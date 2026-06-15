from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Any

from .facts import fact_candidates_from_llm_json
from .models import RoutePlan
from .prompting import synthesize_answer_sections
from .router import route_query

logger = logging.getLogger(__name__)

_ROUTER_SYSTEM_PROMPT = "Return RoutePlan JSON only."
_FACT_EXTRACTOR_PROMPT = "Extract durable personalization facts JSON with facts array."
_base = Path(__file__).resolve().parent.parent.parent / "prompts"

_rp = _base / "router_schema_prompt.md"
if _rp.exists():
    _ROUTER_SYSTEM_PROMPT = _rp.read_text(encoding="utf-8")
    logger.info("Loaded router schema prompt from %s", _rp)
else:
    logger.warning("Router schema prompt not found at %s", _rp)

_fp = _base / "fact_extractor_prompt.md"
if _fp.exists():
    _FACT_EXTRACTOR_PROMPT = _fp.read_text(encoding="utf-8")
    logger.info("Loaded fact extractor prompt from %s", _fp)
else:
    logger.warning("Fact extractor prompt not found at %s", _fp)


class QueryPipeline:
    def __init__(
        self,
        postgres,
        qdrant,
        embedder,
        router_llm,
        reranker_llm,
        fact_llm,
        answer_llm=None,
        neo4j=None,
    ):
        self.postgres = postgres
        self.qdrant = qdrant
        self.embedder = embedder
        self.router_llm = router_llm
        self.reranker_llm = reranker_llm
        self.fact_llm = fact_llm
        self.answer_llm = answer_llm
        self.neo4j = neo4j

    def _route(self, query: str, patient_ref_code: str | None) -> RoutePlan:
        deterministic = route_query(query, patient_ref_code)
        # Always try LLM routing first, fall back to deterministic only if LLM fails
        if self.router_llm is None:
            return deterministic
        try:
            data = self.router_llm.complete_json(_ROUTER_SYSTEM_PROMPT, query)
            return RoutePlan(
                intent=data.get("intent", deterministic.intent),
                patient_ref_code=data.get("patient_ref_code") or patient_ref_code,
                time_scope=data.get("time_scope", deterministic.time_scope),
                entities=data.get("entities", []),
                use_neo4j=bool(data.get("use_neo4j", deterministic.use_neo4j)),
                use_qdrant=bool(data.get("use_qdrant", deterministic.use_qdrant)),
                use_hyde=bool(data.get("use_hyde", deterministic.use_hyde)),
                chunk_types=data.get("chunk_types", deterministic.chunk_types),
                prompt_name=data.get("prompt_name", deterministic.prompt_name),
                date_from=data.get("date_from"),
                date_to=data.get("date_to"),
                confidence=float(data.get("confidence", 0.5)),
                reasoning_summary=data.get("reasoning_summary", "LLM structured route"),
            )
        except Exception as exc:
            logger.warning("LLM routing failed, falling back to deterministic: %s", exc)
            return deterministic

    def _generate_hyde(self, query: str, route: RoutePlan) -> str:
        if not route.use_hyde:
            return query
        # Do not use HyDE for exact ref/lab/drug/date queries
        exact_tokens = ["ref", "lab", "drug", "date", "ngày", "mã", "code"]
        if any(token in query.lower() for token in exact_tokens):
            return query
        llm = self.answer_llm or self.router_llm
        if llm is None:
            return query
        try:
            return llm.complete_text(
                "You are a medical retrieval assistant. Generate a concise, clinically accurate paragraph that would be found in a patient record and directly answers the user's query. Use the same language as the query. Output only the paragraph, no explanation.",
                query,
            )
        except Exception as exc:
            logger.warning("HyDE generation failed, using raw query: %s", exc)
            return query

    def _extract_facts(
        self, patient_ref_code: str | None, query: str, session_ref_code: str
    ) -> list[Any]:
        if not patient_ref_code:
            return []
        try:
            data = self.fact_llm.complete_json(
                _FACT_EXTRACTOR_PROMPT, query
            )
            facts = fact_candidates_from_llm_json(
                patient_ref_code,
                data,
                f"MSG:{hashlib.sha256((session_ref_code + query).encode()).hexdigest()[:16]}",
            )
            if facts:
                self.postgres.upsert_patient_facts(facts)
                if self.neo4j is not None:
                    self.neo4j.upsert_fact_nodes(facts)
            return facts
        except Exception as exc:
            logger.warning("Fact extraction failed: %s", exc)
            return []

    def _rank(self, query: str, chunks) -> list[dict[str, Any]]:
        if not chunks:
            return []
        fallback = False
        try:
            prompt = (
                "Rank chunks for query and return JSON array [{chunk_ref_code, score, reason}].\n"
                + "\n".join(
                    f"{chunk.chunk_ref_code}: {chunk.text_for_llm[:500]}"
                    for chunk in chunks
                )
            )
            data = self.reranker_llm.complete_json(
                "Return reranking JSON only.", f"Query: {query}\n{prompt}"
            )
            scores = {
                item["chunk_ref_code"]: item
                for item in (data if isinstance(data, list) else data.get("ranked", []))
            }
        except Exception as exc:
            logger.warning("LLM reranking failed, using raw scores: %s", exc)
            scores = {}
            fallback = True
        ranked = []
        for chunk in chunks:
            if fallback:
                ranked.append(
                    {
                        "chunk_ref_code": chunk.chunk_ref_code,
                        "score": None,
                        "reranker_fallback": True,
                        "text_for_llm": chunk.text_for_llm,
                        "metadata": {
                            "chunk_type": chunk.chunk_type,
                            "source_ref_code": chunk.source_ref_code,
                        },
                    }
                )
            else:
                score = float(scores.get(chunk.chunk_ref_code, {}).get("score", 0.5))
                ranked.append(
                    {
                        "chunk_ref_code": chunk.chunk_ref_code,
                        "score": score,
                        "text_for_llm": chunk.text_for_llm,
                        "metadata": {
                            "chunk_type": chunk.chunk_type,
                            "source_ref_code": chunk.source_ref_code,
                        },
                    }
                )
        return sorted(
            ranked,
            key=lambda item: item["score"] if item["score"] is not None else -1,
            reverse=True,
        )

    def _generate_answer(
        self,
        query: str,
        clinical_lines: list[str],
        structured_lines: list[str],
        memory_lines: list[str],
        interpretation: str,
    ) -> str:
        if self.answer_llm is None:
            answer = synthesize_answer_sections(
                clinical_lines, structured_lines, memory_lines, interpretation
            )
            return (
                answer + "\n\n[Answer generated via local synthesis; LLM unavailable.]"
            )
        try:
            system_prompt = (
                "You are a clinical assistant. Answer the user's query using the provided evidence sections. "
                "Separate your response into: Clinical evidence, Structured measurements, Personalization memory, and Model interpretation. "
                "Be factual, cite dates and values when available, and do not speculate beyond the evidence."
            )
            user_prompt = (
                f"User query: {query}\n\n"
                f"Clinical evidence:\n"
                + "\n".join(f"- {line}" for line in clinical_lines)
                + "\n\n"
                "Structured measurements:\n"
                + "\n".join(f"- {line}" for line in structured_lines)
                + "\n\n"
                "Personalization memory (not clinical evidence):\n"
                + "\n".join(f"- {line}" for line in memory_lines)
                + "\n\n"
                f"Model interpretation: {interpretation}"
            )
            return self.answer_llm.complete_text(system_prompt, user_prompt)
        except Exception as exc:
            logger.warning("LLM answer generation failed, using local synthesis: %s", exc)
            answer = synthesize_answer_sections(
                clinical_lines, structured_lines, memory_lines, interpretation
            )
            return (
                answer + "\n\n[Answer generated via local synthesis; LLM unavailable.]"
            )

    def answer(
        self,
        query: str,
        patient_ref_code: str | None = None,
        session_ref_code: str | None = None,
    ) -> dict[str, Any]:
        session_ref_code = (
            session_ref_code
            or f"SESSION:{hashlib.sha256((patient_ref_code or '' + query).encode()).hexdigest()[:12]}"
        )
        if hasattr(self.postgres, "save_chat_message"):
            self.postgres.save_chat_message(
                session_ref_code, patient_ref_code, "user", query
            )
        route = self._route(query, patient_ref_code)

        # Structured retrieval: Neo4j first if available, else PostgreSQL
        graph_evidence = []
        if route.use_neo4j:
            if self.neo4j is not None and hasattr(self.neo4j, "latest_graph_evidence"):
                try:
                    graph_evidence = self.neo4j.latest_graph_evidence(
                        route.patient_ref_code, route
                    )
                except Exception as exc:
                    logger.warning("Neo4j graph evidence retrieval failed: %s", exc)
                    graph_evidence = []
            if not graph_evidence and hasattr(self.postgres, "latest_graph_evidence"):
                graph_evidence = self.postgres.latest_graph_evidence(
                    route.patient_ref_code, route
                )

        candidates = []
        if route.use_qdrant:
            try:
                hyde_query = self._generate_hyde(query, route)
                query_vector = self.embedder.embed_texts([hyde_query])[0]
                candidates = self.qdrant.search(
                    query_vector,
                    patient_ref_code=route.patient_ref_code,
                    chunk_types=route.chunk_types,
                )
            except Exception as exc:
                logger.warning("Qdrant search failed: %s", exc)
                candidates = []

        chunk_refs = [
            candidate["chunk_ref_code"]
            for candidate in candidates
            if candidate.get("chunk_ref_code")
        ]
        chunks = self.postgres.fetch_chunks(chunk_refs) if chunk_refs else []

        ranked = self._rank(query, chunks)
        memory_used = (
            self.postgres.active_facts(patient_ref_code) if patient_ref_code else []
        )
        new_facts = self._extract_facts(patient_ref_code, query, session_ref_code)
        clinical_lines = [str(item) for item in graph_evidence] + [
            item["text_for_llm"] for item in ranked[:5] if item.get("text_for_llm")
        ]
        structured_lines = [
            str(item) for item in graph_evidence if isinstance(item, dict)
        ]
        memory_lines = [str(item) for item in memory_used]
        interpretation = (
            "Retrieved evidence was used to answer the question."
            if clinical_lines
            else "No matching clinical evidence was found for this query."
        )
        answer = self._generate_answer(
            query, clinical_lines, structured_lines, memory_lines, interpretation
        )

        if hasattr(self.postgres, "save_chat_message"):
            self.postgres.save_chat_message(
                session_ref_code, patient_ref_code, "assistant", answer
            )

        # Include structured graph evidence in the response evidence list
        evidence = ranked + list(graph_evidence)

        return {
            "answer": answer,
            "route_plan": route.__dict__,
            "evidence": evidence,
            "memory_used": memory_used,
            "flow_id": None,
            "new_facts": [fact.__dict__ for fact in new_facts],
        }
