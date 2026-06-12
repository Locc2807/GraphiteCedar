from __future__ import annotations

import hashlib
from typing import Any

from .facts import fact_candidates_from_llm_json
from .models import RoutePlan
from .prompting import synthesize_answer_sections
from .router import route_query


class QueryPipeline:
    def __init__(self, postgres, qdrant, embedder, router_llm, reranker_llm, fact_llm):
        self.postgres = postgres
        self.qdrant = qdrant
        self.embedder = embedder
        self.router_llm = router_llm
        self.reranker_llm = reranker_llm
        self.fact_llm = fact_llm

    def _route(self, query: str, patient_ref_code: str | None) -> RoutePlan:
        deterministic = route_query(query, patient_ref_code)
        exact = any(token in query.lower() for token in ["hba1c", "alt", "ast", "ggt", "mới nhất", "latest", "ngày", "ref"])
        if exact:
            return deterministic
        try:
            data = self.router_llm.complete_json("Return RoutePlan JSON only.", query)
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
        except Exception:
            return deterministic

    def _extract_facts(self, patient_ref_code: str | None, query: str, session_ref_code: str) -> list[FactCandidate]:
        if not patient_ref_code:
            return []
        try:
            data = self.fact_llm.complete_json("Extract durable personalization facts JSON with facts array.", query)
            facts = fact_candidates_from_llm_json(patient_ref_code, data, f"MSG:{hashlib.sha256((session_ref_code + query).encode()).hexdigest()[:16]}")
            if facts:
                self.postgres.upsert_patient_facts(facts)
            return facts
        except Exception:
            return []

    def _rank(self, query: str, chunks) -> list[dict[str, Any]]:
        if not chunks:
            return []
        try:
            prompt = "Rank chunks for query and return JSON array [{chunk_ref_code, score, reason}].\n" + "\n".join(f"{chunk.chunk_ref_code}: {chunk.text_for_llm[:500]}" for chunk in chunks)
            data = self.reranker_llm.complete_json("Return reranking JSON only.", f"Query: {query}\n{prompt}")
            scores = {item["chunk_ref_code"]: item for item in (data if isinstance(data, list) else data.get("ranked", []))}
        except Exception:
            scores = {}
        ranked = []
        for chunk in chunks:
            score = float(scores.get(chunk.chunk_ref_code, {}).get("score", 0.5))
            ranked.append({"chunk_ref_code": chunk.chunk_ref_code, "score": score, "text_for_llm": chunk.text_for_llm, "metadata": {"chunk_type": chunk.chunk_type, "source_ref_code": chunk.source_ref_code}})
        return sorted(ranked, key=lambda item: item["score"], reverse=True)

    def answer(self, query: str, patient_ref_code: str | None = None, session_ref_code: str | None = None) -> dict[str, Any]:
        session_ref_code = session_ref_code or f"SESSION:{hashlib.sha256((patient_ref_code or '' + query).encode()).hexdigest()[:12]}"
        if hasattr(self.postgres, "save_chat_message"):
            self.postgres.save_chat_message(session_ref_code, patient_ref_code, "user", query)
        route = self._route(query, patient_ref_code)
        graph_evidence = self.postgres.latest_graph_evidence(route.patient_ref_code, route) if route.use_neo4j else []
        candidates = []
        if route.use_qdrant:
            query_vector = self.embedder.embed_texts([query])[0]
            candidates = self.qdrant.search(query_vector, patient_ref_code=route.patient_ref_code, chunk_types=route.chunk_types)
        chunks = self.postgres.fetch_chunks([candidate["chunk_ref_code"] for candidate in candidates if candidate.get("chunk_ref_code")])
        ranked = self._rank(query, chunks)
        memory_used = self.postgres.active_facts(patient_ref_code) if patient_ref_code else []
        new_facts = self._extract_facts(patient_ref_code, query, session_ref_code)
        clinical_lines = [str(item) for item in graph_evidence] + [item["text_for_llm"] for item in ranked[:5]]
        memory_lines = [str(item) for item in memory_used]
        interpretation = "Retrieved evidence was used to answer the question." if clinical_lines else "No matching clinical evidence was found for this query."
        answer = synthesize_answer_sections(clinical_lines, [], memory_lines, interpretation)
        return {"answer": answer, "route_plan": route.__dict__, "evidence": ranked, "memory_used": memory_used, "flow_id": None, "new_facts": [fact.__dict__ for fact in new_facts]}
