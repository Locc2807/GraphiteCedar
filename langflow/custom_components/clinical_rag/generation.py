from __future__ import annotations

import json

from clinical_rag.clients import OpenAILLMClient
from clinical_rag.config import get_settings
from clinical_rag.prompting import synthesize_answer_sections

from .base import DataInput, Output, StrInput, ThinComponent


class HyDEGenerator(ThinComponent):
    display_name = "HyDE Generator"
    name = "HyDEGenerator"
    description = (
        "Generate hypothetical retrieval text only for broad semantic queries."
    )
    icon = "wand"
    category = "Clinical RAG / Generation"
    inputs = [
        StrInput(
            name="user_query",
            display_name="User Query",
            info="The user's natural language query.",
        ),
        DataInput(
            name="route_plan", display_name="Route Plan", info="Structured route plan."
        ),
    ]
    outputs = [Output(display_name="HyDE Text", name="hyde_text", method="run")]

    def run(self, user_query, route_plan):
        settings = get_settings()
        llm_client = OpenAILLMClient(
            settings.openai_base_url, settings.openai_api_key, settings.hyde_model
        )
        return llm_client.complete_text(
            "Write hypothetical clinical retrieval text, not an answer.",
            user_query,
        )


class ClinicalReranker(ThinComponent):
    display_name = "Clinical Reranker"
    name = "ClinicalReranker"
    description = "Rerank full PostgreSQL chunk text by relevance."
    icon = "list"
    category = "Clinical RAG / Query"
    inputs = [
        StrInput(
            name="query", display_name="Query", info="The query text for reranking."
        ),
        DataInput(
            name="chunks",
            display_name="Chunks",
            info="List of clinical chunks to rerank.",
        ),
    ]
    outputs = [Output(display_name="Ranked Chunks", name="ranked_chunks", method="run")]

    def run(self, query, chunks):
        settings = get_settings()
        llm_client = OpenAILLMClient(
            settings.reranker_base_url,
            settings.reranker_api_key,
            settings.reranker_model,
        )
        return llm_client.complete_json(
            "Return reranked chunk JSON.",
            json.dumps(
                {"query": query, "chunks": chunks}, default=str, ensure_ascii=False
            ),
        )


class PromptSelector(ThinComponent):
    display_name = "Prompt Selector"
    name = "PromptSelector"
    description = "Select one prompt from fixed enum."
    icon = "bookmark"
    category = "Clinical RAG / Query"
    inputs = [
        DataInput(
            name="route_plan", display_name="Route Plan", info="Structured route plan."
        ),
    ]
    outputs = [
        Output(
            display_name="Prompt Template Name",
            name="prompt_template_name",
            method="prompt_template_name",
        ),
        Output(
            display_name="Prompt Inputs", name="prompt_inputs", method="prompt_inputs"
        ),
    ]

    def prompt_template_name(self, route_plan):
        return route_plan.prompt_name

    def prompt_inputs(self, route_plan):
        return {}


class AnswerSynthesizer(ThinComponent):
    display_name = "Answer Synthesizer"
    name = "AnswerSynthesizer"
    description = "Generate final answer using evidence and memory separately."
    icon = "message-square"
    category = "Clinical RAG / Generation"
    inputs = [
        StrInput(
            name="user_query",
            display_name="User Query",
            info="The user's natural language query.",
        ),
        DataInput(
            name="route_plan", display_name="Route Plan", info="Structured route plan."
        ),
        DataInput(
            name="graph_results",
            display_name="Graph Results",
            info="Results from Neo4j graph retrieval.",
        ),
        DataInput(
            name="ranked_chunks",
            display_name="Ranked Chunks",
            info="Reranked clinical chunks.",
        ),
        DataInput(
            name="memory_facts",
            display_name="Memory Facts",
            info="Personalization memory facts.",
        ),
        StrInput(
            name="prompt_template_name",
            display_name="Prompt Template Name",
            info="Name of the selected prompt template.",
        ),
    ]
    outputs = [
        Output(display_name="Answer", name="answer", method="answer"),
        Output(display_name="Citations", name="citations", method="citations"),
    ]

    def answer(
        self,
        user_query,
        route_plan,
        graph_results,
        ranked_chunks,
        memory_facts,
        prompt_template_name,
    ):
        clinical_evidence = (
            [c.text_for_llm for c in ranked_chunks] if ranked_chunks else []
        )
        structured_measurements = (
            [str(r) for r in graph_results] if graph_results else []
        )
        personalization_memory = [str(f) for f in memory_facts] if memory_facts else []
        return synthesize_answer_sections(
            clinical_evidence,
            structured_measurements,
            personalization_memory,
            prompt_template_name,
        )

    def citations(
        self,
        user_query,
        route_plan,
        graph_results,
        ranked_chunks,
        memory_facts,
        prompt_template_name,
    ):
        citations = []
        for chunk in ranked_chunks or []:
            citations.append(
                {"type": "chunk", "ref": getattr(chunk, "chunk_ref_code", None)}
            )
        for result in graph_results or []:
            if isinstance(result, dict):
                citations.append(
                    {"type": "graph", "ref": result.get("examination_ref_code")}
                )
        return citations
