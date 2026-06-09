from __future__ import annotations

import json

from clinical_rag.clients import OpenAILLMClient
from clinical_rag.config import get_settings

from ..base import DataInput, Output, StrInput, ThinComponent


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
