from __future__ import annotations

import json

from clinical_rag.prompting import synthesize_answer_sections

from .base import ThinComponent


class HyDEGenerator(ThinComponent):
    display_name = "HyDEGenerator"
    name = "HyDEGenerator"
    category = "Clinical RAG / Generation"

    def run(self, llm_client, query: str):
        return llm_client.complete_text("Write hypothetical clinical retrieval text, not an answer.", query)


class ClinicalReranker(ThinComponent):
    display_name = "ClinicalReranker"
    name = "ClinicalReranker"
    category = "Clinical RAG / Generation"

    def run(self, reranker_llm, query: str, chunks):
        return reranker_llm.complete_json("Return reranked chunk JSON.", json.dumps({"query": query, "chunks": chunks}, default=str, ensure_ascii=False))


class PromptSelector(ThinComponent):
    display_name = "PromptSelector"
    name = "PromptSelector"
    category = "Clinical RAG / Generation"

    def run(self, route_plan):
        return route_plan.prompt_name


class AnswerSynthesizer(ThinComponent):
    display_name = "AnswerSynthesizer"
    name = "AnswerSynthesizer"
    category = "Clinical RAG / Generation"

    def run(self, clinical_evidence: list[str], structured_measurements: list[str], personalization_memory: list[str], model_interpretation: str):
        return synthesize_answer_sections(clinical_evidence, structured_measurements, personalization_memory, model_interpretation)
