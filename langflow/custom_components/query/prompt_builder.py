"""Prompt Builder component - selects system prompt based on intent classification."""
from __future__ import annotations

from lfx.custom import Component
from lfx.io import HandleInput, Output
from lfx.schema import Data, Message

from retrieval.prompt_builder import build_prompt
from config.models import QueryAnalysis, RetrievalPlan


class PromptBuilderComponent(Component):
    display_name = "Prompt Builder"
    description = "Selects system prompt by intent classification and builds user prompt with context."
    icon = "edit"
    name = "PromptBuilderComponent"

    inputs = [
        HandleInput(
            name="analysis",
            display_name="Query Analysis",
            info="QueryAnalysis from Clinical Query Analyzer.",
            input_types=["Data", "JSON"],
            required=True,
        ),
        HandleInput(
            name="fused_context",
            display_name="Fused Context",
            info="Fused context from Context Fusion.",
            input_types=["Data", "JSON"],
            required=True,
        ),
    ]

    outputs = [
        Output(display_name="System Prompt", name="system_prompt", method="build_system"),
        Output(display_name="User Prompt", name="user_prompt", method="build_user"),
    ]

    def _get_analysis_and_context(self):
        raw_analysis = self.analysis
        if hasattr(raw_analysis, "data"):
            raw_analysis = raw_analysis.data

        plan = RetrievalPlan(
            sql=raw_analysis.get("retrieval_plan", {}).get("sql", False),
            vector=raw_analysis.get("retrieval_plan", {}).get("vector", False),
            graph=raw_analysis.get("retrieval_plan", {}).get("graph", False),
        )
        analysis = QueryAnalysis(
            user_intent=raw_analysis.get("user_intent", ""),
            patient_scope=raw_analysis.get("patient_scope"),
            need_rewrite=raw_analysis.get("need_rewrite", False),
            rewritten_query=raw_analysis.get("rewritten_query", ""),
            need_hyde=raw_analysis.get("need_hyde", False),
            hyde_document=raw_analysis.get("hyde_document", ""),
            retrieval_plan=plan,
            intent_classification=raw_analysis.get("intent_classification", "general"),
            confidence=raw_analysis.get("confidence", 1.0),
        )

        raw_context = self.fused_context
        if hasattr(raw_context, "data"):
            raw_context = raw_context.data

        return analysis, raw_context

    def build_system(self) -> Message:
        analysis, context = self._get_analysis_and_context()
        system_prompt, _ = build_prompt(analysis, context)
        return Message(text=system_prompt)

    def build_user(self) -> Message:
        analysis, context = self._get_analysis_and_context()
        _, user_prompt = build_prompt(analysis, context)
        return Message(text=user_prompt)
