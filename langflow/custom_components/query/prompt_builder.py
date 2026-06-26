"""Prompt Builder component - selects system prompt and builds user context for the built-in Prompt Template."""
from __future__ import annotations

from lfx.custom import Component
from lfx.io import HandleInput, Output
from lfx.schema import Message

from retrieval.prompt_builder import select_intent_template, build_user_context
from config.models import QueryAnalysis, RetrievalPlan

from retrieval.normalize import normalize_data_payload


class PromptBuilderComponent(Component):
    display_name = "Prompt Selector"
    description = "Selects intent-based system prompt template and builds user context payload."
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
        HandleInput(
            name="template_general",
            display_name="Template: General",
            input_types=["Message"],
            required=False,
        ),
        HandleInput(
            name="template_lab_review",
            display_name="Template: Lab Review",
            input_types=["Message"],
            required=False,
        ),
        HandleInput(
            name="template_medication",
            display_name="Template: Medication",
            input_types=["Message"],
            required=False,
        ),
        HandleInput(
            name="template_diagnosis",
            display_name="Template: Diagnosis",
            input_types=["Message"],
            required=False,
        ),
        HandleInput(
            name="template_timeline",
            display_name="Template: Timeline",
            input_types=["Message"],
            required=False,
        ),
    ]

    outputs = [
        Output(display_name="Template Text", name="template_text", method="build_template"),
        Output(display_name="User Context", name="user_context", method="build_user_context_output"),
    ]

    def _get_analysis_and_context(self):
        raw_analysis = normalize_data_payload(self.analysis)

        plan = RetrievalPlan(
            sql=raw_analysis.get("retrieval_plan", {}).get("sql", False),
            vector=raw_analysis.get("retrieval_plan", {}).get("vector", False),
            graph=raw_analysis.get("retrieval_plan", {}).get("graph", False),
        )
        
        intent = raw_analysis.get("intent_classification", "general")
        if intent not in ["general", "lab_review", "medication", "diagnosis", "timeline"]:
            intent = "general"

        analysis = QueryAnalysis(
            user_intent=raw_analysis.get("user_intent", ""),
            patient_scope=raw_analysis.get("patient_scope"),
            need_rewrite=raw_analysis.get("need_rewrite", False),
            rewritten_query=raw_analysis.get("rewritten_query", ""),
            need_hyde=raw_analysis.get("need_hyde", False),
            hyde_document=raw_analysis.get("hyde_document", ""),
            retrieval_plan=plan,
            intent_classification=intent,
            confidence=raw_analysis.get("confidence", 1.0),
        )

        raw_context = normalize_data_payload(self.fused_context)
        return analysis, raw_context

    def build_template(self) -> Message:
        analysis, _ = self._get_analysis_and_context()
        intent = analysis.intent_classification or "general"

        slot_name = f"template_{intent}"
        if hasattr(self, slot_name):
            val = getattr(self, slot_name)
            if val is not None:
                if isinstance(val, Message):
                    return val
                if isinstance(val, str):
                    return Message(text=val)

        template = select_intent_template(analysis)
        return Message(text=template)

    def build_user_context_output(self) -> Message:
        analysis, context = self._get_analysis_and_context()
        user_context_str = build_user_context(context, analysis.user_intent, analysis.patient_scope)
        return Message(text=user_context_str)
