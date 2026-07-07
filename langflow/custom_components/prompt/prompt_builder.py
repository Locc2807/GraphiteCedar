"""PromptBuilderComponent — intent-driven dynamic prompt assembly.


Intent prompts are collected into a JSON dict of {"<intent>": "<prompt_text>"}
and concatenated with base prompt and fused context.
"""
from __future__ import annotations

import json

from lfx.custom import Component
from lfx.io import HandleInput, MessageInput, MessageTextInput, Output
from lfx.schema import Message


class PromptBuilderComponent(Component):
    display_name = "Prompt Builder"
    description = (
        "Builds system prompt by intent. Connect PromptTemplate outputs "
        "to the 'Intent Prompts' list. "
        "Output format: template + intent prompt + fused_context}."
    )
    icon = "filter-alt"
    name = "PromptBuilderComponent"

    inputs = [
        MessageTextInput(
            name="base_prompt",
            display_name="Base Prompt",
            info="Base prompt text. Always included as the header of the system prompt.",
            value="You are a medical assistant.",
        ),
        MessageInput(
            name="fused_context",
            display_name="Fused Context",
            info=(
                "Fused context from Context Fusion as a Message (plain text). "
                "ContextFusion emitted Data: text aggregation only."
            ),
            required=False,
        ),
        HandleInput(
            name="analysis",
            display_name="Query Analysis",
            info=(
                "QueryAnalysis from Query Analyzer. "
                "Uses ``intent_classification`` to pick the right prompt."
            ),
            input_types=["Data"],
            required=True,
        ),
        HandleInput(
            name="intent_prompts",
            display_name="Intent Prompts",
            info=(
                "Connected PromptTemplate outputs, one per intent. "
                "The Message.sender field must match the intent name "
                "(e.g. 'medication_guidance', 'lab_explanation')."
            ),
            input_types=["Message"],
            is_list=True,
            required=False,
        ),
    ]

    outputs = [
        Output(
            display_name="System Prompt",
            name="system_prompt",
            method="build_system_prompt",
        ),
    ]

    # -- helpers -----------------------------------------------------------

    def _get_analysis_dict(self) -> dict:
        v = self.analysis
        if v is None:
            return {}
        if isinstance(v, list) and v:
            v = v[0]
        if hasattr(v, "data") and isinstance(v.data, dict):
            return v.data
        return v if isinstance(v, dict) else {}

    def _get_fused_context_text(self) -> str:
        v = self.fused_context
        if v is None:
            return ""
        if isinstance(v, list) and v:
            v = v[0]
        if isinstance(v, Message):
            return v.text or ""
        if hasattr(v, "text"):
            return v.text or ""
        return str(v) if v else ""

    def _extract_prompt_text(self, prompt_val) -> dict:
        """Extract text from Message / Data / str port value."""
        if prompt_val is None:
            return {}
        if hasattr(prompt_val, "data") and isinstance(prompt_val.data, dict):
            return prompt_val.data
        if isinstance(prompt_val, list) and prompt_val:
            prompt_val = prompt_val[0]
        if isinstance(prompt_val, str):
            return dict(json.loads(prompt_val))
        return dict(json.loads(prompt_val.data)) if hasattr(prompt_val, "data") else {}

    # -- core logic --------------------------------------------------------

    def build_system_prompt(self) -> Message:
        analysis = self._get_analysis_dict()

        # Always include base prompt as the base
        template_text = self.base_prompt or ""

        # ContextFusion already formatted plain-text context — use as-is
        context_text = self._get_fused_context_text()

        # Collect all intent prompts into JSON dict: {"intent_name": "prompt_text"}
        intent_dict = self._extract_prompt_text(self.intent_prompts) if self.intent_prompts else {}

        # Concatenate: template + fused context + intent prompts JSON
        parts: list[str] = ["=== Base Prompt ===", template_text]

        if intent_dict:
            parts.append("=== Intent Prompts ===")
            intent = analysis.get("intent_classification", "general")
            intent_prompt = intent_dict.get(intent) or next(iter(intent_dict.values()), "")
            parts.append(intent_prompt)

        if context_text:
            parts.append("=== Context ===")
            parts.append(context_text)

        return Message(text="\n\n".join(parts))
