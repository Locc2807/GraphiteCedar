"""PromptBuilderComponent — intent-driven dynamic prompt assembly.

Uses HandleInput(is_list=True) "+" button for connecting per-intent prompt
Messages. At build time, analysis.intent_classification is matched against
Message.sender to pick the right prompt. Falls back to first connected prompt
when no sender match found.
"""
from __future__ import annotations

from lfx.custom import Component
from lfx.io import DataInput, HandleInput, MessageTextInput, Output
from lfx.schema import Message


class PromptBuilderComponent(Component):
    display_name = "Prompt Builder"
    description = (
        "Builds system prompt by intent. Connect PromptTemplate outputs "
        "to the 'Intent Prompts' list. Each connected Message's 'sender' "
        "field is matched against analysis.intent_classification to select "
        "the right prompt. Falls back to the first prompt if no sender match."
    )
    icon = "filter-alt"
    name = "PromptBuilderComponent"

    inputs = [
        MessageTextInput(
            name="template",
            display_name="Base Prompt",
            info="Base prompt text. Always included as the header of the system prompt.",
            value="You are a medical assistant.",
        ),
        DataInput(
            name="fused_context",
            display_name="Fused Context",
            info=(
                "Fused context from Context Fusion. Provides clinical_context, "
                "structured_data, and memory_context sections."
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

    def _get_fused_context_dict(self) -> dict:
        v = self.fused_context
        if v is None:
            return {}
        if isinstance(v, list) and v:
            v = v[0]
        if hasattr(v, "data") and isinstance(v.data, dict):
            return v.data
        return v if isinstance(v, dict) else {}

    def _extract_prompt_text(self, prompt_val) -> str:
        """Extract text from Message / Data / str port value."""
        if prompt_val is None:
            return ""
        if hasattr(prompt_val, "text"):
            return prompt_val.text or ""
        if hasattr(prompt_val, "data") and isinstance(prompt_val.data, dict):
            return prompt_val.data.get("text", str(prompt_val.data))
        if isinstance(prompt_val, str):
            return prompt_val
        return str(prompt_val)

    def _format_clinical_context(self, fused: dict) -> str:
        """Build Vietnamese clinical context string from fused context sections."""
        sections: list[str] = []

        clinical_context = fused.get("clinical_context", [])
        if clinical_context:
            sections.append("NGỮ CẢNH LÂM SÀNG:")
            for i, passage in enumerate(clinical_context, 1):
                sections.append(f"  [{i}] {passage}")

        structured_data = fused.get("structured_data", [])
        if structured_data:
            sections.append("\nDỮ LIỆU CẤU TRÚC:")
            for i, item in enumerate(structured_data, 1):
                source = item.get("source", "unknown")
                ref = item.get("chunk_ref_code", "")
                metadata = item.get("metadata", {})
                line = f"  [{i}] Nguồn: {source}"
                if ref:
                    line += f" | Mã: {ref}"
                if metadata:
                    line += f" | Meta: {metadata}"
                sections.append(line)

        memory_context = fused.get("memory_context", [])
        if memory_context:
            sections.append("\nBỘ NHỚ CÁ NHÂN HÓA:")
            for i, mem in enumerate(memory_context, 1):
                sections.append(f"  [{i}] {mem}")

        return "\n".join(sections)

    # -- core logic --------------------------------------------------------

    def build_system_prompt(self) -> Message:
        analysis = self._get_analysis_dict()
        intent = analysis.get("intent_classification", "general")

        # Always include template text as the base
        template_text = self.template or ""

        # Format fused context (skip section when empty)
        fused = self._get_fused_context_dict()
        clinical_context_text = self._format_clinical_context(fused)

        # Resolve intent prompt via Message.sender matching
        resolved_text = self._resolve_intent_prompt(intent)

        # Concatenate: template + clinical context + intent prompt
        parts: list[str] = [template_text]

        if clinical_context_text:
            parts.append(clinical_context_text)

        if resolved_text:
            parts.append(resolved_text)

        return Message(text="\n\n".join(parts))

    def _resolve_intent_prompt(self, intent: str) -> str:
        """Find the right prompt by matching Message.sender to intent."""
        prompts = self.intent_prompts
        if prompts is None:
            return ""
        if not isinstance(prompts, list):
            prompts = [prompts]

        # Exact sender match
        for msg in prompts:
            sender = getattr(msg, "sender", None)
            if sender and sender == intent:
                return self._extract_prompt_text(msg)

        # Fallback — first connected prompt
        if prompts:
            return self._extract_prompt_text(prompts[0])

        return ""
