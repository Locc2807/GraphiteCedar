"""PrometheusPromptBuilder — intent-driven dynamic prompt assembly.

User enters intent names (comma or newline separated) in the ``intents_list``
CodeInput. ``update_build_config`` creates one ``prompt_{intent}`` HandleInput
port per intent. At build time, ``analysis.intent_classification`` picks the
matching port, ``fused_context`` supplies clinical context, and the two are
merged into a single system ``Message``.
"""
from __future__ import annotations

from lfx.custom import Component
from lfx.io import CodeInput, DataInput, HandleInput, MessageTextInput, Output
from lfx.schema import Message


class PromptBuilderComponent(Component):
    display_name = "Prompt Builder"
    description = (
        "Builds system prompt by intent. Enter intent names in 'intents_list' "
        "(comma or newline separated) to create one 'prompt_{intent}' port "
        "per intent. Connect PromptTemplate outputs to matching ports. The "
        "fused_context and analysis inputs drive Vietnamese clinical context "
        "assembly."
    )
    icon = "filter-alt"
    name = "PromptBuilderComponent"

    inputs = [
        CodeInput(
            name="intents_list",
            display_name="Intents List",
            info=(
                "Intent names, one per line or comma separated. Each intent "
                "creates a 'prompt_{intent}' HandleInput port. Edit to add "
                "or remove intent ports in real time."
            ),
            value="general\nlab_results\ndiagnosis\nmedication",
            real_time_refresh=True,
        ),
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
                "Uses ``intent_classification`` to pick the right port."
            ),
            input_types=["Data"],
            required=True,
        ),
    ]

    outputs = [
        Output(
            display_name="System Prompt",
            name="system_prompt",
            method="build_system_prompt",
        ),
    ]

    def update_build_config(
        self,
        build_config: dict,
        field_value: str,
        field_name: str | None = None,
    ) -> dict:
        """Create ``prompt_{intent}`` HandleInput ports from ``intents_list``."""
        if field_name == "intents_list":
            # Remove stale dynamic ports
            stale = [k for k in build_config if k.startswith("prompt_")]
            for k in stale:
                del build_config[k]

            # Split by comma or newline, strip whitespace, drop empties
            raw = field_value or ""
            for sep in (",", "\n"):
                raw = raw.replace(sep, "\n")
            intents = [i.strip() for i in raw.split("\n") if i.strip()]

            for intent in intents:
                build_config[f"prompt_{intent}"] = {
                    "type": "HandleInput",
                    "input_types": ["Message"],
                    "display_name": f"Prompt: {intent}",
                    "info": (
                        f"System prompt template for '{intent}' intent. "
                        "Connect PromptTemplate output here."
                    ),
                    "required": False,
                }
        return build_config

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

    def build_system_prompt(self) -> Message:
        analysis = self._get_analysis_dict()
        intent = analysis.get("intent_classification", "general")

        # Always include template text as the base
        template_text = self.template or ""

        # Format fused context (skip section when empty)
        fused = self._get_fused_context_dict()
        clinical_context_text = self._format_clinical_context(fused)

        # Get matching prompt port text
        port_name = f"prompt_{intent}"
        prompt_val = getattr(self, port_name, None)
        intent_prompt = self._extract_prompt_text(prompt_val)

        # Concatenate: template + clinical context + intent prompt
        parts: list[str] = [template_text]

        if clinical_context_text:
            parts.append(clinical_context_text)

        if intent_prompt:
            parts.append(intent_prompt)

        final_text = "\n\n".join(parts)
        return Message(text=final_text)
