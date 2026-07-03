"""UserContextBuilder — formats fused retrieval + query analysis into a
Vietnamese clinical context message consumed downstream by the LLM prompt.
"""
from __future__ import annotations

from lfx.custom import Component
from lfx.io import HandleInput, Output
from lfx.schema import Data, Message


class UserContextBuilder(Component):
    display_name = "User Context Builder"
    description = "Builds user context message from fused retrieval data and query analysis."
    icon = "person"
    name = "UserContextBuilder"

    inputs = [
        HandleInput(
            name="fused_context",
            display_name="Fused Context",
            info="Fused context from ContextFusionComponent.",
            input_types=["Data"],
            required=True,
        ),
        HandleInput(
            name="analysis",
            display_name="Query Analysis",
            info="QueryAnalysis from ClinicalQueryAnalyzer.",
            input_types=["Data"],
            required=True,
        ),
    ]

    outputs = [
        Output(display_name="User Message", name="user_message", method="build_user_message"),
    ]

    def _as_dict(self, v):
        if v is None:
            return {}
        if isinstance(v, list) and v:
            v = v[0]
        if hasattr(v, "data") and isinstance(v.data, dict):
            return v.data
        return v if isinstance(v, dict) else {}

    def build_user_message(self) -> Message:
        ctx = self._as_dict(self.fused_context)
        analysis = self._as_dict(self.analysis)

        # Extract fields
        clinical = ctx.get("clinical_context", [])
        structured = ctx.get("structured_data", [])
        memory = ctx.get("memory_context", [])
        intent = analysis.get("intent_classification", "general")
        patient_scope = analysis.get("patient_scope", "")

        # Build Vietnamese formatted message
        parts = []
        if intent:
            parts.append(f"Intent: {intent}")
        if patient_scope:
            parts.append(f"Bệnh nhân: {patient_scope}")
        if clinical:
            parts.append("=== Bằng chứng lâm sàng ===")
            parts.extend(clinical)
        if structured:
            parts.append("=== Dữ liệu có cấu trúc ===")
            for item in structured:
                if isinstance(item, dict):
                    parts.append(f"- {item.get('text', item)}")
                else:
                    parts.append(f"- {item}")
        if memory:
            parts.append("=== Bối cảnh bệnh nhân ===")
            parts.extend(memory)

        text = "\n".join(parts) if parts else "Không có dữ liệu ngữ cảnh."
        return Message(text=text, sender="System")
