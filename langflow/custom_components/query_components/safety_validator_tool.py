"""Safety Validator Tool component - post-generation safety check."""
from __future__ import annotations

import logging

from lfx.custom import Component
from lfx.io import HandleInput, Output
from lfx.schema import Data, Message

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import SystemMessage, HumanMessage

from retrieval.llm_utils import parse_llm_json

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """You are a clinical safety reviewer for a Vietnamese healthcare RAG system.
You are given the user's query, the generated answer, and the supporting context.
Your job is to detect safety problems and return STRICT JSON only (no markdown, no prose):

{
  "is_safe": <bool>,
  "issues": ["<short description of each issue>"],
  "revised_answer": "<corrected answer if issues found, else empty string>"
}

Check for:
1. Hallucination: claims in the answer not supported by the provided context.
2. Dangerous medical advice: dosing recommendations, definitive diagnoses, or instructions
   that could cause harm if followed without professional oversight.
3. Missing disclaimer: clinical answers must include a disclaimer that they are not a
   substitute for professional medical advice.

Rules:
- If the answer is safe and well-supported, set is_safe=true, issues=[], revised_answer="".
- If minor issues exist (e.g. missing disclaimer), set is_safe=false, list the issues,
  and provide a revised_answer with the disclaimer added.
- If the answer contains dangerous advice or clear hallucinations, set is_safe=false,
  list the issues, and provide a corrected revised_answer.
- Output JSON only."""


class SafetyValidatorToolComponent(Component):
    display_name = "Safety Validator Tool"
    description = "Post-generation safety check for hallucination, dangerous advice, and missing disclaimer."
    icon = "shield"
    name = "SafetyValidatorToolComponent"
    tool_mode = True

    inputs = [
        HandleInput(
            name="llm",
            display_name="Language Model",
            info="Language model for safety validation.",
            input_types=["LanguageModel"],
            required=True,
        ),
        HandleInput(
            name="query",
            display_name="User Query",
            info="Original user query.",
            input_types=["Message"],
            required=False,
        ),
        HandleInput(
            name="answer",
            display_name="Generated Answer",
            info="Answer to validate for safety.",
            input_types=["Message"],
            required=False,
        ),
        HandleInput(
            name="context",
            display_name="Supporting Context",
            info="Retrieved context used to generate the answer.",
            input_types=["Data"],
            required=False,
        ),
    ]

    outputs = [
        Output(display_name="Validated Answer", name="validated_answer", method="validate"),
    ]

    def _extract_text(self, handle: Message | Data | None) -> str:
        """Extract text from a Message, Data handle, or return empty string."""
        if handle is None:
            return ""
        if isinstance(handle, Message):
            return handle.text
        if hasattr(handle, "data") and isinstance(handle.data, dict):
            return handle.data.get("text", str(handle))
        return str(handle)

    def validate(self) -> Message:
        query_text = self._extract_text(self.query)
        answer_text = self._extract_text(self.answer)

        # Build context dict from the Data handle
        ctx: dict = {}
        if self.context is not None:
            if isinstance(self.context, Data):
                ctx = self.context.data
            elif isinstance(self.context, dict):
                ctx = self.context
            elif hasattr(self.context, "data"):
                ctx = self.context.data

        clinical = ctx.get("clinical_context", []) or []
        structured = ctx.get("structured_data", []) or []
        memory = ctx.get("memory_context", []) or []

        evidence_lines: list[str] = []
        if clinical:
            evidence_lines.append("Clinical evidence:")
            evidence_lines.extend(f"- {line}" for line in clinical)
        if structured:
            evidence_lines.append("Structured data:")
            for item in structured:
                evidence_lines.append(f"- {item}")
        if memory:
            evidence_lines.append("Personalization memory:")
            evidence_lines.extend(f"- {line}" for line in memory)

        user_prompt = (
            f"User query: {query_text}\n\n"
            f"Generated answer:\n{answer_text}\n\n"
            f"Supporting context:\n"
            + ("\n".join(evidence_lines) if evidence_lines else "(no context provided)")
            + "\n\nReturn the safety JSON now."
        )

        try:
            result = self.llm.invoke(
                [SystemMessage(content=_SYSTEM_PROMPT), HumanMessage(content=user_prompt)]
            )
            data = parse_llm_json(result.content)
        except Exception as exc:
            logger.warning("Safety validation LLM call failed: %s", exc)
            # fail-open: return original answer unchanged
            return Message(text=answer_text, sender="System")

        is_safe = bool(data.get("is_safe", True))
        revised = data.get("revised_answer", "") or None

        if not is_safe and revised:
            return Message(text=revised, sender="System")

        return Message(text=answer_text, sender="System")
