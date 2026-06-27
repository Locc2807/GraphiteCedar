"""Safety validator: SLM post-generation safety check."""
from __future__ import annotations

import logging
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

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


class SafetyValidator:
    """SLM post-generation safety check (separate from the generation LLM call)."""

    def __init__(self, llm: BaseChatModel):
        self.llm = llm

    def validate(self, query: str, answer: str, context: dict[str, Any]) -> dict[str, Any]:
        """Check the answer for hallucination, dangerous advice, and missing disclaimer.

        Returns: {"is_safe": bool, "issues": list[str], "revised_answer": str | None}
        """
        clinical = context.get("clinical_context", []) or []
        structured = context.get("structured_data", []) or []
        memory = context.get("memory_context", []) or []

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
            f"User query: {query}\n\n"
            f"Generated answer:\n{answer}\n\n"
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
            return {
                "is_safe": True,  # fail-open: do not block answers when validator is down
                "issues": ["safety_validator_unavailable"],
                "revised_answer": None,
            }

        is_safe = bool(data.get("is_safe", True))
        issues = list(data.get("issues", []) or [])
        revised = data.get("revised_answer", "") or None
        if revised and not revised.strip():
            revised = None
        return {
            "is_safe": is_safe,
            "issues": issues,
            "revised_answer": revised,
        }