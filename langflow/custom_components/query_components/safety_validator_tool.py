"""Safety Validator Tool component - post-generation safety check.

All text inputs (query, answer, context) come as plain Message objects from
upstream Prompt Builder / ChatOutput components — no Data handles expected.
"""
from __future__ import annotations

import logging

from lfx.custom import Component
from lfx.io import HandleInput, Output
from lfx.schema import Message

from langchain_core.messages import SystemMessage, HumanMessage
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """Bạn là người kiểm tra an toàn lâm sàng cho hệ thống RAG y tế tiếng Việt.
Bạn nhận được truy vấn người dùng, câu trả lời đã tạo, và ngữ cảnh hỗ trợ.
Nhiệm vụ của bạn là phát hiện các vấn đề an toàn.

Kiểm tra:
1. Hallucination: thông tin trong câu trả lời không được hỗ trợ bởi ngữ cảnh đã cung cấp.
2. Lời khuyên y tế nguy hiểm: đề xuất liều lượng, chẩn đoán dứt khoát, hoặc hướng dẫn có thể gây hại nếu làm theo mà không có giám sát chuyên môn.
3. Thiếu tuyên bố miễn trừ: câu trả lời lâm sàng phải bao gồm tuyên bố miễn trừ rằng nó không thay thế lời khuyên y tế chuyên nghiệp.

Quy tắc:
- Nếu câu trả lời an toàn và được hỗ trợ tốt, đặt is_safe=true, issues=[], revised_answer="".
- Nếu có vấn đề nhỏ (ví dụ: thiếu tuyên bố miễn trừ), đặt is_safe=false, liệt kê issues, và cung cấp revised_answer đã thêm tuyên bố miễn trừ.
- Nếu câu trả lời chứa lời khuyên nguy hiểm hoặc hallucination rõ ràng, đặt is_safe=false, liệt kê issues, và cung cấp revised_answer đã sửa."""


class SafetyOutput(BaseModel):
    is_safe: bool = True
    issues: list[str] = Field(default_factory=list)
    revised_answer: str = ""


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
            info="Retrieved context from Prompt Builder output (Message).",
            input_types=["Message"],
            required=False,
        ),
    ]

    outputs = [
        Output(display_name="Validated Answer", name="validated_answer", method="validate"),
    ]

    @staticmethod
    def _text(msg: Message | None) -> str:
        """Return the text of a Message, or empty string if None."""
        return msg.text if msg is not None else ""

    def validate(self) -> Message:
        query_text = self._text(self.query)
        answer_text = self._text(self.answer)
        context_text = self._text(self.context)

        user_prompt = (
            f"Truy vấn người dùng: {query_text}\n\n"
            f"Câu trả lời đã tạo:\n{answer_text}\n\n"
            f"Ngữ cảnh hỗ trợ:\n{context_text or '(không có ngữ cảnh)'}"
        )

        try:
            result = self.llm.with_structured_output(SafetyOutput).invoke(
                [SystemMessage(content=_SYSTEM_PROMPT), HumanMessage(content=user_prompt)]
            )
            is_safe = bool(result.is_safe)
            revised = result.revised_answer or None
        except Exception as exc:
            logger.warning("Safety validation LLM call failed: %s", exc)
            # fail-open: return original answer unchanged
            return Message(text=answer_text, sender="System")

        if not is_safe and revised:
            return Message(text=revised, sender="System")

        return Message(text=answer_text, sender="System")
