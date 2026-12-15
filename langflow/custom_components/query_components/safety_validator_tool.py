"""Safety Validator Tool component - post-generation safety check."""
from __future__ import annotations

import logging

from lfx.custom import Component
from lfx.io import HandleInput, Output
from lfx.schema import Data, Message

from langchain_core.language_models import BaseChatModel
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


# Shown instead of the answer whenever safety cannot be confirmed (validator
# error, unusable verdict, or an unsafe verdict with no corrected answer).
# Fail closed: an unverified clinical answer is never released.
BLOCKED_ANSWER = (
    "Xin lỗi, hiện chưa thể xác minh độ an toàn của câu trả lời này nên tôi "
    "không hiển thị nó. Vui lòng thử lại hoặc tham khảo ý kiến bác sĩ.\n\n"
    "Sorry, I could not verify the safety of this answer, so it is not shown. "
    "Please try again or consult a clinician."
)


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
            info="Retrieved context used to generate the answer.",
            input_types=["Message"],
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
            return handle.text or ""
        if hasattr(handle, "data") and isinstance(handle.data, dict):
            return handle.data.get("text", str(handle))
        return str(handle)

    def validate(self) -> Message:
        query_text = self._extract_text(self.query)
        answer_text = self._extract_text(self.answer)

        # ContextFusion emits a plain-text Message, extract directly
        context_text = self._extract_text(self.context)

        user_prompt = (
            f"User query: {query_text}\n\n"
            f"Generated answer:\n{answer_text}\n\n"
            f"Supporting context:\n{context_text or '(no context provided)'}"
        )

        if not answer_text.strip():
            return Message(text=answer_text, sender="System")

        try:
            raw = self.llm.with_structured_output(SafetyOutput).invoke(
                [SystemMessage(content=_SYSTEM_PROMPT), HumanMessage(content=user_prompt)]
            )
            # Some OpenAI-compatible endpoints return a dict instead of the model.
            result = SafetyOutput.model_validate(raw)
        except Exception as exc:
            logger.warning("Safety validation failed; withholding answer: %s", exc)
            return Message(text=BLOCKED_ANSWER, sender="System")

        if result.is_safe:
            return Message(text=answer_text, sender="System")

        logger.warning("Safety validator flagged answer: %s", result.issues)
        revised = (result.revised_answer or "").strip()
        return Message(text=revised or BLOCKED_ANSWER, sender="System")
