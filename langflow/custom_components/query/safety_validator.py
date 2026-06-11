"""Safety Validator component - SLM post-generation safety check."""
from __future__ import annotations

from lfx.custom import Component
from lfx.io import HandleInput, Output
from lfx.schema import Data, Message

from config.config import get_settings
from config.clients import LLMClient
from retrieval.safety_validator import SafetyValidator


class SafetyValidatorComponent(Component):
    display_name = "Safety Validator"
    description = "Validates agent answer for hallucination and dangerous medical advice."
    icon = "shield"
    name = "SafetyValidatorComponent"

    inputs = [
        HandleInput(
            name="query",
            display_name="User Query",
            info="Original user query.",
            input_types=["Message"],
            required=True,
        ),
        HandleInput(
            name="answer",
            display_name="Agent Answer",
            info="Answer from the Agent.",
            input_types=["Message"],
            required=True,
        ),
        HandleInput(
            name="context",
            display_name="Fused Context",
            info="Context used to generate the answer (optional).",
            input_types=["Data", "JSON"],
            required=False,
        ),
    ]

    outputs = [
        Output(display_name="Validated Answer", name="validated_answer", method="validate"),
    ]

    def validate(self) -> Message:
        query = self.query
        if isinstance(query, Message):
            query_text = query.text
        elif hasattr(query, "data"):
            query_text = query.data.get("text", str(query))
        else:
            query_text = str(query)

        answer = self.answer
        if isinstance(answer, Message):
            answer_text = answer.text
        elif hasattr(answer, "data"):
            answer_text = answer.data.get("text", str(answer))
        else:
            answer_text = str(answer)

        context = {}
        if self.context:
            raw_ctx = self.context
            if hasattr(raw_ctx, "data"):
                raw_ctx = raw_ctx.data
            context = raw_ctx

        settings = get_settings()
        llm = LLMClient(
            settings.openai_base_url,
            settings.openai_api_key,
            settings.openai_model,
        )
        validator = SafetyValidator(llm)
        result = validator.validate(query_text, answer_text, context)

        if not result.get("is_safe", True):
            revised = result.get("revised_answer")
            if revised:
                return Message(text=revised)

        return Message(text=answer_text)
