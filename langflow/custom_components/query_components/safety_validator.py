"""Safety Validator component - SLM post-generation safety check."""
from __future__ import annotations

from lfx.custom import Component
from lfx.io import HandleInput, Output
from lfx.schema import Data, Message

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from config.config import get_settings
from retrieval.safety_validator import SafetyValidator
from retrieval.llm_utils import parse_llm_json
from retrieval.normalize import normalize_data_payload, normalize_query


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
        HandleInput(
            name="llm",
            display_name="Language Model",
            info="Language model for safety validation.",
            input_types=["LanguageModel"],
        ),
    ]

    outputs = [
        Output(display_name="Validated Answer", name="validated_answer", method="validate"),
    ]

    def validate(self) -> Message:
        query_text = normalize_query(self.query)
        answer_text = normalize_query(self.answer)
        context = normalize_data_payload(self.context) if self.context else {}

        if hasattr(self, "llm") and self.llm is not None:
            llm = self.llm
        else:
            settings = get_settings()
            from langchain_openai import ChatOpenAI

            llm = ChatOpenAI(
                base_url=settings.openai_base_url,
                api_key=settings.openai_api_key,
                model=settings.openai_model,
            )

        validator = SafetyValidator(llm)
        result = validator.validate(query_text, answer_text, context)

        if not result.get("is_safe", True):
            revised = result.get("revised_answer")
            if revised:
                return Message(text=revised)

        return Message(text=answer_text)