"""Memory Extraction Tool Component - LLM-powered fact extraction as a Tool."""
from __future__ import annotations

from lfx.custom import Component
from lfx.io import HandleInput, Output, StrInput
from lfx.schema import Data, Message

from config.config import get_settings
from retrieval.memory_manager import MemoryManager


class MemoryExtractionToolComponent(Component):
    display_name = "Memory Extraction"
    description = "Extract personalization facts from conversation and store them as patient memory."
    icon = "brain"
    name = "MemoryExtractionToolComponent"
    tool_mode = True

    inputs = [
        HandleInput(
            name="llm",
            display_name="Language Model",
            info="Language model for fact extraction.",
            input_types=["LanguageModel"],
            required=False,
        ),
        StrInput(
            name="patient_ref_code",
            display_name="Patient Ref Code",
            info="Patient reference code.",
            required=False,
            value="",
        ),
        HandleInput(
            name="query",
            display_name="User Query",
            info="Current user query (for context extraction).",
            input_types=["Message"],
            required=False,
        ),
        HandleInput(
            name="answer",
            display_name="Agent Answer",
            info="Agent's answer (for fact extraction).",
            input_types=["Message"],
            required=False,
        ),
    ]

    outputs = [
        Output(display_name="Tool Output", name="tool_output", method="run"),
    ]

    def run(self) -> Data:
        patient_ref = self.patient_ref_code or None

        # No patient ref → skip silently
        if not patient_ref:
            return Data(data={"status": "skipped", "facts": []})

        settings = get_settings()
        manager = MemoryManager(settings.postgres_dsn)

        # Extract text from query Message
        query = self.query
        if isinstance(query, Message):
            query_text = query.text
        elif hasattr(query, "data"):
            query_text = query.data.get("text", str(query))
        else:
            query_text = str(query)

        # Extract text from answer Message
        answer = self.answer
        if isinstance(answer, Message):
            answer_text = answer.text
        elif hasattr(answer, "data"):
            answer_text = answer.data.get("text", str(answer))
        else:
            answer_text = str(answer)

        # Fallback LLM if none provided
        if not hasattr(self, "llm") or self.llm is None:
            from langchain_openai import ChatOpenAI

            self.llm = ChatOpenAI(
                base_url=settings.openai_base_url,
                api_key=settings.openai_api_key,
                model=settings.openai_model,
            )

        stored = manager.extract_and_store(
            patient_ref, query_text, answer_text, llm=self.llm
        )

        return Data(data={
            "status": "success",
            "facts": [f.__dict__ for f in stored],
        })
