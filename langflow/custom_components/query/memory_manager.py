"""Memory Manager component - handles patient memory CRUD and fact extraction."""
from __future__ import annotations

from lfx.custom import Component
from lfx.io import HandleInput, Output, StrInput
from lfx.schema import Data, Message

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import SystemMessage, HumanMessage

from config.config import get_settings
from retrieval.llm_utils import parse_llm_json
from retrieval.memory_manager import MemoryManager


class MemoryManagerComponent(Component):
    display_name = "Memory Manager"
    description = "Manages patient memory: retrieve active memories and extract new facts."
    icon = "brain"
    name = "MemoryManagerComponent"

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
        Output(display_name="Memory Result", name="memory_result", method="manage"),
    ]

    def manage(self) -> Data:
        patient_ref = self.patient_ref_code or None
        settings = get_settings()
        manager = MemoryManager(settings.postgres_dsn)

        active_memories = []
        if patient_ref:
            try:
                active_memories = manager.get_memory(patient_ref)
            except Exception:
                pass

        new_facts = []
        if patient_ref and self.query and self.answer:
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

            try:
                if not hasattr(self, "llm") or self.llm is None:
                    from langchain_openai import ChatOpenAI
                    self.llm = ChatOpenAI(
                        base_url=settings.openai_base_url,
                        api_key=settings.openai_api_key,
                        model=settings.openai_model,
                    )
                new_facts = manager.extract_and_store(
                    patient_ref, query_text, answer_text, llm=self.llm
                )
            except Exception:
                pass

        return Data(data={
            "active_memories": [m.__dict__ for m in active_memories],
            "new_facts": [f.__dict__ for f in new_facts],
        })
