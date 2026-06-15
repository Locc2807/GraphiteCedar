from __future__ import annotations

try:
    from clinical_rag.clients import OpenAILLMClient
    from clinical_rag.config import get_settings
    from clinical_rag.prompting import synthesize_answer_sections

    _HAS_CLINICAL_RAG = True
except Exception:
    _HAS_CLINICAL_RAG = False

try:
    from lfx.custom import Component
    from lfx.io import DataInput, Output, StrInput
except Exception:
    Component = object

    class _Stub:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    DataInput = _Stub
    Output = _Stub
    StrInput = _Stub


def _unwrap(value):
    if hasattr(value, "data") and isinstance(value.data, dict):
        if "value" in value.data:
            return value.data["value"]
    return value


class HyDEGenerator(Component):
    display_name = "HyDE Generator"
    name = "HyDEGenerator"
    description = (
        "Generate hypothetical retrieval text only for broad semantic queries."
    )
    icon = "wand"
    category = "Clinical RAG / Generation"
    inputs = [
        StrInput(
            name="user_query",
            display_name="User Query",
            info="The user's natural language query.",
        ),
        DataInput(
            name="route_plan", display_name="Route Plan", info="Structured route plan."
        ),
    ]
    outputs = [Output(display_name="HyDE Text", name="hyde_text", method="run")]

    def run(self):
        if not _HAS_CLINICAL_RAG:
            msg = "clinical_rag package not available"
            raise ImportError(msg)
        user_query = self.user_query
        settings = get_settings()
        llm_client = OpenAILLMClient(
            settings.openai_base_url, settings.openai_api_key, settings.hyde_model
        )
        hyde_text = llm_client.complete_text(
            "Write hypothetical clinical retrieval text, not an answer.",
            user_query,
        )
        self.status = "Generated HyDE text"
        return hyde_text


class AnswerSynthesizer(Component):
    display_name = "Answer Synthesizer"
    name = "AnswerSynthesizer"
    description = "Generate final answer using evidence and memory separately."
    icon = "message-square"
    category = "Clinical RAG / Generation"
    inputs = [
        StrInput(
            name="user_query",
            display_name="User Query",
            info="The user's natural language query.",
        ),
        DataInput(
            name="route_plan", display_name="Route Plan", info="Structured route plan."
        ),
        DataInput(
            name="graph_results",
            display_name="Graph Results",
            info="Results from Neo4j graph retrieval.",
        ),
        DataInput(
            name="ranked_chunks",
            display_name="Ranked Chunks",
            info="Reranked clinical chunks.",
        ),
        DataInput(
            name="memory_facts",
            display_name="Memory Facts",
            info="Personalization memory facts.",
        ),
        StrInput(
            name="prompt_template_name",
            display_name="Prompt Template Name",
            info="Name of the selected prompt template.",
        ),
    ]
    outputs = [
        Output(display_name="Answer", name="answer", method="answer"),
        Output(display_name="Citations", name="citations", method="citations"),
    ]

    def answer(self):
        if not _HAS_CLINICAL_RAG:
            msg = "clinical_rag package not available"
            raise ImportError(msg)
        ranked_chunks = _unwrap(getattr(self, "ranked_chunks", None)) or []
        graph_results = _unwrap(getattr(self, "graph_results", None)) or []
        memory_facts = _unwrap(getattr(self, "memory_facts", None)) or []
        prompt_template_name = getattr(self, "prompt_template_name", "clinical_summary_prompt")
        clinical_evidence = [c.text_for_llm for c in ranked_chunks]
        structured_measurements = [str(r) for r in graph_results]
        personalization_memory = [str(f) for f in memory_facts]
        answer = synthesize_answer_sections(
            clinical_evidence,
            structured_measurements,
            personalization_memory,
            prompt_template_name,
        )
        self.status = "Synthesized answer"
        return answer

    def citations(self):
        ranked_chunks = _unwrap(getattr(self, "ranked_chunks", None)) or []
        graph_results = _unwrap(getattr(self, "graph_results", None)) or []
        citations = []
        for chunk in ranked_chunks:
            citations.append(
                {"type": "chunk", "ref": getattr(chunk, "chunk_ref_code", None)}
            )
        for result in graph_results:
            if isinstance(result, dict):
                citations.append(
                    {"type": "graph", "ref": result.get("examination_ref_code")}
                )
        return citations
