from clinical_rag.clients import OpenAILLMClient
from clinical_rag.config import get_settings
from clinical_rag.prompting import synthesize_answer_sections
from lfx.custom import Component
from lfx.io import DataInput, Output, StrInput
from lfx.schema import Data


class HyDEGenerator(Component):
    display_name = "HyDE Generator for me"
    description = "Generate hypothetical document embeddings."
    icon = "zap"

    inputs = [
        StrInput(name="query", display_name="Query", info="User query text."),
        DataInput(name="route_plan", display_name="Route Plan", info="Route plan from router."),
    ]

    outputs = [
        Output(display_name="HyDE Text", name="hyde_text", method="generate"),
    ]

    def generate(self) -> Data:
        settings = get_settings()
        client = OpenAILLMClient(settings.openai_base_url, settings.openai_api_key, settings.hyde_model)
        hyde = client.complete_text("Generate a hypothetical document that answers this query:", self.query)
        return Data(data={"hyde_text": hyde})


class AnswerSynthesizer(Component):
    display_name = "Answer Synthesizer"
    description = "Generate final answer using evidence and memory separately."
    icon = "message-square"

    inputs = [
        StrInput(name="user_query", display_name="User Query", info="User query text."),
        DataInput(name="route_plan", display_name="Route Plan", info="Route plan from router."),
        DataInput(name="graph_results", display_name="Graph Results", info="Graph evidence from Neo4j."),
        DataInput(name="ranked_chunks", display_name="Ranked Chunks", info="Ranked clinical chunks from Qdrant."),
        DataInput(name="memory_facts", display_name="Memory Facts", info="Memory facts for the patient."),
        StrInput(name="prompt_template_name", display_name="Prompt Template Name", info="Name of the prompt template to use."),
    ]

    outputs = [
        Output(display_name="Answer", name="answer", method="answer"),
        Output(display_name="Citations", name="citations", method="citations"),
    ]

    def answer(self) -> Data:
        route = self.route_plan
        if isinstance(route, Data):
            route = route.data.get("route_plan")
        graph = self.graph_results
        if isinstance(graph, Data):
            graph = graph.data.get("graph_results")
        chunks = self.ranked_chunks
        if isinstance(chunks, Data):
            chunks = chunks.data.get("ranked_chunks")
        memory = self.memory_facts
        if isinstance(memory, Data):
            memory = memory.data.get("memory_facts")
        answer = synthesize_answer_sections(
            self.user_query,
            route,
            graph,
            chunks,
            memory,
            self.prompt_template_name,
        )
        return Data(data={"answer": answer})

    def citations(self) -> Data:
        chunks = self.ranked_chunks
        if isinstance(chunks, Data):
            chunks = chunks.data.get("ranked_chunks")
        graph = self.graph_results
        if isinstance(graph, Data):
            graph = graph.data.get("graph_results")
        citations = []
        for chunk in (chunks or []):
            if hasattr(chunk, "chunk_ref_code"):
                citations.append({"type": "chunk", "ref": chunk.chunk_ref_code})
        for result in (graph or []):
            if hasattr(result, "examination_ref_code"):
                citations.append({"type": "graph", "ref": result.examination_ref_code})
        return Data(data={"citations": citations})
