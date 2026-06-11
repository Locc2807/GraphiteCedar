from __future__ import annotations

from clinical_rag.chunks import build_chunks

try:
    from langflow.custom import Component
    from langflow.io import DataInput, Output
except Exception:
    Component = object

    class _Stub:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    DataInput = _Stub
    Output = _Stub


class ClinicalChunkBuilder(Component):
    display_name = "Clinical Chunk Builder"
    name = "ClinicalChunkBuilder"
    description = "Create schema-aware chunks from encounters, lab panels, abnormal lab items, imaging reports, prescriptions, drug items."
    icon = "puzzle"
    category = "Clinical RAG / Ingestion"
    inputs = [
        DataInput(
            name="normalized_bundle",
            display_name="Normalized Bundle",
            info="Normalized clinical bundle.",
        ),
    ]
    outputs = [Output(display_name="Chunks", name="chunks", method="run")]

    def run(self, normalized_bundle):
        return build_chunks(normalized_bundle)
