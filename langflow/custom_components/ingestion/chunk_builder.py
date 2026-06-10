from __future__ import annotations

from clinical_rag.chunks import build_chunks

try:
    from ..base import DataInput, Output, ThinComponent
except ImportError:
    from base import DataInput, Output, ThinComponent


class ClinicalChunkBuilder(ThinComponent):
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
