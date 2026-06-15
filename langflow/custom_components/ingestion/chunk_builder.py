from __future__ import annotations

try:
    from clinical_rag.chunks import build_chunks

    _HAS_CLINICAL_RAG = True
except Exception:
    _HAS_CLINICAL_RAG = False

try:
    from lfx.custom import Component
    from lfx.io import DataInput, Output
except Exception:
    Component = object

    class _Stub:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    DataInput = _Stub
    Output = _Stub


def _unwrap(value):
    if hasattr(value, "data") and isinstance(value.data, dict):
        if "value" in value.data:
            return value.data["value"]
    return value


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

    def run(self):
        if not _HAS_CLINICAL_RAG:
            msg = "clinical_rag package not available"
            raise ImportError(msg)
        normalized_bundle = _unwrap(self.normalized_bundle)
        chunks = build_chunks(normalized_bundle)
        self.status = f"Built {len(chunks)} chunks"
        return chunks
