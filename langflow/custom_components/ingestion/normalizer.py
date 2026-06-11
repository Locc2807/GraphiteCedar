from __future__ import annotations

from clinical_rag.normalizer import normalize_bundle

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


class ClinicalNormalizer(Component):
    display_name = "Clinical Normalizer"
    name = "ClinicalNormalizer"
    description = "Normalize dates, vitals, numeric lab values, blood pressure, quantity, empty strings."
    icon = "sliders"
    category = "Clinical RAG / Ingestion"
    inputs = [
        DataInput(
            name="parsed_file",
            display_name="Parsed File",
            info="Parsed clinical file object.",
        ),
    ]
    outputs = [
        Output(display_name="Normalized Bundle", name="normalized_bundle", method="run")
    ]

    def run(self, parsed_file):
        return normalize_bundle(parsed_file)
