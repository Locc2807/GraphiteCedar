from __future__ import annotations

from clinical_rag.normalizer import normalize_bundle

try:
    from ..base import DataInput, Output, ThinComponent
except ImportError:
    from base import DataInput, Output, ThinComponent


class ClinicalNormalizer(ThinComponent):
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
