from __future__ import annotations

try:
    from clinical_rag.normalizer import normalize_bundle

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
    """Extract the underlying value from a Data wrapper if present."""
    if hasattr(value, "data") and isinstance(value.data, dict):
        if "value" in value.data:
            return value.data["value"]
    return value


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

    def run(self):
        if not _HAS_CLINICAL_RAG:
            msg = "clinical_rag package not available"
            raise ImportError(msg)
        parsed_file = _unwrap(self.parsed_file)
        bundle = normalize_bundle(parsed_file)
        self.status = f"Normalized {len(bundle.examinations)} examinations"
        return bundle
