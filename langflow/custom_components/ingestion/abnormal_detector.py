from __future__ import annotations

from clinical_rag.abnormal import detect_abnormal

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


class AbnormalLabDetector(Component):
    display_name = "Abnormal Lab Detector"
    name = "AbnormalLabDetector"
    description = "Set abnormal_flag, abnormal_direction, abnormal_reason on lab items when parseable."
    icon = "activity"
    category = "Clinical RAG / Ingestion"
    inputs = [
        DataInput(
            name="normalized_bundle",
            display_name="Normalized Bundle",
            info="Normalized clinical bundle with lab items.",
        ),
    ]
    outputs = [
        Output(display_name="Normalized Bundle", name="normalized_bundle", method="run")
    ]

    def run(self, normalized_bundle):
        for item in normalized_bundle.lab_items:
            result = detect_abnormal(item.results_raw, item.normal_value_raw)
            item.abnormal_flag = result.abnormal_flag
            item.abnormal_direction = result.abnormal_direction
            item.abnormal_reason = result.abnormal_reason
        return normalized_bundle
