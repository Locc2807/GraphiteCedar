from __future__ import annotations

from clinical_rag.parser import parse_clinical_json

try:
    from langflow.custom import Component
    from langflow.io import DataInput, Output, StrInput
except Exception:
    Component = object

    class _Stub:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    DataInput = _Stub
    Output = _Stub
    StrInput = _Stub


class ClinicalJsonParser(Component):
    display_name = "ClinicalJsonParser"
    name = "ClinicalJsonParser"
    description = (
        "Parse JSON array/dict into tolerant internal models; preserve raw payload."
    )
    icon = "file-json"
    category = "Clinical RAG / Ingestion"
    inputs = [
        DataInput(
            name="file_bytes",
            display_name="File Bytes",
            info="Raw file content as bytes.",
        ),
        StrInput(name="filename", display_name="Filename", info="Original filename."),
    ]
    outputs = [Output(display_name="Parsed File", name="parsed_file", method="run")]

    def run(self, file_bytes, filename):
        return parse_clinical_json(file_bytes, filename)
