from __future__ import annotations

from clinical_rag.parser import parse_clinical_json

try:
    from ..base import DataInput, Output, StrInput, ThinComponent
except ImportError:
    from base import DataInput, Output, StrInput, ThinComponent


class ClinicalJsonParser(ThinComponent):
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
