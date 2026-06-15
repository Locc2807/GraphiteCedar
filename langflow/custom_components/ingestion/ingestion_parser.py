from __future__ import annotations

try:
    from clinical_rag.parser import parse_clinical_json

    _HAS_CLINICAL_RAG = True
except Exception:
    _HAS_CLINICAL_RAG = False

try:
    from lfx.custom import Component
    from lfx.io import DataInput, Output, StrInput
    from lfx.schema import Data
except Exception:
    Component = object

    class _Stub:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    DataInput = _Stub
    Output = _Stub
    StrInput = _Stub
    Data = _Stub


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

    def run(self):
        if not _HAS_CLINICAL_RAG:
            msg = "clinical_rag package not available"
            raise ImportError(msg)
        parsed = parse_clinical_json(self.file_bytes, self.filename)
        self.status = f"Parsed {len(parsed.examinations)} examinations"
        return Data(data={"parsed_file": parsed})
