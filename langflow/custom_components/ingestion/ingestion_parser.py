from clinical_rag.parser import parse_clinical_json
from lfx.custom import Component
from lfx.io import DataInput, Output, StrInput
from lfx.schema import Data


class ClinicalJsonParser(Component):
    display_name = "Clinical JSON Parser"
    description = "Parse clinical JSON file into structured data."
    icon = "file-json"

    inputs = [
        DataInput(name="file_content", display_name="File Content", info="Raw file content as bytes or string."),
        StrInput(name="filename", display_name="Filename", info="Original filename."),
    ]

    outputs = [
        Output(display_name="Parsed Clinical Data", name="parsed_data", method="parse"),
    ]

    def parse(self) -> Data:
        content = self.file_content
        if isinstance(content, Data):
            content = content.data
        if isinstance(content, bytes):
            content = content.decode("utf-8")
        parsed = parse_clinical_json(content, self.filename)
        return Data(data={"parsed_data": parsed})
