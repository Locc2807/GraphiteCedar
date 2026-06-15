from clinical_rag.normalizer import normalize_bundle
from lfx.custom import Component
from lfx.io import DataInput, Output
from lfx.schema import Data


class ClinicalNormalizer(Component):
    display_name = "Clinical Normalizer"
    description = "Normalize clinical data into standard format."
    icon = "sliders"

    inputs = [
        DataInput(name="parsed_data", display_name="Parsed Data", info="Parsed clinical data from parser."),
    ]

    outputs = [
        Output(display_name="Normalized Bundle", name="normalized_bundle", method="normalize"),
    ]

    def normalize(self) -> Data:
        parsed = self.parsed_data
        if isinstance(parsed, Data):
            parsed = parsed.data.get("parsed_data")
        bundle = normalize_bundle(parsed)
        return Data(data={"normalized_bundle": bundle})
