from clinical_rag.abnormal import detect_abnormal
from lfx.custom import Component
from lfx.io import DataInput, Output
from lfx.schema import Data


class AbnormalLabDetector(Component):
    display_name = "Abnormal Lab Detector"
    description = "Detect abnormal lab values in normalized bundle."
    icon = "alert-triangle"

    inputs = [
        DataInput(name="normalized_bundle", display_name="Normalized Bundle", info="Normalized clinical bundle."),
    ]

    outputs = [
        Output(display_name="Bundle with Abnormal Flags", name="bundle_with_flags", method="detect"),
    ]

    def detect(self) -> Data:
        bundle = self.normalized_bundle
        if isinstance(bundle, Data):
            bundle = bundle.data.get("normalized_bundle")
        result = detect_abnormal(bundle)
        return Data(data={"normalized_bundle": result})
