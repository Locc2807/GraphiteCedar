from clinical_rag.chunks import build_chunks
from lfx.custom import Component
from lfx.io import DataInput, Output
from lfx.schema import Data


class ClinicalChunkBuilder(Component):
    display_name = "Clinical Chunk Builder"
    description = "Build chunks from normalized clinical bundle."
    icon = "layers"

    inputs = [
        DataInput(name="normalized_bundle", display_name="Normalized Bundle", info="Normalized clinical bundle."),
    ]

    outputs = [
        Output(display_name="Chunks", name="chunks", method="build"),
    ]

    def build(self) -> Data:
        bundle = self.normalized_bundle
        if isinstance(bundle, Data):
            bundle = bundle.data.get("normalized_bundle")
        chunks = build_chunks(bundle)
        return Data(data={"chunks": chunks})
