"""Clinical chunk builder: turn a NormalizedClinicalBundle into ClinicalChunks.

Thin Langflow wrapper around `ingestion.chunks.build_chunks`.
"""
from __future__ import annotations

import logging

from ingestion.chunks import build_chunks
from lfx.custom import Component
from lfx.io import DataInput, Output
from lfx.schema import Data

logger = logging.getLogger(__name__)


class ClinicalChunkBuilder(Component):
    display_name = "Clinical Chunk Builder"
    description = "Build clinical chunks from a NormalizedClinicalBundle."
    icon = "layers"

    inputs = [
        DataInput(
            name="normalized_bundle",
            display_name="Normalized Bundle",
            info="Normalized clinical bundle from Clinical Document Writer.",
        ),
    ]

    outputs = [
        Output(display_name="Chunks", name="chunks", method="build_chunks"),
    ]

    def build_chunks(self) -> Data:
        bundle = self.normalized_bundle
        if isinstance(bundle, Data):
            bundle = bundle.data.get("normalized_bundle")
        if bundle is None:
            logger.warning("Chunk builder received an empty bundle.")
            return Data(data={"chunks": []})

        try:
            chunks = build_chunks(bundle)
        except Exception as exc:
            logger.exception("build_chunks failed")
            return Data(data={"chunks": [], "error": str(exc)})

        return Data(data={"chunks": chunks})