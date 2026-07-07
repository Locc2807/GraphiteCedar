"""Normalized bundle extractor: parse + normalize raw clinical data into a structured dict.

Thin Langflow wrapper around `parsing.parser.parse_clinical_json` and
`parsing.normalizer.normalize_bundle`. Converts the dataclass to a plain
dict for downstream components.
"""
from __future__ import annotations

import json
import logging
from dataclasses import asdict
from typing import Any

from lfx.custom import Component
from lfx.io import DataInput, Output
from lfx.schema import Data
from parsing.normalizer import normalize_bundle
from parsing.parser import parse_clinical_json

logger = logging.getLogger(__name__)


class NormalizedBundleOutput(Component):
    display_name = "Normalized Bundle"
    description = (
        "Parse clinical JSON file data and produce a normalized bundle dict. "
        "Useful when downstream components need structured access to the bundle "
        "without persisting it."
    )
    icon = "package"

    inputs = [
        DataInput(
            name="file_data",
            display_name="File Data",
            input_types=["Message"],
            info="Raw clinical JSON from a built-in Read File component.",
        ),
    ]

    outputs = [
        Output(
            display_name="Bundle Data",
            name="bundle_data",
            method="build_bundle",
        ),
    ]

    def _extract_bytes(self) -> tuple[bytes, str]:
        """Unwrap file_data into bytes + filename."""
        payload: Any = self.file_data
        if isinstance(payload, Data):
            payload = payload.data.get("text") or payload.data.get("content") or payload.data

        if isinstance(payload, (bytes, bytearray)):
            file_bytes = bytes(payload)
        elif isinstance(payload, str):
            file_bytes = payload.encode("utf-8")
        elif isinstance(payload, dict):
            file_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        else:
            file_bytes = str(payload).encode("utf-8")

        filename = getattr(self, "filename", None) or "clinical_upload.json"
        return file_bytes, filename

    def build_bundle(self) -> Data:
        file_bytes, filename = self._extract_bytes()

        try:
            parsed = parse_clinical_json(file_bytes, filename)
            bundle = normalize_bundle(parsed)
        except Exception:
            logger.exception("Failed to parse + normalize file data")
            return Data(
                data={
                    "error": "Failed to parse + normalize file data",
                    "bundle": None,
                    "patient_ref_code": None,
                }
            )

        return Data(
            data={
                "bundle": asdict(bundle),
                "patient_ref_code": bundle.patient_ref_code,
            }
        )
