"""IngestionRunTracker: start/end state for an ingestion run.

Use two instances of this component in a Langflow flow:
- At the start: status="processing" → creates an ingestion run record.
- At the end: status="succeeded"/"failed" → updates the record with outcome.
"""
from __future__ import annotations

import logging
from typing import Any

from config.config import get_settings
from ingestion.postgres_repo import PostgresRepository
from lfx.custom import Component
from lfx.io import DataInput, DropdownInput, Output, StrInput
from lfx.schema import Data

logger = logging.getLogger(__name__)


class IngestionRunTracker(Component):
    display_name = "Ingestion Run Tracker"
    description = (
        "Track start/end state for an ingestion run. "
        "status='processing' creates a new run; "
        "status='succeeded'/'failed' updates it."
    )
    icon = "activity"

    inputs = [
        DataInput(
            name="trigger",
            info="Any input to trigger execution",
        ),
        StrInput(
            name="file_ref_code",
            required=True,
        ),
        StrInput(
            name="ingestion_run_ref_code",
            required=True,
        ),
        DropdownInput(
            name="status",
            value="processing",
            options=["processing", "succeeded", "partial", "failed"],
        ),
        StrInput(
            name="error_message",
            value="",
        ),
        DataInput(
            name="counters",
            info="Optional counters dict wrapped in Data",
        ),
    ]

    outputs = [
        Output(
            display_name="Tracker Result",
            name="tracker_result",
            method="track_run",
        ),
    ]

    def _extract_counters(self) -> dict[str, Any] | None:
        """Unwrap the counters input into a plain dict or None."""
        raw: Any = self.counters
        if raw is None:
            return None
        if isinstance(raw, Data):
            inner = raw.data
            return inner if isinstance(inner, dict) else None
        if isinstance(raw, dict):
            return raw
        return None

    def track_run(self) -> Data:
        settings = get_settings()
        counters = self._extract_counters()
        error_message: str | None = self.error_message or None

        try:
            repo = PostgresRepository(settings.postgres_dsn)

            if self.status == "processing":
                repo.create_ingestion_run(
                    ingestion_run_ref_code=self.ingestion_run_ref_code,
                    file_ref_code=self.file_ref_code,
                    status=self.status,
                )
            else:
                repo.update_ingestion_run(
                    ingestion_run_ref_code=self.ingestion_run_ref_code,
                    status=self.status,
                    error_message=error_message,
                    counters=counters,
                )

            return Data(
                data={
                    "ingestion_run_ref_code": self.ingestion_run_ref_code,
                    "status": self.status,
                }
            )

        except Exception as exc:
            logger.exception(
                "IngestionRunTracker failed for %s (status=%s)",
                self.ingestion_run_ref_code,
                self.status,
            )
            return Data(
                data={
                    "ingestion_run_ref_code": self.ingestion_run_ref_code,
                    "status": "error",
                    "error": str(exc),
                }
            )
