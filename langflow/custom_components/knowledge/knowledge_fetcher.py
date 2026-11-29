"""Langflow Knowledge Fetcher component - wraps the Python KnowledgeFetcher."""
from __future__ import annotations

import logging

from lfx.custom import Component
from lfx.io import Output, StrInput
from lfx.schema import Data

from config.config import get_settings
from knowledge.fetcher import KnowledgeFetcher

logger = logging.getLogger(__name__)


class KnowledgeFetcherComponent(Component):
    display_name = "Knowledge Fetcher"
    description = (
        "Best-effort lookup of medical concepts in RxNav and NLM Clinical Tables. "
        "Returns ontology IDs (rxcui / loinc / icd10cm) for the given entity name."
    )
    icon = "search"
    name = "KnowledgeFetcherComponent"

    inputs = [
        StrInput(
            name="entity_name",
            display_name="Entity Name",
            info="Canonical name of the entity to look up (drug, disease, lab, symptom).",
            required=True,
        ),
        StrInput(
            name="entity_type",
            display_name="Entity Type",
            info="One of: drug, disease, lab_marker, symptom.",
            value="drug",
            required=True,
        ),
    ]

    outputs = [
        Output(display_name="Grounding Result", name="grounding_result", method="lookup"),
    ]

    def lookup(self) -> Data:
        settings = get_settings()
        fetcher = KnowledgeFetcher(
            rxnav_url=settings.rxnav_url,
            clinical_tables_url=settings.clinical_tables_url,
        )
        etype = self.entity_type.strip().lower()
        name = self.entity_name.strip()
        if etype == "drug":
            result = fetcher.lookup_drug(name)
        elif etype == "disease":
            result = fetcher.lookup_disease(name)
        elif etype == "lab_marker":
            result = fetcher.lookup_lab_marker(name)
        elif etype == "symptom":
            result = fetcher.lookup_symptom(name)
        else:
            return Data(
                data={
                    "status": "error",
                    "error": f"unknown entity_type: {etype}",
                    "entity_type": etype,
                    "canonical_name": name,
                }
            )

        return Data(
            data={
                "status": "fetched" if result.source_id else "unmapped",
                "entity_type": result.entity_type,
                "canonical_name": result.canonical_name,
                "ontology": result.ontology,
                "source_id": result.source_id,
                "matched_name": result.matched_name,
                "match_type": result.match_type,
            }
        )

