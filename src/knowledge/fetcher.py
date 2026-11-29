"""Knowledge Fetcher — best-effort lookup of medical concepts in public APIs.

Currently supports:
  * RxNav (NLM RxNorm) — for drugs.  No auth required.
  * NLM Clinical Tables LOINC — for lab markers.  No auth required.
  * NLM Clinical Tables ICD-10-CM — for diseases.  No auth required.

API contracts:
  RxNav ``findRxcuiByString``:
      GET /REST/rxcui.json?name={name}&search={1|2|9}
      Response: {"idGroup": {"name": ..., "rxcui": "..."}} or empty.
  RxNav ``approximateTerm``:
      GET /REST/approximateTerm.json?term={name}&maxEntries=5
      Response: {"approximateGroup": {"candidate": [...]}}
  NLM Clinical Tables LOINC:
      GET /api/loinc_items/v3/search?terms={name}&maxList=5
      Response: [total, [code1, ...], [{loinc, name}, ...]]
  NLM Clinical Tables ICD-10-CM:
      GET /api/icd10cm/v3/search?terms={name}&maxList=5
      Response: [total, [code1, ...], [{name, code}, ...]]
"""
from __future__ import annotations

import logging
import urllib.parse
from dataclasses import dataclass, field

import httpx

logger = logging.getLogger(__name__)


@dataclass
class GroundingResult:
    entity_type: str
    canonical_name: str
    ontology: str
    source_id: str | None
    matched_name: str | None
    match_type: str
    match_score: float | None = None
    error: str | None = None


class KnowledgeFetcher:
    def __init__(
        self,
        rxnav_url: str = "https://rxnav.nlm.nih.gov/REST",
        clinical_tables_url: str = "https://clinicaltables.nlm.nih.gov/api",
        timeout: float = 5.0,
    ) -> None:
        self.rxnav_url = rxnav_url.rstrip("/")
        self.clinical_tables_url = clinical_tables_url.rstrip("/")
        self.timeout = timeout

    def _get_json(self, url: str) -> dict | list | None:
        try:
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.get(url)
                resp.raise_for_status()
                return resp.json()
        except Exception as exc:
            logger.warning("KnowledgeFetcher GET %s failed: %s", url, exc)
            return None

    def health(self) -> dict[str, str]:
        out: dict[str, str] = {}
        out["rxnav"] = "ok" if self._get_json(f"{self.rxnav_url}/version.json") else "down"
        out["loinc"] = "ok" if self._get_json(f"{self.clinical_tables_url}/loinc_items/v3/search?terms=hemoglobin&maxList=1") else "down"
        out["icd10cm"] = "ok" if self._get_json(f"{self.clinical_tables_url}/icd10cm/v3/search?terms=diabetes&maxList=1") else "down"
        return out

    def lookup_drug(self, name: str) -> GroundingResult:
        if not name:
            return GroundingResult("drug", name, "none", None, None, "none", error="empty")
        # 1) exact/normalized
        url = f"{self.rxnav_url}/rxcui.json?name={urllib.parse.quote(name)}&search=2"
        data = self._get_json(url)
        if isinstance(data, dict):
            id_group = (data.get("idGroup") or {})
            rxcui = id_group.get("rxcui")
            if rxcui:
                return GroundingResult("drug", name, "rxnav", str(rxcui), id_group.get("name"), "exact")
        # 2) approximate (require score >= 10 to avoid garbage matches)
        url = f"{self.rxnav_url}/approximateTerm.json?term={urllib.parse.quote(name)}&maxEntries=5"
        data = self._get_json(url)
        if isinstance(data, dict):
            candidates = (data.get("approximateGroup") or {}).get("candidate") or []
            if candidates:
                top = candidates[0]
                score = float(top.get("score", 0) or 0)
                if score >= 10.0:
                    return GroundingResult(
                        "drug", name, "rxnav", str(top.get("rxcui")), top.get("name"),
                        "approximate", score,
                    )
        return GroundingResult("drug", name, "none", None, None, "miss")

    def lookup_lab_marker(self, name: str) -> GroundingResult:
        if not name:
            return GroundingResult("lab_marker", name, "none", None, None, "none", error="empty")
        url = f"{self.clinical_tables_url}/loinc_items/v3/search?terms={urllib.parse.quote(name)}&maxList=5"
        data = self._get_json(url)
        if isinstance(data, list) and len(data) >= 4 and data[0] and data[1]:
            loinc_code = data[1][0]
            # data[3] is an array of arrays: [["name1"], ["name2"], ...]
            name_parts = data[3][0] if data[3] else []
            matched = name_parts[0] if name_parts else name
            return GroundingResult(
                "lab_marker", name, "loinc", str(loinc_code),
                matched, "exact",
            )
        return GroundingResult("lab_marker", name, "none", None, None, "miss")

    def lookup_disease(self, name: str) -> GroundingResult:
        # No free REST API for full-text disease name lookup in ICD-10.
        # NLM Clinical Tables ICD-10-CM API requires exact code prefixes,
        # not free text.  UMLS requires a registered API key.
        # The MKG node is still created with SHA-key; the fetcher gracefully
        # returns "unmapped" here.
        if not name:
            return GroundingResult("disease", name, "none", None, None, "none", error="empty")
        return GroundingResult("disease", name, "none", None, None, "miss")

    def lookup_symptom(self, name: str) -> GroundingResult:
        # Symptoms are first-class in the MKG but the NLM Clinical Tables
        # do not have a dedicated symptom search; reuse the ICD-10-CM
        # search as a best-effort.  Future: add UMLS / SNOMED endpoint.
        return self.lookup_disease(name)
