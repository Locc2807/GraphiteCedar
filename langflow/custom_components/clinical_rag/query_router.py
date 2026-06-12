from __future__ import annotations

from clinical_rag.router import route_query

from .base import ThinComponent


class ClinicalQueryRouter(ThinComponent):
    display_name = "ClinicalQueryRouter"
    category = "Clinical RAG / Query"

    def run(self, user_query: str, patient_ref_code: str | None = None, chat_context=None):
        return route_query(user_query, patient_ref_code, chat_context)
