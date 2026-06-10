from __future__ import annotations

from clinical_rag.router import route_query

try:
    from ..base import DataInput, Output, StrInput, ThinComponent
except ImportError:
    from base import DataInput, Output, StrInput, ThinComponent


class ClinicalQueryRouter(ThinComponent):
    display_name = "ClinicalQueryRouter"
    name = "ClinicalQueryRouter"
    description = "Output strict JSON route plan."
    icon = "route"
    category = "Clinical RAG / Query"
    inputs = [
        StrInput(
            name="user_query",
            display_name="User Query",
            info="The user's natural language query.",
        ),
        StrInput(
            name="patient_ref_code",
            display_name="Patient Ref Code",
            info="Optional explicit patient reference code.",
            required=False,
        ),
        DataInput(
            name="chat_context",
            display_name="Chat Context",
            info="Previous chat messages for context.",
            required=False,
        ),
    ]
    outputs = [Output(display_name="Route Plan", name="route_plan", method="run")]

    def run(self, user_query, patient_ref_code=None, chat_context=None):
        return route_query(user_query, patient_ref_code, chat_context)
