from __future__ import annotations

from clinical_rag.router import route_query

try:
    from langflow.custom import Component
    from langflow.io import DataInput, Output, StrInput
except Exception:
    Component = object

    class _Stub:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    DataInput = _Stub
    Output = _Stub
    StrInput = _Stub


class ClinicalQueryRouter(Component):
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
