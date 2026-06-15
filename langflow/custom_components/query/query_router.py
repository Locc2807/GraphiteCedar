from __future__ import annotations

try:
    from clinical_rag.router import route_query

    _HAS_CLINICAL_RAG = True
except Exception:
    _HAS_CLINICAL_RAG = False

try:
    from lfx.custom import Component
    from lfx.io import DataInput, Output, StrInput
except Exception:
    Component = object

    class _Stub:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    DataInput = _Stub
    Output = _Stub
    StrInput = _Stub


def _unwrap(value):
    if hasattr(value, "data") and isinstance(value.data, dict):
        if "value" in value.data:
            return value.data["value"]
    return value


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

    def run(self):
        if not _HAS_CLINICAL_RAG:
            msg = "clinical_rag package not available"
            raise ImportError(msg)
        user_query = self.user_query
        patient_ref_code = getattr(self, "patient_ref_code", None)
        chat_context = _unwrap(getattr(self, "chat_context", None))
        route = route_query(user_query, patient_ref_code, chat_context)
        self.status = f"Routed to {route.intent}"
        return route
