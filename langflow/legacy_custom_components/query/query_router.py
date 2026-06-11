from clinical_rag.retrieval.router import route_query
from lfx.custom import Component
from lfx.io import DataInput, Output, StrInput
from lfx.schema import Data


class ClinicalQueryRouter(Component):
    display_name = "Clinical Query Router"
    description = "Route clinical queries to appropriate retrieval paths."
    icon = "git-branch"

    inputs = [
        StrInput(name="query", display_name="Query", info="User query text."),
        StrInput(name="patient_ref_code", display_name="Patient Ref Code", info="Patient reference code.", required=False),
        DataInput(name="chat_context", display_name="Chat Context", info="Chat context.", required=False),
    ]

    outputs = [
        Output(display_name="Route Plan", name="route_plan", method="route"),
    ]

    def route(self) -> Data:
        context = self.chat_context
        if isinstance(context, Data):
            context = context.data.get("chat_context")
        route = route_query(self.query, self.patient_ref_code, context)
        return Data(data={"route_plan": route})
