from lfx.custom import Component
from lfx.io import DataInput, Output
from lfx.schema import Data


class PromptSelector(Component):
    display_name = "Prompt Selector"
    description = "Select prompt template based on route plan."
    icon = "file-text"

    inputs = [
        DataInput(name="route_plan", display_name="Route Plan", info="Route plan from router."),
    ]

    outputs = [
        Output(display_name="Prompt Template Name", name="prompt_template_name", method="select_template"),
        Output(display_name="Prompt Inputs", name="prompt_inputs", method="build_inputs"),
    ]

    def select_template(self) -> Data:
        route = self.route_plan
        if isinstance(route, Data):
            route = route.data.get("route_plan")
        template_name = route.get("prompt_template", "default") if isinstance(route, dict) else getattr(route, "prompt_template", "default")
        return Data(data={"prompt_template_name": template_name})

    def build_inputs(self) -> Data:
        route = self.route_plan
        if isinstance(route, Data):
            route = route.data.get("route_plan")
        inputs = route.get("prompt_inputs", {}) if isinstance(route, dict) else getattr(route, "prompt_inputs", {})
        return Data(data={"prompt_inputs": inputs})
