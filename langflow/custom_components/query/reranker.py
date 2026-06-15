from __future__ import annotations

try:
    from lfx.custom import Component
    from lfx.io import DataInput, Output
except Exception:
    Component = object

    class _Stub:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    DataInput = _Stub
    Output = _Stub


def _unwrap(value):
    if hasattr(value, "data") and isinstance(value.data, dict):
        if "value" in value.data:
            return value.data["value"]
    return value


class PromptSelector(Component):
    display_name = "Prompt Selector"
    name = "PromptSelector"
    description = "Select one prompt from fixed enum."
    icon = "bookmark"
    category = "Clinical RAG / Query"
    inputs = [
        DataInput(
            name="route_plan", display_name="Route Plan", info="Structured route plan."
        ),
    ]
    outputs = [
        Output(
            display_name="Prompt Template Name",
            name="prompt_template_name",
            method="prompt_template_name",
        ),
        Output(
            display_name="Prompt Inputs", name="prompt_inputs", method="prompt_inputs"
        ),
    ]

    def prompt_template_name(self):
        route_plan = _unwrap(self.route_plan)
        return getattr(route_plan, "prompt_name", "clinical_summary_prompt")

    def prompt_inputs(self):
        return {}
