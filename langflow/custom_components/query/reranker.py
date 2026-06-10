from __future__ import annotations

try:
    from ..base import DataInput, Output, ThinComponent
except ImportError:
    from base import DataInput, Output, ThinComponent


class PromptSelector(ThinComponent):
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

    def prompt_template_name(self, route_plan):
        return route_plan.prompt_name

    def prompt_inputs(self, route_plan):
        return {}
