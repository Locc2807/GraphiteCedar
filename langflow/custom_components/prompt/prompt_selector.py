"""PromptSelector — selects system prompt by intent via template-based dynamic ports.

Configure 'Base Prompt' template with ``{intent_X}`` placeholders, click refresh
to dynamically create one HandleInput per placeholder. Connect each
PromptTemplate node's output to the matching intent port. At build time,
``analysis.intent_classification`` determines which port to read and its text
is substituted into the placeholder in the template.
"""
from __future__ import annotations

import re

from lfx.custom import Component
from lfx.io import HandleInput, MessageTextInput, Output
from lfx.schema import Data, Message


class PromptSelector(Component):
    display_name = "Prompt Selector"
    description = (
        "Selects system prompt by intent using a template with {intent_X} "
        "placeholders. Click refresh after editing the template to create "
        "one HandleInput per placeholder. Connect each PromptTemplate output "
        "to the matching intent port."
    )
    icon = "filter-alt"
    name = "PromptSelector"

    inputs = [
        MessageTextInput(
            name="template",
            display_name="Base Prompt",
            info=(
                "Base prompt template. Use {intent_X} placeholders where X is "
                "the intent name. Click refresh to create one input port per "
                "placeholder."
            ),
            value="You are a medical assistant.\n{intent_general}",
            refresh_button=True,
        ),
        HandleInput(
            name="analysis",
            display_name="Query Analysis",
            info=(
                "QueryAnalysis from Query Analyzer. "
                "Uses ``intent_classification`` to pick the right port."
            ),
            input_types=["Data"],
            required=True,
        ),
    ]

    outputs = [
        Output(
            display_name="System Prompt",
            name="system_prompt",
            method="build_system_prompt",
        ),
    ]

    def update_build_config(
        self,
        build_config: dict,
        field_value: str,
        field_name: str | None = None,
    ) -> dict:
        """Scan the template for ``{intent_X}`` and create matching HandleInput ports."""
        if field_name == "template":
            # Remove stale dynamic ports
            stale = [k for k in build_config if k.startswith("prompt_")]
            for k in stale:
                del build_config[k]

            # Scan template for intent placeholders
            intents = re.findall(r"\{intent_(\w+)\}", field_value or "")
            for intent in intents:
                build_config[f"prompt_{intent}"] = {
                    "type": "HandleInput",
                    "input_types": ["Message"],
                    "display_name": f"Prompt: {intent}",
                    "info": (
                        f"System prompt template for '{intent}' intent. "
                        "Connect PromptTemplate output here."
                    ),
                    "required": False,
                }
        return build_config

    def _get_analysis_dict(self) -> dict:
        v = self.analysis
        if v is None:
            return {}
        if isinstance(v, list) and v:
            v = v[0]
        if hasattr(v, "data") and isinstance(v.data, dict):
            return v.data
        return v if isinstance(v, dict) else {}

    def build_system_prompt(self) -> Message:
        raw = self._get_analysis_dict()
        intent = raw.get("intent_classification", "general")

        port_name = f"prompt_{intent}"
        prompt_val = getattr(self, port_name, None)
        template_text = self.template or ""

        if prompt_val is None:
            return Message(text=template_text)

        # Extract text from Message / Data / str
        if hasattr(prompt_val, "text"):
            replacement = prompt_val.text
        elif hasattr(prompt_val, "data") and isinstance(prompt_val.data, dict):
            replacement = prompt_val.data.get("text", str(prompt_val.data))
        elif isinstance(prompt_val, str):
            replacement = prompt_val
        else:
            replacement = str(prompt_val)

        placeholder = f"{{intent_{intent}}}"
        final_text = template_text.replace(placeholder, str(replacement))
        return Message(text=final_text)
