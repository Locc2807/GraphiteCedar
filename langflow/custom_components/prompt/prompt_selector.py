"""PromptSelector — selects system prompt by intent via dynamic input ports.

Configure 'Registered Intents' (comma-separated), click refresh to create
dynamic HandleInput ports. Connect each PromptTemplate node's output to the
matching intent port.  At build time, ``analysis.intent_classification``
determines which port to read.
"""
from __future__ import annotations

from lfx.custom import Component
from lfx.io import HandleInput, Output, StrInput
from lfx.schema import Data, Message


class PromptSelector(Component):
    display_name = "Prompt Selector"
    description = (
        "Selects system prompt by intent. "
        "Configure 'Registered Intents' (comma-separated), click refresh to "
        "create dynamic input ports.  Connect each PromptTemplate output to "
        "the matching intent port."
    )
    icon = "filter-alt"
    name = "PromptSelector"

    inputs = [
        StrInput(
            name="registered_intents",
            display_name="Registered Intents",
            info=(
                "Comma-separated intent names. "
                "Click refresh to create/update dynamic input ports."
            ),
            value="general,lab_review,medication,diagnosis,timeline",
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
        """Dynamically create/remove HandleInput ports for registered intents."""
        if field_name == "registered_intents":
            # Remove stale dynamic ports
            stale = [k for k in build_config if k.startswith("prompt_")]
            for k in stale:
                del build_config[k]

            # Create one HandleInput per registered intent
            intents = [i.strip() for i in field_value.split(",") if i.strip()]
            for intent in intents:
                build_config[f"prompt_{intent}"] = {
                    "type": "HandleInput",
                    "input_types": ["Message", "Data"],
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
        if prompt_val is None:
            return Message(text="")

        # Extract text from Message / Data / str
        if hasattr(prompt_val, "text"):
            text = prompt_val.text
        elif hasattr(prompt_val, "data") and isinstance(prompt_val.data, dict):
            text = prompt_val.data.get("text", "")
        elif isinstance(prompt_val, str):
            text = prompt_val
        else:
            text = str(prompt_val)

        return Message(text=str(text))
