"""vLLM OpenAI-compatible chat model component for Langflow.

This is the custom LLM component that the Agent uses. It connects to an
OpenAI-compatible API endpoint (vLLM, Ollama, etc.) and produces a
LanguageModel output that can be wired to Agent.model.
"""
from __future__ import annotations

from langchain_openai import ChatOpenAI

from lfx.base.models.model import LCModelComponent
from lfx.field_typing import LanguageModel
from lfx.field_typing.range_spec import RangeSpec
from lfx.inputs.inputs import (
    BoolInput,
    DictInput,
    IntInput,
    SecretStrInput,
    SliderInput,
    StrInput,
)


def _get_base_inputs():
    """Get the base inputs from LCModelComponent."""
    getter = getattr(LCModelComponent, "get_base_inputs", None)
    if callable(getter):
        return getter()
    return getattr(LCModelComponent, "_base_inputs", [])


class VLLMChatModelComponent(LCModelComponent):
    display_name = "vLLM Chat Model"
    description = "Generates text through an OpenAI-compatible API (vLLM, Ollama, etc.)."
    icon = "Bot"
    name = "VLLMChatModel"

    inputs = [
        *_get_base_inputs(),
        StrInput(
            name="model_name",
            display_name="Model Name",
            advanced=False,
            info="The model identifier exposed by the chat completion server.",
            value="langflow",
        ),
        StrInput(
            name="api_base",
            display_name="API Base URL",
            advanced=False,
            info="The base URL of the OpenAI-compatible API, usually ending with /v1.",
            value="http://host.docker.internal:20128/v1",
        ),
        SecretStrInput(
            name="api_key",
            display_name="API Key",
            advanced=False,
            required=False,
            value="",
            info="API key for the chat completion server. Leave empty if no auth required.",
        ),
        SliderInput(
            name="temperature",
            display_name="Temperature",
            value=0.1,
            range_spec=RangeSpec(min=0, max=1, step=0.01),
            show=True,
        ),
        IntInput(
            name="max_tokens",
            display_name="Max Tokens",
            advanced=True,
            value=0,
            info="Maximum tokens to generate. Use 0 to omit the client-side limit.",
            range_spec=RangeSpec(min=0, max=128000, step=1, step_type="int"),
        ),
        BoolInput(
            name="json_mode",
            display_name="JSON Mode",
            advanced=True,
            value=False,
            info="Ask the model to return a JSON object when supported.",
        ),
        DictInput(
            name="model_kwargs",
            display_name="Model Kwargs",
            advanced=True,
            info="Additional model-specific arguments. Do not put secrets here.",
        ),
    ]

    def build_model(self) -> LanguageModel:
        params: dict[str, object] = {
            "model": self.model_name or "langflow",
            "base_url": self.api_base or "http://host.docker.internal:20128/v1",
            "temperature": self.temperature if self.temperature is not None else 0.1,
        }

        if self.api_key:
            params["api_key"] = self.api_key
        else:
            params["api_key"] = "dummy"

        if self.max_tokens and self.max_tokens > 0:
            params["max_tokens"] = self.max_tokens

        if self.model_kwargs:
            params["model_kwargs"] = dict(self.model_kwargs)

        model = ChatOpenAI(**params)

        if self.json_mode:
            model = model.bind(response_format={"type": "json_object"})

        return model
