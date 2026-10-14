"""LocalLLM — OpenAI-compatible chat model pointing to a local Ollama/vLLM server."""
from __future__ import annotations

from lfx.base.models.model import LCModelComponent
from lfx.field_typing import LanguageModel
from lfx.io import FloatInput, IntInput, MessageTextInput, SecretStrInput


class LocalLLMComponent(LCModelComponent):
    display_name = "Local LLM"
    description = "OpenAI-compatible chat model for local servers (Ollama, vLLM, LM Studio, etc.)."
    icon = "cpu"
    name = "LocalLLMComponent"

    inputs = [
        MessageTextInput(
            name="base_url",
            display_name="Base URL",
            info="Base URL of the local LLM server (OpenAI-compatible).",
            value="http://host.docker.internal:11434/v1",
            required=True,
        ),
        SecretStrInput(
            name="api_key",
            display_name="API Key",
            info="API key (use 'placeholder' for local servers that don't require auth).",
            value="placeholder",
            required=False,
        ),
        MessageTextInput(
            name="model_name",
            display_name="Model Name",
            info="Model name as served by the local server (e.g. qwen2.5:7b, llama3.2).",
            value="qwen2.5:7b",
            required=True,
        ),
        FloatInput(
            name="temperature",
            display_name="Temperature",
            value=0.3,
            advanced=True,
        ),
        IntInput(
            name="max_tokens",
            display_name="Max Tokens",
            value=2048,
            advanced=True,
        ),
    ]

    def build_model(self) -> LanguageModel:
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=self.model_name,
            base_url=self.base_url,
            api_key=self.api_key or "placeholder",
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
