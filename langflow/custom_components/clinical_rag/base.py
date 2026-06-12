from __future__ import annotations

try:  # pragma: no cover - exercised inside the Langflow container
    from langflow.custom import Component as _LangflowComponent
    from langflow.io import Output as _Output
except Exception:  # Local tests do not require Langflow to be installed.
    _LangflowComponent = object

    class _Output:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)


class ThinComponent(_LangflowComponent):
    display_name = "ThinComponent"
    name = "ThinComponent"
    description = "Thin wrapper around clinical_rag service code."
    icon = "stethoscope"
    category = "Clinical RAG"
    inputs = []
    outputs = [_Output(display_name="Output", name="output", method="run")]

    def __repr__(self) -> str:
        return f"<{self.display_name}>"
