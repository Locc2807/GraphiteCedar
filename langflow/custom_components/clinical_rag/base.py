from __future__ import annotations

try:  # pragma: no cover - exercised inside the Langflow container
    from langflow.custom import Component as _LangflowComponent
    from langflow.io import Output as _Output
    from langflow.io import StrInput as _StrInput
    from langflow.io import IntInput as _IntInput
    from langflow.io import BoolInput as _BoolInput
    from langflow.io import DictInput as _DictInput
    from langflow.io import DataInput as _DataInput
except Exception:  # Local tests do not require Langflow to be installed.
    _LangflowComponent = object

    class _Output:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    class _StrInput:
        def __init__(
            self,
            name="",
            display_name="",
            info="",
            value="",
            advanced=False,
            required=True,
            **kwargs,
        ):
            self.name = name
            self.display_name = display_name
            self.info = info
            self.value = value
            self.advanced = advanced
            self.required = required
            self.__dict__.update(kwargs)

    class _IntInput:
        def __init__(
            self,
            name="",
            display_name="",
            info="",
            value=0,
            advanced=False,
            required=True,
            **kwargs,
        ):
            self.name = name
            self.display_name = display_name
            self.info = info
            self.value = value
            self.advanced = advanced
            self.required = required
            self.__dict__.update(kwargs)

    class _BoolInput:
        def __init__(
            self,
            name="",
            display_name="",
            info="",
            value=False,
            advanced=False,
            required=True,
            **kwargs,
        ):
            self.name = name
            self.display_name = display_name
            self.info = info
            self.value = value
            self.advanced = advanced
            self.required = required
            self.__dict__.update(kwargs)

    class _DictInput:
        def __init__(
            self,
            name="",
            display_name="",
            info="",
            value=None,
            advanced=False,
            required=True,
            **kwargs,
        ):
            self.name = name
            self.display_name = display_name
            self.info = info
            self.value = value or {}
            self.advanced = advanced
            self.required = required
            self.__dict__.update(kwargs)

    class _DataInput:
        def __init__(
            self,
            name="",
            display_name="",
            info="",
            value=None,
            advanced=False,
            required=True,
            **kwargs,
        ):
            self.name = name
            self.display_name = display_name
            self.info = info
            self.value = value
            self.advanced = advanced
            self.required = required
            self.__dict__.update(kwargs)


# Re-export for component modules
Output = _Output
StrInput = _StrInput
IntInput = _IntInput
BoolInput = _BoolInput
DictInput = _DictInput
DataInput = _DataInput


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
