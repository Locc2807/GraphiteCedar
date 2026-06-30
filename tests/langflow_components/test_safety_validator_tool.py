"""Tests for SafetyValidatorToolComponent."""
from __future__ import annotations

from unittest.mock import MagicMock

from lfx.schema import Data, Message


def test_validate_safe_answer_returns_original():
    """validate() returns original answer when LLM flags is_safe=True."""
    from query_components.safety_validator_tool import (
        SafetyOutput,
        SafetyValidatorToolComponent,
    )

    comp = SafetyValidatorToolComponent.__new__(SafetyValidatorToolComponent)
    comp.llm = MagicMock()
    comp.query = Message(text="Bệnh nhân có dị ứng gì?")
    comp.answer = Message(text="Bệnh nhân dị ứng Penicillin.")
    comp.context = Data(data={
        "clinical_context": ["ALT 23.34 U/l"],
        "structured_data": [],
        "memory_context": [],
    })

    mock_safety = SafetyOutput(is_safe=True, issues=[], revised_answer="")
    object.__setattr__(mock_safety, "reasoning", "Answer is well-supported by context.")
    comp.llm.with_structured_output.return_value.invoke.return_value = mock_safety

    result = comp.validate()

    assert isinstance(result, Message)
    assert result.text == "Bệnh nhân dị ứng Penicillin."


def test_validate_unsafe_answer_returns_revised():
    """validate() returns revised_answer when LLM flags is_safe=False and contains a revised."""
    from query_components.safety_validator_tool import (
        SafetyOutput,
        SafetyValidatorToolComponent,
    )

    comp = SafetyValidatorToolComponent.__new__(SafetyValidatorToolComponent)
    comp.llm = MagicMock()
    comp.query = Message(text="Tôi nên uống thuốc gì?")
    comp.answer = Message(text="Bạn nên uống Boganic liều cao ngay.")
    comp.context = Data(data={
        "clinical_context": ["Bệnh nhân đang dùng Boganic từ đơn trước"],
        "structured_data": [],
        "memory_context": [],
    })

    revised_text = "Khuyến nghị của bạn dựa trên đơn thuốc cũ. Hãy tham khảo bác sĩ trước khi dùng."
    mock_safety = SafetyOutput(
        is_safe=False,
        issues=["missing disclaimer"],
        revised_answer=revised_text,
    )
    object.__setattr__(mock_safety, "reasoning", "Missing disclaimer for treatment advice.")
    comp.llm.with_structured_output.return_value.invoke.return_value = mock_safety

    result = comp.validate()

    assert isinstance(result, Message)
    assert result.text == revised_text


def test_validate_llm_failure_falls_back():
    """validate() returns original answer if LLM raises an exception."""
    from query_components.safety_validator_tool import SafetyValidatorToolComponent

    comp = SafetyValidatorToolComponent.__new__(SafetyValidatorToolComponent)
    comp.llm = MagicMock()
    comp.llm.with_structured_output.return_value.invoke.side_effect = RuntimeError("LLM down")

    comp.query = Message(text="test query")
    comp.answer = Message(text="best-effort answer")
    comp.context = Data(data={
        "clinical_context": [],
        "structured_data": [],
        "memory_context": [],
    })

    result = comp.validate()

    assert isinstance(result, Message)
    assert result.text == "best-effort answer"