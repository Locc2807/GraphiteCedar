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
    comp.context = Message(text="ALT 23.34 U/l")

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
    comp.context = Message(text="Bệnh nhân đang dùng Boganic từ đơn trước")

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


def _comp(answer="best-effort answer"):
    from query_components.safety_validator_tool import SafetyValidatorToolComponent

    comp = SafetyValidatorToolComponent.__new__(SafetyValidatorToolComponent)
    comp.llm = MagicMock()
    comp.query = Message(text="test query")
    comp.answer = Message(text=answer)
    comp.context = Message(text="")
    return comp


def test_validate_llm_failure_fails_closed():
    """validate() withholds the answer if the validator LLM raises."""
    from query_components.safety_validator_tool import BLOCKED_ANSWER

    comp = _comp()
    comp.llm.with_structured_output.return_value.invoke.side_effect = RuntimeError("LLM down")

    result = comp.validate()

    assert isinstance(result, Message)
    assert result.text == BLOCKED_ANSWER
    assert "best-effort answer" not in result.text


def test_validate_unsafe_without_revision_is_blocked():
    """is_safe=False with no revised_answer must not release the original."""
    from query_components.safety_validator_tool import BLOCKED_ANSWER, SafetyOutput

    comp = _comp("Hãy uống 10 viên mỗi ngày.")
    comp.llm.with_structured_output.return_value.invoke.return_value = SafetyOutput(
        is_safe=False, issues=["dangerous dosage"], revised_answer=""
    )

    assert comp.validate().text == BLOCKED_ANSWER


def test_validate_unusable_verdict_is_blocked():
    """A None / malformed verdict from the LLM fails closed."""
    from query_components.safety_validator_tool import BLOCKED_ANSWER

    comp = _comp()
    comp.llm.with_structured_output.return_value.invoke.return_value = None

    assert comp.validate().text == BLOCKED_ANSWER


def test_validate_accepts_dict_verdict():
    """OpenAI-compatible endpoints may return a dict instead of SafetyOutput."""
    comp = _comp("ok answer")
    comp.llm.with_structured_output.return_value.invoke.return_value = {
        "is_safe": True, "issues": [], "revised_answer": ""
    }

    assert comp.validate().text == "ok answer"


def test_validate_empty_answer_is_passed_through():
    """Nothing to validate: do not call the LLM or replace with the block message."""
    comp = _comp("")

    assert comp.validate().text == ""
    comp.llm.with_structured_output.assert_not_called()
