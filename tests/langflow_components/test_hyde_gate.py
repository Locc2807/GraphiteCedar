"""Tests for HyDEGateComponent."""
from __future__ import annotations

from unittest.mock import MagicMock, patch

from lfx.schema import Data


def test_gate_pass_through_when_no_hyde_needed():
    """If need_hyde is False, returns analysis unchanged."""
    from query_components.hyde_gate import HyDEGateComponent

    comp = HyDEGateComponent.__new__(HyDEGateComponent)
    analysis_data = {
        "user_intent": "Xét nghiệm gan",
        "need_hyde": False,
        "hyde_document": "",
    }
    comp.analysis = Data(data=analysis_data)

    result = comp.gate()

    assert isinstance(result, Data)
    assert result.data["user_intent"] == "Xét nghiệm gan"
    assert result.data["hyde_document"] == ""


def test_gate_generates_hyde_when_needed():
    """If need_hyde is True and hyde_document is empty, calls LLM to generate document."""
    from query_components.hyde_gate import HyDEGateComponent

    comp = HyDEGateComponent.__new__(HyDEGateComponent)
    analysis_data = {
        "user_intent": "Xét nghiệm gan",
        "need_hyde": True,
        "hyde_document": "",
        "rewritten_query": "Bệnh nhân bị xơ gan thế nào",
    }
    comp.analysis = Data(data=analysis_data)

    mock_llm = MagicMock()
    mock_result = MagicMock()
    mock_result.content = "Bệnh nhân xơ gan có ALT và AST tăng nhẹ."
    mock_llm.invoke.return_value = mock_result
    comp.llm = mock_llm

    result = comp.gate()

    assert isinstance(result, Data)
    assert result.data["hyde_document"] == "Bệnh nhân xơ gan có ALT và AST tăng nhẹ."
    mock_llm.invoke.assert_called_once()


def test_gate_pass_through_when_hyde_already_present():
    """If need_hyde is True but hyde_document is already present, does not call LLM."""
    from query_components.hyde_gate import HyDEGateComponent

    comp = HyDEGateComponent.__new__(HyDEGateComponent)
    analysis_data = {
        "user_intent": "Xét nghiệm gan",
        "need_hyde": True,
        "hyde_document": "Đã có tài liệu giả định từ trước.",
    }
    comp.analysis = Data(data=analysis_data)

    mock_llm = MagicMock()
    comp.llm = mock_llm

    result = comp.gate()

    assert isinstance(result, Data)
    assert result.data["hyde_document"] == "Đã có tài liệu giả định từ trước."
    mock_llm.invoke.assert_not_called()
