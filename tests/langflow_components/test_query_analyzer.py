"""Tests for ClinicalQueryAnalyzer component."""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from lfx.schema import Data, Message


def test_analyze_returns_structured_data():
    """analyze() returns Data with expected keys."""
    from query_components.query_analyzer import ClinicalQueryAnalyzer
    from config.models import QueryAnalysis, RetrievalPlan

    comp = ClinicalQueryAnalyzer.__new__(ClinicalQueryAnalyzer)
    comp.query = Message(text="Tóm tắt bệnh gan")
    comp.patient_ref_code = "DR180001474"

    mock_llm = MagicMock()
    mock_structured = MagicMock()
    mock_structured.invoke.return_value = QueryAnalysis(
        user_intent="lab_review",
        patient_scope="DR180001474",
        need_rewrite=False,
        rewritten_query="",
        need_hyde=False,
        hyde_document="",
        retrieval_plan=RetrievalPlan(sql=True, vector=True, graph=True),
        intent_classification="lab_review",
        confidence=0.95,
        sql_query="SELECT * FROM lab_items",
        vector_query="xét nghiệm gan",
        graph_params={"limit": 10},
    )
    mock_llm.with_structured_output.return_value = mock_structured
    comp.llm = mock_llm

    result = comp.analyze()

    assert isinstance(result, Data)
    data = result.data
    assert isinstance(data, dict)
    assert data["user_intent"] == "lab_review"
    assert data["patient_scope"] == "DR180001474"
    assert data["confidence"] == 0.95
    assert data["retrieval_plan"] == {"sql": True, "vector": True, "graph": True}
    assert data["intent_classification"] == "lab_review"
    assert data["sql_query"] == "SELECT * FROM lab_items"
    assert data["vector_query"] == "xét nghiệm gan"
    assert data["graph_params"] == {"limit": 10}


def test_analyze_with_data_input():
    """analyze() handles Data input wrapping text."""
    from query_components.query_analyzer import ClinicalQueryAnalyzer
    from config.models import QueryAnalysis, RetrievalPlan

    comp = ClinicalQueryAnalyzer.__new__(ClinicalQueryAnalyzer)
    comp.query = Data(data={"text": "Xét nghiệm ALT"})
    comp.patient_ref_code = ""

    mock_llm = MagicMock()
    mock_structured = MagicMock()
    mock_structured.invoke.return_value = QueryAnalysis(
        user_intent="Xét nghiệm ALT",
        patient_scope=None,
        need_rewrite=False,
        rewritten_query="",
        need_hyde=False,
        hyde_document="",
        retrieval_plan=RetrievalPlan(sql=True, vector=False, graph=False),
        intent_classification="lab_review",
        confidence=0.9,
        sql_query="SELECT * FROM lab_items WHERE canonical_name = 'ALT'",
        vector_query="",
        graph_params={},
    )
    mock_llm.with_structured_output.return_value = mock_structured
    comp.llm = mock_llm

    result = comp.analyze()
    assert result.data["intent_classification"] == "lab_review"
    assert "ALT" in result.data["sql_query"]


def test_analyze_with_plain_string_query():
    """analyze() handles plain string query (no Message wrapper)."""
    from query_components.query_analyzer import ClinicalQueryAnalyzer
    from config.models import QueryAnalysis, RetrievalPlan

    comp = ClinicalQueryAnalyzer.__new__(ClinicalQueryAnalyzer)
    comp.query = "Kiểm tra men gan"
    comp.patient_ref_code = "DR180001474"

    mock_llm = MagicMock()
    mock_structured = MagicMock()
    mock_structured.invoke.return_value = QueryAnalysis(
        user_intent="Kiểm tra men gan",
        patient_scope="DR180001474",
        need_rewrite=False,
        rewritten_query="",
        need_hyde=False,
        hyde_document="",
        retrieval_plan=RetrievalPlan(sql=True, vector=True, graph=True),
        intent_classification="general",
        confidence=0.8,
        sql_query="",
        vector_query="Kiểm tra men gan",
        graph_params={},
    )
    mock_llm.with_structured_output.return_value = mock_structured
    comp.llm = mock_llm

    result = comp.analyze()
    assert isinstance(result, Data)
    assert result.data["user_intent"] == "Kiểm tra men gan"


def test_build_message_rewritten():
    """build_message() returns Message with rewritten_query when need_rewrite=True."""
    from query_components.query_analyzer import ClinicalQueryAnalyzer
    from config.models import QueryAnalysis, RetrievalPlan

    comp = ClinicalQueryAnalyzer.__new__(ClinicalQueryAnalyzer)
    comp.query = Message(text="original query text")
    comp.patient_ref_code = ""

    mock_llm = MagicMock()
    mock_structured = MagicMock()
    mock_structured.invoke.return_value = QueryAnalysis(
        user_intent="search",
        patient_scope=None,
        need_rewrite=True,
        rewritten_query="rewritten text",
        need_hyde=False,
        hyde_document="",
        retrieval_plan=RetrievalPlan(sql=False, vector=True, graph=False),
        intent_classification="general",
        confidence=0.9,
        sql_query="",
        vector_query="rewritten text",
        graph_params={},
    )
    mock_llm.with_structured_output.return_value = mock_structured
    comp.llm = mock_llm

    result = comp.build_message()
    assert isinstance(result, Message)
    assert result.text == "rewritten text"


@pytest.mark.parametrize(
    "query_input,expected_text",
    [
        (Message(text="original query text"), "original query text"),
        (Data(data={"text": "original query text"}), "original query text"),
        ("original query text", "original query text"),
    ],
    ids=["Message_input", "Data_input", "str_input"],
)
def test_build_message_original(query_input, expected_text):
    """build_message() with need_rewrite=False returns original query text, unwrapping Message/Data/str."""
    from query_components.query_analyzer import ClinicalQueryAnalyzer
    from config.models import QueryAnalysis, RetrievalPlan

    comp = ClinicalQueryAnalyzer.__new__(ClinicalQueryAnalyzer)
    comp.query = query_input
    comp.patient_ref_code = ""

    mock_llm = MagicMock()
    mock_structured = MagicMock()
    mock_structured.invoke.return_value = QueryAnalysis(
        user_intent="search",
        patient_scope=None,
        need_rewrite=False,
        rewritten_query="",
        need_hyde=False,
        hyde_document="",
        retrieval_plan=RetrievalPlan(sql=False, vector=True, graph=False),
        intent_classification="general",
        confidence=0.9,
        sql_query="",
        vector_query="original query text",
        graph_params={},
    )
    mock_llm.with_structured_output.return_value = mock_structured
    comp.llm = mock_llm

    result = comp.build_message()
    assert isinstance(result, Message)
    assert result.text == expected_text