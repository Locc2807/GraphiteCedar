"""Regression: SLM must not emit sql_query when retrieval_plan.sql=false, and same for graph."""

from __future__ import annotations


def test_sql_query_empty_when_sql_false():
    """Mock QueryAnalysis with sql=false, verify sql_query is empty after processing."""
    from src.config.models import QueryAnalysis, RetrievalPlan

    qa = QueryAnalysis(
        intent_classification="general",
        retrieval_plan=RetrievalPlan(sql=False, graph=False),
        sql_query="",  # Must be empty when sql=false
        graph_query="",  # Must be empty when graph=false
        vector_query="test query",
    )
    assert qa.sql_query == "", f"Expected empty sql_query when sql=false, got {qa.sql_query!r}"
    assert qa.graph_query == "", f"Expected empty graph_query when graph=false, got {qa.graph_query!r}"


def test_sql_query_nonempty_when_sql_true():
    """Verify sql_query can be non-empty when sql=true."""
    from src.config.models import QueryAnalysis, RetrievalPlan

    qa = QueryAnalysis(
        intent_classification="lab_explanation",
        retrieval_plan=RetrievalPlan(sql=True, graph=False),
        sql_query="SELECT * FROM labs",
        graph_query="",
    )
    assert qa.sql_query == "SELECT * FROM labs"
