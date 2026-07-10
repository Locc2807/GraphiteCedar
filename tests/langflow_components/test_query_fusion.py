"""Tests for QueryFusionComponent."""
from __future__ import annotations

import pytest

from lfx.schema import Data, DataFrame, Message


def test_fusion_original_only():
    """build_table() with empty rewritten_query/hyde_document → 1 row (original)."""
    from query_components.query_fusion import QueryFusionComponent

    component = QueryFusionComponent()
    component.analysis = Data(data={"rewritten_query": "", "hyde_document": ""})
    component.original_query = Message(text="hello")
    res = component.build_table()
    assert isinstance(res, DataFrame)
    records = res.to_dict(orient="records")
    assert len(records) == 1
    assert records[0]["query"] == "hello"
    assert records[0]["type"] == "original"


def test_fusion_rewritten_and_hyde():
    """build_table() with non-empty rewritten_query and hyde_document → 3 rows (original, rewritten, hyde)."""
    from query_components.query_fusion import QueryFusionComponent

    component = QueryFusionComponent()
    component.analysis = Data(data={
        "rewritten_query": "rewritten hello",
        "hyde_document": "hyde hello",
    })
    component.original_query = Message(text="hello")
    res = component.build_table()
    assert isinstance(res, DataFrame)
    records = res.to_dict(orient="records")
    assert len(records) == 3

    types = {row["type"] for row in records}
    assert types == {"original", "rewritten", "hyde"}

    queries = {row["query"] for row in records}
    assert queries == {"hello", "rewritten hello", "hyde hello"}


def test_fusion_rewritten_only():
    """build_table() with non-empty rewritten_query, empty hyde_document → 2 rows (original, rewritten)."""
    from query_components.query_fusion import QueryFusionComponent

    component = QueryFusionComponent()
    component.analysis = Data(data={
        "rewritten_query": "rewritten hello",
        "hyde_document": "",
    })
    component.original_query = Message(text="hello")
    res = component.build_table()
    assert isinstance(res, DataFrame)
    records = res.to_dict(orient="records")
    assert len(records) == 2

    types = {row["type"] for row in records}
    assert types == {"original", "rewritten"}

    queries = {row["query"] for row in records}
    assert queries == {"hello", "rewritten hello"}


def test_fusion_hyde_only():
    """build_table() with empty rewritten_query, non-empty hyde_document → 2 rows (original, hyde)."""
    from query_components.query_fusion import QueryFusionComponent

    component = QueryFusionComponent()
    component.analysis = Data(data={
        "rewritten_query": "",
        "hyde_document": "hyde hello",
    })
    component.original_query = Message(text="hello")
    res = component.build_table()
    assert isinstance(res, DataFrame)
    records = res.to_dict(orient="records")
    assert len(records) == 2

    types = {row["type"] for row in records}
    assert types == {"original", "hyde"}

    queries = {row["query"] for row in records}
    assert queries == {"hello", "hyde hello"}


def test_fusion_whitespace_only_skipped():
    """build_table() skips rewritten/hyde when they contain only whitespace."""
    from query_components.query_fusion import QueryFusionComponent

    component = QueryFusionComponent()
    component.analysis = Data(data={
        "rewritten_query": "   ",
        "hyde_document": "\t\n",
    })
    component.original_query = Message(text="hello")
    res = component.build_table()
    assert isinstance(res, DataFrame)
    records = res.to_dict(orient="records")
    assert len(records) == 1
    assert records[0]["type"] == "original"