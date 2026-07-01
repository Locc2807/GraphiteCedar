"""Tests for QueryFusionComponent."""
from __future__ import annotations

import pytest

from lfx.schema import Data, DataFrame, Message


def test_fusion_original_only():
    """build_table() with need_rewrite=False, need_hyde=False → 1 row (original)."""
    from query_components.query_fusion import QueryFusionComponent

    component = QueryFusionComponent()
    component.analysis = Data(data={"need_rewrite": False, "need_hyde": False})
    component.original_query = Message(text="hello")
    res = component.build_table()
    assert isinstance(res, DataFrame)
    records = res.to_dict(orient="records")
    assert len(records) == 1
    assert records[0]["query"] == "hello"
    assert records[0]["type"] == "original"


def test_fusion_rewritten_and_hyde():
    """build_table() with need_rewrite=True, need_hyde=True → 3 rows (original, rewritten, hyde)."""
    from query_components.query_fusion import QueryFusionComponent

    component = QueryFusionComponent()
    component.analysis = Data(data={
        "need_rewrite": True,
        "rewritten_query": "rewritten hello",
        "need_hyde": True,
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
    """build_table() with need_rewrite=True, need_hyde=False → 2 rows (original, rewritten)."""
    from query_components.query_fusion import QueryFusionComponent

    component = QueryFusionComponent()
    component.analysis = Data(data={
        "need_rewrite": True,
        "rewritten_query": "rewritten hello",
        "need_hyde": False,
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
