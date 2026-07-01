"""Tests for QueryAggregatorComponent."""
from __future__ import annotations

import sys

import lfx.schema
import pytest
from lfx.schema.dataframe import Table as _Table

# Patch: lfx.schema does not export Table directly (only DataFrame alias).
# Make `from lfx.schema import Table` and `Table.data` work for these tests.
lfx.schema.Table = _Table
sys.modules["lfx.schema"].Table = _Table
from lfx.schema import Data, Message  # noqa: E402
from lfx.schema.dataframe import Table  # noqa: E402,F401

Table.data = property(lambda self: self.to_dict(orient="records"))


def test_aggregator_original_only():
    """build_table() with need_rewrite=False, need_hyde=False → 1 row (original)."""
    from query_components.query_aggregator import QueryAggregatorComponent

    component = QueryAggregatorComponent()
    component.analysis = Data(data={"need_rewrite": False, "need_hyde": False})
    component.original_query = Message(text="hello")
    res = component.build_table()
    assert isinstance(res, Table)
    assert len(res.data) == 1
    assert res.data[0]["query"] == "hello"
    assert res.data[0]["type"] == "original"


def test_aggregator_rewritten_and_hyde():
    """build_table() with need_rewrite=True, need_hyde=True → 3 rows (original, rewritten, hyde)."""
    from query_components.query_aggregator import QueryAggregatorComponent

    component = QueryAggregatorComponent()
    component.analysis = Data(data={
        "need_rewrite": True,
        "rewritten_query": "rewritten hello",
        "need_hyde": True,
        "hyde_document": "hyde hello",
    })
    component.original_query = Message(text="hello")
    res = component.build_table()
    assert isinstance(res, Table)
    assert len(res.data) == 3

    types = {row["type"] for row in res.data}
    assert types == {"original", "rewritten", "hyde"}

    queries = {row["query"] for row in res.data}
    assert queries == {"hello", "rewritten hello", "hyde hello"}


def test_aggregator_rewritten_only():
    """build_table() with need_rewrite=True, need_hyde=False → 2 rows (original, rewritten)."""
    from query_components.query_aggregator import QueryAggregatorComponent

    component = QueryAggregatorComponent()
    component.analysis = Data(data={
        "need_rewrite": True,
        "rewritten_query": "rewritten hello",
        "need_hyde": False,
    })
    component.original_query = Message(text="hello")
    res = component.build_table()
    assert isinstance(res, Table)
    assert len(res.data) == 2

    types = {row["type"] for row in res.data}
    assert types == {"original", "rewritten"}

    queries = {row["query"] for row in res.data}
    assert queries == {"hello", "rewritten hello"}
