"""Query-path connections are pooled/shared instead of opened per call."""
from __future__ import annotations

import sys
import types
from contextlib import contextmanager
from unittest.mock import MagicMock, patch

from config import clients, db
from lfx.schema import Data


# --------------------------------------------------------------------------- #
#  PostgreSQL pool
# --------------------------------------------------------------------------- #

class FakePool:
    created: list["FakePool"] = []

    def __init__(self, dsn, **kwargs):
        self.dsn, self.kwargs = dsn, kwargs
        self.opened = self.closed = False
        self.borrowed = 0
        FakePool.created.append(self)

    check_connection = staticmethod(lambda conn: None)

    def open(self):
        self.opened = True

    def close(self):
        self.closed = True

    @contextmanager
    def connection(self, timeout=None):
        self.borrowed += 1
        self.timeout = timeout
        yield MagicMock(name="conn")


def _fake_psycopg_pool():
    FakePool.created.clear()
    db.close_all()
    return patch.dict(sys.modules, {"psycopg_pool": types.SimpleNamespace(ConnectionPool=FakePool)})


def test_pool_is_created_once_and_reused():
    with _fake_psycopg_pool():
        for _ in range(3):
            with db.connection("postgresql://a", connect_timeout=7):
                pass
        db.close_all()

    assert len(FakePool.created) == 1
    pool = FakePool.created[0]
    assert pool.opened and pool.borrowed == 3 and pool.closed
    assert pool.timeout == 7
    assert pool.kwargs["max_size"] == db.DEFAULT_MAX_SIZE
    assert pool.kwargs["kwargs"] == {"connect_timeout": 7}
    assert pool.kwargs["check"] is FakePool.check_connection


def test_read_only_and_read_write_use_separate_pools():
    with _fake_psycopg_pool():
        with db.connection("postgresql://a", read_only=True):
            pass
        with db.connection("postgresql://a"):
            pass
        with db.connection("postgresql://b", read_only=True):
            pass
        db.close_all()

    assert len(FakePool.created) == 3
    ro, rw, other = FakePool.created
    assert ro.kwargs["kwargs"]["options"] == "-c default_transaction_read_only=on"
    assert "options" not in rw.kwargs["kwargs"]
    assert other.dsn == "postgresql://b"


def test_close_all_closes_and_forgets_pools():
    with _fake_psycopg_pool():
        with db.connection("postgresql://a"):
            pass
        db.close_all()
        with db.connection("postgresql://a"):
            pass
        db.close_all()

    assert len(FakePool.created) == 2
    assert all(p.closed for p in FakePool.created)


class FakeCursor:
    description = [types.SimpleNamespace(name="canonical_name")]

    def __init__(self):
        self.executed: list[tuple] = []
        self.fetch_limit = None

    def execute(self, sql, params=None):
        self.executed.append((sql, params))

    def fetchmany(self, n):
        self.fetch_limit = n
        return [("ALT",)]

    def fetchall(self):
        return []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_sql_retriever_runs_scoped_query_on_a_read_only_pooled_connection():
    from retrieval.sql_retriever import SQLRetriever

    cursor = FakeCursor()
    conn = MagicMock()
    conn.cursor.return_value = cursor
    seen = {}

    @contextmanager
    def fake_connection(dsn, **kwargs):
        seen.update(dsn=dsn, **kwargs)
        yield conn

    with patch("retrieval.sql_retriever.db.connection", fake_connection):
        rows = SQLRetriever("postgresql://x", connect_timeout=9)._execute(
            "SELECT canonical_name FROM lab_items", "P1"
        )

    assert rows == [{"canonical_name": "ALT"}]
    assert seen == {"dsn": "postgresql://x", "read_only": True, "connect_timeout": 9}
    assert conn.read_only is True
    sqls = [sql for sql, _ in cursor.executed]
    assert sqls[0].startswith("SET LOCAL statement_timeout")
    assert sqls[1] == "SET LOCAL search_path TO ''"
    assert sqls[2].startswith("WITH examinations AS") and cursor.executed[2][1] == ("P1",)
    assert cursor.fetch_limit == 200


def test_memory_manager_reads_on_read_only_pool_and_writes_on_read_write_pool():
    from retrieval.memory_manager import MemoryManager

    modes = []

    @contextmanager
    def fake_connection(dsn, **kwargs):
        modes.append(kwargs.get("read_only", False))
        conn = MagicMock()
        cursor = FakeCursor()
        cursor.description = [types.SimpleNamespace(name="memory_key")]
        conn.cursor.return_value = cursor
        yield conn

    manager = MemoryManager("postgresql://x")
    with patch("retrieval.memory_manager.db.connection", fake_connection):
        manager.get_memory("P1", "profile")
        assert manager.add_memory("P1", "k", "v", "profile") is True

    assert modes == [True, False]


# --------------------------------------------------------------------------- #
#  Neo4j shared client
# --------------------------------------------------------------------------- #

def test_shared_neo4j_client_is_reused_per_credentials_and_closed_once():
    clients.close_shared_neo4j_clients()
    closed = []
    with patch.object(clients.Neo4jClient, "close", lambda self: closed.append(self.uri)):
        a = clients.get_shared_neo4j_client("bolt://one", "u", "p")
        again = clients.get_shared_neo4j_client("bolt://one", "u", "p")
        other = clients.get_shared_neo4j_client("bolt://two", "u", "p")
        assert a is again and a is not other

        clients.close_shared_neo4j_clients()
        assert sorted(closed) == ["bolt://one", "bolt://two"]
        assert clients.get_shared_neo4j_client("bolt://one", "u", "p") is not a
        clients.close_shared_neo4j_clients()


def test_graph_retriever_component_borrows_the_shared_client_and_never_closes_it():
    from query_components.graph_retriever import GraphRetrieverComponent

    comp = GraphRetrieverComponent.__new__(GraphRetrieverComponent)
    comp.analysis = Data(data={
        "patient_scope": "P1",
        "retrieval_plan": {"graph": True},
        "graph_query": "",
        "graph_params": {},
    })
    shared = MagicMock()
    retriever = MagicMock()
    retriever.retrieve.return_value = []

    with patch("query_components.graph_retriever.get_shared_neo4j_client", return_value=shared) as get, \
         patch("query_components.graph_retriever._GraphRetriever", return_value=retriever) as cls, \
         patch("query_components.graph_retriever.get_settings",
               return_value=MagicMock(neo4j_uri="bolt://n", neo4j_user="u", neo4j_password="p")):
        comp.retrieve()
        comp.retrieve()

    assert get.call_count == 2
    get.assert_called_with("bolt://n", "u", "p")
    cls.assert_called_with(shared)
    shared.close.assert_not_called()


# --------------------------------------------------------------------------- #
#  Qdrant shared client
# --------------------------------------------------------------------------- #

def test_hybrid_search_reuses_one_qdrant_client_per_url():
    from query_components.hybrid_qdrant_search import HybridQdrantSearch

    HybridQdrantSearch._qclient = None
    with patch("qdrant_client.QdrantClient", side_effect=lambda **kw: MagicMock(name="client")) as cls:
        first = HybridQdrantSearch._get_qdrant_client("http://qdrant:6333")
        again = HybridQdrantSearch._get_qdrant_client("http://qdrant:6333")
        moved = HybridQdrantSearch._get_qdrant_client("http://other:6333")

    assert first is again and first is not moved
    assert cls.call_count == 2
    HybridQdrantSearch._qclient = None
