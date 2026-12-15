"""Safety tests for SQLRetriever: read-only, patient-scoped, allow-listed."""
from __future__ import annotations

import pytest

from retrieval.sql_retriever import SQLRetriever


@pytest.fixture
def retriever() -> SQLRetriever:
    return SQLRetriever("postgresql://unused")


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM lab_items WHERE canonical_name = 'ALT'",
        "SELECT li.result FROM lab_items li JOIN examinations e "
        "ON li.examination_ref_code = e.examination_ref_code "
        "WHERE e.patient_ref_code = 'P1' ORDER BY e.date_of_examination DESC LIMIT 5",
        "SELECT canonical_name, COUNT(*) FROM lab_items GROUP BY canonical_name",
        "SELECT diagnose FROM examinations WHERE diagnose ILIKE '%gan%'",
        # Column names that merely contain a forbidden substring must pass.
        "SELECT updated_at, created_at FROM examinations",
        "SELECT * FROM examinations;",
    ],
)
def test_accepts_safe_selects(retriever, sql):
    assert retriever._is_safe_select(sql)


@pytest.mark.parametrize(
    "sql",
    [
        "DELETE FROM examinations",
        "SELECT * FROM examinations; DROP TABLE examinations",
        "SELECT * FROM examinations -- comment",
        "SELECT * FROM examinations /* c */",
        "WITH x AS (SELECT 1) SELECT * FROM examinations",
        "SELECT * INTO tmp FROM examinations",
        "SELECT * FROM examinations FOR UPDATE",
        # Other tables / schemas, even when an allowed table is also named.
        "SELECT * FROM examinations, memory_clinical",
        "SELECT * FROM public.examinations",
        "SELECT * FROM pg_catalog.pg_roles, examinations",
        "SELECT * FROM information_schema.tables, examinations",
        'SELECT * FROM "examinations"',
        # Functions with side effects / file access.
        "SELECT pg_read_file('/etc/passwd') FROM examinations",
        "SELECT pg_sleep(100) FROM examinations",
        "SELECT set_config('x', 'y', false) FROM examinations",
        "SELECT lo_import('/etc/passwd') FROM examinations",
        # No allowed table at all.
        "SELECT 1",
        "",
    ],
)
def test_rejects_unsafe_selects(retriever, sql):
    assert not retriever._is_safe_select(sql)


def test_scope_sql_shadows_every_allowed_table():
    scoped = SQLRetriever._scope_sql("SELECT * FROM lab_items")
    assert scoped.startswith("WITH examinations AS")
    assert "patient_ref_code = %s" in scoped
    for table in ("lab_items", "lab_panels", "prescriptions", "drug_items", "image_reports"):
        assert f"{table} AS (" in scoped
    assert scoped.endswith("SELECT * FROM lab_items")


def test_scope_sql_escapes_percent_signs():
    scoped = SQLRetriever._scope_sql("SELECT * FROM examinations WHERE diagnose LIKE '%gan%'")
    assert "LIKE '%%gan%%'" in scoped


def test_retrieve_requires_patient_scope(retriever):
    analysis = {
        "retrieval_plan": {"sql": True},
        "sql_query": "SELECT * FROM examinations",
    }
    assert retriever.retrieve(analysis, None) == []
    assert retriever.retrieve(analysis, "") == []


def test_retrieve_rejects_unsafe_sql_without_touching_db(retriever, monkeypatch):
    def boom(*_a, **_k):
        raise AssertionError("DB must not be reached for unsafe SQL")

    monkeypatch.setattr(retriever, "_execute", boom)
    analysis = {
        "retrieval_plan": {"sql": True},
        "sql_query": "SELECT * FROM examinations, memory_clinical",
    }
    assert retriever.retrieve(analysis, "P1") == []
