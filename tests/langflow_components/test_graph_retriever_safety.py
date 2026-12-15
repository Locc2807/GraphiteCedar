"""Safety tests for GraphRetriever: read-only, patient-scoped Cypher."""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from retrieval.graph_tools import _GENERIC_FALLBACK_CYPHER, GraphRetriever

SAFE = [
    "MATCH (p:Patient {patient_ref_code: $patient_ref_code})-[:HAS_EXAMINATION]->(e:Examination) "
    "RETURN e ORDER BY e.date_of_examination DESC",
    "MATCH (p:Patient {patient_ref_code: $patient_ref_code})-[:HAS_EXAMINATION]->(e)"
    "-[:HAS_PRESCRIPTION]->(pr)-[:HAS_MEDICATION]->(m:Medication) "
    "RETURN m.canonical_drug_name, e.date_of_examination LIMIT $limit",
    # Knowledge graph only: no patient data, no patient parameter.
    "MATCH (d:Drug)-[:INTERACTS_WITH]->(d2:Drug) WHERE d.name = 'Aspirin' RETURN d2.name",
    "MATCH (d:Drug)-[:TREATS]->(x:Disease) RETURN d, x",
]

UNSAFE = [
    "MATCH (n) DETACH DELETE n",
    "MATCH (p:Patient {patient_ref_code: $patient_ref_code}) SET p.x = 1 RETURN p",
    "MATCH (p:Patient {patient_ref_code: $patient_ref_code}) CREATE (:Foo) RETURN p",
    "MERGE (n:Drug {name: 'x'}) RETURN n",
    "MATCH (p:Patient {patient_ref_code: $patient_ref_code}) REMOVE p.name RETURN p",
    "CALL dbms.security.listUsers()",
    "MATCH (n:Drug) CALL apoc.cypher.runWrite('CREATE (:X)', {}) YIELD value RETURN n",
    "LOAD CSV FROM 'http://evil/x.csv' AS r RETURN r",
    "MATCH (n:Drug) RETURN n; MATCH (m) DETACH DELETE m",
    "MATCH (n:Drug) RETURN n // trailing comment",
    "MATCH (n:`Patient`) RETURN n",
    "USE other MATCH (n:Drug) RETURN n",
    # Other patient hard-coded, or patient data without the scope parameter.
    "MATCH (p:Patient {patient_ref_code: 'OTHER'}) RETURN p, $patient_ref_code",
    "MATCH (p:Patient) RETURN p",
    "MATCH (e:Examination) RETURN e",
    "MATCH (n) RETURN n",
    "MATCH (a)-[r]->(b) RETURN a",
    "MATCH (d:Drug)--(x) RETURN x",
    "MATCH (d:Drug)-[:HAS_EXAMINATION]->(x) RETURN x",
    "",
    "DROP INDEX foo",
]


@pytest.mark.parametrize("cypher", SAFE)
def test_accepts_safe_cypher(cypher):
    assert GraphRetriever._is_safe_cypher(cypher)


@pytest.mark.parametrize("cypher", UNSAFE)
def test_rejects_unsafe_cypher(cypher):
    assert not GraphRetriever._is_safe_cypher(cypher)


def test_unsafe_query_never_reaches_neo4j_and_uses_fallback():
    neo4j = MagicMock()
    neo4j.execute_query.return_value = []
    GraphRetriever(neo4j).retrieve("MATCH (n) DETACH DELETE n", "P1")

    executed = [call.args[0] for call in neo4j.execute_query.call_args_list]
    assert executed == [_GENERIC_FALLBACK_CYPHER]


def test_safe_query_is_executed_as_given():
    neo4j = MagicMock()
    neo4j.execute_query.return_value = []
    query = SAFE[0]
    GraphRetriever(neo4j).retrieve(query, "P1")

    assert neo4j.execute_query.call_args.args[0] == query
    assert neo4j.execute_query.call_args.args[1]["patient_ref_code"] == "P1"
