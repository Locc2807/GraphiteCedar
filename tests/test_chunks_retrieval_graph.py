from __future__ import annotations

from clinical_rag.chunks import build_chunks
from clinical_rag.neo4j_mapper import build_graph_projection
from clinical_rag.normalizer import normalize_bundle
from clinical_rag.parser import parse_clinical_json
from clinical_rag.qdrant_payload import ALLOWED_QDRANT_PAYLOAD_FIELDS, build_qdrant_payload
from clinical_rag.retrieval import InMemoryChunkStore, fetch_chunks_for_candidates


def test_chunk_builder_creates_schema_aware_chunks_with_stable_refs(real_patient_file):
    bundle = normalize_bundle(parse_clinical_json(real_patient_file.read_bytes(), real_patient_file.name))
    chunks = build_chunks(bundle)
    types = {chunk.chunk_type for chunk in chunks}

    assert {"encounter_overview", "clinical_note", "lab_panel", "lab_item_abnormal", "imaging_report", "prescription", "drug_item"}.issubset(types)
    sample = next(chunk for chunk in chunks if chunk.chunk_type == "lab_panel")
    assert sample.chunk_ref_code.startswith("CHK:")
    assert sample.patient_ref_code == "DR180001474"
    assert sample.source_ref_code == sample.source_ref_code.strip()
    assert sample.text_for_embedding
    assert sample.text_for_llm
    assert sample.content_sha256
    assert build_chunks(bundle)[0].chunk_ref_code == chunks[0].chunk_ref_code


def test_qdrant_payload_is_exactly_minimal_and_excludes_full_text(real_patient_file):
    bundle = normalize_bundle(parse_clinical_json(real_patient_file.read_bytes(), real_patient_file.name))
    chunk = build_chunks(bundle)[0]

    payload = build_qdrant_payload(chunk)
    assert set(payload) == ALLOWED_QDRANT_PAYLOAD_FIELDS
    assert "text_for_llm" not in payload
    assert "text_for_embedding" not in payload
    assert "raw_json" not in payload
    assert payload["chunk_ref_code"] == chunk.chunk_ref_code


def test_retrieval_fetches_full_text_from_postgres_like_store_by_chunk_ref(real_patient_file):
    bundle = normalize_bundle(parse_clinical_json(real_patient_file.read_bytes(), real_patient_file.name))
    chunks = build_chunks(bundle)
    store = InMemoryChunkStore(chunks)
    payload = build_qdrant_payload(chunks[0])

    fetched = fetch_chunks_for_candidates([{"chunk_ref_code": payload["chunk_ref_code"], "score": 0.9}], store)
    assert fetched[0].chunk_ref_code == chunks[0].chunk_ref_code
    assert fetched[0].text_for_llm == chunks[0].text_for_llm
    assert fetched[0].score == 0.9


def test_neo4j_mapper_projects_relationships_without_losing_refs(real_patient_file):
    bundle = normalize_bundle(parse_clinical_json(real_patient_file.read_bytes(), real_patient_file.name))
    graph = build_graph_projection(bundle)

    labels = {node["label"] for node in graph.nodes}
    rel_types = {rel["type"] for rel in graph.relationships}
    assert {"Patient", "Encounter", "LabPanel", "LabObservation", "ImagingStudy", "Prescription", "MedicationOrder", "DrugConcept"}.issubset(labels)
    assert {"HAS_ENCOUNTER", "HAS_LAB_PANEL", "HAS_OBSERVATION", "HAS_IMAGING", "HAS_PRESCRIPTION", "CONTAINS", "OF_DRUG"}.issubset(rel_types)
    assert any(node["properties"].get("ref_code") == "DR180001474" for node in graph.nodes)
    assert any(node["properties"].get("ref_code") == "HSKBNT20260320083027343" for node in graph.nodes)
