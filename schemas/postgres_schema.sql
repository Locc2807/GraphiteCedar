-- PostgreSQL source-of-truth schema for Clinical Graph RAG.
-- This schema is intentionally explicit. It is not an ORM dump.

CREATE EXTENSION IF NOT EXISTS pgcrypto;

CREATE TABLE IF NOT EXISTS raw_clinical_files (
    file_ref_code TEXT PRIMARY KEY,
    filename TEXT,
    original_filename TEXT NOT NULL,
    tenant_id TEXT NOT NULL DEFAULT 'default',
    patient_ref_code TEXT,
    content_sha256 TEXT NOT NULL,
    raw_json JSONB NOT NULL,
    uploaded_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    ingestion_status TEXT NOT NULL DEFAULT 'uploaded'
);

CREATE TABLE IF NOT EXISTS ingestion_runs (
    ingestion_run_ref_code TEXT PRIMARY KEY,
    file_ref_code TEXT NOT NULL REFERENCES raw_clinical_files(file_ref_code),
    status TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    started_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    finished_at TIMESTAMPTZ,
    error_message TEXT,
    counters JSONB NOT NULL DEFAULT '{}'::jsonb
);

CREATE TABLE IF NOT EXISTS patients (
    patient_ref_code TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL DEFAULT 'default',
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    first_seen_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    last_seen_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS examinations (
    examination_ref_code TEXT PRIMARY KEY,
    patient_ref_code TEXT NOT NULL REFERENCES patients(patient_ref_code),
    tenant_id TEXT NOT NULL DEFAULT 'default',
    file_ref_code TEXT REFERENCES raw_clinical_files(file_ref_code),
    date_of_examination DATE,
    address TEXT,
    cause_of_examination TEXT,
    pathological_raw TEXT,
    pathological TEXT,
    medical_history_raw TEXT,
    medical_history TEXT,
    diagnose_raw TEXT,
    diagnose TEXT,
    summary_raw TEXT,
    summary TEXT,
    note_raw TEXT,
    note TEXT,
    blood_pressure_raw TEXT,
    systolic INTEGER,
    diastolic INTEGER,
    heart_rate_raw TEXT,
    heart_rate_num NUMERIC,
    temperature_raw TEXT,
    temperature_num NUMERIC,
    breathing_rate_raw TEXT,
    breathing_rate_num NUMERIC,
    weight_raw TEXT,
    weight_num NUMERIC,
    height_raw TEXT,
    height_num NUMERIC,
    bmi_raw TEXT,
    bmi_num NUMERIC,
    examined_by TEXT,
    examined_by_name TEXT,
    site_code TEXT,
    raw_payload JSONB NOT NULL,
    content_sha256 TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_examinations_patient_date ON examinations(patient_ref_code, date_of_examination DESC);

CREATE TABLE IF NOT EXISTS image_reports (
    image_analyse_ref_code TEXT PRIMARY KEY,
    examination_ref_code TEXT NOT NULL REFERENCES examinations(examination_ref_code),
    patient_ref_code TEXT NOT NULL REFERENCES patients(patient_ref_code),
    date_of_examination DATE,
    action_code TEXT,
    action_name TEXT,
    request TEXT,
    summary TEXT,
    image_links JSONB NOT NULL DEFAULT '[]'::jsonb,
    raw_payload JSONB NOT NULL,
    content_sha256 TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_image_reports_patient_date ON image_reports(patient_ref_code, date_of_examination DESC);

CREATE TABLE IF NOT EXISTS lab_panels (
    test_ref_code TEXT PRIMARY KEY,
    examination_ref_code TEXT NOT NULL REFERENCES examinations(examination_ref_code),
    patient_ref_code TEXT NOT NULL REFERENCES patients(patient_ref_code),
    test_code TEXT,
    examination_code TEXT,
    action_code TEXT,
    action_name TEXT,
    raw_payload JSONB NOT NULL,
    content_sha256 TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_lab_panels_patient ON lab_panels(patient_ref_code);

CREATE TABLE IF NOT EXISTS lab_items (
    test_item_ref_code TEXT PRIMARY KEY,
    test_ref_code TEXT NOT NULL REFERENCES lab_panels(test_ref_code),
    examination_ref_code TEXT NOT NULL REFERENCES examinations(examination_ref_code),
    patient_ref_code TEXT NOT NULL REFERENCES patients(patient_ref_code),
    date_of_examination DATE,
    action_code TEXT,
    action_name TEXT,
    canonical_name TEXT,
    result_raw TEXT,
    results_raw TEXT,
    value_num NUMERIC,
    result_num NUMERIC,
    result_text TEXT,
    unit TEXT,
    normal_value_raw TEXT,
    normal_low NUMERIC,
    normal_high NUMERIC,
    normal_operator TEXT,
    abnormal_flag BOOLEAN,
    abnormal_direction TEXT,
    abnormal_reason TEXT,
    raw_payload JSONB NOT NULL,
    content_sha256 TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_lab_items_patient_date ON lab_items(patient_ref_code, date_of_examination DESC);
CREATE INDEX IF NOT EXISTS idx_lab_items_canonical ON lab_items(canonical_name);
CREATE INDEX IF NOT EXISTS idx_lab_items_abnormal ON lab_items(patient_ref_code, abnormal_flag) WHERE abnormal_flag IS TRUE;

CREATE TABLE IF NOT EXISTS prescriptions (
    drug_ref_code TEXT PRIMARY KEY,
    examination_ref_code TEXT NOT NULL REFERENCES examinations(examination_ref_code),
    patient_ref_code TEXT NOT NULL REFERENCES patients(patient_ref_code),
    notes TEXT,
    raw_payload JSONB NOT NULL,
    content_sha256 TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS drug_items (
    drug_item_ref_code TEXT PRIMARY KEY,
    drug_ref_code TEXT NOT NULL REFERENCES prescriptions(drug_ref_code),
    examination_ref_code TEXT NOT NULL REFERENCES examinations(examination_ref_code),
    patient_ref_code TEXT NOT NULL REFERENCES patients(patient_ref_code),
    unit_code TEXT,
    unit_name TEXT,
    supplies_code TEXT,
    supplies_name TEXT,
    canonical_drug_name TEXT,
    quantity_raw TEXT,
    quantity_num NUMERIC,
    uses TEXT,
    raw_payload JSONB NOT NULL,
    content_sha256 TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_drug_items_patient ON drug_items(patient_ref_code);
CREATE INDEX IF NOT EXISTS idx_drug_items_canonical ON drug_items(canonical_drug_name);

CREATE TABLE IF NOT EXISTS clinical_chunks (
    chunk_ref_code TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL DEFAULT 'default',
    patient_ref_code TEXT NOT NULL REFERENCES patients(patient_ref_code),
    examination_ref_code TEXT REFERENCES examinations(examination_ref_code),
    chunk_type TEXT NOT NULL,
    source_ref_type TEXT NOT NULL,
    source_ref_code TEXT NOT NULL,
    parent_ref_code TEXT,
    date DATE,
    is_abnormal BOOLEAN NOT NULL DEFAULT false,
    text_for_embedding TEXT NOT NULL,
    text_for_llm TEXT NOT NULL,
    content_sha256 TEXT NOT NULL,
    qdrant_point_id TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (chunk_type, source_ref_type, source_ref_code, content_sha256)
);

CREATE INDEX IF NOT EXISTS idx_clinical_chunks_patient_type_date ON clinical_chunks(patient_ref_code, chunk_type, date DESC);
CREATE INDEX IF NOT EXISTS idx_clinical_chunks_source ON clinical_chunks(source_ref_type, source_ref_code);

CREATE TABLE IF NOT EXISTS patient_facts (
    fact_ref_code TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL DEFAULT 'default',
    patient_ref_code TEXT NOT NULL REFERENCES patients(patient_ref_code),
    fact_type TEXT NOT NULL,
    content TEXT NOT NULL,
    normalized_content TEXT,
    confidence NUMERIC NOT NULL CHECK (confidence >= 0 AND confidence <= 1),
    source_type TEXT NOT NULL,
    source_ref_code TEXT NOT NULL,
    sensitivity TEXT NOT NULL DEFAULT 'normal',
    status TEXT NOT NULL DEFAULT 'active',
    extracted_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    last_seen_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    expires_at TIMESTAMPTZ,
    created_by TEXT NOT NULL DEFAULT 'fact_extractor_llm',
    raw_payload JSONB NOT NULL DEFAULT '{}'::jsonb
);

CREATE INDEX IF NOT EXISTS idx_patient_facts_patient_status ON patient_facts(patient_ref_code, status, last_seen_at DESC);

CREATE TABLE IF NOT EXISTS chat_sessions (
    session_ref_code TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL DEFAULT 'default',
    patient_ref_code TEXT REFERENCES patients(patient_ref_code),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS chat_messages (
    message_ref_code TEXT PRIMARY KEY,
    session_ref_code TEXT NOT NULL REFERENCES chat_sessions(session_ref_code),
    patient_ref_code TEXT REFERENCES patients(patient_ref_code),
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
