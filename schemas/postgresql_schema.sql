-- PostgreSQL schema for Clinical Graph RAG
-- Canonical source of truth for patient data, chunks, memory, and knowledge registry

-- ============================================================================
-- Extensions
-- ============================================================================
CREATE EXTENSION IF NOT EXISTS "pgcrypto";

-- ============================================================================
-- Patients
-- ============================================================================
CREATE TABLE IF NOT EXISTS patients (
    patient_ref_code        TEXT PRIMARY KEY,
    tenant_id               TEXT NOT NULL DEFAULT 'default',
    last_seen_at            TIMESTAMPTZ NOT NULL DEFAULT now(),
    created_at              TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at              TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_patients_tenant
    ON patients (tenant_id);

-- ============================================================================
-- Raw Artifacts (original JSON files)
-- ============================================================================
CREATE TABLE IF NOT EXISTS raw_artifacts (
    raw_artifact_id         BIGSERIAL PRIMARY KEY,
    file_ref_code           TEXT UNIQUE NOT NULL,
    tenant_id               TEXT NOT NULL DEFAULT 'default',
    patient_ref_code        TEXT REFERENCES patients(patient_ref_code) ON DELETE CASCADE,
    filename                TEXT,
    content_sha256          TEXT UNIQUE,
    raw_json                JSONB NOT NULL,
    schema_version          TEXT DEFAULT '1.0',
    ingested_at             TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_raw_artifacts_patient
    ON raw_artifacts (patient_ref_code);

-- ============================================================================
-- Ingestion Runs
-- ============================================================================
CREATE TABLE IF NOT EXISTS ingestion_runs (
    ingestion_run_ref_code  TEXT PRIMARY KEY,
    file_ref_code           TEXT NOT NULL REFERENCES raw_artifacts(file_ref_code) ON DELETE CASCADE,
    status                  TEXT NOT NULL DEFAULT 'processing',
    counters                JSONB NOT NULL DEFAULT '{}'::jsonb,
    error_message           TEXT,
    started_at              TIMESTAMPTZ NOT NULL DEFAULT now(),
    finished_at             TIMESTAMPTZ
);

-- ============================================================================
-- Examinations
-- ============================================================================
CREATE TABLE IF NOT EXISTS examinations (
    examination_ref_code    TEXT PRIMARY KEY,
    patient_ref_code        TEXT NOT NULL REFERENCES patients(patient_ref_code) ON DELETE CASCADE,
    raw_artifact_id         BIGINT REFERENCES raw_artifacts(raw_artifact_id) ON DELETE SET NULL,
    file_order              INTEGER,

    date_of_examination     DATE,
    address                 TEXT,
    cause_of_examination    TEXT,
    pathological            TEXT,
    medical_history         TEXT,
    diagnose                TEXT,
    summary                 TEXT,
    note                    TEXT,

    blood_pressure_raw      TEXT,
    blood_pressure_systolic SMALLINT,
    blood_pressure_diastolic SMALLINT,
    heart_rate_raw          TEXT,
    heart_rate_num          NUMERIC(6,2),
    temperature_raw         TEXT,
    temperature_num         NUMERIC(4,1),
    breathing_rate_raw      TEXT,
    breathing_rate_num      NUMERIC(6,2),
    weight_raw              TEXT,
    weight_num              NUMERIC(6,2),
    height_raw              TEXT,
    height_num              NUMERIC(6,2),
    bmi_raw                 TEXT,
    bmi_num                 NUMERIC(5,2),

    examined_by             TEXT,
    examined_by_name        TEXT,
    site_code               TEXT,

    raw_payload             JSONB NOT NULL DEFAULT '{}'::jsonb,
    content_sha256          TEXT,

    created_at              TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at              TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_examinations_patient_date
    ON examinations (patient_ref_code, date_of_examination DESC);

-- ============================================================================
-- Image Reports
-- ============================================================================
CREATE TABLE IF NOT EXISTS image_reports (
    image_analyse_ref_code  TEXT PRIMARY KEY,
    examination_ref_code    TEXT NOT NULL REFERENCES examinations(examination_ref_code) ON DELETE CASCADE,
    patient_ref_code        TEXT NOT NULL REFERENCES patients(patient_ref_code) ON DELETE CASCADE,
    date_of_examination     DATE,
    action_code             TEXT,
    action_name             TEXT,
    request                 TEXT,
    summary                 TEXT,
    image_links             JSONB NOT NULL DEFAULT '[]'::jsonb,
    raw_payload             JSONB NOT NULL DEFAULT '{}'::jsonb,
    content_sha256          TEXT,
    created_at              TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at              TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_image_reports_exam
    ON image_reports (examination_ref_code);

-- ============================================================================
-- Lab Panels
-- ============================================================================
CREATE TABLE IF NOT EXISTS lab_panels (
    test_ref_code           TEXT PRIMARY KEY,
    examination_ref_code    TEXT NOT NULL REFERENCES examinations(examination_ref_code) ON DELETE CASCADE,
    patient_ref_code        TEXT NOT NULL REFERENCES patients(patient_ref_code) ON DELETE CASCADE,
    test_code               TEXT,
    examination_code        TEXT,
    action_code             TEXT,
    action_name             TEXT,
    raw_payload             JSONB NOT NULL DEFAULT '{}'::jsonb,
    content_sha256          TEXT,
    created_at              TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at              TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_lab_panels_exam
    ON lab_panels (examination_ref_code);

-- ============================================================================
-- Lab Items (individual test results)
-- ============================================================================
CREATE TABLE IF NOT EXISTS lab_items (
    test_item_ref_code      TEXT PRIMARY KEY,
    test_ref_code           TEXT NOT NULL REFERENCES lab_panels(test_ref_code) ON DELETE CASCADE,
    examination_ref_code    TEXT NOT NULL REFERENCES examinations(examination_ref_code) ON DELETE CASCADE,
    patient_ref_code        TEXT NOT NULL REFERENCES patients(patient_ref_code) ON DELETE CASCADE,
    date_of_examination     DATE,
    action_code             TEXT,
    action_name             TEXT,
    canonical_name          TEXT,
    result_raw              TEXT,
    result_num              NUMERIC(12,4),
    result_text             TEXT,
    unit                    TEXT,
    normal_value_raw        TEXT,
    abnormal_flag           BOOLEAN,
    abnormal_direction      TEXT,
    abnormal_reason         TEXT,
    raw_payload             JSONB NOT NULL DEFAULT '{}'::jsonb,
    content_sha256          TEXT,
    created_at              TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at              TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_lab_items_test_ref
    ON lab_items (test_ref_code);

CREATE INDEX IF NOT EXISTS idx_lab_items_patient
    ON lab_items (patient_ref_code, date_of_examination DESC);

CREATE INDEX IF NOT EXISTS idx_lab_items_abnormal
    ON lab_items (patient_ref_code) WHERE abnormal_flag = true;

-- ============================================================================
-- Prescriptions
-- ============================================================================
CREATE TABLE IF NOT EXISTS prescriptions (
    drug_ref_code           TEXT PRIMARY KEY,
    examination_ref_code    TEXT NOT NULL REFERENCES examinations(examination_ref_code) ON DELETE CASCADE,
    patient_ref_code        TEXT NOT NULL REFERENCES patients(patient_ref_code) ON DELETE CASCADE,
    notes                   TEXT,
    raw_payload             JSONB NOT NULL DEFAULT '{}'::jsonb,
    content_sha256          TEXT,
    created_at              TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at              TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_prescriptions_exam
    ON prescriptions (examination_ref_code);

-- ============================================================================
-- Drug Items (individual medications)
-- ============================================================================
CREATE TABLE IF NOT EXISTS drug_items (
    drug_item_ref_code      TEXT PRIMARY KEY,
    drug_ref_code           TEXT NOT NULL REFERENCES prescriptions(drug_ref_code) ON DELETE CASCADE,
    examination_ref_code    TEXT NOT NULL REFERENCES examinations(examination_ref_code) ON DELETE CASCADE,
    patient_ref_code        TEXT NOT NULL REFERENCES patients(patient_ref_code) ON DELETE CASCADE,
    item_order              INTEGER,
    unit_code               TEXT,
    unit_name               TEXT,
    supplies_code           TEXT,
    supplies_name           TEXT,
    canonical_drug_name     TEXT,
    quantity_raw            TEXT,
    quantity_num            NUMERIC(12,4),
    uses                    TEXT,
    raw_payload             JSONB NOT NULL DEFAULT '{}'::jsonb,
    content_sha256          TEXT,
    created_at              TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at              TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_drug_items_drug_ref
    ON drug_items (drug_ref_code);

CREATE INDEX IF NOT EXISTS idx_drug_items_patient
    ON drug_items (patient_ref_code);

-- ============================================================================
-- Clinical Chunks (metadata for Qdrant points)
-- ============================================================================
CREATE TABLE IF NOT EXISTS clinical_chunks (
    chunk_ref_code          TEXT PRIMARY KEY,
    tenant_id               TEXT NOT NULL DEFAULT 'default',
    patient_ref_code        TEXT NOT NULL REFERENCES patients(patient_ref_code) ON DELETE CASCADE,
    examination_ref_code    TEXT,
    chunk_type              TEXT NOT NULL,
    source_ref_type         TEXT NOT NULL,
    source_ref_code         TEXT NOT NULL,
    parent_ref_code         TEXT,
    date                    DATE,
    is_abnormal             BOOLEAN NOT NULL DEFAULT false,
    text_for_embedding      TEXT NOT NULL,
    content_sha256          TEXT NOT NULL,
    qdrant_point_id         TEXT,
    created_at              TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at              TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_clinical_chunks_patient
    ON clinical_chunks (patient_ref_code);

CREATE INDEX IF NOT EXISTS idx_clinical_chunks_type
    ON clinical_chunks (chunk_type);

CREATE INDEX IF NOT EXISTS idx_clinical_chunks_qdrant
    ON clinical_chunks (qdrant_point_id);

-- ============================================================================
-- Memory: Profile (preferences, episodic, contextual)
-- ============================================================================
CREATE TABLE IF NOT EXISTS memory_profile (
    memory_profile_id       BIGSERIAL PRIMARY KEY,
    patient_ref_code        TEXT NOT NULL REFERENCES patients(patient_ref_code) ON DELETE CASCADE,
    memory_key              TEXT NOT NULL,
    memory_value            TEXT NOT NULL,
    source_message_ref      TEXT,
    confidence              NUMERIC(5,4) DEFAULT 1.0,
    is_active               BOOLEAN NOT NULL DEFAULT true,
    created_at              TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at              TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (patient_ref_code, memory_key)
);

CREATE INDEX IF NOT EXISTS idx_memory_profile_patient
    ON memory_profile (patient_ref_code, memory_key);

-- ============================================================================
-- Memory: Clinical (allergies, chronic conditions, family history)
-- ============================================================================
CREATE TABLE IF NOT EXISTS memory_clinical (
    memory_clinical_id      BIGSERIAL PRIMARY KEY,
    patient_ref_code        TEXT NOT NULL REFERENCES patients(patient_ref_code) ON DELETE CASCADE,
    memory_key              TEXT NOT NULL,
    memory_value            TEXT NOT NULL,
    source_message_ref      TEXT,
    confidence              NUMERIC(5,4) DEFAULT 1.0,
    is_active               BOOLEAN NOT NULL DEFAULT true,
    created_at              TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at              TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (patient_ref_code, memory_key)
);

CREATE INDEX IF NOT EXISTS idx_memory_clinical_patient
    ON memory_clinical (patient_ref_code, memory_key);

-- ============================================================================
-- Chat Sessions
-- ============================================================================
CREATE TABLE IF NOT EXISTS chat_sessions (
    session_ref_code        TEXT PRIMARY KEY,
    patient_ref_code        TEXT REFERENCES patients(patient_ref_code) ON DELETE CASCADE,
    created_at              TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- ============================================================================
-- Chat Messages
-- ============================================================================
CREATE TABLE IF NOT EXISTS chat_messages (
    message_ref_code        TEXT PRIMARY KEY,
    session_ref_code        TEXT NOT NULL REFERENCES chat_sessions(session_ref_code) ON DELETE CASCADE,
    patient_ref_code        TEXT,
    role                    TEXT NOT NULL,
    content                 TEXT NOT NULL,
    created_at              TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_chat_messages_session
    ON chat_messages (session_ref_code, created_at);

-- ============================================================================
-- Knowledge Registry (entity tracking for lazy enrichment)
-- ============================================================================
CREATE TABLE IF NOT EXISTS knowledge_registry (
    entity_key              TEXT PRIMARY KEY,
    entity_type             TEXT NOT NULL,
    canonical_name          TEXT NOT NULL,
    raw_name                TEXT,
    source                  TEXT,
    source_id               TEXT,
    status                  TEXT NOT NULL DEFAULT 'detected',
    fetched_at              TIMESTAMPTZ,
    neo4j_synced            BOOLEAN NOT NULL DEFAULT false,
    metadata                JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at              TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at              TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_knowledge_registry_type
    ON knowledge_registry (entity_type);

CREATE INDEX IF NOT EXISTS idx_knowledge_registry_status
    ON knowledge_registry (status);

-- ============================================================================
-- Entity Mentions (which patients have which entities)
-- ============================================================================
CREATE TABLE IF NOT EXISTS entity_mentions (
    mention_id              BIGSERIAL PRIMARY KEY,
    entity_key              TEXT NOT NULL REFERENCES knowledge_registry(entity_key) ON DELETE CASCADE,
    patient_ref_code        TEXT NOT NULL REFERENCES patients(patient_ref_code) ON DELETE CASCADE,
    examination_ref_code    TEXT,
    mention_context         TEXT,
    mention_type            TEXT,
    created_at              TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (entity_key, patient_ref_code, examination_ref_code)
);

CREATE INDEX IF NOT EXISTS idx_entity_mentions_entity
    ON entity_mentions (entity_key);

CREATE INDEX IF NOT EXISTS idx_entity_mentions_patient
    ON entity_mentions (patient_ref_code);
