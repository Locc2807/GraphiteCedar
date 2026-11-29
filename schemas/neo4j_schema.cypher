// ============================================================================
// Neo4j Schema for Healthcare Graph RAG
// Patient Graph + Medical Knowledge Graph
// ============================================================================

// ============================================================================
// Constraints - Patient Graph
// ============================================================================

CREATE CONSTRAINT patient_ref_code_unique IF NOT EXISTS
FOR (n:Patient)
REQUIRE n.patient_ref_code IS UNIQUE;

CREATE CONSTRAINT examination_ref_code_unique IF NOT EXISTS
FOR (n:Examination)
REQUIRE n.examination_ref_code IS UNIQUE;

CREATE CONSTRAINT imaging_report_ref_code_unique IF NOT EXISTS
FOR (n:ImagingReport)
REQUIRE n.image_analyse_ref_code IS UNIQUE;

CREATE CONSTRAINT lab_panel_ref_code_unique IF NOT EXISTS
FOR (n:LabPanel)
REQUIRE n.test_ref_code IS UNIQUE;

CREATE CONSTRAINT lab_result_ref_code_unique IF NOT EXISTS
FOR (n:LabResult)
REQUIRE n.test_item_ref_code IS UNIQUE;

CREATE CONSTRAINT prescription_ref_code_unique IF NOT EXISTS
FOR (n:Prescription)
REQUIRE n.drug_ref_code IS UNIQUE;

CREATE CONSTRAINT medication_ref_code_unique IF NOT EXISTS
FOR (n:Medication)
REQUIRE n.drug_item_ref_code IS UNIQUE;

// ============================================================================
// Constraints - Medical Knowledge Graph
// ============================================================================

CREATE CONSTRAINT drug_key_unique IF NOT EXISTS
FOR (n:Drug)
REQUIRE n.drug_key IS UNIQUE;

CREATE CONSTRAINT disease_key_unique IF NOT EXISTS
FOR (n:Disease)
REQUIRE n.disease_key IS UNIQUE;

CREATE CONSTRAINT symptom_key_unique IF NOT EXISTS
FOR (n:Symptom)
REQUIRE n.symptom_key IS UNIQUE;

CREATE CONSTRAINT lab_marker_key_unique IF NOT EXISTS
FOR (n:LabMarker)
REQUIRE n.lab_marker_key IS UNIQUE;

CREATE CONSTRAINT guideline_key_unique IF NOT EXISTS
FOR (n:Guideline)
REQUIRE n.guideline_key IS UNIQUE;

// ============================================================================
// Indexes
// ============================================================================

CREATE INDEX patient_ref_code_idx IF NOT EXISTS
FOR (n:Patient)
ON (n.patient_ref_code);

CREATE INDEX examination_date_idx IF NOT EXISTS
FOR (n:Examination)
ON (n.date_of_examination);

CREATE INDEX drug_name_idx IF NOT EXISTS
FOR (n:Drug)
ON (n.name);

CREATE INDEX disease_name_idx IF NOT EXISTS
FOR (n:Disease)
ON (n.name);

CREATE INDEX symptom_name_idx IF NOT EXISTS
FOR (n:Symptom)
ON (n.name);

CREATE INDEX lab_marker_name_idx IF NOT EXISTS
FOR (n:LabMarker)
ON (n.name);

// ============================================================================
// Patient Graph - Relationships
// ============================================================================

// (Patient)-[:HAS_EXAMINATION]->(Examination)
// (Examination)-[:HAS_IMAGING_REPORT]->(ImagingReport)
// (Examination)-[:HAS_LAB_PANEL]->(LabPanel)
// (LabPanel)-[:HAS_RESULT]->(LabResult)
// (Examination)-[:HAS_PRESCRIPTION]->(Prescription)
// (Prescription)-[:HAS_MEDICATION]->(Medication)
// (Examination)-[:NEXT_EXAMINATION]->(Examination)  // timeline

// ============================================================================
// Medical Knowledge Graph - Relationships
// ============================================================================

// (Drug)-[:TREATS]->(Disease)
// (Drug)-[:CONTRAINDICATED_FOR]->(Disease)
// (Drug)-[:INTERACTS_WITH]->(Drug)
// (Disease)-[:CAUSES]->(Symptom)
// (Disease)-[:HAS_LAB_MARKER]->(LabMarker)
// (Guideline)-[:RECOMMENDS]->(Drug)
// (Guideline)-[:RECOMMENDS]->(Disease)
// (Drug)-[:IS_A]->(Drug)        // hierarchy
// (Disease)-[:IS_A]->(Disease)  // hierarchy
// (Symptom)-[:IS_A]->(Symptom)  // hierarchy

// ============================================================================
// Cross-graph Links (Patient ↔ Knowledge)
// ============================================================================

// (Medication)-[:IS_DRUG]->(Drug)        // links patient med to knowledge
// (LabResult)-[:IS_MARKER]->(LabMarker)  // links patient lab to knowledge
// (Examination)-[:HAS_DIAGNOSIS]->(Disease) // links patient dx to knowledge
