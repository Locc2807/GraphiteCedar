// Neo4j constraints for Clinical Graph RAG.
// Run on system initialization.

CREATE CONSTRAINT patient_ref_code_unique IF NOT EXISTS
FOR (p:Patient) REQUIRE p.ref_code IS UNIQUE;

CREATE CONSTRAINT encounter_ref_code_unique IF NOT EXISTS
FOR (e:Encounter) REQUIRE e.ref_code IS UNIQUE;

CREATE CONSTRAINT doctor_ref_code_unique IF NOT EXISTS
FOR (d:Doctor) REQUIRE d.ref_code IS UNIQUE;

CREATE CONSTRAINT facility_code_unique IF NOT EXISTS
FOR (f:Facility) REQUIRE f.code IS UNIQUE;

CREATE CONSTRAINT lab_panel_ref_code_unique IF NOT EXISTS
FOR (p:LabPanel) REQUIRE p.ref_code IS UNIQUE;

CREATE CONSTRAINT lab_observation_ref_code_unique IF NOT EXISTS
FOR (o:LabObservation) REQUIRE o.ref_code IS UNIQUE;

CREATE CONSTRAINT lab_test_concept_name_unique IF NOT EXISTS
FOR (t:LabTestConcept) REQUIRE t.canonical_name IS UNIQUE;

CREATE CONSTRAINT imaging_study_ref_code_unique IF NOT EXISTS
FOR (i:ImagingStudy) REQUIRE i.ref_code IS UNIQUE;

CREATE CONSTRAINT imaging_finding_ref_code_unique IF NOT EXISTS
FOR (f:ImagingFinding) REQUIRE f.ref_code IS UNIQUE;

CREATE CONSTRAINT body_structure_name_unique IF NOT EXISTS
FOR (b:BodyStructure) REQUIRE b.name IS UNIQUE;

CREATE CONSTRAINT prescription_ref_code_unique IF NOT EXISTS
FOR (p:Prescription) REQUIRE p.ref_code IS UNIQUE;

CREATE CONSTRAINT medication_order_ref_code_unique IF NOT EXISTS
FOR (m:MedicationOrder) REQUIRE m.ref_code IS UNIQUE;

CREATE CONSTRAINT drug_concept_name_unique IF NOT EXISTS
FOR (d:DrugConcept) REQUIRE d.canonical_name IS UNIQUE;

CREATE CONSTRAINT diagnosis_mention_ref_code_unique IF NOT EXISTS
FOR (d:DiagnosisMention) REQUIRE d.ref_code IS UNIQUE;

CREATE CONSTRAINT condition_concept_name_unique IF NOT EXISTS
FOR (c:ConditionConcept) REQUIRE c.canonical_name IS UNIQUE;

CREATE CONSTRAINT fact_ref_code_unique IF NOT EXISTS
FOR (f:FactNode) REQUIRE f.ref_code IS UNIQUE;

CREATE INDEX encounter_patient_date IF NOT EXISTS
FOR (e:Encounter) ON (e.patient_ref_code, e.date);

CREATE INDEX lab_observation_patient_test_date IF NOT EXISTS
FOR (o:LabObservation) ON (o.patient_ref_code, o.canonical_name, o.date);

CREATE INDEX factnode_patient_status IF NOT EXISTS
FOR (f:FactNode) ON (f.patient_ref_code, f.status);
