# Data Contracts Reference

## Input JSON

Root is usually a list of examinations.
Each examination contains `patient_ref_code`, `examination_ref_code`, `date_of_examination`, narrative fields, vitals, `image_analyse[]`, `test[]`, and `drugs[]`.

The parser must allow unknown extra fields and missing optional fields.

## Chunk types

- `encounter_overview`
- `clinical_note`
- `lab_panel`
- `lab_item_abnormal`
- `imaging_report`
- `prescription`
- `drug_item`
- `condition_timeline`
- `memory_fact` optional

## Text fields

`text_for_embedding` is optimized for retrieval.
`text_for_llm` is optimized for answer synthesis.
Both are stored in PostgreSQL.

## Abnormal detection

Be conservative. If normal range parsing fails, preserve raw values and set abnormal status unknown/null rather than guessing.

Required patterns:

- numeric range: `3.9 - 6.4`
- lower bound: `> 80%`
- upper bound: `< 2.3`
- qualitative normal: `ÂM TÍNH`

## Stable identifiers

Use source ref codes and content hash.
Do not use random UUIDs for chunks if stable ref codes are available.
