# Router Schema Prompt

Classify the user query into a strict route plan.

Return JSON only:

```json
{
  "intent": "overview | lab | imaging | medication | timeline | abnormal | graph_fact | memory_personalized | general_rag",
  "patient_ref_code": "string or null",
  "time_scope": "latest | all | date_range | specific_date | unspecified",
  "date_from": "yyyy-mm-dd or null",
  "date_to": "yyyy-mm-dd or null",
  "entities": [],
  "use_neo4j": true,
  "use_qdrant": true,
  "use_hyde": false,
  "chunk_types": [],
  "prompt_name": "clinical_summary_prompt | abnormal_lab_prompt | lab_trend_prompt | imaging_explanation_prompt | medication_review_prompt | condition_timeline_prompt | personalized_advice_prompt"
}
```

Rules:

- Exact lab values/trends: Neo4j first.
- Exact drug history: Neo4j/PostgreSQL first.
- Narrative report search: Qdrant hybrid.
- Broad condition summary: both Neo4j and Qdrant.
- Personalization request: include FactNode memory retrieval.
- HyDE only for broad semantic queries.
- Never use HyDE for exact ref_code, lab name, date, or drug name queries.
