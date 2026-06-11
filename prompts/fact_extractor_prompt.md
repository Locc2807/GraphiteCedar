# Fact Extractor Prompt

Extract only durable patient-specific personalization facts from the conversation.

Return strict JSON:

```json
{
  "facts": [
    {
      "fact_type": "preference | lifestyle | adherence | goal | communication | constraint | symptom_context | care_plan_preference",
      "content": "...",
      "normalized_content": "...",
      "confidence": 0.0,
      "sensitivity": "normal | medical | high",
      "ttl_days": null,
      "evidence_quote": "short exact quote from user or conversation"
    }
  ],
  "rejected": [
    {
      "candidate": "...",
      "reason": "speculative | transient | not_patient_specific | unsafe_sensitive_inference | unsupported"
    }
  ]
}
```

Rules:

- Do not extract diagnoses.
- Do not infer sensitive attributes.
- Do not store one-off temporary statements.
- Do not store facts unless tied to the current patient.
- Prefer fewer, high-confidence facts.
