# Dynamic Memory: FactNode

## Purpose

`FactNode` personalizes answers. It does not replace clinical evidence.

## Fact types

Allowed `fact_type` values:

- `preference`
- `lifestyle`
- `adherence`
- `goal`
- `communication`
- `constraint`
- `symptom_context`
- `care_plan_preference`

## Extraction rules

Extract only facts that are:

1. Patient-specific.
2. Stable enough to be useful later.
3. Explicitly stated or strongly grounded in chat.
4. Useful for personalization.

Reject:

- speculative diagnoses
- personality judgments
- inferred sensitive facts
- one-off transient statements
- facts not tied to a patient

## FactCandidate JSON

```json
{
  "patient_ref_code": "DR...",
  "fact_type": "adherence",
  "content": "Bệnh nhân nói thường quên uống thuốc buổi tối.",
  "normalized_content": "often_forgets_evening_medication",
  "confidence": 0.86,
  "source_type": "chat_message",
  "source_ref_code": "MSG_...",
  "sensitivity": "medical",
  "ttl_days": null
}
```

## Query-time usage

Memory facts must be passed to the final prompt under a separate heading:

```text
Personalization memory, not clinical evidence:
- ...
```

The answer must not cite memory as clinical evidence.
