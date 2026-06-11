# Safety and Memory Reference

## Memory purpose

FactNode memory personalizes responses. It is not clinical evidence.

## Store only explicit, useful, durable facts

Allowed examples:

- Patient often forgets evening medication.
- Patient prefers short checklist advice.
- Patient is trying to avoid alcohol.
- Patient wants food suggestions that are easy to prepare.

Rejected examples:

- Patient is non-compliant.
- Patient likely has depression.
- Patient has a new diagnosis not in clinical evidence.
- Any sensitive inference not explicitly stated.

## Prompt separation

Final answer prompts must separate:

- Clinical evidence
- Structured measurements
- Personalization memory
- Model interpretation

## FactNode lifecycle

Facts must support:

- active/inactive/superseded status
- confidence
- source message ref
- last seen timestamp
- optional TTL
