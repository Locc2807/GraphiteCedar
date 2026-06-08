from __future__ import annotations


def _section(title: str, lines: list[str] | str) -> str:
    if isinstance(lines, str):
        body = lines
    else:
        body = "\n".join(f"- {line}" for line in lines) if lines else "- None"
    return f"{title}:\n{body}"


def synthesize_answer_sections(
    clinical_evidence: list[str],
    structured_measurements: list[str],
    personalization_memory: list[str],
    model_interpretation: str,
) -> str:
    return "\n\n".join(
        [
            _section("Clinical evidence", clinical_evidence),
            _section("Structured measurements", structured_measurements),
            _section(
                "Personalization memory, not clinical evidence", personalization_memory
            ),
            _section("Model interpretation", model_interpretation),
        ]
    )
