"""LLM output parsing utilities.

Provides ``parse_llm_json()`` — a standalone function that extracts a
JSON dictionary from raw LLM text, handling the same 3 fallback
strategies previously embedded in ``LLMClient.complete_json()``.

Example usage::

    result = parse_llm_json('{"answer": "hello"}')
    # -> {"answer": "hello"}

    result = parse_llm_json(
        'Let me think...\\n{"answer": "hello"}\\nHope this helps!'
    )
    # -> {"answer": "hello"}
"""

import json
import re
from typing import Any, Dict


def parse_llm_json(text: str) -> Dict[str, Any]:
    """Parse a JSON dictionary from raw LLM output text.

    Applies three fallback strategies in order:

    1. Direct ``json.loads()`` on the cleaned text
    2. Regex search for a JSON object containing known keys
    3. Depth-based bracket-balance extraction

    Args:
        text: Raw text from an LLM response, possibly containing
            markdown code fences, reasoning content, or surrounding
            prose.

    Returns:
        Parsed dictionary.

    Raises:
        ValueError: If none of the fallback strategies succeed.
    """
    # Strip markdown code fences if present
    stripped = text.strip()
    if stripped.startswith("```"):
        first_nl = stripped.find("\n")
        if first_nl != -1:
            stripped = stripped[first_nl + 1 :]
        closing = stripped.rfind("```")
        if closing != -1:
            stripped = stripped[:closing]
        stripped = stripped.strip()

    # Strategy 1: direct parse
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        pass

    # Strategy 2: extract first JSON object containing known keys
    # (handles models that output reasoning + JSON, or multiple JSON blocks)
    match = re.search(
        r'\{[^{}]*"'
        r"(?:user_intent|intent|query|retrieval_plan|answer|facts|is_safe)"
        r'"[^}]*\}',
        stripped,
        re.DOTALL,
    )
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass

    # Strategy 3: find any balanced JSON object via bracket depth
    depth = 0
    start_idx = -1
    for i, ch in enumerate(stripped):
        if ch == "{":
            if depth == 0:
                start_idx = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start_idx >= 0:
                try:
                    return json.loads(stripped[start_idx : i + 1])
                except json.JSONDecodeError:
                    start_idx = -1

    raise ValueError(f"LLM output does not contain valid JSON: {text[:500]}")
