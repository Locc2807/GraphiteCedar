from __future__ import annotations

import re

from config.models import AbnormalResult
from .normalizer import parse_number


def _clean(value: object) -> str:
    return str(value or "").strip().upper()


def detect_abnormal(result: object, normal_value: object) -> AbnormalResult:
    raw_result = _clean(result)
    raw_normal = _clean(normal_value)
    if not raw_normal:
        return AbnormalResult(None, "unknown", "normal range missing")

    if "ÂM TÍNH" in raw_normal:
        is_positive = "DƯƠNG" in raw_result or "DUONG" in raw_result
        is_negative = "ÂM" in raw_result or "AM" in raw_result
        if is_positive:
            return AbnormalResult(
                True, "qualitative", "positive result differs from negative normal"
            )
        if is_negative:
            return AbnormalResult(False, None, None)

    value = parse_number(raw_result)
    if value is None:
        return AbnormalResult(None, "unknown", "result is not numeric")

    range_match = re.search(r"(-?\d+(?:\.\d+)?)\s*-\s*(-?\d+(?:\.\d+)?)", raw_normal)
    if range_match:
        low = float(range_match.group(1))
        high = float(range_match.group(2))
        if value < low:
            return AbnormalResult(True, "low", f"{value} below {low}")
        if value > high:
            return AbnormalResult(True, "high", f"{value} above {high}")
        return AbnormalResult(False, None, None)

    bound_match = re.search(r"(<=|≤|<|>=|≥|>)\s*(-?\d+(?:\.\d+)?)", raw_normal)
    if bound_match:
        op, threshold_text = bound_match.groups()
        threshold = float(threshold_text)
        if op in {">", ">=", "≥"}:
            if value < threshold or (op == ">" and value <= threshold):
                return AbnormalResult(
                    True, "low", f"{value} below required {op} {threshold}"
                )
            return AbnormalResult(False, None, None)
        if value > threshold or (op == "<" and value >= threshold):
            return AbnormalResult(
                True, "high", f"{value} above required {op} {threshold}"
            )
        return AbnormalResult(False, None, None)

    return AbnormalResult(None, "unknown", "normal range is unparseable")
