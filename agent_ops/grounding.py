from __future__ import annotations

import re
from typing import Any

from agent_ops.constants import GROUNDING_FLOAT_TOLERANCE, GROUNDING_TRIVIAL_NUMBERS

_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_-])\$?-?\d+(?:,\d{3})*(?:\.\d+)?%?")


def _collect_evidence_numbers(obj: Any, out: set[float]) -> None:
    if isinstance(obj, bool) or obj is None:
        return
    if isinstance(obj, (int, float)):
        val = float(obj)
        out.add(round(val, 4))
        out.add(round(val, 2))
        out.add(round(val, 1))
        out.add(round(val * 100.0, 2))
        out.add(round(val * 100.0, 1))
        return
    if isinstance(obj, str):
        for match in _NUMBER_RE.findall(obj):
            parsed = _parse_num(match)
            if parsed is not None:
                out.add(round(parsed, 4))
                out.add(round(parsed, 2))
                out.add(round(parsed, 1))
        return
    if isinstance(obj, list):
        for item in obj:
            _collect_evidence_numbers(item, out)
        return
    if isinstance(obj, dict):
        for value in obj.values():
            _collect_evidence_numbers(value, out)


def _parse_num(token: str) -> float | None:
    cleaned = token.replace("$", "").replace(",", "").replace("%", "").strip()
    try:
        return float(cleaned)
    except ValueError:
        return None


def _matches_evidence(val: float, evidence_nums: set[float]) -> bool:
    abs_val = abs(val)
    candidates = {round(val, 4), round(val, 2), round(val, 1), round(abs_val, 2), round(abs_val, 1)}
    if any(c in evidence_nums for c in candidates):
        return True
    # Allow slight rounding drift (e.g. 21.4% vs 21.43%) against nearby evidence values.
    return any(
        abs(ev - val) <= GROUNDING_FLOAT_TOLERANCE or abs(ev - abs_val) <= GROUNDING_FLOAT_TOLERANCE
        for ev in evidence_nums
    )


def verify_report_grounding(
    texts: list[str],
    evidence_entries: list[dict[str, Any]],
    extra_verified_objects: list[Any] | None = None,
) -> dict[str, Any]:
    """Deterministically verify that numeric claims appear in tool/SQL evidence."""
    evidence_nums: set[float] = set()
    for entry in evidence_entries:
        _collect_evidence_numbers(entry.get("data"), evidence_nums)
    for obj in extra_verified_objects or []:
        _collect_evidence_numbers(obj, evidence_nums)

    checked: list[float] = []
    unmatched: list[float] = []
    for text in texts:
        for token in _NUMBER_RE.findall(text):
            parsed = _parse_num(token)
            if parsed is None:
                continue
            checked.append(parsed)
            if parsed in GROUNDING_TRIVIAL_NUMBERS or _matches_evidence(parsed, evidence_nums):
                continue
            unmatched.append(parsed)

    return {
        "grounded": len(unmatched) == 0 and len(evidence_entries) > 0,
        "evidence_records": len(evidence_entries),
        "checked_count": len(checked),
        "unmatched_numbers": unmatched,
    }
