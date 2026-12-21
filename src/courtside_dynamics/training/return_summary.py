"""Summarize the first A shot from point records, including unfinished points."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from math import isfinite
from statistics import median
from typing import Any

_FLAGS = ("contact", "legal_hit", "crossed", "landed_in")
_FIELDS = (
    "bounce_gap_xy_m",
    "closest_gap_m",
    "bounce_to_hit_ms",
    "face_elevation_deg",
    "approach_angle_deg",
    "paddle_forward_m_s",
    "landing_x_m",
    "landing_y_m",
)


def _distribution(rows: Iterable[Mapping[str, Any]], field: str) -> dict[str, Any]:
    values = [r[field] for r in rows if r[field] is not None]
    if not all(type(v) in (int, float) and isfinite(v) for v in values):
        raise ValueError(f"invalid first-return measurement {field}")
    return {"samples": len(values), "median": median(values) if values else None}


def summarize_returns(episodes: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    """Use all points as the denominator, even if the serve never arrived.

    Older traces and synthetic campaign fixtures lack geometry. An absent
    measurement must not turn into a zero, or a timeout into a definite miss.
    """
    points = [p for ep in episodes for p in ep["points"]]
    if not any(p.get("first_return") is not None for p in points):
        return None
    for point in points:
        row = point.get("first_return")
        if row is None or point["server"] not in ("A", "B"):
            raise ValueError("incomplete first-return evidence")
        if (
            any(type(row[key]) is not bool for key in _FLAGS)
            or row["legal_hit"] != (point["legal_hits_a"] > 0)
            or row["legal_hit"] != (row["outcome"] != "no_hit")
            or row["landed_in"] != (row["outcome"] == "in")
            or (row["outcome"] == "open" and not point["partial"])
            or (row["landed_in"] and not row["crossed"])
            or (row["crossed"] and not row["legal_hit"])
            or (row["legal_hit"] and not row["contact"])
        ):
            raise ValueError("inconsistent first-return evidence")

    result: dict[str, Any] = {}
    for role, server in (("receiving", "B"), ("serving", "A")):
        group = [p for p in points if p["server"] == server]
        rows = [p["first_return"] for p in group]
        misses = [
            p["first_return"]
            for p in group
            if not p["partial"]
            and p["ender"] == "policy_never_reached"
            and p["legal_hits_a"] == 0
        ]
        result[role] = {
            "points": len(rows),
            "partial_points": sum(p["partial"] for p in group),
            **{key: sum(r[key] for r in rows) for key in _FLAGS},
            "outcomes": dict(Counter(r["outcome"] for r in rows)),
            "measurements": {key: _distribution(rows, key) for key in _FIELDS},
            "miss_closest_gap_m": _distribution(misses, "closest_gap_m"),
        }
    return result


def format_returns(summary: Mapping[str, Any]) -> list[str]:
    """Render the same point totals and conditional medians as the JSON report."""
    lines = ["First A return · counts include unfinished points"]
    for role, group in summary.items():
        n = group["points"]
        if not n:
            continue
        lines.append(
            f"  {role} · {n} points ({group['partial_points']} partial) · "
            f"{group['contact']} contacts · {group['legal_hit']} legal · "
            f"{group['crossed']} crossed · {group['landed_in']} landed in"
        )
        measures = group["measurements"]
        for label, stat, unit in (
            ("gap at bounce", measures["bounce_gap_xy_m"], "m"),
            ("closest gap on second-bounce misses", group["miss_closest_gap_m"], "m"),
            ("bounce to hit", measures["bounce_to_hit_ms"], "ms"),
            ("face elevation", measures["face_elevation_deg"], "°"),
            ("approach angle", measures["approach_angle_deg"], "°"),
            ("forward paddle speed", measures["paddle_forward_m_s"], "m/s"),
        ):
            if stat["samples"]:
                lines.append(
                    f"    {label} · median {stat['median']:.3f} {unit} "
                    f"({stat['samples']} samples)"
                )
    return lines
