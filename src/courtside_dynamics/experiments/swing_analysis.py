"""Paired first-shot effects on the unmodified policy's point opportunities."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from statistics import median
from typing import Any

from courtside_dynamics.envs._paddle_court import PADDLE_COURT
from courtside_dynamics.experiments import pilot_analysis, serve_analysis
from courtside_dynamics.training.return_summary import summarize_returns

_Row = Mapping[str, Any]
_Groups = Sequence[Sequence[_Row]]


def _summary(groups: _Groups) -> dict[str, Any]:
    totals = summarize_returns([{"points": points} for points in groups])
    if totals is None:
        raise ValueError("missing first-return evidence")
    for role, server in serve_analysis.ROLES.items():
        row = totals[role]
        n = row["points"]
        if not n:
            raise ValueError(f"no {role} opportunities")
        row["k1"] = row.pop("legal_hit")
        row["k2"] = sum(
            p["legal_hits_a"] >= 2 for ep in groups for p in ep if p["server"] == server
        )
        for metric in serve_analysis.METRICS:
            count = row[metric]
            row[metric] = {"count": count, "rate": count / n}
    return totals


def _long(shot: _Row) -> bool:
    depth = shot["landing_x_m"]
    return depth is not None and depth > PADDLE_COURT.half_length


def _matched(pairs: list[tuple[_Row, _Row]]) -> dict[str, Any]:
    # Subtract speeds within each retained hit before taking the median.
    # Each arm's marginal speed also includes gained or lost opportunities.
    delta = [
        after["paddle_forward_m_s"] - before["paddle_forward_m_s"]
        for before, after in pairs
        if before["legal_hit"] and after["legal_hit"]
    ]
    replays = [after for before, after in pairs if _long(before)]
    outcomes = Counter(shot["outcome"] for shot in replays)
    return {
        "retained": len(delta),
        "lost": sum(a["legal_hit"] and not b["legal_hit"] for a, b in pairs),
        "gained": sum(b["legal_hit"] and not a["legal_hit"] for a, b in pairs),
        "speed_delta_m_s": {
            "samples": len(delta),
            "median": median(delta) if delta else None,
        },
        "original_long": {
            "count": len(replays),
            "outcomes": dict(outcomes),
            "converted_in": outcomes["in"],
            "lost_hit": outcomes["no_hit"],
            "still_long": sum(_long(shot) for shot in replays),
        },
    }


def paired_effects(baseline: _Groups, variant: _Groups) -> dict[str, Any]:
    """Recount matched point replays, clustering draws by original episode.

    Each replay inherits its own baseline prefix. End steps and partial flags
    can therefore change independently within the same episode group.
    """
    if len(baseline) != pilot_analysis.EPISODES or len(variant) != len(baseline):
        raise ValueError("expected 30 paired diagnostic episodes")
    pairs: dict[str, list[tuple[_Row, _Row]]] = {"A": [], "B": []}
    for i, (original, replays) in enumerate(zip(baseline, variant, strict=True)):
        if not original or len(original) != len(replays):
            raise ValueError(f"unmatched points in episode {i}")
        for j, (before, after) in enumerate(zip(original, replays, strict=True)):
            server = "AB"[(i + j) % 2]
            for point in (before, after):
                hits = point["legal_hits_a"]
                shot = point.get("first_return")
                if (
                    point["server"] != server
                    or point["termination"] in ("nonfinite_state", "unsafe_physics")
                    or type(point["partial"]) is not bool
                    or point["partial"] != (point["ender"] == "cap")
                    or type(hits) is not int
                    or hits < 0
                    or shot is None
                    or (hits > 0) != (shot["paddle_forward_m_s"] is not None)
                    or (hits > 1 and not shot["landed_in"])
                ):
                    raise ValueError(f"invalid replay at episode {i}, point {j}")
            a, b = before["first_return"], after["first_return"]
            if a["bounce_gap_xy_m"] != b["bounce_gap_xy_m"]:
                raise ValueError(f"approach changed at episode {i}, point {j}")
            pairs[server].append((a, b))

    base, modified = _summary(baseline), _summary(variant)
    return {
        "baseline": base,
        "variant": modified,
        "differences": serve_analysis.paired_differences(
            [{"points": points} for points in baseline],
            [{"points": points} for points in variant],
            base,
            modified,
        ),
        "matched": {
            role: _matched(pairs[server])
            for role, server in serve_analysis.ROLES.items()
        },
    }
