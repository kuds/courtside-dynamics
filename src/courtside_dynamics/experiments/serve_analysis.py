"""Recount the matched PaddleTennis serve comparison from saved episodes."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from courtside_dynamics.experiments import pilot_analysis
from courtside_dynamics.seed_ledger import SERVE_FRESH_BLOCKS

PAIRS = (("full-1", "straight-1"), ("full-2", "straight-2"))
JOBS = tuple(name for pair in PAIRS for name in pair)
FRESH = {
    name: block
    for pair, block in zip(PAIRS, SERVE_FRESH_BLOCKS, strict=True)
    for name in pair
}

_ROLES = {"receiving": "B", "serving": "A"}
_METRICS = ("k1", "contact", "crossed", "landed_in", "k2")
_Episodes = Sequence[Mapping[str, Any]]


def analyze_job(name: str, episodes: _Episodes) -> dict[str, Any]:
    """Verify the fresh block, including first-shot evidence on partial points."""
    from courtside_dynamics.training.return_summary import summarize_returns

    start, last = FRESH[name]
    if last - start + 1 != pilot_analysis.EPISODES:
        raise ValueError("invalid fresh block size")
    job = pilot_analysis.analyze(name, episodes, seed_start=start)
    first = summarize_returns(episodes)
    if first is None:
        raise ValueError("missing first-return evidence")
    job["first_returns"] = first
    for role in _ROLES:
        for key in ("contact", "crossed", "landed_in"):
            count = first[role][key]
            job[role][key] = {"count": count, "rate": count / job[role]["points"]}
    return job


def _resample(episodes: _Episodes, server: str, draws: np.ndarray) -> np.ndarray:
    """One denominator and five numerators per episode, in _METRICS order."""
    counts = np.zeros((len(episodes), 1 + len(_METRICS)), dtype=np.int64)
    for i, episode in enumerate(episodes):
        for point in episode["points"]:
            if point["server"] != server:
                continue
            shot = point["first_return"]
            counts[i] += (
                1,
                shot["legal_hit"],
                shot["contact"],
                shot["crossed"],
                shot["landed_in"],
                point["legal_hits_a"] >= 2,
            )
    return counts[draws].sum(axis=1)


def compare(episodes: Mapping[str, _Episodes]) -> dict[str, Any]:
    """Compare pooled point rates on the original and resampled episode pairs.

    The arms share episode seeds but play different numbers of points. Each
    resample therefore has two denominators. Only draws with both positive
    contribute to the interval for a given role.
    """
    if set(episodes) != set(JOBS):
        raise ValueError("expected both arms for each registered pair")
    jobs = {name: analyze_job(name, episodes[name]) for name in JOBS}
    draws = pilot_analysis.episode_draws()
    pairs = {}
    for i, (full, straight) in enumerate(PAIRS, start=1):
        if FRESH[full] != FRESH[straight]:
            raise ValueError("fresh episode blocks differ within a pair")
        pair: dict[str, Any] = {"full": full, "straight": straight}
        for role, server in _ROLES.items():
            baseline = _resample(episodes[full], server, draws)
            variant = _resample(episodes[straight], server, draws)
            valid = (baseline[:, 0] > 0) & (variant[:, 0] > 0)
            if not valid.any():
                raise ValueError(f"no paired draws with {role} points")
            differences = {}
            for col, key in enumerate(_METRICS, start=1):
                delta = (
                    variant[valid, col] / variant[valid, 0]
                    - baseline[valid, col] / baseline[valid, 0]
                )
                differences[key] = {
                    "difference": jobs[straight][role][key]["rate"]
                    - jobs[full][role][key]["rate"],
                    "ci95": pilot_analysis.interval95(delta),
                    "valid_draws": int(valid.sum()),
                }
            pair[role] = differences
        pairs[str(i)] = pair
    return {"jobs": jobs, "pairs": pairs}


def summary(data: Mapping[str, Any]) -> str:
    """Render the comparison without pooling different training seeds."""
    lines = [
        "## Fresh evaluation on full-variation serves",
        "",
        "The primary measure is the share of B-served points with a legal A hit (k=1). "
        "Each rate includes all points in its row, even unfinished points. "
        "Contact includes illegal touches. Crossing and landing refer to the first "
        "legal A shot. A second legal A hit on the same point counts toward k=2.",
        "",
        "| Job | A role | Points | Partial | k=1 | Contact | Crossed | Landed in | k=2 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in JOBS:
        for role in _ROLES:
            row = data["jobs"][name][role]
            fractions = " | ".join(
                f"{row[k]['count']} ({row[k]['rate']:.1%})" for k in _METRICS
            )
            lines.append(
                f"| {name} | {role} | {row['points']} | {row['partial_points']} | {fractions} |"
            )
    lines.extend(
        (
            "",
            "## Paired differences in percentage points",
            "",
            "Each difference is the 0° arm's rate minus the 4° arm's rate for "
            "the same training seed. Both arms faced 4° lateral angle noise "
            "in evaluation. Brackets "
            "show 95% intervals from resampling whole matched episodes. These "
            "intervals describe uncertainty within each pair. Two training seeds "
            "cannot establish superiority across training runs.",
            "",
            "| Pair | A role | Valid draws | k=1 | Contact | Crossed | Landed in | k=2 |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        )
    )
    for index, pair in data["pairs"].items():
        for role in _ROLES:
            row = pair[role]
            cells = []
            for key in _METRICS:
                lo, hi = row[key]["ci95"]
                cells.append(
                    f"{100 * row[key]['difference']:+.1f} [{100 * lo:.1f}, {100 * hi:.1f}]"
                )
            lines.append(
                f"| {index} | {role} | {row['k1']['valid_draws']} | {' | '.join(cells)} |"
            )
    return "\n".join(lines) + "\n"
