"""Recount matched PaddleTennis serve and checkpoint comparisons from episodes."""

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
    start, last = FRESH[name]
    if last - start + 1 != pilot_analysis.EPISODES:
        raise ValueError("invalid fresh block size")
    return _analyze(name, episodes, start)


def _analyze(name: str, episodes: _Episodes, seed_start: int) -> dict[str, Any]:
    from courtside_dynamics.training.return_summary import summarize_returns

    job = pilot_analysis.analyze(name, episodes, seed_start=seed_start)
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


def _differences(
    baseline: _Episodes,
    variant: _Episodes,
    baseline_job: Mapping[str, Any],
    variant_job: Mapping[str, Any],
) -> dict[str, Any]:
    """Subtract pooled point rates on matched whole-episode draws.

    The arms share episode seeds but play different numbers of points. Each
    resample therefore has two denominators. Only draws with both positive
    contribute to the interval for a given role.
    """
    draws = pilot_analysis.episode_draws()
    pair = {}
    for role, server in _ROLES.items():
        before = _resample(baseline, server, draws)
        after = _resample(variant, server, draws)
        valid = (before[:, 0] > 0) & (after[:, 0] > 0)
        if not valid.any():
            raise ValueError(f"no paired draws with {role} points")
        differences = {}
        for col, key in enumerate(_METRICS, start=1):
            delta = (
                after[valid, col] / after[valid, 0]
                - before[valid, col] / before[valid, 0]
            )
            differences[key] = {
                "difference": variant_job[role][key]["rate"]
                - baseline_job[role][key]["rate"],
                "ci95": pilot_analysis.interval95(delta),
                "valid_draws": int(valid.sum()),
            }
        pair[role] = differences
    return pair


def compare_checkpoints(
    baseline: _Episodes, challenger: _Episodes, *, seed_start: int
) -> dict[str, Any]:
    """Compare first-shot landings and other rates for two selected policies.

    Under the ground rule, each first shot landing in bounds accounts for
    exactly one confirmation. Later confirmations count toward the rally
    metric. Check these against the independent episode counter before
    computing the returns-selected minus reward-selected differences.
    """
    jobs = {}
    for name, episodes in (("reward", baseline), ("returns", challenger)):
        job = _analyze(name, episodes, seed_start)
        total = 0
        for episode in episodes:
            points = episode["points"]
            first = sum(p["first_return"]["landed_in"] for p in points)
            later = episode["rally_returns_a"]
            confirmed = episode.get("valid_return_count_a")
            # Only the last hit on a point can remain unconfirmed. Of k
            # legal hits, at least k - 2 must be confirmed after the first.
            if (
                type(confirmed) is not int
                or confirmed != first + later
                or any(
                    p["legal_hits_a"] > 1 and not p["first_return"]["landed_in"]
                    for p in points
                )
                or later < sum(max(p["legal_hits_a"] - 2, 0) for p in points)
            ):
                raise ValueError(f"{name} first shots disagree with confirmed returns")
            total += confirmed
        job["episode_valid_return_count_a_ep_mean"] = total / len(episodes)
        jobs[name] = job
    return {
        **jobs,
        "differences": _differences(
            baseline, challenger, jobs["reward"], jobs["returns"]
        ),
    }


def compare(episodes: Mapping[str, _Episodes]) -> dict[str, Any]:
    """Compare registered straight-serve runs against their full-variation peers."""
    if set(episodes) != set(JOBS):
        raise ValueError("expected both arms for each registered pair")
    jobs = {name: analyze_job(name, episodes[name]) for name in JOBS}
    pairs = {}
    for i, (full, straight) in enumerate(PAIRS, start=1):
        if FRESH[full] != FRESH[straight]:
            raise ValueError("fresh episode blocks differ within a pair")
        pairs[str(i)] = {
            "full": full,
            "straight": straight,
            **_differences(
                episodes[full], episodes[straight], jobs[full], jobs[straight]
            ),
        }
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
