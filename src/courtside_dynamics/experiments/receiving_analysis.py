"""Compare receiving-only control with the unchanged policy on matched seeds."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

from courtside_dynamics.experiments import pilot_analysis, serve_analysis

_Row = dict[str, Any]
_EXTRA: dict[str, Callable[[Mapping[str, Any]], bool]] = {
    "double_hit_a": lambda p: p["double_hit_a"],
    "second_return_a": lambda p: p["returns_a"] >= 2,
}


def _check_episode(name: str, episode: _Row) -> None:
    """Reconcile the action log and point counters with the full episode."""
    start = changes = confirmations = 0
    for point in episode["points"]:
        end = point["end_step"]
        changed = point.get("changed_steps")
        if (
            type(changed) is not int
            or not 0 <= changed <= end - start
            or (changed and (name != "receiving" or point["server"] != "B"))
        ):
            raise ValueError("invalid changed steps for arm or server")
        changes += changed
        start = end

        hits = point["legal_hits_a"]
        returns = point.get("returns_a")
        # Only the final legal shot may be unconfirmed at the end of a point.
        if (
            type(returns) is not int
            or not max(0, hits - 1) <= returns <= hits
            or (returns > 0) != point["first_return"]["landed_in"]
        ):
            raise ValueError("invalid point confirmations")
        confirmations += returns
        double = point.get("double_hit_a")
        if (
            type(double) is not bool
            or (point["termination"] == "double_hit")
            != (point["ender"] == "double_hit")
            or (double and (point["termination"] != "double_hit" or not hits))
        ):
            raise ValueError("invalid double hit attribution")

    if (
        type(episode.get("changed_steps")) is not int
        or episode["changed_steps"] != changes
    ):
        raise ValueError("changed steps disagree with episode counter")
    # analyze_policy also checks first landings + rally_returns_a against this total.
    if episode["valid_return_count_a"] != confirmations:
        raise ValueError("point confirmations disagree with episode counter")


def _arm(name: str, records: list[_Row], seed_start: int, draws: np.ndarray) -> _Row:
    result = serve_analysis.analyze_policy(
        name, records, seed_start=seed_start, draws=draws
    )
    for episode in records:
        _check_episode(name, episode)
    for role, server in serve_analysis.ROLES.items():
        points = [p for ep in records for p in ep["points"] if p["server"] == server]
        group = result[role]
        group["changed_steps"] = sum(p["changed_steps"] for p in points)
        group["modified_points"] = sum(p["changed_steps"] > 0 for p in points)
        group["confirmations"] = sum(p["returns_a"] for p in points)
        group["later_confirmations"] = (
            group["confirmations"] - group["landed_in"]["count"]
        )
        for key, metric in _EXTRA.items():
            count = sum(metric(p) for p in points)
            group[key] = {"count": count, "rate": count / len(points)}
    return result


def _per_episode(pairs: list[_Row], draws: np.ndarray) -> _Row:
    """Compare totals per fixed horizon, irrespective of the points played."""
    effects = {}
    for key in ("valid_return_count_a", "rally_returns_a"):
        before = np.array([pair["original"][key] for pair in pairs])
        after = np.array([pair["receiving"][key] for pair in pairs])
        delta = after - before
        effects[key] = {
            "original": float(before.mean()),
            "receiving": float(after.mean()),
            "difference": float(delta.mean()),
            "ci95": pilot_analysis.interval95(delta[draws].mean(axis=1)),
            "valid_draws": len(draws),
        }
    return effects


def compare(pairs: list[_Row], *, seed_start: int, episodes: int) -> _Row:
    """Estimate receiving minus original effects with whole episodes as pairs.

    The A-served opening point must match before any intervention is possible.
    Later points can diverge even when the controller is inactive on A serves.
    """
    if type(episodes) is not int or episodes < 1 or len(pairs) != episodes:
        raise ValueError(f"expected {episodes} paired episodes")
    if type(seed_start) is not int or seed_start < 0:
        raise ValueError("invalid starting seed")
    if any(pair.keys() != {"original", "receiving"} for pair in pairs):
        raise ValueError("expected original and receiving arms")
    draws = pilot_analysis.episode_draws(episodes)
    records = {name: [p[name] for p in pairs] for name in ("original", "receiving")}
    arms = {name: _arm(name, rows, seed_start, draws) for name, rows in records.items()}
    for pair in pairs[::2]:
        if pair["original"]["points"][0] != pair["receiving"]["points"][0]:
            raise ValueError("opening A serve changed before intervention")
    return {
        "arms": arms,
        "opening_serve_pairs": len(pairs[::2]),
        "differences": serve_analysis.paired_differences(
            records["original"],
            records["receiving"],
            arms["original"],
            arms["receiving"],
            extra_metrics=_EXTRA,
            draws=draws,
        ),
        "per_episode": _per_episode(pairs, draws),
    }
