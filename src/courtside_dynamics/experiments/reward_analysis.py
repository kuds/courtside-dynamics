"""Recount first-shot payments, time preference and fixed-horizon exposure."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from math import fsum
from statistics import fmean

from courtside_dynamics.digests import PADDLE_TENNIS_REWARD_INFO_KEYS
from courtside_dynamics.experiments.reward_controls import CONTROLS
from courtside_dynamics.experiments.reward_ledger import check_close, check_equal
from courtside_dynamics.experiments.reward_probe import ROLES, Row

_TASK = ("rew_return", "rew_fault", "rew_unsafe")


def payments(row: Row, gamma: float) -> dict[str, float]:
    """Observed discounted sums from reset. No value bootstrap or GAE."""
    events = row["events"]
    if not 0 < gamma <= 1:
        raise ValueError("invalid PPO discount")
    prior = 0
    for event in events:
        if not prior < event["step"] <= row["steps"]:
            raise ValueError("invalid reward event ordering")
        prior = event["step"]
        if set(event["terms"]).difference(PADDLE_TENNIS_REWARD_INFO_KEYS):
            raise ValueError("unexpected reward component")
    totals = {}
    discounted = {}
    for key in PADDLE_TENNIS_REWARD_INFO_KEYS:
        totals[key] = fsum(event["terms"].get(key, 0.0) for event in events)
        discounted[key] = fsum(
            gamma ** (event["step"] - 1) * event["terms"].get(key, 0.0)
            for event in events
        )
    points = row["points"]
    a = sum(p["a"] for p in points)
    b = sum(p["b"] for p in points)
    faults = sum(p["end"] != "partial" for p in points)
    check_equal(totals["rew_return"], a + b, "return credits")
    check_equal(totals["rew_fault"], -faults, "point costs")
    check_equal(totals["rew_unsafe"], 0.0, "unsafe reward")
    check_close(row["task"], a + b - faults, "task reward")
    check_close(row["training"], fsum(totals.values()), "training reward")
    return {
        **totals,
        "steps": row["steps"],
        "credit_a": a,
        "credit_b": b,
        "task": row["task"],
        "training": row["training"],
        "discounted_task": fsum(discounted[k] for k in _TASK),
        "discounted_training": fsum(discounted.values()),
        "discounted_contact_net": discounted["rew_shaping"]
        + discounted["rew_shaping_clawback"],
        "discounted_reach_net": discounted["rew_reach"]
        + discounted["rew_reach_clawback"],
    }


def _means(rows: Sequence[dict[str, float]]) -> dict[str, float]:
    return {key: fmean(row[key] for row in rows) for key in rows[0]}


def outcome(row: Row) -> str:
    """Classify the realized outcome, including opponent misses before A acts."""
    (point,) = row["points"]
    if point["a"]:
        return "return_in"
    if point["hits"] and point["end"] == "OUT_OF_BOUNDS":
        return "legal_out"
    if point["end"] == "VOLLEY_RETURN" and any(e.get("contact") for e in row["events"]):
        return "early_volley"
    if point["end"] == "SECOND_BOUNCE" and (row["server"] == "B" or point["b"]):
        return "wait"
    return point["end"]


def first_shots(feeds: list[Row], gamma: float) -> Row:
    """Keep every trial and identify the same-feed subset with all four outcomes."""
    groups: dict[str, list[dict[str, float]]] = {name: [] for name in CONTROLS}
    outcomes: dict[str, Counter[str]] = {name: Counter() for name in CONTROLS}
    paired = []
    cutoffs = []
    for i, feed in enumerate(feeds):
        trials = feed["trials"]
        realized = {name: outcome(trials[name]) for name in CONTROLS}
        for name in CONTROLS:
            outcomes[name][realized[name]] += 1
            groups[name].append(payments(trials[name], gamma))
        if all(realized[name] == name for name in CONTROLS):
            paired.append(i)
        if realized["wait"] == "wait" and realized["legal_out"] == "legal_out":
            cutoff = feed["cutoff"]
            clock = trials["wait"]["steps"]
            hard = trials["legal_out"]
            check_equal(cutoff["steps"], min(clock, hard["steps"]), "clock length")
            check_equal(
                cutoff["motion_sha256"],
                hard["prefix_sha256"] or hard["motion_sha256"],
                "matched prefix",
            )
            short = payments(cutoff, gamma)
            delta = short["task"] - hard["task"]
            check_equal(
                delta, float(cutoff["points"][0]["end"] == "partial"), "deferred fault"
            )
            cutoffs.append(
                {
                    "task_delta": delta,
                    "training_delta": short["training"] - hard["training"],
                    "contact_net": short["rew_shaping"] + short["rew_shaping_clawback"],
                    "reach_net": short["rew_reach"] + short["rew_reach_clawback"],
                }
            )
    if not paired or not cutoffs:
        raise ValueError("no matched controls or cutoff comparisons")
    return {
        "feeds": len(feeds),
        "outcomes": {k: dict(counts) for k, counts in outcomes.items()},
        "all": {k: _means(group) for k, group in groups.items()},
        "matched_seeds": [feeds[i]["trials"]["wait"]["seed"] for i in paired],
        "matched": {
            k: _means([group[i] for i in paired]) for k, group in groups.items()
        },
        "hard_beats_wait": {
            k: sum(
                groups["legal_out"][i][k] > groups["wait"][i][k] + 1e-10 for i in paired
            )
            for k in ("task", "training", "discounted_task", "discounted_training")
        },
        "in_beats_out": {
            k: sum(
                groups["return_in"][i][k] > groups["legal_out"][i][k] + 1e-10
                for i in paired
            )
            for k in ("task", "training", "discounted_task", "discounted_training")
        },
        "cutoff": {
            "comparisons": len(cutoffs),
            "deferred_faults": int(sum(x["task_delta"] for x in cutoffs)),
            "mean": _means(cutoffs),
        },
    }


def fixed_horizon(episodes: list[Row], gamma: float) -> Row:
    """Split by actual point server, including mid-episode relaunches."""
    means = _means([payments(ep, gamma) for ep in episodes])
    roles = {}
    for server, role in ROLES.items():
        points = [
            p for ep in episodes for p in ep["points"] if p["server"] == server.name
        ]
        a, b = (sum(p[side] for p in points) for side in ("a", "b"))
        faults = sum(p["end"] != "partial" for p in points)
        terms: Counter[str] = Counter()
        for ep in episodes:
            for event in ep["events"]:
                if event["server"] == server.name:
                    terms.update(event["terms"])
        check_equal(terms["rew_return"], a + b, "role return credit")
        check_equal(terms["rew_fault"], -faults, "role point costs")
        roles[role] = {
            "points": len(points),
            "partial": len(points) - faults,
            "hits": sum(p["hits"] for p in points),
            "credit_a": a,
            "credit_b": b,
            "faults": faults,
            "task": a + b - faults,
            "training": fsum(terms.values()),
        }
    for key in ("task", "training"):
        check_close(
            fsum(r[key] for r in roles.values()), len(episodes) * means[key], key
        )
    return {"episodes": len(episodes), "means": means, "totals_by_role": roles}
