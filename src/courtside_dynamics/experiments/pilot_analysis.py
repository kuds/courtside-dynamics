"""Registered PaddleTennis PPO analysis. Replay only, without rolling episodes."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from courtside_dynamics.seed_ledger import PPO_FRESH_BLOCKS

BENCHMARK = "benchmark"
PILOT = ("pilot-1", "pilot-2", "pilot-3")
REPLICATION = ("replication-1", "replication-2", "replication-3")
JOBS = (BENCHMARK, *PILOT, *REPLICATION)
FRESH = dict(zip((*PILOT, *REPLICATION), PPO_FRESH_BLOCKS, strict=True))
EPISODES = 30
HORIZON = 1_500
EVAL_FREQ = 32_768
BUDGET = 120 * 8 * 1_024
BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SEED = 732
PILOT_BAR = 0.5
REPLICATION_BAR = 0.1


def interval95(samples: np.ndarray) -> list[float]:
    return np.quantile(samples, [0.025, 0.975]).tolist()


def episode_draws(episodes: int | None = None) -> np.ndarray:
    """Use identical episode indices for each arm of a matched comparison."""
    size = EPISODES if episodes is None else episodes
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    return rng.integers(size, size=(BOOTSTRAP_DRAWS, size))


def analyze(
    name: str,
    episodes: Sequence[Mapping[str, Any]],
    *,
    seed_start: int | None = None,
    draws: np.ndarray | None = None,
) -> dict[str, Any]:
    """Pool points for rates, then resample whole episodes for uncertainty.

    Episode totals are the unit of the bootstrap. For each replicate, sum the
    hit and point counts across all sampled episodes before taking their ratio.
    """
    if seed_start is None:
        seed_start = FRESH[name][0]
    size = EPISODES if draws is None else draws.shape[1]
    if len(episodes) != size:
        raise ValueError(f"expected {size} fresh episodes")
    # Columns hold points, partial points, k=1 and k=2. Server A is serving.
    counts = np.zeros((size, 2, 4), dtype=np.int64)
    headline = np.zeros(size, dtype=np.float64)
    for i, ep in enumerate(episodes):
        if type(ep["seed"]) is not int or ep["seed"] != seed_start + i:
            raise ValueError("unexpected fresh episode seed or order")
        if (
            ep["stop_reason"] != "timeout"
            or type(ep["steps"]) is not int
            or ep["steps"] != HORIZON
        ):
            raise ValueError("unsafe or short episode")
        end = possible_returns = 0
        for j, point in enumerate(ep["points"]):
            if point["server"] != "AB"[(i + j) % 2]:
                raise ValueError("unexpected serve schedule")
            if point["termination"] in ("nonfinite_state", "unsafe_physics"):
                raise ValueError("unsafe point")
            if (
                type(point["end_step"]) is not int
                or not end < point["end_step"] <= HORIZON
            ):
                raise ValueError("invalid point boundary")
            end = point["end_step"]
            partial = point["partial"]
            if (
                type(partial) is not bool
                or partial != (point["ender"] == "cap")
                or (partial and end != HORIZON)
            ):
                raise ValueError("invalid partial point")
            k = point["legal_hits_a"]
            if type(k) is not int or k < 0:
                raise ValueError("invalid legal hit count")
            counts[i, (i + j) % 2] += (1, partial, k >= 1, k >= 2)
            possible_returns += max(k - 1, 0)
        if end != HORIZON:
            raise ValueError("incomplete episode")
        conversions = ep["rally_returns_a"]
        if type(conversions) is not int or not 0 <= conversions <= possible_returns:
            raise ValueError("invalid episode headline")
        headline[i] = conversions

    if draws is None:
        draws = episode_draws()
    pooled = counts.sum(axis=0)
    bootstrap = counts[draws].sum(axis=1)
    result: dict[str, Any] = {
        "episodes": size,
        "episode_rally_returns_a_ep_mean": float(headline.mean()),
        "headline_ci95": interval95(headline[draws].mean(axis=1)),
        "success_rate": float((headline >= 1).mean()),
    }
    for side, role in enumerate(("serving", "receiving")):
        total, partials, first, second = pooled[side].tolist()
        if not total:
            raise ValueError(f"no {role} points")
        split = {"points": total, "partial_points": partials}
        for k, hits in enumerate((first, second), start=1):
            valid = bootstrap[:, side, 0] > 0
            distribution = bootstrap[valid, side, k + 1] / bootstrap[valid, side, 0]
            split[f"k{k}"] = {
                "count": hits,
                "rate": hits / total,
                "ci95": interval95(distribution),
                "valid_draws": int(valid.sum()),
            }
        result[role] = split
    return result


def check_diagnosis(
    diagnosis: Mapping[str, Any], analysis: Mapping[str, Any], block: tuple[int, int]
) -> None:
    """Reconcile the saved diagnosis with the independent point recount."""
    if (
        diagnosis["mode"] != "continuous"
        or diagnosis["points_per_episode"] is not None
        or diagnosis["episodes"] != EPISODES
        or diagnosis["episode_len"] != HORIZON
        or diagnosis["seed_start"] != block[0]
        or diagnosis["seed_stop"] != block[1] + 1
        or diagnosis["metrics"]["unsafe_terminations"]
    ):
        raise ValueError("fresh report disagrees with the evaluation task")
    if (
        "first_returns" in analysis
        and analysis["first_returns"] != diagnosis["first_returns"]
    ):
        raise ValueError("first-return summary disagrees with point records")
    metrics = diagnosis["metrics"]
    for side in ("receiving", "serving"):
        split = analysis[side]
        if (
            split["points"] != metrics[f"{side}_points"]
            or split["partial_points"] != metrics[f"{side}_partial_points"]
            or any(
                split[k]["count"] != metrics[f"{k}_{side}_count"] for k in ("k1", "k2")
            )
        ):
            raise ValueError("fresh point totals disagree with the diagnosis ledger")


RECOMMENDATION = {
    "BENCHMARK": "Measure one complete training and evaluation cycle before budgeting both pilot jobs.",
    "PILOT": "Complete both initial jobs before assessing receiving k=1.",
    "EXTEND": "One initial seed passed. Allow the single third pilot seed.",
    "STOP": "Fewer than two pilots reached receiving k=1. Inspect first-hit traces, reward gradients and PPO settings before another experiment.",
    "REPLICATE": "At least two pilots passed. Complete the three registered replication seeds.",
    "INVESTIGATE": "At least one replication missed receiving k=2. Separate missed first hits from losses on the second exchange and test one change at a time.",
    "REPLICATED": "All three replications reached receiving k=2. Consider separately budgeting a matched comparison. This result does not establish improvement.",
    "REVIEW": "Pause and investigate invalid evidence, unsafe termination or an unregistered launch.",
}


def decide(results: Mapping[str, Mapping[str, Any]]) -> tuple[str, list[str]]:
    """Return the decision and the only jobs the evidence permits next.

    Missing jobs remain eligible, running jobs are never relaunched, and a
    failed attempt pauses the campaign. The first two pilot jobs and the
    three replication jobs can each run concurrently within their stage.
    """
    if set(results) - set(JOBS):
        raise ValueError("unknown pilot job")
    if any(row["status"] not in ("COMPLETE", "RUNNING") for row in results.values()):
        return "REVIEW", []
    for stage, names in (("BENCHMARK", (BENCHMARK,)), ("PILOT", PILOT[:2])):
        missing = [n for n in names if n not in results]
        if missing or any(results[n]["status"] != "COMPLETE" for n in names):
            if any(n in results for n in JOBS[JOBS.index(names[-1]) + 1 :]):
                return "REVIEW", []
            return stage, missing

    def passes(name: str) -> bool:
        k, threshold = ("k1", PILOT_BAR) if name in PILOT else ("k2", REPLICATION_BAR)
        counts = results[name]["analysis"]["receiving"]
        if not 0 <= counts[k]["count"] <= counts["points"] or counts["points"] == 0:
            raise ValueError("invalid receiving denominator or count")
        return counts[k]["count"] / counts["points"] >= threshold

    wins = sum(passes(name) for name in PILOT[:2])
    if wins != 1 and PILOT[2] in results:
        return "REVIEW", []
    if wins == 1:
        third = results.get(PILOT[2])
        if third is None or third["status"] != "COMPLETE":
            if any(name in results for name in REPLICATION):
                return "REVIEW", []
            return "EXTEND", [PILOT[2]] if third is None else []
        wins += passes(PILOT[2])
    if wins < 2:
        return ("REVIEW" if any(n in results for n in REPLICATION) else "STOP"), []
    remaining = [n for n in REPLICATION if n not in results]
    if remaining or any(results[n]["status"] != "COMPLETE" for n in REPLICATION):
        return "REPLICATE", remaining
    return ("REPLICATED" if all(map(passes, REPLICATION)) else "INVESTIGATE"), []


def forecast(benchmark: Mapping[str, Any]) -> dict[str, float]:
    """One-run planning scenarios at observed speed, excluding fresh scoring."""
    clock = benchmark["seconds"]
    cycles = BUDGET // EVAL_FREQ
    per_batch = clock["periodic_eval_seconds"] / (
        benchmark["evaluations"] + benchmark["confirmations"]
    )
    base = (
        cycles * (clock["training_and_overhead"] + per_batch)
        + clock["closing_eval_seconds"]
    )
    return {
        "one_confirmation": round(base + per_batch, 3),
        "every_confirmation": round(base + cycles * per_batch, 3),
    }


def job_table(report: Mapping[str, Any], *, title: str) -> list[str]:
    """A reviewable decision sheet alongside the machine-readable evidence."""
    lines = [
        f"# {title} · {report['decision']}",
        "",
        report["recommendation"],
        "",
        f"Frozen plan `{report['plan_sha256']}`",
        "",
        f"Recorded time across attempts is at least {report['reported_job_seconds'] / 3600:.3f} job hours. Concurrent jobs overlap.",
        "",
        "| Job | Status | Seed | Selected step | Adam steps | Confirmations | Job seconds |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for name, row in report["jobs"].items():
        lines.append(
            f"| {name} | {row['status']} | {row.get('training_seed', '—')} | "
            f"{row.get('selected', {}).get('step', '—')} | {row.get('selected', {}).get('optimizer_steps', '—')} | "
            f"{row.get('confirmations', '—')} | {row.get('job_seconds', '—')} |"
        )
    for name, row in report["jobs"].items():
        if "reason" in row:
            lines.extend(("", f"**{name}** {row['reason']}"))
    if report["unexpected_attempts"]:
        lines.extend(
            (
                "",
                "Unregistered attempts include "
                + ", ".join(report["unexpected_attempts"])
                + ".",
            )
        )
    if report["missing_timing"]:
        lines.extend(
            ("", "Time is unavailable for " + ", ".join(report["missing_timing"]) + ".")
        )
    return lines


def summary(report: Mapping[str, Any]) -> str:
    lines = job_table(report, title="PaddleTennis PPO decision")
    lines.extend(
        (
            "",
            "## Fresh evaluation",
            "",
            "Partial points count toward both rates. The headline is mean second-or-later confirmed A returns per episode. Brackets show 95% episode bootstrap intervals within each seed.",
            "",
            "| Job | A role | Partial | k=1 | k=2 | Headline |",
            "|---|---|---:|---|---|---|",
        )
    )
    for name, row in report["jobs"].items():
        if "analysis" not in row:
            continue
        measured = row["analysis"]
        low, high = measured["headline_ci95"]
        headline = (
            f"{measured['episode_rally_returns_a_ep_mean']:.3f} [{low:.3f}, {high:.3f}]"
        )
        for side in ("receiving", "serving"):
            split = measured[side]
            fields = []
            for k in ("k1", "k2"):
                entry = split[k]
                low, high = entry["ci95"]
                fields.append(
                    f"{entry['count']}/{split['points']} {entry['rate']:.1%} [{low:.1%}, {high:.1%}]"
                )
            lines.append(
                f"| {name} | {side} | {split['partial_points']} | {fields[0]} | {fields[1]} | {headline} |"
            )
            headline = "—"
    lines.extend(
        (
            "",
            "The pilot requires receiving k=1 of at least 50% on two seeds. Replication requires receiving k=2 of at least 10% on each of three new seeds. These few seeds give limited precision across training runs.",
            "",
        )
    )
    return "\n".join(lines)
