"""Replay the frozen PaddleTennis rules from scheduled observations.

See docs/paddle_tennis_registered_run_prereg_20260816.md §§1a–1b and 3–5.
The LS1 gate uses the first million steps. The registered criteria use the
full three million. Neither reads the selected checkpoint or opens the
held-out block. This module needs no training dependencies.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from itertools import pairwise
from typing import Any

from courtside_dynamics.experiments.records import (
    COMPLETED,
    EARLY_STOP,
    RUN_RECORD_SCHEMA,
)
from courtside_dynamics.seed_ledger import DIAGNOSIS_CALIBRATION

DIAGNOSIS_SCHEMA = "courtside-paddle-diagnosis/1"
CAMPAIGN_RULE_VERSION = "paddle-registered-20260816/1"

_CADENCE = 100_000
_GATE = 1_000_000
_DEADLINE = 500_000
_REGISTERED = 3_000_000
_EPISODES = 30
_EPISODE_LEN = 1500
_START = DIAGNOSIS_CALIBRATION[0]
_MECHANISM = "legal_hit_count_a_ep_mean"
_Row = Mapping[str, Any]
_Series = dict[int, dict[str, float]]


def _count(row: _Row, key: str, *, minimum: int = 0) -> int:
    value = row.get(key)
    if type(value) is not int or value < minimum:
        raise ValueError(f"missing or invalid {key}")
    return value


def _number(value: Any, name: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError(f"missing or invalid {name}")
    return float(value)


def _probe_metrics(probe: _Row, run_id: str) -> dict[str, float]:
    """Check scalar summaries against their integer numerators and denominators."""
    if probe.get("schema") != DIAGNOSIS_SCHEMA or probe.get("run_id") != run_id:
        raise ValueError("wrong diagnosis schema or run_id")
    if probe.get("player") != f"checkpoint@{probe['step']}":
        raise ValueError("expected the scheduled checkpoint player")
    if (
        probe.get("mode") != "continuous"
        or probe.get("points_per_episode", 1) is not None
        or _count(probe, "episode_len") != _EPISODE_LEN
    ):
        raise ValueError("expected continuous 1500-step evaluation")
    if (
        _count(probe, "episodes") != _EPISODES
        or _count(probe, "seed_start") != _START
        or _count(probe, "seed_stop") != _START + _EPISODES
    ):
        raise ValueError("expected 30 episodes on seeds 5200–5229")
    episodes = probe.get("episode_records")
    if not isinstance(episodes, list) or len(episodes) != _EPISODES:
        raise ValueError("missing diagnosis episodes")
    totals: Counter[str] = Counter()
    for seed, episode in enumerate(episodes, start=_START):
        if not isinstance(episode, Mapping) or _count(episode, "seed") != seed:
            raise ValueError("unexpected episode seed")
        if episode.get("stop_reason") in ("nonfinite_state", "unsafe_physics"):
            raise ValueError("unsafe episode ending")
        if (
            episode.get("stop_reason") != "timeout"
            or _count(episode, "steps") != _EPISODE_LEN
        ):
            raise ValueError("incomplete continuous episode")
        points_in_episode = episode.get("points")
        if not isinstance(points_in_episode, list) or not points_in_episode:
            raise ValueError("missing episode points")
        end_step = 0
        for point in points_in_episode:
            if not isinstance(point, Mapping) or type(point.get("partial")) is not bool:
                raise ValueError("missing point evidence")
            end_step = _count(point, "end_step", minimum=end_step + 1)
            if point["partial"] and end_step != _EPISODE_LEN:
                raise ValueError("partial point before episode timeout")
            if point.get("termination") in ("nonfinite_state", "unsafe_physics"):
                raise ValueError("unsafe point ending")
            if point.get("server") not in ("A", "B"):
                raise ValueError("missing point server")
            side = "serving" if point["server"] == "A" else "receiving"
            totals[f"{side}_points"] += 1
            totals["partial_points"] += point["partial"]
            totals["touched_after_bounce_count"] += _count(point, "touches")
            totals["touched_after_bounce_samples"] += _count(
                point, "bounce_opportunities"
            )
            hits = _count(point, "legal_hits_a")
            for k in (1, 2, 3):
                totals[f"k{k}_{side}_count"] += hits >= k
        # A fault on the very last step can leave a completed final point.
        if end_step != _EPISODE_LEN:
            raise ValueError("point history does not reach the episode timeout")
    metrics = probe.get("metrics")
    if not isinstance(metrics, Mapping):
        raise ValueError("missing diagnosis metrics")
    if _count(metrics, "unsafe_terminations"):
        raise ValueError("unsafe termination")
    points = _count(metrics, "points", minimum=_EPISODES)
    for key, count in totals.items():
        if _count(metrics, key) != count:
            raise ValueError(f"episode records disagree with {key}")
    if totals["partial_points"] > _EPISODES:
        raise ValueError("invalid partial_points")
    if points != totals["receiving_points"] + totals["serving_points"]:
        raise ValueError("serving and receiving counts disagree with points")

    def checked_rate(key: str, hits: int, samples: int) -> float:
        rate = _number(metrics.get(key), key)
        if hits > samples or rate != hits / samples:
            raise ValueError(f"{key} disagrees with counts")
        return rate

    samples = _count(metrics, "touched_after_bounce_samples", minimum=1)
    touches = _count(metrics, "touched_after_bounce_count")
    _count(metrics, "ready_error_samples", minimum=1)
    values = {
        "touched_after_bounce_rate": checked_rate(
            "touched_after_bounce_rate", touches, samples
        ),
        "ready_error_mean": _number(
            metrics.get("ready_error_mean"), "ready_error_mean"
        ),
    }
    for side in ("receiving", "serving"):
        denominator = _count(metrics, f"{side}_points", minimum=1)
        for k in (1, 2, 3):
            prefix = f"k{k}_{side}"
            key = f"{prefix}_survival"
            values[key] = checked_rate(key, totals[f"{prefix}_count"], denominator)
    for k in (2, 3):
        key = f"k{k}_either_survival"
        best = max(values[f"k{k}_{side}_survival"] for side in ("receiving", "serving"))
        if _number(metrics.get(key), key) != best:
            raise ValueError(f"{key} disagrees with parity counts")
        values[key] = best
    return values


def _diagnosis_series(
    probes: Sequence[_Row], run_id: str, trained: int, issues: list[str]
) -> _Series:
    series: _Series = {}
    previous = 0
    for index, probe in enumerate(probes):
        if not isinstance(probe, Mapping) or type(probe.get("step")) is not int:
            issues.append(f"probe {index} has no integer step")
            continue
        step = probe["step"]
        if step <= previous or step % _CADENCE or step > min(trained, _REGISTERED):
            issues.append(f"unexpected or out-of-order probe at step {step}")
            continue
        previous = step
        try:
            series[step] = _probe_metrics(probe, run_id)
        except (ValueError, OverflowError) as error:
            issues.append(f"step {step} — {error}")
    expected = range(_CADENCE, min(trained, _REGISTERED) + 1, _CADENCE)
    missing = sorted(set(expected) - series.keys())
    if missing:
        issues.append(f"missing valid 100k diagnosis steps {missing}")
    return series


def _mechanism(evaluations: Sequence[_Row], issues: list[str]) -> dict[str, Any]:
    """M uses every 25k info evaluation, independently of the 100k probes."""
    values: dict[int, float] = {}
    prior_issues = len(issues)
    try:
        for row in evaluations:
            if not isinstance(row, Mapping):
                raise ValueError("malformed eval_info row")
            if row.get("metric") != _MECHANISM:
                continue
            step = int(str(row.get("timestep")))
            value = _number(float(str(row.get("value"))), _MECHANISM)
            if step in values:
                raise ValueError(f"duplicate {_MECHANISM} at {step}")
            values[step] = value
    except (ValueError, OverflowError) as error:
        issues.append(f"invalid M evaluation — {error}")
    valid = list(values) == list(range(25_000, _REGISTERED + 1, 25_000))
    positive = [step for step, value in values.items() if value > 0]
    verdict = "REVIEW"
    if not valid:
        issues.append(
            "M requires all 120 ordered 25k legal_hit_count_a_ep_mean evaluations"
        )
    elif 2 * len(positive) == len(values):
        # Both inclusive halves of the pre-registration apply at exact equality.
        issues.append("M is exactly 50%, on both registered boundaries")
    elif len(issues) == prior_issues:
        verdict = "PASS" if 2 * len(positive) > len(values) else "FAIL"
    return {
        "metric": _MECHANISM,
        "verdict": verdict,
        "value": len(positive) / len(values) if values else None,
        "positive_steps": positive,
        "evaluations": len(values),
    }


def _diagnosis_bars(series: _Series, guard_before_deadline: bool) -> dict[str, Any]:
    """Retain peaks and steps even when incomplete evidence blocks a verdict."""
    bars: dict[str, Any] = {}

    def peak(
        name: str,
        key: str,
        *,
        start: int = 0,
        end: int = _REGISTERED,
        lower: bool = False,
    ) -> float | None:
        window = {s: v[key] for s, v in series.items() if start < s <= end}
        step = (min if lower else max)(window, key=window.__getitem__, default=None)
        value = window[step] if step is not None else None
        bars[name] = {"metric": key, "value": value, "step": step, "verdict": "REVIEW"}
        return value

    touch = "touched_after_bounce_rate"
    receive = "k1_receiving_survival"
    early = peak("LS-C", touch, end=_DEADLINE)
    best = max((v[touch] for s, v in series.items() if s <= _GATE), default=None)
    bars["LS-C"]["gate_peak"] = best
    if guard_before_deadline:
        bars["LS-C"].update(verdict="FAIL", reason="guard abort before 500k")
    elif early is not None and best is not None:
        bars["LS-C"]["verdict"] = (
            "PASS" if early >= 0.10 else "FAIL" if best < 0.05 else "MIDDLE"
        )
    k1 = peak("LS-K1", receive, end=_GATE)
    if k1 is not None:
        bars["LS-K1"]["verdict"] = (
            "PASS" if k1 >= 0.10 else "FAIL" if k1 <= 0.02 else "MIDDLE"
        )
    error = peak("LS-G", "ready_error_mean", end=_GATE, lower=True)
    if error is not None:
        bars["LS-G"]["verdict"] = (
            "PASS" if error <= 2 else "FAIL" if error >= 2.4 else "MIDDLE"
        )

    for name, metric, fail, passed in (
        ("RK1", "k2_either_survival", 0.01, 0.05),
        ("RE1", touch, 0.41, 0.50),
        ("RS2", "k1_serving_survival", 0, 0.25),
    ):
        value = peak(name, metric)
        if value is not None:
            bars[name]["verdict"] = (
                "PASS" if value >= passed else "FAIL" if value <= fail else "MIDDLE"
            )
    triple = peak("RK2", "k3_either_survival")
    if triple is not None:
        bars["RK2"].update(verdict="RECORDED", observed=triple > 0)
    late = peak("RE3", receive, start=_DEADLINE)
    hits = [s for s, v in series.items() if s > _DEADLINE and v[receive] >= 0.80]
    pair = next(([a, b] for a, b in pairwise(hits) if b - a == _CADENCE), [])
    bars["RE3"].update(qualifying_steps=hits, consecutive_steps=pair)
    if late is not None:
        bars["RE3"]["verdict"] = "PASS" if pair else "FAIL" if late < 0.68 else "MIDDLE"
    return bars


def campaign_decisions(
    probes: Sequence[_Row], *, run_record: _Row, evaluations: Sequence[_Row] = ()
) -> dict[str, Any]:
    """Score scheduled continuous probes, never the selected checkpoint.

    Supply a verified run record, its ordered diagnosis JSON objects and
    optional long-format eval_info.csv rows. The latter are required only
    for the 3M registered decision. Missing evidence blocks routing while
    observed peaks remain visible. A positive 3M result still requires a
    separately authorized held-out evaluation.
    """
    issues: list[str] = []
    run_id = run_record.get("run_id")
    if not isinstance(run_id, str) or not run_id.strip():
        issues.append("missing run_id")
        run_id = ""
    algo = run_record.get("algo")
    if (
        run_record.get("schema") != RUN_RECORD_SCHEMA
        or run_record.get("recipe") != "PaddleTennis"
        or not isinstance(algo, Mapping)
        or algo.get("name") != "SAC"
    ):
        issues.append("expected a current PaddleTennis SAC record")
    status = run_record.get("status")
    reason = run_record.get("stop_reason")
    budget = run_record.get("budget")
    trained = total = 0
    if isinstance(budget, Mapping):
        try:
            trained = _count(budget, "trained_timesteps", minimum=1)
            total = _count(budget, "total_timesteps", minimum=1)
        except ValueError as error:
            issues.append(str(error))
    guard = (
        status == EARLY_STOP
        and isinstance(reason, str)
        and reason.partition(":")[0] == "degenerate_signal"
        and trained < total
    )
    if total not in (_GATE, _REGISTERED):
        issues.append("expected the 1M gate or 3M registered budget")
    if not guard and (status != COMPLETED or trained != total):
        issues.append("run did not complete its recorded budget")
    if "stop_reason" not in run_record or (
        reason is not None and not isinstance(reason, str)
    ):
        issues.append("missing or invalid stop_reason")
    elif status == COMPLETED and reason is not None:
        # train() labels a guard firing at the last evaluation as full budget.
        prefix, _, explanation = reason.partition(":")
        if prefix != "full_budget" or not explanation.strip():
            issues.append("stop_reason contradicts completed status")
    series = _diagnosis_series(probes, run_id, trained, issues)
    bars = _diagnosis_bars(series, guard and trained < _DEADLINE)

    warm_start = run_record.get("warm_start")
    if "warm_start" not in run_record or (
        warm_start is not None and not isinstance(warm_start, Mapping)
    ):
        issues.append("missing or invalid warm_start")
    registered_issues = issues.copy()
    if warm_start is not None:
        issues.append("LS1 requires a from-scratch run")
    if trained < _GATE and not guard:
        issues.append("incomplete LS1 history")
    if issues:
        verdict = "REVIEW"
    elif guard or "FAIL" in (bars["LS-C"]["verdict"], bars["LS-K1"]["verdict"]):
        verdict = "FAIL"
    elif bars["LS-C"]["verdict"] == bars["LS-K1"]["verdict"] == "PASS":
        verdict = "PASS"
    else:
        verdict = "MIDDLE"

    if trained != _REGISTERED:
        registered_issues.append("the registered decision requires a full 3M run")
    bars["M"] = _mechanism(evaluations, registered_issues)
    registered = "REVIEW"
    if not registered_issues:
        passed = sum(bars[key]["verdict"] == "PASS" for key in ("RE1", "RE3", "RS2"))
        if bars["RK1"]["verdict"] == "FAIL" or bars["M"]["verdict"] == "FAIL":
            registered = "STOP_AMEND"
        elif warm_start is None and verdict != "PASS":
            registered_issues.append("LS1 did not clear the from-scratch gate")
        elif bars["RK1"]["verdict"] == "PASS" and passed >= 2:
            registered = "HELD_OUT_REQUIRED"
        else:
            registered_issues.append(
                "no automatic branch, review trajectory and prior extensions"
            )
    return {
        "rule_version": CAMPAIGN_RULE_VERSION,
        "run_id": run_id,
        "trained_timesteps": trained,
        "stop_reason": reason if isinstance(reason, str) else None,
        "evidence_steps": list(series),
        "bars": bars,
        "verdict": verdict,
        "issues": issues,
        "registered_verdict": registered,
        "registered_issues": registered_issues,
    }
