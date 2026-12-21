"""Read-only attribution of Phase 5B's scheduled PaddleTennis evaluations."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from courtside_dynamics.digests import PADDLE_TENNIS_REWARD_INFO_KEYS
from courtside_dynamics.experiments import records
from courtside_dynamics.experiments.pilot_analysis import BUDGET, EVAL_FREQ
from courtside_dynamics.experiments.protocols import get_protocol
from courtside_dynamics.experiments.select import (
    SELECTION_RULE_VERSION,
    Decision,
    SelectionRule,
)
from courtside_dynamics.experiments.serve_analysis import JOBS

_CSV = "metrics/eval_info.csv"
_TRACE = "reports/pilot_selection.json"


def _sealed(path: Path, entries: dict[str, tuple[int, str]], name: str) -> bytes:
    data = (path / name).read_bytes()
    if entries.get(name) != (len(data), hashlib.sha256(data).hexdigest()):
        raise ValueError(f"{path / name} differs from the recorded manifest")
    return data


def _evaluations(data: bytes) -> dict[int, dict[str, float]]:
    history: dict[int, dict[str, float]] = {}
    for item in csv.DictReader(io.StringIO(data.decode("utf-8-sig"))):
        row = history.setdefault(int(item["timestep"]), {})
        if item["metric"] in row:
            raise ValueError("duplicate evaluation metric")
        row[item["metric"]] = float(item["value"])
    return history


def _components(metrics: dict[str, float]) -> dict[str, float]:
    """Each player earns one unit per confirmed return. Only A has a counter."""
    terms = {k: metrics[f"{k}_ep_sum_mean"] for k in PADDLE_TENNIS_REWARD_INFO_KEYS}
    reward = metrics["episode_reward_mean"]
    a = metrics["episode_valid_return_count_a_ep_mean"]
    b = terms["rew_return"] - a
    penalty = terms["rew_fault"]
    hits = metrics["episode_legal_hit_count_a_ep_mean"]
    if (
        not all(math.isfinite(x) for x in (a, b, hits, penalty, reward))
        or not 0 <= a <= hits
        or b < -1e-10
        or penalty > 0
        or -penalty != metrics["points_played_ep_mean"]
        or any(v != 0 for k, v in terms.items() if k not in ("rew_return", "rew_fault"))
        or not math.isclose(a + b + penalty, reward, abs_tol=1e-10)
    ):
        raise ValueError("unshaped evaluation reward does not reconcile")
    return {
        "legal_hits_a": hits,
        "credit_a": a,
        "credit_b": b,
        "point_penalty": penalty,
        "reward": reward,
        "rally_returns_a": metrics["episode_rally_returns_a_ep_mean"],
        "success_rate": metrics["success_rate"],
    }


def _criterion(
    rule: SelectionRule, score: tuple[float, ...], prior: tuple[float, ...]
) -> str:
    """Label the first key outside tolerance after the shared rule has decided."""
    for key, new, old, delta in zip(
        rule.keys, score, prior, rule.min_deltas, strict=True
    ):
        if new > old + delta or new < old - delta:
            return key
    return "within_tolerance"


def _audit_job(
    job: dict[str, Any],
    rows: list[dict[str, Any]],
    history: dict[int, dict[str, float]],
    rule: SelectionRule,
) -> dict[str, Any]:
    steps = list(range(EVAL_FREQ, BUDGET + 1, EVAL_FREQ))
    if list(history) != steps or [r["step"] for r in rows] != steps:
        raise ValueError("incomplete or reordered evaluation series")
    best: Decision | None = None
    standard: Counter[str] = Counter()
    confirmation: Counter[str] = Counter()
    replacements = []
    samples = {}
    for row in rows:
        step, confirm = row["step"], row["confirmation"]
        metrics = history[step]
        if any(metrics[k] != v for k, v in row["standard"].items()):
            raise ValueError(f"history disagrees with selection at {step}")

        def recorded(batch: dict[str, float] | None = confirm) -> dict[str, float]:
            if batch is None:
                raise ValueError("missing paired confirmation")
            return batch

        decision = rule.decide(
            step,
            metrics,
            best=best.score if best else None,
            best_confirm=best.confirm_score if best else None,
            collect_confirmation=recorded,
        )
        if (decision.confirm_score is None) != (confirm is None):
            raise ValueError(f"unexpected confirmation at {step}")
        sample = {"step": step, "decision": decision.decision, **_components(metrics)}
        if best is not None:
            key = _criterion(rule, decision.score, best.score)
            standard[key] += 1
            sample["standard_key"] = key
            if decision.confirm_score is not None:
                assert best.confirm_score is not None
                check = _criterion(rule, decision.confirm_score, best.confirm_score)
                confirmation[check] += 1
                sample["confirmation_key"] = check
                if decision.accepted:
                    replacements.append(
                        {"step": step, "standard": key, "confirmation": check}
                    )
        if decision.accepted:
            best = decision
        samples[step] = sample

    if (
        best is None
        or rows[steps.index(best.step)] != job["selected"]
        or confirmation.total() + 1 != job["confirmations"]
        or len(rows) != job["evaluations"]
    ):
        raise ValueError("replay differs from the published checkpoint selection")
    return {
        "run_id": job["run_id"],
        "evaluations": len(rows),
        "zero_credit_a": sum(s["credit_a"] == 0 for s in samples.values()),
        "standard_comparisons": dict(standard),
        "confirmation_comparisons": dict(confirmation),
        "replacements": replacements,
        "first": samples[steps[0]],
        "selected": samples[best.step],
        "last_scheduled": samples[steps[-1]],
    }


@dataclass(frozen=True)
class ServeHistory:
    rows: list[dict[str, Any]]
    metrics: dict[int, dict[str, float]]
    audit: dict[str, Any]


def verified_histories(
    root: Path, *, evidence: Path = Path("docs/paddle_serve_evidence")
) -> dict[str, ServeHistory]:
    """Bind each original CSV to its manifest, trace and published selection."""
    frozen = records.read_json_object(evidence / "plan.json")
    plan = frozen["registration"]
    report = records.read_json_object(evidence / "report.json")
    protocol = get_protocol("paddle-npoint@v4")
    if (
        records.canonical_sha256(plan) != frozen["sha256"]
        or frozen["sha256"] != report["plan_sha256"]
        or plan["selection_rule_version"] != SELECTION_RULE_VERSION
        or plan["protocol_fingerprint"] != protocol.fingerprint
        or report["decision"] != "COMPLETE"
        or set(report["jobs"]) != set(JOBS)
    ):
        raise ValueError("expected a complete registered v4 serve comparison")

    results = {}
    for name in JOBS:
        job = report["jobs"][name]
        train = evidence / name / "train"
        if (
            job["status"] != "COMPLETE"
            or job["plan_sha256"] != frozen["sha256"]
            or records.sha256_file(train / records.SYNC_MANIFEST_NAME)
            != job["manifest_sha256"]
        ):
            raise ValueError(f"{name} differs from the published study")
        entries = records.sealed_entries(train, job["run_id"])
        trace = json.loads(_sealed(train, entries, _TRACE))
        if trace["plan_sha256"] != frozen["sha256"]:
            raise ValueError(f"unexpected selection plan for {name}")
        history = _evaluations(_sealed(root / name / "train", entries, _CSV))
        rows = trace["measurements"]
        audit = _audit_job(job, rows, history, protocol.selection_rule())
        results[name] = ServeHistory(rows, history, audit)
    return results


def audit_selection(
    root: Path, *, evidence: Path = Path("docs/paddle_serve_evidence")
) -> dict[str, Any]:
    """Attribute standard batches pooled across roles and replay paired decisions."""
    histories = verified_histories(root, evidence=evidence)
    return {name: history.audit for name, history in histories.items()}
