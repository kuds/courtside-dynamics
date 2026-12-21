"""Compare two independent paired selectors over the same saved PPO trajectory."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import Any

from courtside_dynamics.experiments import pilot_training
from courtside_dynamics.experiments.protocols import get_protocol
from courtside_dynamics.experiments.reward_selection import ServeHistory
from courtside_dynamics.experiments.select import (
    Decision,
    SelectionRule,
    selection_score,
)
from courtside_dynamics.experiments.selection_probe import CREDIT_A, METRICS

Batch = dict[str, float]
Row = dict[str, Any]


def rules() -> dict[str, SelectionRule]:
    """Change only the last metric, retaining its 0.25 per-episode tolerance."""
    original = get_protocol("paddle-npoint@v4").selection_rule()
    if original.keys != pilot_training.KEYS or not original.confirm:
        raise ValueError("expected paired v4 selection")
    alternate = replace(original, keys=(*original.keys[:-1], CREDIT_A))
    return {"reward": original, "returns": alternate}


def _metrics(batch: Batch) -> Batch:
    values = selection_score(batch, METRICS)
    result = dict(zip(METRICS, values, strict=True))
    pilot_training._check_batch(result)
    rally, success, _ = (result[k] for k in pilot_training.KEYS)
    if not 0 <= success <= min(1, rally) or not 0 <= rally <= result[CREDIT_A]:
        raise ValueError("inconsistent A return counts")
    return result


def _original_metrics(batch: Batch) -> Batch:
    return {key: batch[key] for key in (*pilot_training.KEYS, *pilot_training.SAFETY)}


def standard_batches(history: ServeHistory) -> list[Row]:
    """Retain the projection of the sealed CSV needed to reproduce both rankings."""
    return [
        {"step": step, "standard": _metrics(metrics)}
        for step, metrics in history.metrics.items()
    ]


def compare_rules(
    standards: list[Row],
    original: list[Row],
    collect: Callable[[int], Batch],
) -> list[Row]:
    """Collect once per qualifying step and keep each arm's own paired incumbent.

    An extra draw for one rule cannot promote a candidate for the other.
    Every recorded Phase 5B confirmation must agree on all original keys.
    """
    selectors = rules()
    best: dict[str, Decision] = {}
    rows = []
    for row, archived in zip(standards, original, strict=True):
        step = row["step"]
        metrics = _metrics(row["standard"])
        if (
            step != archived["step"]
            or _original_metrics(metrics) != archived["standard"]
        ):
            raise ValueError(f"standard batch differs at {step}")
        evidence: Row = {"step": step, "standard": metrics, "confirmation": None}

        def confirmation(evidence: Row = evidence) -> Batch:
            if evidence["confirmation"] is None:
                evidence["confirmation"] = _metrics(collect(evidence["step"]))
            return evidence["confirmation"]

        for arm, rule in selectors.items():
            prior = best.get(arm)
            choice = rule.decide(
                step,
                metrics,
                best=prior.score if prior else None,
                best_confirm=prior.confirm_score if prior else None,
                collect_confirmation=confirmation,
            )
            if arm == "reward":
                recorded = archived["confirmation"]
                if (choice.confirm_score is None) != (recorded is None):
                    raise ValueError(
                        f"baseline confirmation schedule differs at {step}"
                    )
                if (
                    recorded is not None
                    and _original_metrics(confirmation()) != recorded
                ):
                    raise ValueError(f"confirmation differs from original at {step}")
            if choice.accepted:
                best[arm] = choice
            evidence[arm] = {
                "decision": choice.decision,
                "confirmed": choice.confirm_score is not None,
                "incumbent": best[arm].step,
            }
        rows.append(evidence)
    if not rows:
        raise ValueError("missing evaluation history")
    return rows


def summarize(rows: list[Row], expected: int) -> Row:
    """Include initial incumbents in counts of confirmation batches."""
    if not rows or rows[-1]["reward"]["incumbent"] != expected:
        raise ValueError("baseline differs from the published winning step")
    return {
        "selected": {arm: rows[-1][arm]["incumbent"] for arm in rules()},
        "confirmations": {
            **{arm: sum(row[arm]["confirmed"] for row in rows) for arm in rules()},
            "union": sum(row["confirmation"] is not None for row in rows),
        },
    }
