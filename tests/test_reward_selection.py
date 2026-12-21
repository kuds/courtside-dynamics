"""Replay the Phase 5B paired decisions without opening any model or simulator."""

import json
from pathlib import Path

import pytest

from courtside_dynamics.digests import PADDLE_TENNIS_REWARD_INFO_KEYS
from courtside_dynamics.experiments import records, reward_selection
from courtside_dynamics.experiments.protocols import get_protocol

EVIDENCE = Path(__file__).resolve().parents[1] / "docs" / "paddle_serve_evidence"
RULE = get_protocol("paddle-npoint@v4").selection_rule()


def _example():
    # Replay the real conditional confirmation schedule. Use synthetic,
    # internally consistent components for the unpublished evaluation CSV.
    job = records.read_json_object(EVIDENCE / "report.json")["jobs"]["straight-2"]
    trace = EVIDENCE / "straight-2/train/reports/pilot_selection.json"
    rows = records.read_json_object(trace)["measurements"]
    history = {}
    for row in rows:
        metrics = row["standard"]
        a = metrics["episode_rally_returns_a_ep_mean"] * 2
        history[row["step"]] = {
            **{f"{k}_ep_sum_mean": 0.0 for k in PADDLE_TENNIS_REWARD_INFO_KEYS},
            **metrics,
            "rew_return_ep_sum_mean": a + 2,
            "points_played_ep_mean": a + 2 - metrics["episode_reward_mean"],
            "rew_fault_ep_sum_mean": metrics["episode_reward_mean"] - a - 2,
            "episode_legal_hit_count_a_ep_mean": a,
            "episode_valid_return_count_a_ep_mean": a,
        }
    return job, rows, history


def test_roles_of_standard_and_confirmation_tiebreaks_are_separate():
    job, rows, history = _example()
    result = reward_selection._audit_job(job, rows, history, RULE)
    assert result["selected"]["step"] == 753664
    assert result["selected"]["standard_key"] == RULE.keys[0]
    assert result["selected"]["confirmation_key"] == "episode_reward_mean"
    assert result["selected"]["credit_b"] == pytest.approx(2)
    assert result["last_scheduled"]["decision"] == "not_improved"
    assert result["last_scheduled"]["reward"] > result["selected"]["reward"]
    assert result["last_scheduled"]["standard_key"] == RULE.keys[0]
    assert sum(result["standard_comparisons"].values()) == 29
    assert result["confirmation_comparisons"] == {"episode_reward_mean": 2}
    json.dumps(result, allow_nan=False)


def test_all_steps_require_reconciliation_and_complete_paired_evidence():
    job, rows, history = _example()
    with pytest.raises(ValueError, match="incomplete"):
        reward_selection._audit_job(job, rows[:-1], history, RULE)
    for key in (
        "rew_shaping_ep_sum_mean",
        "rew_return_ep_sum_mean",
        "points_played_ep_mean",
    ):
        step = rows[1]["step"]
        damaged = {**history, step: {**history[step], key: 123}}
        with pytest.raises(ValueError, match="reconcile"):
            reward_selection._audit_job(job, rows, damaged, RULE)
    rows[1]["confirmation"] = rows[0]["confirmation"]
    with pytest.raises(ValueError, match="unexpected confirmation"):
        reward_selection._audit_job(job, rows, history, RULE)
    rows[0]["confirmation"] = None
    with pytest.raises(ValueError, match="missing paired confirmation"):
        reward_selection._audit_job(job, rows, history, RULE)


def test_corrupted_csv_rejected_before_any_interpretation(tmp_path):
    csv = tmp_path / "full-1/train/metrics/eval_info.csv"
    csv.parent.mkdir(parents=True)
    csv.write_bytes(b"\xff")
    with pytest.raises(ValueError, match="eval_info.csv differs"):
        reward_selection.audit_selection(tmp_path, evidence=EVIDENCE)
