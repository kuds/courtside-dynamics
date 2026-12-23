"""The shot comparison's arms differ as stated, and its stated rule is applied."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from courtside_dynamics.seed_ledger import (
    REACH_COMPARISON,
    SHOT_COMPARISON,
    ReservedSeedError,
    validate_seed_range,
)
from courtside_dynamics.training.artifacts import write_run_config
from courtside_dynamics.training.train import resolve_seed_plan
from tests._helpers import reopen_paddle_ground2
from tools import paddle_reach_comparison as reach
from tools import paddle_shot_comparison as study


def _scores(landed: int, *, points: int = 4) -> dict:
    """Two identical episodes; ``landed`` of ``points`` first shots in, per role."""
    role = [points, points, landed, landed, 0]
    row = {"returns": 1, "rally_returns": 0, "receiving": role, "serving": role}
    return {"seed_start": SHOT_COMPARISON[0], "episodes": [row, row]}


def _job(job: str, landed: int, sha: str = "a", dirty: bool = False) -> dict:
    return {
        "schema": study.SCHEMA,
        "job": job,
        "git": {"sha": sha, "dirty": dirty},
        "noise": {str(study.HALF): 0.5, str(study.STEPS): 0.25, "first_at_floor": None},
        "scores": {str(step): _scores(landed) for step in (study.HALF, study.STEPS)},
    }


def test_the_arms_differ_only_as_stated(tmp_path):
    recorded = {}
    for arm in study.ARMS:
        cfg = study.config(f"{arm}-2", tmp_path / arm)
        (tmp_path / arm).mkdir()
        write_run_config(cfg, str(tmp_path / arm))
        payload = json.loads((tmp_path / arm / "config.json").read_text())
        payload.pop("timestamp_utc")
        payload["train_config"].pop("log_dir")
        kwargs = payload["env"]["constructor_kwargs"]
        evaluation = payload["evaluation_env"]["constructor_kwargs"]
        assert kwargs["reach_mode"] == "approach"
        assert not {"reach_mode", "crossing_shaping"} & set(evaluation)
        policy = payload["train_config"]["model_kwargs"]["policy_kwargs"]
        changed = (
            kwargs.pop("crossing_shaping", 0.0),
            policy.pop("log_std_init"),
            payload["train_config"].pop("action_noise_floor"),
        )
        recorded[arm] = (changed, payload)
    assert {arm: changed for arm, (changed, _) in recorded.items()} == {
        "control": (0.0, -1.0, 0.0),
        "crossing": (0.5, -1.0, 0.0),
        "quiet": (0.0, -3.0, 0.2),
        "both": (0.5, -3.0, 0.2),
    }
    rest = [json.dumps(p, sort_keys=True) for _, p in recorded.values()]
    assert len(set(rest)) == 1
    assert recorded["control"][1]["train_config"]["seed"] == study.SEEDS["2"]


def test_the_seeds_are_reserved_new_and_separate(tmp_path):
    first, last = SHOT_COMPARISON
    with pytest.raises(ReservedSeedError):
        validate_seed_range(first, 1)
    used = set(range(first, last + 1)) | set(
        range(REACH_COMPARISON[0], REACH_COMPARISON[1] + 1)
    )
    configs = [reach.config(f"tuned-approach-{pair}", tmp_path) for pair in reach.SEEDS]
    configs += [study.config(f"control-{pair}", tmp_path) for pair in study.SEEDS]
    for cfg in configs:
        for _label, start, count in resolve_seed_plan(cfg).allocations():
            seeds = set(range(start, start + count))
            assert not used & seeds
            used |= seeds


@pytest.mark.parametrize(
    ("gains", "expected"),
    [
        ([0.5, 0.6], "INCOMPLETE"),
        ([0.1, 0.1, 0.1], "SUPPORTED"),
        ([0.01, 0.2, 0.2], "SUPPORTED"),
        ([0.0, 0.9, 0.9], "NOT SUPPORTED"),
        ([-0.1, 0.9, 0.9], "NOT SUPPORTED"),
        ([0.09, 0.09, 0.09], "NOT SUPPORTED"),
    ],
)
def test_verdict(gains, expected):
    assert study.verdict(gains) == expected


def test_shares_pool_points_and_roles():
    (plain,) = _scores(1)["episodes"][:1]
    uneven = {**plain, "serving": [12, 6, 3, 0, 0]}
    result = study.shares({"episodes": [plain, uneven]})
    assert result["k1"] == pytest.approx((4 + 4 + 4 + 6) / 24)
    assert result["crossed"] == pytest.approx((1 + 1 + 1 + 3) / 24)
    assert result["landed"] == pytest.approx((1 + 1 + 1 + 0) / 24)
    assert result["receiving_landed"] == pytest.approx(2 / 8)
    assert result["serving_landed"] == pytest.approx(1 / 16)
    assert result["returns"] == 1.0


def test_the_gain_is_arm_minus_control():
    assert study.difference(_scores(1), _scores(3)) == {"gain": 0.5, "ci95": [0.5, 0.5]}


def test_noise_reads_the_rollout_at_halfway_and_the_last_update(tmp_path):
    (tmp_path / "metrics").mkdir()
    (tmp_path / "metrics" / "progress.csv").write_text(
        "time/total_timesteps,train/action_std\n"
        f"8192,\n{study.HALF},0.5\n{study.HALF},\n{study.STEPS},0.2\n{study.STEPS},0.3\n"
    )
    assert study.noise(tmp_path) == {
        str(study.HALF): 0.5,
        str(study.STEPS): 0.3,
        "first_at_floor": study.STEPS,
    }


def _save(root, *rows):
    for row in rows:
        (root / row["job"]).mkdir()
        (root / row["job"] / "score.json").write_text(json.dumps(row))


def test_report_applies_the_rule_to_each_arm(tmp_path):
    _save(
        tmp_path,
        *(
            _job(f"{arm}-{pair}", landed)
            for pair in study.SEEDS
            for arm, landed in (("control", 0), ("crossing", 3), ("quiet", 0))
        ),
        {
            **_job("both-1", 4),
            "noise": {str(study.HALF): 0.3, str(study.STEPS): 0.2, "first_at_floor": 8192},
        },
    )
    text = study.report(study.collect(tmp_path))
    assert "**crossing: SUPPORTED**, mean gain +75.0%" in text
    assert "**quiet: NOT SUPPORTED**, mean gain +0.0%" in text
    assert "**both: INCOMPLETE**, mean gain +100.0%" in text
    assert "- both-1: noise floor first reached at 8,192 steps" in text
    assert "- quiet-1: noise floor never reached" in text
    assert "crossing-1: noise floor" not in text


@pytest.mark.parametrize("other", [{"sha": "b"}, {"dirty": True}])
def test_report_refuses_mixed_or_uncommitted_code(tmp_path, other):
    _save(tmp_path, _job("control-1", 0), _job("crossing-1", 3, **other))
    with pytest.raises(ValueError, match="mixed or uncommitted"):
        study.collect(tmp_path)


def test_run_refuses_uncommitted_code_before_training(tmp_path, monkeypatch):
    reopen_paddle_ground2(monkeypatch)
    monkeypatch.setattr(study, "_git_dirty", lambda: True)
    with pytest.raises(SystemExit, match="commit the code"):
        study.run(tmp_path, "control-1")
    assert not list(tmp_path.iterdir())


def test_the_published_results_match_their_evidence(capsys):
    docs = Path(__file__).resolve().parents[1] / "docs"
    evidence = docs / "paddle_shot_evidence.json"
    study.main(["report", "--read", str(evidence)])
    report = capsys.readouterr().out
    page = (docs / "paddle_shot_reward.md").read_text(encoding="utf-8")
    final = report.split(f"**{study.STEPS:,} steps**")[1]
    rows = [line for line in final.splitlines() if line.startswith("| ")]
    assert len(rows) == 1 + len(study.JOBS) + 1
    assert all(row in page for row in rows)
    jobs = json.loads(evidence.read_text())["jobs"]
    assert set(jobs) == {study.SCRIPTED, *study.JOBS}
    labels = {"crossing": "crossing", "quiet": "quiet, with floor", "both": "both"}
    for arm, label in labels.items():
        gains = [
            study.difference(
                jobs[f"control-{pair}"]["scores"][str(study.STEPS)],
                jobs[f"{arm}-{pair}"]["scores"][str(study.STEPS)],
            )["gain"]
            for pair in study.SEEDS
        ]
        assert study.verdict(gains) == "NOT SUPPORTED"
        seeds = " / ".join(f"{100 * gain:+.1f}" for gain in gains)
        mean = f"{100 * sum(gains) / 3:+.1f}"
        assert f"| {label} | {seeds} points | {mean} | Not supported |" in page
    second = {
        job: study.reach.rates(jobs[job]["scores"][str(study.STEPS)])
        for job in study.JOBS
    }
    best, runner_up = second.pop("control-2"), second.pop("quiet-2")
    for rates in (best, runner_up):
        assert f"{rates['receiving_k2']:.1%}" in page
        assert f"{rates['serving_k2']:.1%}" in page
    assert all(
        rates[f"{role}_k2"] < 0.0255
        for rates in second.values()
        for role in study.reach.ROLES
    )
