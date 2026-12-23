"""The reach reward comparison changes one option and applies its stated rule."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from courtside_dynamics.recipes import build_train_config
from courtside_dynamics.seed_ledger import (
    REACH_COMPARISON,
    ReservedSeedError,
    validate_seed_range,
)
from courtside_dynamics.training.artifacts import write_run_config
from courtside_dynamics.training.train import resolve_seed_plan
from tests._helpers import reopen_paddle_ground2
from tools import paddle_reach_comparison as study


def _scores(k1: int, *, points: int = 4) -> dict:
    """Two identical episodes with ``k1`` of ``points`` receiving hits."""
    row = {
        "returns": 1,
        "rally_returns": 0,
        "receiving": [points, k1, 0, 0, 0],
        "serving": [points, 0, 0, 0, 0],
    }
    return {"seed_start": study.FIRST, "episodes": [row, row]}


def _job(job: str, k1: int, sha: str = "a", dirty: bool = False) -> dict:
    return {
        "schema": study.SCHEMA,
        "job": job,
        "git": {"sha": sha, "dirty": dirty},
        "scores": {str(step): _scores(k1) for step in (study.HALF, study.STEPS)},
    }


@pytest.mark.parametrize("profile", study.PROFILES)
def test_matched_jobs_differ_only_in_reach_mode(tmp_path, profile):
    recorded = {}
    for mode in study.MODES:
        cfg = study.config(f"{profile}-{mode}-2", tmp_path / mode)
        (tmp_path / mode).mkdir()
        write_run_config(cfg, str(tmp_path / mode))
        payload = json.loads((tmp_path / mode / "config.json").read_text())
        payload.pop("timestamp_utc")
        payload["train_config"].pop("log_dir")
        recorded[mode] = payload
    kwargs = recorded["approach"]["env"]["constructor_kwargs"]
    assert kwargs.pop("reach_mode") == "approach"
    assert kwargs["reach_shaping"] == kwargs["contact_shaping"] == 0.25
    assert recorded["approach"] == recorded["bounce"]
    evaluation = recorded["bounce"]["evaluation_env"]["constructor_kwargs"]
    assert evaluation["reach_shaping"] == evaluation["contact_shaping"] == 0.0


def test_the_seeds_are_reserved_and_separate(tmp_path):
    with pytest.raises(ReservedSeedError):
        validate_seed_range(study.FIRST, 1)
    validate_seed_range(study.FIRST, study.EPISODES, allow=(REACH_COMPARISON,))
    used = set(range(study.FIRST, study.LAST + 1))
    for pair in study.SEEDS:
        plan = resolve_seed_plan(study.config(f"tuned-bounce-{pair}", tmp_path))
        for _label, first, count in plan.allocations():
            seeds = set(range(first, first + count))
            assert not used & seeds
            used |= seeds


@pytest.mark.parametrize(
    ("gains", "expected"),
    [
        ([0.5, 0.6], "INCOMPLETE"),
        ([0.2, 0.2, 0.2], "SUPPORTED"),
        ([0.01, 0.5, 0.5], "SUPPORTED"),
        ([0.0, 0.9, 0.9], "NOT SUPPORTED"),
        ([-0.1, 0.9, 0.9], "NOT SUPPORTED"),
        ([0.19, 0.19, 0.19], "NOT SUPPORTED"),
    ],
)
def test_verdict(gains, expected):
    assert study.verdict(gains) == expected


def test_rates_pool_points_and_gain_is_approach_minus_bounce():
    uneven = {
        "episodes": [
            {**_scores(1, points=1)["episodes"][0]},
            {**_scores(0, points=3)["episodes"][0]},
        ]
    }
    assert study.rates(uneven)["receiving_k1"] == pytest.approx(0.25)
    result = study.difference(_scores(1), _scores(3))
    assert result == {"gain": 0.5, "ci95": [0.5, 0.5]}


def _save(root, *rows):
    for row in rows:
        (root / row["job"]).mkdir()
        (root / row["job"] / "score.json").write_text(json.dumps(row))


def test_report_applies_the_rule_per_profile(tmp_path):
    _save(
        tmp_path,
        *(
            _job(f"tuned-{mode}-{pair}", k1)
            for pair in study.SEEDS
            for mode, k1 in (("bounce", 0), ("approach", 3))
        ),
        _job("recipe-bounce-1", 1),
    )
    tuned, recipe = study.report(study.collect(tmp_path)).split("**recipe PPO")
    assert "**SUPPORTED**, mean gain +75.0%" in tuned
    assert "INCOMPLETE" not in tuned
    assert "**INCOMPLETE**" in recipe


@pytest.mark.parametrize("other", [{"sha": "b"}, {"dirty": True}])
def test_report_refuses_mixed_or_uncommitted_code(tmp_path, other):
    _save(
        tmp_path, _job("tuned-bounce-1", 0), _job("tuned-approach-1", 3, **other)
    )
    with pytest.raises(ValueError, match="mixed or uncommitted"):
        study.collect(tmp_path)


def test_run_refuses_uncommitted_code_before_training(tmp_path, monkeypatch):
    reopen_paddle_ground2(monkeypatch)
    monkeypatch.setattr(study, "_git_dirty", lambda: True)
    with pytest.raises(SystemExit, match="commit the code"):
        study.run(tmp_path, "tuned-bounce-1")
    assert not list(tmp_path.iterdir())


def test_the_published_results_match_their_evidence(capsys):
    docs = Path(__file__).resolve().parents[1] / "docs"
    evidence = docs / "paddle_reach_evidence.json"
    study.main(["report", "--read", str(evidence)])
    report = capsys.readouterr().out
    tuned, recipe = report.split("**recipe PPO settings**")
    assert "**SUPPORTED**, mean gain +57.7%" in tuned
    assert "**NOT SUPPORTED**, mean gain +12.5%" in recipe
    page = (docs / "paddle_reach_reward.md").read_text(encoding="utf-8")
    assert "+57.5 / +26.5 / +89.0 points | +57.7 | Supported" in page
    assert "-24.0 / +21.9 / +39.5 points | +12.5 | Not supported" in page
    page_tuned, page_recipe = page.split("Final models, recipe settings:")
    for published, printed in ((page_tuned, tuned), (page_recipe, recipe)):
        rows = [line for line in printed.splitlines() if f", {study.STEPS:,} |" in line]
        assert len(rows) == 6
        assert all(row in published for row in rows)
    scripted = next(row for row in tuned.splitlines() if "scripted" in row)
    assert page.count(scripted) == 2
    jobs = json.loads(evidence.read_text())["jobs"]
    assert set(jobs) == {study.SCRIPTED, *study.JOBS}


def test_the_published_run_file_gives_the_tuned_setup(tmp_path):
    page = Path(__file__).resolve().parents[1] / "docs/paddle_reach_reward.md"
    blocks = page.read_text(encoding="utf-8").split("```toml\n")[1:]
    run_file = tmp_path / "run.toml"
    run_file.write_text(blocks[-1].split("```")[0])
    copied = build_train_config(
        "PaddleTennis",
        algo="PPO",
        log_dir=str(tmp_path),
        seed=0,
        config_file=run_file,
    )
    studied = study.config("tuned-approach-1", tmp_path)
    assert copied.model_kwargs == studied.model_kwargs
    envs = [cfg.env_fn() for cfg in (copied, studied)]
    try:
        first, second = (env.unwrapped._ezpickle_kwargs for env in envs)
        assert first == second and first["reach_mode"] == "approach"
    finally:
        for env in envs:
            env.close()
