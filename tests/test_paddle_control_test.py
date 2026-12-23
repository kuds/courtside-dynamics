"""The control test changes only the control, and its stated rule is applied."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from courtside_dynamics.envs._paddle_trials import TRIAL_ENVS
from courtside_dynamics.seed_ledger import (
    CONTROL_TEST,
    PASS_MARKS,
    ReservedSeedError,
    validate_seed_range,
)
from courtside_dynamics.training.artifacts import write_run_config
from tools import paddle_control_test as study
from tools import paddle_long_runs as long_runs


def _recorded(directory, cfg):
    write_run_config(cfg, str(directory))
    return json.loads((directory / "config.json").read_text())


def test_an_arm_is_a_long_run_on_its_own_task(tmp_path):
    before = _recorded(tmp_path / "long", long_runs.config("seed-4", tmp_path / "long"))
    for arm, task in TRIAL_ENVS.items():
        directory = tmp_path / arm
        cfg = study.config(f"{arm}-4", directory)
        after = _recorded(directory, cfg)
        assert cfg.seed == long_runs.SEEDS["4"] == 15_004_000
        assert cfg.total_timesteps == study.STEPS == 983_040
        for key in ("env", "evaluation_env"):
            assert after[key]["class"] == task.__name__
            assert after[key]["task_id"] == task.task_id
            kwargs = dict(after[key]["constructor_kwargs"])
            assert kwargs.pop("frame_skip") == 20
            assert kwargs == before[key]["constructor_kwargs"]
        assert after["env"]["constructor_kwargs"]["reach_mode"] == "approach"
        assert cfg.model_kwargs == long_runs.config("seed-4", directory).model_kwargs
        assert cfg.action_noise_floor == long_runs.FLOOR


def test_eight_new_or_known_seeds_and_a_block_of_its_own():
    assert list(study.SEEDS.values()) == [
        *range(15_001_000, 15_007_000, 1_000),
        15_010_000,
        15_011_000,
    ]
    assert len(study.JOBS) == 24
    for low, high in (CONTROL_TEST, PASS_MARKS):
        with pytest.raises(ReservedSeedError):
            validate_seed_range(low, high - low + 1)


@pytest.mark.parametrize(
    ("learned", "ships"),
    [
        # Today's control stays unless a new one leads it by three runs.
        ((1, 3, 3), "position"),
        ((0, 2, 2), "position"),
        ((1, 4, 3), "limit"),
        ((1, 3, 4), "speed"),
        # When both do, the limit goes in unless speed leads it by two.
        ((1, 5, 5), "limit"),
        ((1, 5, 6), "limit"),
        ((1, 5, 7), "speed"),
        ((1, 4, 6), "speed"),
        ((6, 8, 8), "position"),
        ((5, 8, 8), "limit"),
    ],
)
def test_rule(learned, ships):
    landed = {
        arm: [0.20] * count + [0.199] * (8 - count)
        for arm, count in zip(study.ARMS, learned, strict=True)
    }
    assert study.ARMS == ("position", "limit", "speed")
    assert study.verdict(landed) == ships
    landed["speed"].pop()
    assert study.verdict(landed) == "INCOMPLETE"


def _observation(bounces, command, speed, to_play=True):
    observation = np.zeros(48)
    observation[[33, 30, 29]] = bounces, 1.0, to_play
    observation[12] = speed
    observation[0] = command
    return observation


def test_what_a_policy_does_with_each_ball_it_must_return(monkeypatch):
    monkeypatch.setattr(
        study.Watched, "raw", lambda self, obs: np.array([obs[0], 0, 0])
    )
    policy = study.Watched(
        SimpleNamespace(_model=SimpleNamespace(policy=None), _normalizer=None)
    )
    for step in (
        _observation(0, -3.0, 9.0),  # before the bounce
        _observation(1, 0.5, 0.1),
        _observation(1, 1.5, 2.0),
        _observation(1, 1.0, 5.0, to_play=False),  # already hit
        _observation(1, -2.0, -0.4),  # the next ball, left alone
    ):
        policy(step)
    first = {"paddle_forward_m_s": 1.234, "landing_x_m": 4.5, "landed_in": True}
    point = SimpleNamespace(
        serve_side_is_policy=False,
        policy_hits=1,
        first_return=first,
        first_hit_observation=_observation(1, 1.5, 2.0),
        episode_step=5,
    )
    row = policy.read([point])
    assert row["balls"] == [[2.0, 1.0], [-0.4, -2.0]]
    assert row["shots"] == [[1.23, 4.5]]
    assert policy.read([point])["balls"] == []


def _job(arm, number, landed, swings=5):
    row = {
        "returns": 1,
        "rally_returns": 0,
        "receiving": [20, 20, 10, landed, 2],
        "serving": [20, 20, 10, 5, 0],
        "balls": [[1.0, 0.5]] * swings + [[0.1, -1.0]] * (100 - swings),
        "shots": [[2.0, 4.0], [3.0, None]],
    }
    scores = {
        n: {"seed_start": CONTROL_TEST[0], "episodes": [row]} for n in study.POLICIES
    }
    return {
        "schema": study.SCHEMA,
        "job": f"{arm}-{number}",
        "git": {"sha": "a", "dirty": False},
        "noise": 0.8,
        "scores": scores,
    }


def _save(root, row):
    (root / row["job"]).mkdir()
    (root / row["job"] / "score.json").write_text(json.dumps(row))


def test_report_counts_learned_runs_and_runs_that_never_swing(tmp_path):
    for number in study.SEEDS:
        _save(tmp_path, _job("position", number, landed=3))
        _save(tmp_path, _job("limit", number, landed=4, swings=50))
    assert "**INCOMPLETE**" in study.report(study.collect(tmp_path))
    for number in study.SEEDS:
        _save(tmp_path, _job("speed", number, landed=5, swings=10))
    evidence = json.loads(json.dumps(study.collect(tmp_path)))
    text = study.report(evidence)
    assert "| position | 0 of 8 | 8 of 8 |" in text
    assert "| limit | 8 of 8 | 0 of 8 |" in text
    assert "| speed | 8 of 8 | 0 of 8 |" in text
    assert "Control to ship: **limit**" in text


def test_jobs_from_two_revisions_are_refused(tmp_path):
    _save(tmp_path, _job("limit", "1", landed=4))
    _save(
        tmp_path, _job("limit", "2", landed=4) | {"git": {"sha": "b", "dirty": False}}
    )
    with pytest.raises(ValueError, match="mixed"):
        study.collect(tmp_path)


def test_the_published_results_match_their_evidence(capsys):
    docs = Path(__file__).resolve().parents[1] / "docs"
    study.main(["report", "--read", str(docs / "paddle_control_evidence.json")])
    printed = capsys.readouterr().out
    assert "Control to ship: **limit**" in printed
    page = (docs / "paddle_control_test.md").read_text(encoding="utf-8")
    rows = [line for line in printed.splitlines() if line.startswith("| ")]
    # Two tables per control, then the learned runs.
    assert len(rows) == 3 * (1 + 8 + 1 + 1 + 8) + 4
    assert [row for row in rows if row not in page] == []
