"""The plain view hides only its ten values, and the study's rule holds."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from courtside_dynamics.envs import PADDLE_TENNIS_OBSERVATION_NAMES, PaddleTennisEnv
from courtside_dynamics.envs._paddle_plain_view import HIDDEN, PlainViewEnv
from courtside_dynamics.envs.tennis_rules import CourtSide
from courtside_dynamics.experiments import paddle_ground2
from courtside_dynamics.task_identity import check_task_identity
from courtside_dynamics.training.artifacts import write_run_config
from tools import paddle_limit_runs as limit
from tools import paddle_plain_view as study

NAMES = PADDLE_TENNIS_OBSERVATION_NAMES
HIDDEN_AT = [NAMES.index(name) for name in HIDDEN]


def _play(env, seed, side):
    """A scripted episode as (observation, reward, state) steps."""
    observation, _ = env.reset(seed=seed, options={"serve_side": side})
    steps = [(observation, 0.0, env.data.qpos.copy())]
    done = False
    while not done:
        action = env.scripted_player(observation)
        observation, reward, terminated, truncated, _ = env.step(action)
        steps.append((observation, reward, env.data.qpos.copy()))
        done = terminated or truncated
    return steps


@pytest.mark.parametrize("side", ["a", "b"])
def test_only_the_ten_values_differ_and_the_game_is_the_same(side):
    envs = [
        cls(**paddle_ground2.EVALUATION_ENV) for cls in (PaddleTennisEnv, PlainViewEnv)
    ]
    full, plain = (_play(env, 82_000_300, side) for env in envs)
    assert len(full) == len(plain) == 1_501
    seen = np.array([step[0] for step in full])
    shown = np.array([step[0] for step in plain])
    assert (shown[:, HIDDEN_AT] == 0.0).all()
    # Each of them says something in the full view, except that a terminal
    # phase is never shown when the points go on.
    silent = {name for name in HIDDEN if not seen[:, NAMES.index(name)].any()}
    assert silent <= {"rally_phase_terminal", "own_is_serving"}
    seen[:, HIDDEN_AT] = 0.0
    np.testing.assert_array_equal(shown, seen)
    for a, b in zip(full, plain, strict=True):
        assert a[1] == b[1]
        np.testing.assert_array_equal(a[2], b[2])
    # The opponent still sees everything.
    opponent = envs[1].observation_for_side(CourtSide.B)
    np.testing.assert_array_equal(opponent, envs[0].observation_for_side(CourtSide.B))
    assert opponent[HIDDEN_AT].any()


def test_a_serve_and_a_return_look_alike_until_the_hit():
    """The flags that stay take the same values for both kinds of ball."""
    env = PlainViewEnv(**paddle_ground2.EVALUATION_ENV)
    flags = slice(
        NAMES.index("rally_phase_initial_feed"), NAMES.index("rally_count") + 1
    )
    returner = NAMES.index("expected_returner_is_own")
    seen = {"served": set(), "returned": set()}
    for side in "ab":
        observation, _ = env.reset(seed=82_000_301, options={"serve_side": side})
        for _ in range(1_000):
            count = env._rules.snapshot().legal_hit_count_b
            if observation[returner]:
                kind = "returned" if count else "served"
                seen[kind].add(tuple(observation[flags]))
            observation, *_ = env.step(env.scripted_player(observation))
    assert seen["served"] == seen["returned"]
    assert len(seen["served"]) == 3  # before the net, after it, after the bounce


def test_policies_do_not_move_between_the_views():
    boxes = [cls().observation_space for cls in (PaddleTennisEnv, PlainViewEnv)]
    for recorded, target in (boxes, boxes[::-1]):
        with pytest.raises(ValueError, match="observation version mismatch"):
            check_task_identity(recorded, target, label="policy")


def _differences(one, other, path=""):
    if isinstance(one, dict) and isinstance(other, dict):
        return {
            name
            for key in one.keys() | other.keys()
            for name in _differences(one.get(key), other.get(key), f"{path}/{key}")
        }
    return set() if one == other else {path}


def test_the_runs_are_the_constant_runs_on_the_plain_view(tmp_path):
    recorded = []
    for name, cfg in (
        ("plain", study.config("plain-4", tmp_path)),
        ("constant", limit.config("constant-4", tmp_path)),
    ):
        write_run_config(cfg, str(tmp_path / name))
        payload = json.loads((tmp_path / name / "config.json").read_text())
        payload.pop("timestamp_utc")
        recorded.append(payload)
    plain, constant = recorded
    assert plain["train_config"]["total_timesteps"] == study.STEPS == 3_006_464
    assert plain["train_config"]["seed"] == 15_015_000
    assert _differences(plain, constant) == {
        "/env/class",
        "/env/observation_id",
        "/evaluation_env/class",
        "/evaluation_env/observation_id",
        "/comparability_key/observation_id",
        # The distance to the nearest protocol counts the class and the view.
        "/comparability_key/eval_protocol/differs",
        "/comparability_key/eval_protocol/fingerprint",
    }


@pytest.mark.parametrize(
    ("flags", "plain", "expected"),
    [
        ([1, 1, 1, 1, 1, 1], [2, 2, 2, 2, 2, 0], "PLAIN"),
        ([2, 2, 2, 2, 2, 0], [1, 1, 1, 1, 1, 1], "FLAGS"),
        # A tie counts for neither.
        ([0, 0, 1, 1, 1, 1], [0, 0, 2, 2, 2, 2], "NO CLEAR DIFFERENCE"),
        ([1, 1, 1, 1, 1, 1], [2, 2, 2, 2, 2], "INCOMPLETE"),
    ],
)
def test_the_rule(flags, plain, expected):
    assert study.better({"flags": flags, "plain": plain}) == expected


def _scored(landed):
    row = {
        "returns": 5 + landed,
        "rally_returns": 0,
        "receiving": [20, 20, 10, 5, 2],
        "serving": [20, 20, 10, 4, 0],
    }
    return {"seed_start": 83_000_000, "episodes": [row]}


def _job(job, landed, sha="a", steps=study.SCORED):
    return {
        "schema": study.SCHEMA,
        "job": job,
        "git": {"sha": sha, "dirty": False},
        "noise": {str(step): 0.25 for step in steps},
        "scores": {str(step): _scored(landed) for step in steps},
    }


def _save(root, *rows):
    for row in rows:
        (root / row["job"]).mkdir()
        (root / row["job"] / "score.json").write_text(json.dumps(row))


def test_the_rule_reads_the_policies_at_two_million_steps(tmp_path):
    assert study.VERDICT == 1_966_080
    other = {"jobs": {f"constant-{n}": _job(f"constant-{n}", 1) for n in limit.SEEDS}}
    *first, last = study.JOBS
    rows = [_job(job, 2) for job in first] + [_job(last, 0)]
    for row in rows:  # The other policies would say the opposite.
        row["scores"][str(limit.SCORED[0])] = _scored(0)
        row["scores"][str(limit.STEPS)] = _scored(0)
    _save(tmp_path, *rows[:-1])
    assert "**INCOMPLETE**" in study.report(study.collect(tmp_path), other)
    _save(tmp_path, rows[-1])
    text = study.report(json.loads(json.dumps(study.collect(tmp_path))), other)
    assert "| flags, 2M | 1.00 | 0.00 | 25.0% | 20.0% | 10.0% |" in text
    assert "| plain, 2M | 1.67 | 0.00 | 25.0% | 20.0% | 10.0% |" in text
    assert "| plain, 3M | 0.00 | 0.00 | 25.0% | 20.0% | 10.0% |" in text
    assert "More returned balls landed at 2M, by the rule: **PLAIN**" in text


def test_returned_balls_are_counted_the_same_from_pooled_scores():
    """1.17 returns a game over 100 games, 117 of them against serves, is none."""
    row = {"returns": 1.17, "receiving": [300, 200, 150, 117, 0]}
    assert study.returned_landed({"episodes": [row], "pooled": 100}) == 0.0
    row = {"returns": 1.18, "receiving": [300, 200, 150, 117, 0]}
    assert study.returned_landed({"episodes": [row], "pooled": 100}) == 0.01
    rows = [{"returns": n, "receiving": [3, 3, 2, 1, 0]} for n in (1, 2, 4)]
    assert study.returned_landed({"episodes": rows}) == pytest.approx(4 / 3)


def test_jobs_from_two_revisions_are_refused(tmp_path):
    _save(tmp_path, _job("plain-1", 1), _job("plain-2", 1, sha="b"))
    with pytest.raises(ValueError, match="mixed"):
        study.collect(tmp_path)


def test_run_refuses_uncommitted_code_before_training(tmp_path, monkeypatch):
    monkeypatch.setattr(study, "_git_dirty", lambda: True)
    with pytest.raises(SystemExit, match="commit the code"):
        study.run(tmp_path, "plain-1")
    assert list(tmp_path.iterdir()) == []
    assert Path(study.EVIDENCE).name == "paddle_limit_evidence.json"


def test_the_published_results_match_their_evidence(capsys):
    docs = Path(__file__).resolve().parents[1] / "docs"
    study.main(["report", "--read", str(docs / "paddle_plain_evidence.json")])
    printed = capsys.readouterr().out
    assert "INCOMPLETE" not in printed
    page = (docs / "paddle_plain_view.md").read_text(encoding="utf-8")
    rows = [line for line in printed.splitlines() if line.startswith("| ")]
    # Six runs per view, then both views at three steps.
    assert len(rows) == 2 * (1 + 6) + 1 + 6
    assert [row for row in rows if row not in page] == []
    # The page gives the verdict in its own words around the same line.
    assert printed.splitlines()[-1] in page
