"""The mechanics of paddle-tennis-ground/3 and the tool that measures them."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from courtside_dynamics.envs._paddle_court import (
    FORWARD_LIMIT,
    FRAME_SKIP,
    LEAD_S,
    PaddleCourtScene,
    PaddleCourtServe,
    apply_court_action,
    scripted_block_witness,
    scripted_lob_witness,
    scripted_reach_camper_witness,
)
from courtside_dynamics.envs.paddle_tennis import PaddleTennisEnv
from courtside_dynamics.envs.tennis_rules import CourtSide
from courtside_dynamics.training.paddle_diagnosis import run_episode
from tools import paddle_task_marks as marks

PUBLISHED = Path(__file__).resolve().parents[1] / "docs" / "paddle_task_marks.json"


@pytest.fixture
def env():
    with PaddleTennisEnv(points_per_episode=None) as env:
        env.reset(seed=77_300_000)
        yield env


def test_events_are_read_every_two_milliseconds(env):
    assert env.dt == pytest.approx(0.01)
    assert env.reading_interval_s == pytest.approx(0.002)
    env.step(np.zeros(3))
    assert env._latest_event_batch.substeps_sampled == 5
    assert env.data.time == pytest.approx(0.01)
    # The court without an environment keeps the same times.
    scene = PaddleCourtScene()
    scene.serve(
        PaddleCourtServe(), serving_side=CourtSide.A, rng=np.random.default_rng(0)
    )
    assert scene.step_control_frame(1).substeps_sampled == 5
    assert scene.data.time == pytest.approx(0.01)


def test_the_physics_step_is_part_of_the_task():
    with PaddleTennisEnv(frame_skip=FRAME_SKIP) as env:
        assert env.dt == pytest.approx(0.01)
    # Gymnasium compares the control rate with the render rate.
    with pytest.raises(AssertionError):
        PaddleTennisEnv(frame_skip=5)


def test_both_paddles_reach_one_metre_behind_the_baseline(env):
    for side in CourtSide:
        slide = env.data.joint(f"player_{side.label}_slide_x").qpos[0]
        origin = env._paddles[side].world_x(env.data) - slide
        ends = env.model.actuator(f"player_{side.label}_target_x").ctrlrange
        near, far = sorted(abs(origin + ends))
        assert (near, far) == pytest.approx((0.1, env._rules.court.half_length + 1.0))


def test_the_lead_time_follows_from_the_servo_and_the_control_step(env):
    actuator = env.model.actuator("player_a_target_x")
    gain, damping = actuator.gainprm[0], -actuator.biasprm[2]
    slide = env.model.joint("player_a_slide_x").damping[0]
    assert LEAD_S == pytest.approx((damping + slide) / gain + env.dt / 2)


@pytest.mark.parametrize("side", CourtSide)
@pytest.mark.parametrize("x", [-7.0, -3.0, -0.4])
def test_the_limit_only_holds_back_a_forward_target(env, side, x):
    # Stand both paddles at the same side-local x.
    env.data.joint("player_a_slide_x").qpos[0] = x + 1.7
    env.data.joint("player_b_slide_x").qpos[0] = -(x + 1.7)
    scene = PaddleCourtScene()
    scene.data.qpos[:] = env.data.qpos
    index = env.model.actuator(f"player_{side.label}_target_x").id
    sign = 1 if side is CourtSide.A else -1
    for command in (-1.0, -0.4, 0.0, 0.25, 1.0):
        action = np.array([command, 0.3, -0.2])
        env._apply_side_action(side, action)
        np.testing.assert_array_equal(action, [command, 0.3, -0.2])
        asked = -1.7 + command * (1.6 if command >= 0 else 5.8)
        target = -1.7 + sign * env.data.ctrl[index]
        assert target == pytest.approx(min(asked, x + 4.75 * 0.275 / 3))
        # Sideways and up have no limit.
        assert sign * env.data.ctrl[index + 1] == pytest.approx(0.3 * 3.0)
        assert env.data.ctrl[index + 2] == pytest.approx(-0.2 * 0.9)
        apply_court_action(scene.data, scene.paddles, side, action)
        np.testing.assert_array_equal(scene.data.ctrl, env.data.ctrl)


def test_top_forward_speed(env):
    assert marks.top_speed(env) == pytest.approx(FORWARD_LIMIT, abs=0.1)


def test_holding_full_forward_still_returns_a_serve(env, monkeypatch):
    monkeypatch.setattr(marks, "SERVES", 2)
    assert [marks.full_forward(env, server) for server in "ba"] == [2, 2]


def test_the_bounce_does_not_depend_on_its_timing(env):
    rows = np.array(marks.rebounds(env))
    assert 0.60 <= rows.mean() <= 0.64
    assert rows.std(axis=1).max() <= 0.005


def test_the_scripted_player_rallies(env):
    assert env.opponent_controller is env.scripted_player
    (first, *_), _ = run_episode(env, env.scripted_player, 77_300_001, first_server="b")
    assert first.first_return["landed_in"]
    assert first.policy_hits >= 2
    assert first.episode_end is None


@pytest.mark.parametrize(
    ("player", "outcomes"),
    [
        (scripted_block_witness, {"failed_to_cross", "net"}),
        (scripted_lob_witness, {"out"}),
    ],
)
def test_the_poor_players_hit_the_ball_and_miss_the_court(player, outcomes):
    shots = []
    with PaddleTennisEnv() as env:
        for seed in range(82_000_100, 82_000_110):
            (point,), _ = run_episode(env, player, seed, first_server="b")
            assert point.policy_hits >= 1
            shots.append(point.first_return["outcome"])
    assert sum(shot in outcomes for shot in shots) >= 7


def test_the_camper_stands_at_the_landing_depth_and_never_hits():
    with PaddleTennisEnv(reach_shaping=0.25) as env:
        for seed in range(82_000_100, 82_000_105):
            observation, _ = env.reset(seed=seed, options={"serve_side": "b"})
            paid, done = 0.0, False
            while not done:
                action = scripted_reach_camper_witness(observation)
                observation, _, ended, late, info = env.step(action)
                paid += info["rew_reach"]
                done = ended or late
            assert observation[9] == pytest.approx(-4.55, abs=0.01)
            assert info["episode_legal_hit_count_a"] == 0
            assert paid > 0


def test_the_deep_shots_are_the_fifty_of_the_plan():
    shots = json.loads(marks.DEEP_SHOTS.read_text())
    depth, side = np.array([shot["landing"] for shot in shots]).T
    assert len(shots) == 50
    assert depth.min() >= 6.0 and depth.max() < 6.5
    assert np.abs(side).max() <= 2.0


def _row(**changes):
    row = {
        "task": "limit",
        "rally_returns": 4.4,
        "first_in": 0.95,
        "second_hit": 0.90,
        "unsafe": 0,
        "deep_shots": 47,
        "full_forward": [56, 56],
        "top_speed": 4.74,
        "rebound": 0.614,
        "rebound_spread": 0.0044,
        "speed": 0.94,
    }
    return row | changes


@pytest.mark.parametrize(
    ("changes", "missed"),
    [
        ({}, []),
        ({"rally_returns": 4.09}, ["rally returns"]),
        ({"full_forward": [54, 52]}, []),
        ({"full_forward": [56, 51]}, ["full forward"]),
        ({"top_speed": 4.6}, ["top speed"]),
        ({"task": "current", "top_speed": 4.6}, ["top speed"]),
        ({"deep_shots": 29, "speed": 0.89}, ["deep shots", "simulation speed"]),
        (
            {"rebound_spread": 0.006, "rebound": 0.65},
            ["average rebound", "rebound spread"],
        ),
    ],
)
def test_pass_marks(changes, missed):
    assert marks.misses(_row(**changes), today=3.9) == missed


def test_a_task_must_not_rally_less_than_the_one_it_replaced():
    assert marks.misses(_row(rally_returns=4.4), today=4.5) == ["rally returns"]


def test_every_control_reached_its_marks_before_ppo_trained_on_it():
    today, *rows = json.loads(PUBLISHED.read_text())
    assert today["task_id"] == "paddle-tennis-ground/2"
    assert [row["task"] for row in rows] == ["position", "limit", "speed"]
    for row in rows:
        assert row["task_id"] == f"paddle-tennis-ground/3-trial-{row['task']}"
        assert marks.misses(row, today["rally_returns"]) == []


def test_the_current_task_measures_like_the_limit_trial(env, tmp_path, capsys):
    """Only the marks that take no rally. The tool measures the others."""
    (limit,) = [r for r in json.loads(PUBLISHED.read_text()) if r["task"] == "limit"]
    kept = np.array(marks.rebounds(env))
    measured = {
        "top_speed": marks.top_speed(env),
        "deep_shots": marks.deep_shots(env),
        "rebound": float(kept.mean()),
        "rebound_spread": float(kept.std(axis=1).max()),
    }
    assert measured == pytest.approx({key: limit[key] for key in measured}, rel=1e-6)
    # A row without a simulation speed still gets a verdict.
    row = {key: value for key, value in limit.items() if key != "speed"} | measured
    path = tmp_path / "marks.json"
    path.write_text(json.dumps(row | {"task": marks.CURRENT}))
    marks.main(["report", str(PUBLISHED), str(path)])
    last = capsys.readouterr().out.splitlines()[-1]
    assert last.startswith("| current | 4.23 |") and last.endswith("| – | none |")
