"""The three candidate controls of the next PaddleTennis version."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from courtside_dynamics.envs import _paddle_trials as trials
from courtside_dynamics.envs._paddle_court import apply_court_action
from courtside_dynamics.envs.paddle_tennis import PaddleTennisEnv
from courtside_dynamics.envs.tennis_rules import CourtSide
from courtside_dynamics.task_identity import check_task_identity
from courtside_dynamics.training.paddle_diagnosis import run_episode
from tools import paddle_task_marks as marks

ENVS = trials.TRIAL_ENVS


@pytest.fixture(params=ENVS)
def env(request):
    with ENVS[request.param](points_per_episode=None) as env:
        env.reset(seed=77_300_000)
        yield env


def _target(env, side):
    """The side-local x that a player's position servo is told to reach."""
    index = env.model.actuator(f"player_{side.label}_target_x").id
    home = -1.7 if side is CourtSide.A else 1.7
    world = home + env.data.ctrl[index]
    return world if side is CourtSide.A else -world


def _place(env, x):
    """Stand both paddles at the same side-local x."""
    env.data.joint("player_a_slide_x").qpos[0] = x + 1.7
    env.data.joint("player_b_slide_x").qpos[0] = -(x + 1.7)


def test_events_are_still_read_every_two_milliseconds(env):
    assert env.dt == pytest.approx(0.01)
    assert env.reading_interval_s == pytest.approx(0.002)
    env.step(np.zeros(3))
    assert env._latest_event_batch.substeps_sampled == 5
    assert env.data.time == pytest.approx(0.01)
    with PaddleTennisEnv() as today:
        assert today.reading_interval_s == pytest.approx(0.002)


def test_both_paddles_reach_the_new_back_edge(env):
    for side in CourtSide:
        world = env._paddles[side].physical_world_range
        near, far = sorted(abs(x) for x in world)
        assert (near, far) == pytest.approx((0.1, 7.5))
        joint = env.model.joint(f"player_{side.label}_slide_x").range
        actuator = env.model.actuator(f"player_{side.label}_target_x").ctrlrange
        np.testing.assert_allclose(joint, actuator)


def test_the_lead_time_follows_from_the_servo_and_the_control_step(env):
    actuator = env.model.actuator("player_a_target_x")
    gain, damping = actuator.gainprm[0], -actuator.biasprm[2]
    slide = env.model.joint("player_a_slide_x").damping[0]
    assert trials.LEAD_S == pytest.approx((damping + slide) / gain + env.dt / 2)


@pytest.mark.parametrize("side", CourtSide)
@pytest.mark.parametrize("x", [-6.0, -3.0, -0.4])
def test_each_control_sets_the_planned_target(side, x):
    action = np.array([0.0, 0.3, -0.2])
    for name, task in ENVS.items():
        with task() as env:
            env.reset(seed=77_300_000)
            _place(env, x)
            for command in (-1.0, -0.4, 0.0, 0.25, 1.0):
                action[0] = command
                asked = -1.7 + command * (1.6 if command >= 0 else 5.8)
                expected = {
                    "position": asked,
                    "limit": min(asked, x + 4.75 * 0.275 / 3),
                    "speed": x + command * 5 * 0.275 / 3,
                }[name]
                env._apply_side_action(side, action)
                assert _target(env, side) == pytest.approx(
                    np.clip(expected, -7.5, -0.1)
                )
                # Sideways and up stay what they are.
                sent = env.data.ctrl.copy()
                apply_court_action(env.data, env._paddles, side, action)
                first = 0 if side is CourtSide.A else 3
                np.testing.assert_array_equal(
                    sent[first + 1 : first + 3], env.data.ctrl[first + 1 : first + 3]
                )
            np.testing.assert_array_equal(action[1:], [0.3, -0.2])


@pytest.mark.parametrize(("name", "top"), [("limit", 4.75), ("speed", 5.0)])
def test_top_forward_speed(name, top):
    with ENVS[name]() as env:
        assert marks.top_speed(env) == pytest.approx(top, abs=0.1)


def test_the_bounce_does_not_depend_on_its_timing(env):
    rows = np.array(marks.rebounds(env))
    assert 0.60 <= rows.mean() <= 0.64
    assert rows.std(axis=1).max() <= 0.005


def test_the_player_that_belongs_to_a_control_rallies(env):
    assert env.opponent_controller is env.scripted_player
    (first, *_), _ = run_episode(env, env.scripted_player, 77_300_001, first_server="b")
    assert first.first_return["landed_in"]
    assert first.policy_hits >= 2
    assert first.episode_end is None


def test_policies_do_not_move_between_the_controls():
    tasks = (PaddleTennisEnv, *ENVS.values())
    assert len({task.task_id for task in tasks}) == len(tasks)
    with ENVS["limit"]() as env:
        with pytest.raises(ValueError, match="version mismatch"):
            check_task_identity(env.observation_space, ENVS["speed"], label="policy")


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
        ({"deep_shots": 29, "speed": 0.89}, ["deep shots", "simulation speed"]),
        (
            {"rebound_spread": 0.006, "rebound": 0.65},
            ["average rebound", "rebound spread"],
        ),
    ],
)
def test_pass_marks(changes, missed):
    assert marks.misses(_row(**changes), today=3.9) == missed


def test_a_task_must_not_rally_less_than_todays():
    assert marks.misses(_row(rally_returns=4.4), today=4.5) == ["rally returns"]


def test_every_control_reached_its_marks_before_ppo_trained_on_it():
    evidence = Path(__file__).resolve().parents[1] / "docs" / "paddle_task_marks.json"
    today, *rows = json.loads(evidence.read_text())
    assert today["task_id"] == PaddleTennisEnv.task_id
    assert [row["task_id"] for row in rows] == [task.task_id for task in ENVS.values()]
    for row in rows:
        assert marks.misses(row, today["rally_returns"]) == []
