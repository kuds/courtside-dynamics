"""Continuous receiving-only play with the original controller as a paired control."""

from collections import Counter
from dataclasses import replace

import pytest

from courtside_dynamics.envs._paddle_court import (
    _ground_action,
    scripted_ground_opponent,
    scripted_lead_charge_opponent,
)
from courtside_dynamics.envs.paddle_tennis import PaddleTennisEnv
from courtside_dynamics.envs.tennis_rules import CourtSide
from courtside_dynamics.experiments import swing_replay as replay
from courtside_dynamics.experiments.swing_control import scale_forward
from courtside_dynamics.training.paddle_diagnosis import point_record, run_episode

#: The scripted player without its full-forward swing. Shortening a full
#: swing changes nothing, because the forward limit decides its speed.
soft_stroke = _ground_action


def test_receiving_gate_tracks_relaunches_and_preserves_original_play():
    policy = soft_stroke
    with PaddleTennisEnv(points_per_episode=None, episode_len=800) as env:
        pair = replay.receiving_pair(env, policy, 1000, "a")
        original, receiving = pair["original"], pair["receiving"]
        assert original["changed_steps"] == 0
        assert original["points"][0] == receiving["points"][0]
        expected_changes = Counter()

        def direct(obs):
            action = policy(obs)
            if env._serving_side is CourtSide.A:
                return action
            scaled = scale_forward(obs, action, env._paddles[CourtSide.A], 0.25)
            if scaled[0] != action[0]:
                expected_changes[env._points_played] += 1
            return scaled

        traces, _ = run_episode(env, direct, 1000, first_server="a")
        assert set(expected_changes) == {1}
        assert [p["server"] for p in receiving["points"]] == ["A", "B", "A"]
        assert receiving["changed_steps"] == expected_changes.total()
        for i, (trace, point) in enumerate(
            zip(traces, receiving["points"], strict=True)
        ):
            assert point == {
                **point_record(trace),
                "changed_steps": expected_changes[i],
                "returns_a": 0,
                "double_hit_a": False,
            }


def test_changes_and_confirmations_follow_diverging_point_boundaries():
    with PaddleTennisEnv(points_per_episode=None, episode_len=1000) as env:
        pair = replay.receiving_pair(env, soft_stroke, 1000, "b")
    original, receiving = pair["original"], pair["receiving"]
    assert [p["returns_a"] for p in original["points"]] == [1, 1, 0]
    assert [p["returns_a"] for p in receiving["points"]] == [0, 1, 0, 0]
    assert [bool(p["changed_steps"]) for p in receiving["points"]] == [
        True,
        False,
        True,
        False,
    ]
    for arm in pair.values():
        points = arm["points"]
        assert sum(p["returns_a"] for p in points) == arm["valid_return_count_a"]
        assert sum(p["changed_steps"] for p in points) == arm["changed_steps"]


def test_paired_runs_reject_different_initial_observations_or_actions():
    with PaddleTennisEnv(points_per_episode=None, episode_len=20) as env:
        policy = scripted_lead_charge_opponent
        pair = replay.receiving_pair(env, policy, 1000, "b")
        assert pair["original"] == pair["receiving"]
        tape = []
        replay._walk(env, policy, 1000, "b", 1.0, tape=tape)
        with pytest.raises(ValueError, match="approach diverged at step 0"):
            replay._walk(
                env, policy, 1000, "a", 0.25, reference=tape, receiving_only=True
            )

        calls = 0

        def drifting_policy(obs):
            nonlocal calls
            calls += 1
            action = policy(obs)
            if calls == 2 * env.episode_len:
                action[0] += 0.01
            return action

        with pytest.raises(ValueError, match="approach diverged at step 19"):
            replay.receiving_pair(env, drifting_policy, 1000, "b")


def test_double_hit_belongs_to_last_legal_hitter():
    with PaddleTennisEnv(points_per_episode=None, episode_len=350) as env:
        (trace,), _ = run_episode(env, scripted_ground_opponent, 1000, first_server="b")
    assert [s.hitter for s in trace.shots[:2]] == [CourtSide.A, CourtSide.B]
    for count, by_a in [(1, True), (2, False)]:
        fault = replace(trace, termination="double_hit", shots=trace.shots[:count])
        assert replay._point(fault, None, changed_steps=0)["double_hit_a"] is by_a
    with pytest.raises(ValueError, match="double hit without a credited shot"):
        replay._point(
            replace(trace, termination="double_hit", shots=[]), None, changed_steps=0
        )
    with pytest.raises(ValueError, match="changed an A-served point"):
        replay._point(replace(trace, serve_side_is_policy=True), None, changed_steps=1)
