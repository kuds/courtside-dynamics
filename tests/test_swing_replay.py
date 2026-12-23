"""Check isolated swing replays against direct closed-loop controls."""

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


def test_second_point_replay_matches_direct_intervention_and_stops(monkeypatch):
    monkeypatch.setattr(replay, "GAINS", {"25": 0.25})
    policy = soft_stroke
    with PaddleTennisEnv(points_per_episode=None, episode_len=800) as env:
        result = replay.isolated(env, policy, 1000, "a")
        original = result["original"]["points"]
        assert [b["point_index"] for b in result["branches"]] == [0, 1]
        branch = result["branches"][1]
        changed = []

        def direct(obs):
            action = policy(obs)
            if env._points_played == 0:
                return action
            shorter = scale_forward(obs, action, env._paddles[CourtSide.A], 0.25)
            if shorter[0] != action[0]:
                changed.append(env.step_number + 1)
            return shorter

        (first, second), _ = run_episode(
            env, direct, 1000, first_server="a", point_limit=2
        )
        assert point_record(first) == original[0]
        assert first.episode_step < changed[0] == branch["first_change_step"]
        assert branch["variants"]["25"] == {
            "changed_steps": len(changed),
            "point": point_record(second),
        }
        assert (
            second.first_return["bounce_gap_xy_m"]
            == original[1]["first_return"]["bounce_gap_xy_m"]
        )
        assert second.episode_end is None
        assert env.step_number == second.episode_step < env.episode_len


def test_replay_checks_the_intervention_observation_before_changing_target():
    with PaddleTennisEnv(points_per_episode=None, episode_len=125) as env:
        tape = []
        policy = soft_stroke
        replay._walk(env, policy, 1000, "b", 1.0, tape=tape)
        paddle = env._paddles[CourtSide.A]
        start = next(
            i
            for i, (obs, action) in enumerate(tape)
            if scale_forward(obs, action, paddle, 0.5)[0] != action[0]
        )
        tape[start][0][0] += 0.001
        with pytest.raises(ValueError, match="approach diverged"):
            replay._branch(env, policy, 1000, "b", tape, 0, start, 0.5)


def test_point_landing_must_agree_with_confirmation_delta():
    with PaddleTennisEnv(points_per_episode=None, episode_len=350) as env:
        (trace,), _ = run_episode(env, scripted_ground_opponent, 1000, first_server="b")
    assert replay._point(trace, None)["first_return"]["landed_in"]
    damaged = replace(trace, episode_valid_return_count_a=trace.episode_rally_returns_a)
    with pytest.raises(ValueError, match="inconsistent point"):
        replay._point(damaged, None)
    with pytest.raises(ValueError, match="inconsistent point"):
        replay._point(trace, trace)


def test_prebounce_volley_and_unplayable_partial_point_need_no_replay():
    with PaddleTennisEnv(points_per_episode=None, episode_len=100) as env:
        policy = scripted_lead_charge_opponent
        result = replay.isolated(env, policy, 1000, "b")
        original = result["original"]
        volley, partial = original["points"]
        assert volley["termination"] == "volley_return"
        assert partial["partial"] and original["stop_reason"] == "timeout"
        assert not result["branches"]
        arms = replay.continuous(env, policy, 1000, "b")
        assert set(arms) == {"100", *replay.GAINS}
        assert all(arm == original for arm in arms.values())


def test_point_limit_requires_positive_integer():
    with PaddleTennisEnv(points_per_episode=None) as env:
        for invalid in (0, -1, True, 1.5):
            with pytest.raises(ValueError, match="point_limit"):
                run_episode(env, scripted_ground_opponent, 1000, point_limit=invalid)
