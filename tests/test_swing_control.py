"""Physical target and rules checks for the diagnostic swing modifier."""

import numpy as np
import pytest

from courtside_dynamics.envs._paddle_court import scripted_ground_opponent
from courtside_dynamics.envs.paddle_tennis import (
    PADDLE_TENNIS_OBSERVATION_NAMES,
    PaddleTennisEnv,
)
from courtside_dynamics.envs.tennis_rules import CourtSide
from courtside_dynamics.experiments.swing_control import eligible, scale_forward

A = CourtSide.A


@pytest.mark.parametrize("server", ["a", "b"])
def test_gate_tracks_only_first_playable_bounce_in_a_real_rally(server):
    with PaddleTennisEnv(points_per_episode=1) as env:
        obs, _ = env.reset(seed=1000, options={"serve_side": server})
        paddle = env._paddles[A]
        bounces = hits = 0
        changed = False
        for _ in range(env.episode_len):
            assert eligible(obs) == (bounces == 1 and hits == 0)
            action = scripted_ground_opponent(obs)
            scaled = scale_forward(obs, action, paddle, 0.5)
            if not np.array_equal(action, scaled):
                assert hits == 0 and bounces == 1
                changed = True
            # Follow the unmodified control through a second exchange.
            obs, _, terminated, truncated, _ = env.step(action)
            bounces += env._last_transition.first_bounces.count(A)
            hits += env._last_transition.valid_racket_hits.count(A)
            if hits >= 2 or terminated or truncated:
                break
        assert hits >= 2 and changed


@pytest.fixture
def bounce():
    with PaddleTennisEnv(points_per_episode=1) as env:
        obs, _ = env.reset(seed=1000, options={"serve_side": "b"})
        for _ in range(env.episode_len):
            obs, _, terminated, truncated, _ = env.step(scripted_ground_opponent(obs))
            if A in env._last_transition.first_bounces:
                yield obs, env._paddles[A]
                return
            assert not terminated and not truncated
        pytest.fail("expected a playable bounce")


@pytest.mark.parametrize(
    "x,command,gain,expected_x",
    [
        (-4.0, 0.5, 0.5, -2.45),  # Forward target crosses the home pivot.
        (-5.0, -0.4, 0.5, -4.51),  # Negative normalized action moves forward.
        (-2.0, 0.5, 0.5, -1.45),
        (-2.0, 1.0, 0.0, -2.0),
        (-7.7, 0.5, 0.01, -7.5),  # Overshoot of the lower target limit.
    ],
)
def test_world_travel_in_asymmetric_workspace(bounce, x, command, gain, expected_x):
    obs, paddle = bounce
    obs[PADDLE_TENNIS_OBSERVATION_NAMES.index("own_paddle_position_x")] = x
    action = np.array([command, -0.28, 0.72])
    obs.flags.writeable = action.flags.writeable = False
    result = scale_forward(obs, action, paddle, gain)
    assert -1 <= result[0] <= 1
    np.testing.assert_array_equal(result[1:], action[1:])
    assert paddle.targets(result)[0] == pytest.approx(
        paddle.qpos_x_for_world(expected_x)
    )


def test_identity_retreat_and_clamped_forward_target(bounce):
    obs, paddle = bounce
    obs[PADDLE_TENNIS_OBSERVATION_NAMES.index("own_paddle_position_x")] = -1.0
    retreat = np.array([0.1, 0.2, 0.3])
    np.testing.assert_array_equal(scale_forward(obs, retreat, paddle, 0.25), retreat)
    paddle.set_fence((-3.0, -0.6))
    forward = np.array([1.0, 0.2, 0.3])
    np.testing.assert_array_equal(scale_forward(obs, forward, paddle, 1), forward)
    result = scale_forward(obs, forward, paddle, 0.5)
    assert paddle.targets(result)[0] == pytest.approx(paddle.qpos_x_for_world(-0.8))
    for gain in (-0.1, 1.01, np.nan, np.inf):
        with pytest.raises(ValueError, match="gain"):
            scale_forward(obs, forward, paddle, gain)
