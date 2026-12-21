"""Timing regressions for MuJoCo's pre-integration contact cache."""

import mujoco
import numpy as np
import pytest

from courtside_dynamics.envs import BallBounceEnv


def test_downward_contact_does_not_pay_on_release():
    with BallBounceEnv(min_force=100) as env:
        env.reset(seed=3)
        rng = np.random.default_rng(3)
        for step in range(1, 23):
            _, reward, terminated, truncated, info = env.step(rng.uniform(-1, 1, 6))
            assert not (terminated or truncated)
            assert reward == 0.0
            if step == 21:
                assert info["contact_started"]
                assert info["paddle_normal_speed_at_impact"] == pytest.approx(-0.03147013)
        assert info["contact_peak_force"] > 100
        assert info["rebound_relative_speed"] > env.min_rebound_speed
        assert not info["contact_latched"]
        assert info["contact_rejection_reason"] == "passive_paddle"
        assert info["bounce_count"] == 0


@pytest.mark.parametrize(
    ("initial_velocity", "command", "expected_reward"),
    [(0.04, 1, 1.0), (0.06, -1, 0.0)],
)
def test_threshold_uses_impact_substep_and_first_free_velocity(
    initial_velocity, command, expected_reward
):
    with BallBounceEnv(min_force=100) as env:
        env.reset(seed=0)
        slider = env.model.joint("slider_z")
        ball = env.model.joint("ball_freejoint")
        qpos, qvel = env.init_qpos.copy(), env.init_qvel.copy()
        qpos[slider.qposadr[0]] = 0.2
        qvel[slider.dofadr[0]] = initial_velocity
        qpos[ball.qposadr[0] + 2] = 0.261
        qvel[ball.dofadr[0] + 2] = -2.0
        env.set_state(qpos, qvel)
        action = np.array([0, 0, 0, command, 0, 0])
        # Independent vertical trajectory. This centered strike has no
        # angular motion, so qvel directly gives the point velocity.
        shadow = mujoco.MjData(env.model)
        shadow.qpos[:] = qpos
        shadow.qvel[:] = qvel
        shadow.ctrl[:] = action
        mujoco.mj_forward(env.model, shadow)
        samples = []
        for _ in range(env.frame_skip):
            paddle_v = shadow.qvel[slider.dofadr[0]]
            relative_v = shadow.qvel[ball.dofadr[0] + 2] - paddle_v
            mujoco.mj_step(env.model, shadow)
            samples.append((shadow.ncon, paddle_v, relative_v))
        assert samples[0][0] == 0 and samples[1][0] == 1
        release = next(sample for sample in samples[2:] if sample[0] == 0)
        _, reward, _, _, info = env.step(action)
        assert info["paddle_normal_speed_at_impact"] == pytest.approx(samples[1][1])
        assert info["impact_relative_speed"] == pytest.approx(samples[1][2])
        assert info["rebound_relative_speed"] == pytest.approx(release[2])
        assert reward == expected_reward


def test_drop_uses_the_final_pose():
    with BallBounceEnv() as env:
        env.reset(seed=1)
        qpos, qvel = env.init_qpos.copy(), env.init_qvel.copy()
        qpos[env.model.joint("slider_z").qposadr[0]] = 0.2
        ball = env.model.joint("ball_freejoint")
        start = ball.qposadr[0]
        qpos[start : start + 3] = [0.5, 0, 0.207]
        qvel[ball.dofadr[0] + 2] = -2
        env.set_state(qpos, qvel)
        obs, reward, terminated, truncated, info = env.step(np.zeros(6))
        assert info["ball_paddle_height"] == pytest.approx(obs[2] - obs[16])
        assert info["ball_paddle_height"] == pytest.approx(-0.013)
        assert terminated and not truncated and reward == 0.0
