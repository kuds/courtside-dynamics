"""Refunded advances must be zero in the reward ledger and terminal state."""

import mujoco
import numpy as np
import pytest

from courtside_dynamics.envs import WallBallEnv


@pytest.mark.parametrize("failure", ["timeout", "qpos", "qvel", "ctrl", "action", "substep"])
def test_terminal_observation_reflects_refund(failure, monkeypatch):
    with WallBallEnv(episode_len=3, track_shaping_scale=1.0) as env:
        env.reset(seed=0)
        action = np.zeros(3)
        total = 0.0
        for _ in range(2):
            previous, reward, terminated, truncated, _ = env.step(action)
            total += reward
            assert not (terminated or truncated)
        index = env.observation_names.index("pending_advance")
        assert previous[index] == pytest.approx(total)
        assert total > 0
        before = env.data.time

        if failure == "action":
            action[0] = np.nan
        elif failure == "substep":
            original = mujoco.mj_step

            def break_solve(model, data):
                original(model, data)
                data.qpos[env._ball_qposadr] = np.nan

            monkeypatch.setattr(mujoco, "mj_step", break_solve)
        elif failure != "timeout":
            slot = env._ball_qposadr if failure == "qpos" else 0
            getattr(env.data, failure)[slot] = np.nan

        obs, reward, terminated, truncated, info = env.step(action)
        assert total + reward == pytest.approx(0.0)
        assert obs[index] == env._pending_bonus == env._pending_shaping == 0.0
        assert np.isfinite(obs).all()
        assert env.step_number == 3
        assert truncated == info["term_timeout"] == (failure == "timeout")
        assert terminated == info["term_nonfinite"] == (failure != "timeout")
        if failure != "timeout":
            elapsed = env.model.opt.timestep if failure == "substep" else 0.0
            assert env.data.time == pytest.approx(before + elapsed)
            previous[index] = 0.0
            np.testing.assert_array_equal(obs, previous)
