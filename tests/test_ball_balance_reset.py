"""The tray's compiled limits are narrower than its default reset noise."""

import numpy as np
import pytest

from courtside_dynamics.envs import BallBalanceEnv


def test_limited_positions_are_uniform_on_the_legal_noise_interval():
    with BallBalanceEnv() as env:
        model = env.model
        assert model.joint("rotate_x").range == pytest.approx(np.deg2rad([-0.25, 0.25]))
        assert model.joint("slider_z").range == pytest.approx([0.0, 1.0])
        for seed in range(100):
            obs, _ = env.reset(seed=seed)
            draws = np.random.default_rng(seed).random(model.nq)
            assert env.observation_space.contains(obs)
            for joint in np.flatnonzero(model.jnt_limited):
                address = model.jnt_qposadr[joint]
                lo, hi = model.jnt_range[joint]
                pos = env.data.qpos[address]
                assert lo <= pos <= hi
                lower = max(env.init_qpos[address] - 0.01, lo)
                upper = min(env.init_qpos[address] + 0.01, hi)
                assert pos == pytest.approx(lower + (upper - lower) * draws[address])
            assert np.linalg.norm(env.data.joint("ball").qpos[3:]) == pytest.approx(1.0)


def test_zero_noise_and_boundaries_use_compiled_joint_addresses():
    with BallBalanceEnv() as env:
        env.reset(seed=1)
        slider = env.model.joint("slider_z")
        address = slider.qposadr[0]
        env.init_qpos[address] = slider.range[1]
        qpos, qvel = env._noisy_init_state(noise=0, respect_joint_limits=True)
        np.testing.assert_array_equal(qpos, env.init_qpos)
        np.testing.assert_array_equal(qvel, env.init_qvel)
        for _ in range(10):
            qpos, _ = env._noisy_init_state(respect_joint_limits=True)
            assert 0.99 <= qpos[address] <= 1.0
