"""Free-ball world angular velocities agree with MuJoCo through contact."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from courtside_dynamics.envs import BallBounceEnv, HumanoidTennisCoopEnv, WallBallEnv
from courtside_dynamics.task_identity import check_task_identity, task_identity

# First three spin slots and an initial position 5 mm above the impact surface.
# BallBounce strikes the flat paddle. The other balls strike the court.
_CASES = [
    (BallBounceEnv, "ball_freejoint", 18, (0, 0, 0.065), 0.070),
    (WallBallEnv, "ball_x", 17, (0, 0, 0.075), 0.341),
    (HumanoidTennisCoopEnv, "ball_free", 178, (3, 0, 0.0385), 0.170),
]


def _world_spin(env, joint):
    velocity = np.empty(6)
    mujoco.mj_objectVelocity(
        env.model, env.data, mujoco.mjtObj.mjOBJ_BODY, int(joint.bodyid[0]), velocity, 0
    )
    return velocity[:3]


@pytest.mark.parametrize("cls,name,index,position,vx", _CASES)
def test_opposite_world_spin_distinguishes_identical_local_spin(
    cls, name, index, position, vx
):
    observations = []
    for sign in (1, -1):
        with cls() as env:
            env.reset(seed=17)
            assert env.observation_id.endswith("/2")
            assert env.observation_names[index : index + 3] == (
                "ball_world_spin_x",
                "ball_world_spin_y",
                "ball_world_spin_z",
            )
            joint = env.model.joint(name)
            p, d = int(joint.qposadr[0]), int(joint.dofadr[0])
            qpos, qvel = env.data.qpos.copy(), env.data.qvel.copy()
            if cls is BallBounceEnv:
                qpos[:p] = qvel[:d] = 0  # Level the paddle and hold still.
            qpos[p : p + 3] = position
            qpos[p + 3 : p + 7] = [1, 0, 0, 0] if sign == 1 else [0, 0, 0, 1]
            qvel[d : d + 6] = [0, 0, -2, 0, 30, 0]
            env.set_state(qpos, qvel)
            observations.append(env._get_obs())
            world = _world_spin(env, joint)
            np.testing.assert_allclose(world, [0, sign * 30, 0])
            np.testing.assert_allclose(observations[-1][index : index + 3], world)

            after, _, terminated, truncated, _ = env.step(
                np.zeros(env.action_space.shape)
            )
            assert not (terminated or truncated)
            assert env.data.qvel[d + 2] > 0
            assert env.data.qvel[d] == pytest.approx(sign * vx, abs=0.001)
            # Refresh derived quantities only after obtaining the policy input.
            mujoco.mj_forward(env.model, env.data)
            np.testing.assert_allclose(
                after[index : index + 3], _world_spin(env, joint), atol=1e-12, rtol=0
            )
    assert np.flatnonzero(observations[0] != observations[1]).tolist() == [index + 1]


@pytest.mark.parametrize("cls,name,index", [case[:3] for case in _CASES])
def test_arbitrary_spin_uses_the_integrated_pose_without_mutating_state(
    cls, name, index
):
    with cls() as env:
        env.reset(seed=11)
        joint = env.model.joint(name)
        ball = env.data.joint(name)
        # This quaternion cycles x -> y -> z. The cached rotation is stale.
        ball.qpos[3:7] = (0.5, 0.5, 0.5, 0.5)
        ball.qvel[3:6] = (-9, 5, 3)
        before = env.state_vector()
        observed = env._get_obs()[index : index + 3]
        np.testing.assert_array_equal(env.state_vector(), before)
        np.testing.assert_array_equal(observed, [3, -9, 5])
        mujoco.mj_forward(env.model, env.data)
        np.testing.assert_allclose(
            observed, _world_spin(env, joint), atol=1e-12, rtol=0
        )


@pytest.mark.parametrize("cls", [case[0] for case in _CASES])
def test_current_policy_space_rejects_untagged_and_local_spin_inputs(cls):
    with cls() as env:
        space = env.observation_space
        assert task_identity(space) == {
            "task_id": cls.task_id,
            "observation_id": cls.observation_id,
        }
        previous = {**task_identity(space), "observation_id": cls.observation_id[:-1] + "1"}
        for historical in ({}, previous):
            with pytest.raises(ValueError, match="task or observation version mismatch"):
                check_task_identity(historical, space, label="policy")
