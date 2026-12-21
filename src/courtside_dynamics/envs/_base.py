"""Shared plumbing for the Courtside Dynamics MuJoCo environments.

Every env in the curriculum renders the same way (100 fps, the standard
mode trio), truncates on an internal ``episode_len`` counter, applies the
same small uniform state noise on reset, and builds its observation from
interleaved per-joint ``qpos``/``qvel`` blocks. Those pieces live here so
each env file only contains what is actually unique to it: the reward
function, the termination rule, and the observation layout.

Also here, because every env (and every future env) needs them and each
had started growing its own copy: the constructor validators, the
piecewise normalized-action mapping and its inverse, and the
last-finite-observation guard that keeps a blown-up simulation from
feeding NaNs into ``VecNormalize``'s running statistics.
"""
from __future__ import annotations

import math
from typing import Any

import mujoco
import numpy as np
from gymnasium import Env, spec
from gymnasium.envs.mujoco import MujocoEnv
from gymnasium.spaces import Box
from gymnasium.utils import EzPickle
from gymnasium.wrappers import TimeLimit

from courtside_dynamics.task_identity import task_identity


def internal_horizon(env: Env) -> Env:
    """Apply a requested Gymnasium limit before the first reset.

    Gymnasium consumes max_episode_steps in make(), then applies TimeLimit
    outside the environment. Replace it with our internal horizon so that
    truncation, escrow refunds and the observation clock always agree.
    """
    inner = env.env if isinstance(env, TimeLimit) else env
    assert inner.spec is not None
    # The returned EnvSpec must apply the same check when passed back to
    # make() with a fresh limit. A plain function leaves no wrapper trace.
    inner.spec.additional_wrappers = spec(inner.spec.id).additional_wrappers
    if not isinstance(env, TimeLimit):
        return env
    assert env.spec is not None and env.spec.max_episode_steps is not None
    limit = env.spec.max_episode_steps
    base = env.unwrapped
    assert isinstance(base, CourtsideMujocoEnv) and base.spec is not None
    assert isinstance(base, EzPickle)
    try:
        if "episode_len" in base.spec.kwargs and limit != base.episode_len:
            raise ValueError(
                f"max_episode_steps={limit} conflicts with episode_len={base.episode_len}"
            )
        base.episode_len = limit
    except (TypeError, ValueError):
        env.close()
        raise
    # Gym wrappers cache their own EnvSpec copies. Keep recreations from
    # the returned spec and EzPickle worker clones on the same horizon.
    base._ezpickle_kwargs["episode_len"] = limit
    inner.spec.kwargs["episode_len"] = limit
    base.spec.kwargs["episode_len"] = limit
    return inner


def finite_nonnegative(name: str, value: float) -> float:
    """Validate a constructor scalar: finite and ``>= 0``."""
    result = float(value)
    if not math.isfinite(result) or result < 0.0:
        raise ValueError(f"{name} must be finite and non-negative")
    return result


def finite_positive(name: str, value: float) -> float:
    """Validate a constructor scalar: finite and ``> 0``."""
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return result


BALL_WORLD_SPIN_NAMES = tuple(f"ball_world_spin_{axis}" for axis in "xyz")


def ball_world_spin(
    data: mujoco.MjData, qposadr: int, dofadr: int, *, normalize_quaternion: bool = False
) -> np.ndarray:
    """Rotate the free ball's body-local angular velocity into world coordinates.

    Use the integrated pose. The derived MuJoCo body fields can still refer
    to the previous substep after mj_step. WallBall perturbs every reset
    coordinate, so normalize its quaternion on a private copy as mj_forward
    does when computing the body transform.
    """
    rotation = data.qpos[qposadr + 3 : qposadr + 7]
    if normalize_quaternion:
        rotation = rotation.copy()
        mujoco.mju_normalize4(rotation)
    result = np.empty(3, dtype=np.float64)
    mujoco.mju_rotVecQuat(result, data.qvel[dofadr + 3 : dofadr + 6], rotation)
    return result


def piecewise_targets(
    normalized: np.ndarray,
    low: np.ndarray,
    home: np.ndarray,
    high: np.ndarray,
) -> np.ndarray:
    """Map normalized ``[-1, 1]`` actions to targets around a home pose.

    Each half of the action range scales independently, so action zero
    is exactly ``home`` even when the physical limits are asymmetric
    around it -- the calibrated mapping both the wall-ball paddle and
    the humanoid PD targets use. Callers clip/validate ``normalized``
    first; this is the pure mapping.
    """
    normalized = np.asarray(normalized, dtype=np.float64)
    positive_span = np.asarray(high, dtype=np.float64) - home
    negative_span = np.asarray(home, dtype=np.float64) - low
    return np.where(
        normalized >= 0.0,
        home + normalized * positive_span,
        home + normalized * negative_span,
    )


def invert_piecewise_target(
    target: float,
    low: float,
    home: float,
    high: float,
    *,
    span_floor: float = 1e-9,
) -> float:
    """Invert :func:`piecewise_targets` for one scalar world target.

    ``span_floor`` keeps the inversion finite when a caller legally
    pivots ``home`` onto a mapping endpoint (zeroing one half-span);
    the result is clipped to the action range. Scripted controllers
    and certification probes use this instead of hand-inverting the
    env's mapping -- a hand inversion against a stale mapping is
    exactly the silent miscalibration behind the retired-map oracle
    result in review 20260727_233859.
    """
    span = (high - home) if target >= home else (home - low)
    return float(
        np.clip((target - home) / max(span, span_floor), -1.0, 1.0)
    )


class CourtsideMujocoEnv(MujocoEnv):
    """Base class for the curriculum envs.

    Subclasses implement ``_step`` / ``reset_model`` / ``_get_obs`` as
    usual, call :meth:`_noisy_init_state` from ``reset_model``, and can
    use :meth:`_joints_obs` to assemble the per-joint part of the
    observation vector.
    """

    metadata = {  # noqa: RUF012 — gymnasium.Env declares metadata without ClassVar
        "render_modes": [
            "human",
            "rgb_array",
            "depth_array",
        ],
        "render_fps": 100,
    }

    # Gates and schedules use force=False. Only opt in settings the env
    # reads again or whose setter also updates all derived state.
    live_settings = frozenset({"episode_len"})

    def set_wrapper_attr(self, name: str, value: Any, *, force: bool = True) -> bool:
        """Reject unsupported curriculum writes without changing the environment."""
        if not force and name not in self.live_settings:
            return False
        return super().set_wrapper_attr(name, value, force=force)

    def __init__(
        self,
        model_path: str,
        episode_len: int,
        obs_dim: int,
        frame_skip: int = 5,
        **kwargs: Any,
    ) -> None:
        self.episode_len = episode_len
        observation_space = Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float64
        )
        # SB3 embeds this space in the policy and the normalizer. A shape
        # match cannot establish that the input coordinates still agree.
        for name, version in task_identity(self).items():
            setattr(observation_space, name, version)
        MujocoEnv.__init__(
            self,
            model_path,
            frame_skip,
            observation_space=observation_space,
            **kwargs,
        )
        self.step_number = 0
        # Most recent fully finite observation, echoed back if the
        # simulator ever produces a nonfinite state: a single NaN
        # observation ingested by VecNormalize's running statistics
        # silently corrupts every subsequent normalized step.
        self._last_finite_observation: np.ndarray | None = None

    @property
    def episode_len(self) -> int:
        return self._episode_len

    @episode_len.setter
    def episode_len(self, value: int) -> None:
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise TypeError(f"episode_len must be a positive integer, got {value!r}")
        if value < 1:
            raise ValueError(f"episode_len must be at least 1, got {value}")
        self._episode_len = int(value)

    def step(self, action):
        """Draw each completed transition once in human mode, including terminals."""
        result = self._step(action)
        if self.render_mode == "human":
            self.render()
        return result

    def _step(self, action):
        """Advance one control interval and return the Gymnasium transition."""
        raise NotImplementedError

    def _physics_state_is_finite(self) -> bool:
        """Whether the core MuJoCo state arrays are fully finite.

        Checked BEFORE stepping physics on the failure path: MuJoCo
        reacts to NaN qpos/ctrl by warning and resetting its state, so
        a post-step check would see a silently teleported-but-finite
        episode instead of the blow-up. Envs with extra bodies to watch
        (specific geoms' xpos/xmat) override with a superset.
        """
        arrays = (
            self.data.qpos,
            self.data.qvel,
            self.data.ctrl,
            self.data.act,
            self.data.sensordata,
        )
        return all(bool(np.isfinite(values).all()) for values in arrays)

    def _remember_finite_observation(self, observation: np.ndarray) -> None:
        """Record ``observation`` as the fallback for the NaN echo.

        Call from ``reset_model`` after building the (finite) reset
        observation so the first step of an episode always has a
        fallback.
        """
        self._last_finite_observation = np.asarray(observation).copy()

    def _record_or_echo_observation(
        self, observation: np.ndarray, nonfinite: bool
    ) -> np.ndarray:
        """The step-time half of the last-finite-observation guard.

        A healthy observation becomes the new fallback and passes
        through unchanged. When the caller has detected a nonfinite
        state (by whatever definition the env uses -- raw observation,
        qpos/qvel, contact forces), the last finite observation is
        echoed instead; before any finite observation exists (a reset
        that immediately blew up) zeros are echoed rather than the
        poisoned values, and the fallback is never overwritten with
        nonfinite data.
        """
        if nonfinite:
            if self._last_finite_observation is None:
                return np.zeros_like(np.asarray(observation))
            return self._last_finite_observation.copy()
        self._last_finite_observation = np.asarray(observation).copy()
        return observation

    def _noisy_init_state(
        self, noise: float = 0.01, *, respect_joint_limits: bool = False
    ) -> tuple[np.ndarray, np.ndarray]:
        """Perturb the keyframe, optionally sampling legal joint positions.

        Intersect the noise interval with the compiled hinge and slider
        ranges before sampling. Clipping a draw would put excess mass on
        the stops, particularly when the initial position is a limit.
        """
        if respect_joint_limits:
            lower = self.init_qpos - noise
            upper = self.init_qpos + noise
            scalar = np.isin(
                self.model.jnt_type,
                [mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE],
            )
            for joint in np.flatnonzero(scalar & self.model.jnt_limited):
                address = self.model.jnt_qposadr[joint]
                lo, hi = self.model.jnt_range[joint]
                lower[address] = max(lower[address], lo)
                upper[address] = min(upper[address], hi)
            qpos = self.np_random.uniform(low=lower, high=upper)
        else:
            qpos = self.init_qpos + self.np_random.uniform(
                size=self.model.nq, low=-noise, high=noise
            )
        qvel = self.init_qvel + self.np_random.uniform(
            size=self.model.nv, low=-noise, high=noise
        )
        return qpos, qvel

    def _joints_obs(self, *names: str) -> np.ndarray:
        """Concatenate ``qpos``/``qvel`` pairs for each named joint, in order."""
        parts: list[np.ndarray] = []
        for name in names:
            joint = self.data.joint(name)
            parts.append(np.asarray(joint.qpos))
            parts.append(np.asarray(joint.qvel))
        return np.concatenate(parts)
