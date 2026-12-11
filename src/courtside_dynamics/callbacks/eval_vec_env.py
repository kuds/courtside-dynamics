"""Evaluation-oriented ``VecEnv`` implementations and wrapper helpers.

SB3's stock ``DummyVecEnv`` and ``SubprocVecEnv`` auto-reset any finished
worker inside ``step_wait()`` without a seed or reset options. In paired
evaluation (``InfoDictEvalCallback`` and ``experiments.harness``), the
caller immediately re-resets that worker with the next episode's pinned
``(seed, options)``, throwing away the unseeded reset (and wasting one
more reset after the batch's final episode). Furthermore, stock ``VecEnv``
exposes no way to reset a single finished worker or step only active
workers when ``num_envs > 1`` and episodes finish at different lengths.

This module provides two drop-in subclasses:

* :class:`DummyEvalVecEnv` (in-process) and
* :class:`SubprocEvalVecEnv` (one process per worker, preserving
  ``DummyVecEnv``'s exact observation and ``float32`` reward dtypes).

Both support the full SB3 ``VecEnv`` contract unchanged, plus two focused
evaluation primitives:

* ``reset_workers(specs)`` resets only the listed ``(worker_idx, seed,
  options)`` slots (in parallel for subprocess workers) without touching
  any other worker's in-progress episode.
* ``step_active(worker_indices, actions, auto_reset=False)`` steps only
  the active workers (in parallel for subprocess workers) and skips the
  unseeded auto-reset when ``auto_reset=False``.

Combined with batch-1 policy evaluation and in-order episode flushing in
:func:`~courtside_dynamics.callbacks.info_dict_eval.collect_episode_metrics`,
parallel multi-worker evaluation reproduces single-worker paired results
bit for bit while scaling MuJoCo stepping across CPU cores.
"""
from __future__ import annotations

import multiprocessing as mp
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import gymnasium as gym
import numpy as np
from stable_baselines3.common.vec_env import (
    DummyVecEnv,
    SubprocVecEnv,
    VecEnv,
    VecEnvWrapper,
    VecNormalize,
)
from stable_baselines3.common.vec_env.base_vec_env import (
    CloudpickleWrapper,
    VecEnvObs,
    VecEnvStepReturn,
)
from stable_baselines3.common.vec_env.patch_gym import _patch_env
from stable_baselines3.common.vec_env.util import dict_to_obs, obs_space_info


def _pack_obs_list(
    observation_space: gym.Space,
    obs_keys: Sequence[Any],
    obs_shapes: Mapping[Any, tuple[int, ...]],
    obs_dtypes: Mapping[Any, np.dtype[Any]],
    obs_list: Sequence[Any],
) -> VecEnvObs:
    """Pack per-worker observations using ``DummyVecEnv``'s exact buffer cast."""
    batch_size = len(obs_list)
    buffers: OrderedDict[Any, np.ndarray] = OrderedDict(
        (
            key,
            np.zeros(
                (batch_size, *tuple(obs_shapes[key])),
                dtype=obs_dtypes[key],
            ),
        )
        for key in obs_keys
    )
    for pos, obs in enumerate(obs_list):
        if isinstance(obs, dict):
            for key in obs_keys:
                assert key is not None
                buffers[key][pos] = obs[key]
        else:
            buffers[None][pos] = obs
    return dict_to_obs(observation_space, buffers)


def _eval_worker(  # noqa: C901
    remote: mp.connection.Connection,
    parent_remote: mp.connection.Connection,
    env_fn_wrapper: CloudpickleWrapper,
) -> None:
    """Subprocess worker mirroring SB3's ``_worker`` plus ``step_no_reset``."""
    from stable_baselines3.common.env_util import is_wrapped

    parent_remote.close()
    env = _patch_env(env_fn_wrapper.var())
    reset_info: dict[str, Any] | None = {}
    while True:
        try:
            cmd, data = remote.recv()
            if cmd == "step":
                observation, reward, terminated, truncated, info = env.step(data)
                done = terminated or truncated
                info["TimeLimit.truncated"] = truncated and not terminated
                if done:
                    info["terminal_observation"] = observation
                    observation, reset_info = env.reset()
                remote.send((observation, reward, done, info, reset_info))
            elif cmd == "step_no_reset":
                observation, reward, terminated, truncated, info = env.step(data)
                done = terminated or truncated
                info["TimeLimit.truncated"] = truncated and not terminated
                if done:
                    info["terminal_observation"] = observation
                remote.send((observation, reward, done, info))
            elif cmd == "reset":
                maybe_options = {"options": data[1]} if data[1] else {}
                observation, reset_info = env.reset(seed=data[0], **maybe_options)
                remote.send((observation, reset_info))
            elif cmd == "render":
                remote.send(env.render())
            elif cmd == "close":
                env.close()
                remote.close()
                break
            elif cmd == "get_spaces":
                remote.send((env.observation_space, env.action_space))
            elif cmd == "env_method":
                method = env.get_wrapper_attr(data[0])
                remote.send(method(*data[1], **data[2]))
            elif cmd == "get_attr":
                remote.send(env.get_wrapper_attr(data))
            elif cmd == "has_attr":
                try:
                    env.get_wrapper_attr(data)
                    remote.send(True)
                except AttributeError:
                    remote.send(False)
            elif cmd == "set_attr":
                remote.send(setattr(env, data[0], data[1]))  # type: ignore[func-returns-value]
            elif cmd == "is_wrapped":
                remote.send(is_wrapped(env, data))
            else:
                raise NotImplementedError(f"`{cmd}` is not implemented in the worker")
        except EOFError:
            break
        except KeyboardInterrupt:
            break


class DummyEvalVecEnv(DummyVecEnv):
    """In-process ``DummyVecEnv`` with selective worker reset and no-auto-reset step."""

    def __init__(self, env_fns: list[Callable[[], gym.Env]]) -> None:
        super().__init__(env_fns)
        self._eval_obs_keys, self._eval_obs_shapes, self._eval_obs_dtypes = (
            obs_space_info(self.observation_space)
        )

    def reset_workers(
        self,
        specs: Sequence[tuple[int, int | None, Mapping[str, Any] | None]],
    ) -> VecEnvObs:
        """Reset only the specified ``(worker_idx, seed, options)`` workers.

        When ``seed`` is ``None``, consumes any construction-time seed staged
        via ``self.seed(...)`` (mirroring :meth:`DummyVecEnv.reset`); when an
        explicit ``seed`` is passed, clears any staged seed/options for that
        worker so stale values cannot leak into later resets.
        """
        obs_list: list[Any] = []
        for worker_idx, seed, options in specs:
            effective_seed = (
                seed if seed is not None else self._seeds[worker_idx]
            )
            effective_options = (
                dict(options)
                if options is not None
                else (
                    dict(self._options[worker_idx])
                    if self._options[worker_idx]
                    else None
                )
            )
            self._seeds[worker_idx] = None
            self._options[worker_idx] = {}
            maybe_options = (
                {"options": effective_options} if effective_options else {}
            )
            obs, self.reset_infos[worker_idx] = self.envs[worker_idx].reset(
                seed=effective_seed, **maybe_options
            )
            self._save_obs(worker_idx, obs)
            obs_list.append(obs)
        return _pack_obs_list(
            self.observation_space,
            self._eval_obs_keys,
            self._eval_obs_shapes,
            self._eval_obs_dtypes,
            obs_list,
        )

    def step_active(
        self,
        worker_indices: Sequence[int],
        actions: np.ndarray,
        *,
        auto_reset: bool = False,
    ) -> VecEnvStepReturn:
        """Step only ``worker_indices`` without stepping idle slots.

        When ``auto_reset=False``, finished workers do not perform an unseeded
        reset before the caller assigns their next seeded episode (or parks
        them at the end of a batch).
        """
        n_active = len(worker_indices)
        obs_list: list[Any] = []
        rewards = np.zeros((n_active,), dtype=np.float32)
        dones = np.zeros((n_active,), dtype=bool)
        infos: list[dict[str, Any]] = []
        for pos, worker_idx in enumerate(worker_indices):
            obs, reward, terminated, truncated, info = self.envs[
                worker_idx
            ].step(actions[pos])
            done = bool(terminated or truncated)
            info["TimeLimit.truncated"] = bool(truncated and not terminated)
            if done:
                info["terminal_observation"] = obs
                if auto_reset:
                    obs, self.reset_infos[worker_idx] = self.envs[
                        worker_idx
                    ].reset()
            self._save_obs(worker_idx, obs)
            obs_list.append(obs)
            rewards[pos] = reward
            dones[pos] = done
            infos.append(info)
        obs_batch = _pack_obs_list(
            self.observation_space,
            self._eval_obs_keys,
            self._eval_obs_shapes,
            self._eval_obs_dtypes,
            obs_list,
        )
        return obs_batch, rewards, dones, infos


class SubprocEvalVecEnv(SubprocVecEnv):
    """Subprocess ``VecEnv`` with ``DummyVecEnv`` dtypes and eval primitives.

    Spawns :func:`_eval_worker` processes so evaluation can step active
    workers in parallel across CPU cores without unseeded auto-resets, while
    casting observations and rewards through the same buffer dtypes as
    ``DummyVecEnv`` (identical to ``DummyDtypeSubprocVecEnv``).
    """

    def __init__(
        self,
        env_fns: list[Callable[[], gym.Env]],
        start_method: str | None = None,
    ) -> None:
        self.waiting = False
        self.closed = False
        n_envs = len(env_fns)

        if start_method is None:
            forkserver_available = "forkserver" in mp.get_all_start_methods()
            start_method = "forkserver" if forkserver_available else "spawn"
        ctx = mp.get_context(start_method)

        self.remotes, self.work_remotes = zip(
            *[ctx.Pipe() for _ in range(n_envs)], strict=True
        )
        self.processes = []
        for work_remote, remote, env_fn in zip(
            self.work_remotes, self.remotes, env_fns, strict=True
        ):
            args = (work_remote, remote, CloudpickleWrapper(env_fn))
            process = ctx.Process(target=_eval_worker, args=args, daemon=True)  # type: ignore[attr-defined]
            process.start()
            self.processes.append(process)
            work_remote.close()

        self.remotes[0].send(("get_spaces", None))
        observation_space, action_space = self.remotes[0].recv()

        VecEnv.__init__(self, len(env_fns), observation_space, action_space)
        self._eval_obs_keys, self._eval_obs_shapes, self._eval_obs_dtypes = (
            obs_space_info(self.observation_space)
        )

    def _as_dummy_obs(self, obs: Any) -> VecEnvObs:
        buffers: OrderedDict[str | None, np.ndarray] = OrderedDict(
            (
                key,
                np.zeros(
                    (self.num_envs, *tuple(self._eval_obs_shapes[key])),
                    dtype=self._eval_obs_dtypes[key],
                ),
            )
            for key in self._eval_obs_keys
        )
        for key in self._eval_obs_keys:
            buffers[key][...] = obs if key is None else obs[key]
        return dict_to_obs(self.observation_space, buffers)

    def reset(self) -> VecEnvObs:
        return self._as_dummy_obs(super().reset())

    def step_wait(self) -> VecEnvStepReturn:
        obs, rewards, dones, infos = super().step_wait()
        return (
            self._as_dummy_obs(obs),
            np.asarray(rewards, dtype=np.float32),
            np.asarray(dones, dtype=bool),
            list(infos),
        )

    def reset_workers(
        self,
        specs: Sequence[tuple[int, int | None, Mapping[str, Any] | None]],
    ) -> VecEnvObs:
        """Reset only the specified ``(worker_idx, seed, options)`` workers in parallel."""
        for worker_idx, seed, options in specs:
            effective_seed = (
                seed if seed is not None else self._seeds[worker_idx]
            )
            effective_options = (
                dict(options)
                if options is not None
                else (
                    dict(self._options[worker_idx])
                    if self._options[worker_idx]
                    else None
                )
            )
            self._seeds[worker_idx] = None
            self._options[worker_idx] = {}
            self.remotes[worker_idx].send(
                ("reset", (effective_seed, effective_options))
            )
        obs_list: list[Any] = []
        for worker_idx, _, _ in specs:
            obs, reset_info = self.remotes[worker_idx].recv()
            self.reset_infos[worker_idx] = reset_info
            obs_list.append(obs)
        return _pack_obs_list(
            self.observation_space,
            self._eval_obs_keys,
            self._eval_obs_shapes,
            self._eval_obs_dtypes,
            obs_list,
        )

    def step_active(
        self,
        worker_indices: Sequence[int],
        actions: np.ndarray,
        *,
        auto_reset: bool = False,
    ) -> VecEnvStepReturn:
        """Step only ``worker_indices`` in parallel across worker processes."""
        cmd = "step" if auto_reset else "step_no_reset"
        for pos, worker_idx in enumerate(worker_indices):
            self.remotes[worker_idx].send((cmd, actions[pos]))
        n_active = len(worker_indices)
        obs_list: list[Any] = []
        rewards = np.zeros((n_active,), dtype=np.float32)
        dones = np.zeros((n_active,), dtype=bool)
        infos: list[dict[str, Any]] = []
        for pos, worker_idx in enumerate(worker_indices):
            if auto_reset:
                obs, reward, done, info, reset_info = self.remotes[
                    worker_idx
                ].recv()
                self.reset_infos[worker_idx] = reset_info
            else:
                obs, reward, done, info = self.remotes[worker_idx].recv()
            obs_list.append(obs)
            rewards[pos] = reward
            dones[pos] = bool(done)
            infos.append(info)
        obs_batch = _pack_obs_list(
            self.observation_space,
            self._eval_obs_keys,
            self._eval_obs_shapes,
            self._eval_obs_dtypes,
            obs_list,
        )
        return obs_batch, rewards, dones, infos

    def close(self) -> None:
        safe_close_subproc_vec_env(self)


def safe_close_subproc_vec_env(vec_env: SubprocVecEnv) -> None:
    """Close a ``SubprocVecEnv`` safely even when workers died on SIGINT.

    Stock SB3 ``SubprocVecEnv.close()`` sends ``("close", None)`` without
    guarding dead pipes and leaves ``self.closed = False`` if any send/recv
    raises ``BrokenPipeError``/``EOFError``, turning a Ctrl-C interrupt into a
    secondary crash during teardown and leaking surviving workers/pipes
    (``ppo-1``).
    """
    if vec_env.closed:
        return
    try:
        if vec_env.waiting:
            for remote in vec_env.remotes:
                try:
                    remote.recv()
                except (BrokenPipeError, EOFError, OSError):
                    pass
            vec_env.waiting = False
        for remote in vec_env.remotes:
            try:
                remote.send(("close", None))
            except (BrokenPipeError, EOFError, OSError):
                pass
        for process in vec_env.processes:
            try:
                process.join(timeout=5.0)
                if process.is_alive():
                    process.terminate()
                    process.join(timeout=5.0)
            except (OSError, ValueError):
                pass
        for remote in vec_env.remotes:
            try:
                remote.close()
            except OSError:
                pass
    finally:
        vec_env.closed = True


def unwrap_frozen_normalizers(
    eval_env: Any,
) -> tuple[Any | None, tuple[VecNormalize, ...]]:
    """Unwrap frozen ``VecNormalize`` wrappers around a base ``VecEnv``.

    Returns ``(base_env, normalizers_inner_to_outer)`` when every wrapper
    layer is a ``VecNormalize`` with ``training=False``; returns
    ``(None, ())`` if any wrapper is stateful (a ``training=True``
    ``VecNormalize`` or another ``VecEnvWrapper`` such as ``VecFrameStack``),
    so callers never bypass wrapper state.
    """
    wrappers: list[VecNormalize] = []
    current = eval_env
    while isinstance(current, VecEnvWrapper):
        if not isinstance(current, VecNormalize) or current.training:
            return None, ()
        wrappers.append(current)
        current = current.venv
    wrappers.reverse()
    return current, tuple(wrappers)


def normalize_eval_obs(
    normalizers: Sequence[VecNormalize], obs: VecEnvObs
) -> VecEnvObs:
    """Apply frozen ``VecNormalize`` wrappers innermost-to-outermost."""
    result: Any = obs
    for wrapper in normalizers:
        result = wrapper.normalize_obs(result)
    return result


def normalize_eval_rewards(
    normalizers: Sequence[VecNormalize], rewards: np.ndarray
) -> np.ndarray:
    """Apply frozen ``VecNormalize`` reward scaling innermost-to-outermost."""
    result = rewards
    for wrapper in normalizers:
        result = wrapper.normalize_reward(result)
    return result


def slice_vec_obs(obs: Any, index: int) -> Any:
    """Extract a batch-1 observation slice for worker ``index``."""
    if isinstance(obs, dict):
        return {key: value[index : index + 1] for key, value in obs.items()}
    return obs[index : index + 1]
