"""Per-episode ``info`` dict aggregation for evaluation rollouts.

SB3's ``EvalCallback`` logs mean reward across eval episodes, but it
ignores everything in the ``info`` dict. For WallBall that's most of
the useful signal: without per-episode bounce counts, paddle/wall hit
counts, and (for envs that have one) time spent in each phase, the
TensorBoard curves don't tell you whether the agent is learning to
rally or just drifting.

``InfoDictEvalCallback`` rolls ``n_eval_episodes`` on a separate eval
``VecEnv``, collects every scalar ``info`` key it sees, and emits four
classes of aggregate to TensorBoard:

* ``<prefix>/<key>_mean`` — time-averaged scalar (for continuous values
  like ``paddle_touch``).
* ``<prefix>/<key>_final`` and ``<prefix>/<key>_max`` — terminal and
  peak values (for monotone counters like ``rally_count``).
* ``<prefix>/<key>_ep_sum_mean`` — per-episode sum averaged across eval
  episodes, for keys that are per-step increments (the envs' ``rew_*``
  reward-decomposition components by default; see ``episode_sum_keys``).
* ``<prefix>/phase_frac_<label>`` — fraction of eval steps spent in each
  phase, for envs that expose a categorical ``phase_key``.

The metric aggregation is stateless across invocations; every
``_on_step`` trigger produces a fresh sample. When ``best_metric_keys``
is set the callback additionally owns best-model selection and early
stopping (see the parameter docs below): run ``20260712_190054`` proved
that selecting checkpoints by mean eval reward crowns whatever policy
maximizes the reward — including a degenerate one — while the task
metric collapses to zero, so selection must key on the task metric
itself.
"""
from __future__ import annotations

import csv
import hashlib
import json
import numbers
import os
import shutil
from collections import defaultdict, deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Any

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.policies import BasePolicy
from stable_baselines3.common.preprocessing import is_image_space
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecEnv

from courtside_dynamics.callbacks._info import (
    _WRAPPER_INFO_KEYS,
    _is_scalar_value,
    _scalar_info_keys,
)
from courtside_dynamics.callbacks.eval_vec_env import (
    DummyEvalVecEnv,
    SubprocEvalVecEnv,
    normalize_eval_obs,
    normalize_eval_rewards,
    slice_vec_obs,
    unwrap_frozen_normalizers,
)
from courtside_dynamics.experiments.records import BestSaveLedger, ReplaceTogether
from courtside_dynamics.experiments.select import improves

#: Offset between a paired evaluation's standard batch and its
#: ``confirm_best`` batch: standard episode ``i`` resets with seed
#: ``eval_seed + i``, the confirmation batch's episode ``i`` with
#: ``eval_seed + CONFIRMATION_SEED_OFFSET + i``. Far past any
#: ``n_eval_episodes`` so the two batches never share a feed.
CONFIRMATION_SEED_OFFSET = 100_000

#: The ``csv_path`` row ``record_n_updates`` adds to every evaluation.
N_UPDATES_METRIC = "n_updates"


def _sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _string_keys(value: Any, name: str) -> tuple[str, ...]:
    """A de-duplicated tuple of non-empty strings, refusing a bare string.

    A ``str`` is itself a ``Sequence[str]``: ``"crossings_ep_mean"``
    would otherwise iterate into one-letter "keys".
    """
    if isinstance(value, (str, bytes)) or not isinstance(value, Iterable):
        raise TypeError(f"{name} must be a sequence of strings, got {value!r}")
    keys = tuple(dict.fromkeys(value))
    if any(not isinstance(key, str) or not key for key in keys):
        raise TypeError(f"{name} must contain non-empty strings")
    return keys


def _reset_options_tuple(value: Any) -> tuple[dict[str, Any], ...]:
    """Validate ``eval_reset_options``: a non-empty sequence of mappings."""
    if isinstance(value, (str, bytes, Mapping)) or not isinstance(
        value, Sequence
    ):
        raise TypeError(
            f"eval_reset_options must be a sequence of option mappings, "
            f"got {value!r}"
        )
    options: list[dict[str, Any]] = []
    for option in value:
        if not isinstance(option, Mapping) or any(
            not isinstance(key, str) for key in option
        ):
            raise TypeError(
                f"eval_reset_options entries must be mappings with string "
                f"keys, got {option!r}"
            )
        options.append(dict(option))
    if not options:
        raise ValueError(
            "eval_reset_options must hold at least one options mapping "
            "(None disables reset options)"
        )
    return tuple(options)


def _resolve_min_deltas(
    value: float | Mapping[str, float], keys: Sequence[str]
) -> tuple[float | dict[str, float], tuple[float, ...]]:
    """Validate ``best_metric_min_delta``; return it plus per-key deltas.

    A scalar applies to every selection key (the historical form); a
    mapping names a delta per key, missing keys meaning ``0.0``. The
    mapping exists because one delta cannot fit keys of very different
    scale: PaddleTennis' 0.25 sits above the ~0.2 opponent-crossings
    noise, but applied to ``success_rate`` it demands a +25 pp swing
    before the tie-break can register (docs/repo_review_20261005.md
    §5b #8).
    """

    def _delta(raw: Any, label: str) -> float:
        if isinstance(raw, bool):
            raise TypeError(f"{label} must be a number, got {raw!r}")
        if isinstance(value, Mapping) and not isinstance(raw, numbers.Real):
            raise TypeError(f"{label} must be a number, got {raw!r}")
        resolved = float(raw)
        if not np.isfinite(resolved) or resolved < 0.0:
            raise ValueError(f"{label} must be finite and nonnegative")
        return resolved

    if isinstance(value, Mapping):
        unknown = [key for key in value if key not in keys]
        if unknown:
            raise ValueError(
                f"best_metric_min_delta names {unknown}, which are not "
                f"selection keys; best_metric_keys are {list(keys)}"
            )
        per_key = {
            key: _delta(raw, f"best_metric_min_delta[{key!r}]")
            for key, raw in value.items()
        }
        return per_key, tuple(per_key.get(key, 0.0) for key in keys)
    scalar = _delta(value, "best_metric_min_delta")
    return scalar, tuple(scalar for _ in keys)


@dataclass(frozen=True)
class EvaluationBatch:
    """One evaluation batch: its aggregate metrics and per-episode samples.

    ``metrics`` is the row :class:`InfoDictEvalCallback` logs (before it
    merges its context metrics); ``episode_rewards`` and
    ``episode_lengths`` are what it appends to ``evaluations.npz``.
    """

    metrics: dict[str, float]
    episode_rewards: list[float]
    episode_lengths: list[int]
    total_steps: int
    total_episodes: int


def is_episode_sum_key(key: str, episode_sum_keys: Sequence[str] | None) -> bool:
    """Whether a collected step key is summed per episode.

    ``episode_sum_keys=None`` (the default) applies the repo-wide
    naming convention -- ``rew_*`` info keys are per-step reward
    increments -- so recipes opt components in simply by listing
    them in ``info_keys``; an explicit tuple pins the set instead.
    """
    if episode_sum_keys is None:
        return key.startswith("rew_")
    return key in episode_sum_keys


def reset_eval_episode(
    eval_env: VecEnv,
    seed_base: int | None,
    episode: int,
    reset_options: Sequence[Mapping[str, Any]] | None,
) -> Any:
    """Reset the eval env for batch episode ``episode``.

    Paired mode (``seed_base`` set) stages the episode's seed (and
    options, cycled) on the VecEnv, which applies them at this reset
    only; both calls pass through wrappers such as the
    ``VecNormalize(training=False)`` that ``train()`` puts around the
    eval env. Unpaired (``seed_base=None``), a plain reset continues
    the env's own RNG.
    """
    if seed_base is None:
        return eval_env.reset()
    eval_env.seed(seed_base + episode)
    if reset_options is not None:
        eval_env.set_options(
            dict(reset_options[episode % len(reset_options)])
        )
    return eval_env.reset()


@dataclass
class _EpisodeBuffer:
    """In-flight per-episode accumulators for deterministic in-order flushing."""

    ep_idx: int
    reward: float = 0.0
    length: int = 0
    ep_sums: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    buffered_steps: dict[str, list[float]] = field(
        default_factory=lambda: defaultdict(list)
    )
    buffered_phases: dict[int, int] = field(
        default_factory=lambda: defaultdict(int)
    )
    done: bool = False
    step_finals: dict[str, float] | None = None
    terminal: dict[str, float] | None = None


class _OrderedMetricsAggregator:
    """Aggregate parallel worker steps in exact ``0 .. n_eval_episodes - 1`` order.

    Floating-point addition is non-associative, and ``<key>_final`` /
    ``episode_rewards`` / ``episode_lengths`` depend on episode order.
    Holding ``next_to_flush`` lets the oldest unfinished episode accumulate
    directly into ``sums``/``counts``/``maxes`` (zero buffering when
    ``num_envs == 1``) while concurrent episodes buffer only their own step
    values until earlier episodes finish. The resulting ``EvaluationBatch`` is
    bit-for-bit identical for any ``num_envs >= 1``.
    """

    def __init__(
        self,
        *,
        info_keys: Sequence[str] | None,
        terminal_info_keys: Sequence[str],
        episode_distribution_keys: Sequence[str],
        survival_thresholds: Mapping[str, Sequence[int]],
        episode_sum_keys: Sequence[str] | None,
        success_key: str | None,
        phase_key: str | None,
    ) -> None:
        self.sums: dict[str, float] = defaultdict(float)
        self.counts: dict[str, int] = defaultdict(int)
        self.finals: dict[str, float] = {}
        self.maxes: dict[str, float] = {}
        self.phase_counts: dict[int, int] = defaultdict(int)
        self.episode_finals: list[dict[str, float]] = []
        self.episode_sums: list[dict[str, float]] = []
        self.episode_rewards: list[float] = []
        self.episode_lengths: list[int] = []
        self.total_steps = 0
        self.total_episodes = 0
        self.last_info: dict[str, Any] | None = None

        self._phase_key = phase_key
        self._episodes: dict[int, _EpisodeBuffer] = {}
        self._next_to_flush = 0

        # Precompute key filters and episode-sum flags once per batch rather
        # than scanning/sorting every key of info on every single env step.
        self._explicit_info_keys = info_keys is not None
        self._episode_sum_keys = episode_sum_keys
        self._sum_flag_cache: dict[str, bool] = {}

        terminal_requested: list[str] = [
            *terminal_info_keys,
            *episode_distribution_keys,
            *survival_thresholds,
        ]
        if success_key is not None:
            terminal_requested.append(success_key)
        filtered_terminal = tuple(
            dict.fromkeys(
                key
                for key in terminal_requested
                if key not in _WRAPPER_INFO_KEYS and "." not in key
            )
        )

        if info_keys is not None:
            filtered_step = tuple(
                key
                for key in info_keys
                if key not in _WRAPPER_INFO_KEYS and "." not in key
            )
            self._step_keys_and_sum: tuple[tuple[str, bool], ...] = tuple(
                (key, is_episode_sum_key(key, episode_sum_keys))
                for key in filtered_step
            )
            step_set = set(filtered_step)
            self._extra_terminal_keys: tuple[str, ...] = tuple(
                key for key in filtered_terminal if key not in step_set
            )
        else:
            self._step_keys_and_sum = ()
            self._extra_terminal_keys = ()

    def _is_sum_key(self, key: str) -> bool:
        cached = self._sum_flag_cache.get(key)
        if cached is None:
            cached = is_episode_sum_key(key, self._episode_sum_keys)
            self._sum_flag_cache[key] = cached
        return cached

    def _flush_buffered(self, ep: _EpisodeBuffer) -> None:
        if ep.buffered_steps:
            sums = self.sums
            counts = self.counts
            maxes = self.maxes
            for key, values in ep.buffered_steps.items():
                total = sums[key]
                prev_max = maxes.get(key)
                for value in values:
                    total += value
                    if prev_max is None or value > prev_max:
                        prev_max = value
                sums[key] = total
                counts[key] += len(values)
                if prev_max is not None:
                    maxes[key] = prev_max
            ep.buffered_steps.clear()
        if ep.buffered_phases:
            phase_counts = self.phase_counts
            for phase_int, count in ep.buffered_phases.items():
                phase_counts[phase_int] += count
            ep.buffered_phases.clear()

    def _advance_flush(self) -> None:
        while self._next_to_flush in self._episodes:
            ep = self._episodes[self._next_to_flush]
            self._flush_buffered(ep)
            if not ep.done:
                break
            assert ep.step_finals is not None and ep.terminal is not None
            self.finals.update(ep.step_finals)
            self.episode_finals.append(ep.terminal)
            self.episode_sums.append(dict(ep.ep_sums))
            self.episode_rewards.append(ep.reward)
            self.episode_lengths.append(ep.length)
            self.total_steps += ep.length
            self.total_episodes += 1
            del self._episodes[self._next_to_flush]
            self._next_to_flush += 1

    def record_step(
        self,
        ep_idx: int,
        reward: float,
        done: bool,
        info: dict[str, Any],
    ) -> None:
        ep = self._episodes.get(ep_idx)
        if ep is None:
            ep = _EpisodeBuffer(ep_idx)
            self._episodes[ep_idx] = ep

        ep.length += 1
        ep.reward += float(reward)
        self.last_info = info

        direct = ep_idx == self._next_to_flush
        if direct and (ep.buffered_steps or ep.buffered_phases):
            self._flush_buffered(ep)

        step_values: list[tuple[str, float]] = []
        if self._explicit_info_keys:
            if direct:
                sums = self.sums
                counts = self.counts
                maxes = self.maxes
                ep_sums = ep.ep_sums
                for key, is_sum in self._step_keys_and_sum:
                    if key in info:
                        raw = info[key]
                        if _is_scalar_value(raw):
                            value = float(raw)
                            sums[key] += value
                            counts[key] += 1
                            if is_sum:
                                ep_sums[key] += value
                            prev_max = maxes.get(key)
                            if prev_max is None or value > prev_max:
                                maxes[key] = value
                            if done:
                                step_values.append((key, value))
            else:
                buffered = ep.buffered_steps
                ep_sums = ep.ep_sums
                for key, is_sum in self._step_keys_and_sum:
                    if key in info:
                        raw = info[key]
                        if _is_scalar_value(raw):
                            value = float(raw)
                            buffered[key].append(value)
                            if is_sum:
                                ep_sums[key] += value
                            if done:
                                step_values.append((key, value))
        else:
            step_keys = _scalar_info_keys(info)
            if direct:
                sums = self.sums
                counts = self.counts
                maxes = self.maxes
                ep_sums = ep.ep_sums
                for key in step_keys:
                    value = float(info[key])
                    sums[key] += value
                    counts[key] += 1
                    if self._is_sum_key(key):
                        ep_sums[key] += value
                    prev_max = maxes.get(key)
                    if prev_max is None or value > prev_max:
                        maxes[key] = value
                    if done:
                        step_values.append((key, value))
            else:
                buffered = ep.buffered_steps
                ep_sums = ep.ep_sums
                for key in step_keys:
                    value = float(info[key])
                    buffered[key].append(value)
                    if self._is_sum_key(key):
                        ep_sums[key] += value
                    if done:
                        step_values.append((key, value))

        if self._phase_key is not None and self._phase_key in info:
            try:
                phase_int = int(info[self._phase_key])
            except (TypeError, ValueError):
                pass
            else:
                if direct:
                    self.phase_counts[phase_int] += 1
                else:
                    ep.buffered_phases[phase_int] += 1

        if done:
            step_finals = dict(step_values)
            ep_terminal = dict(step_finals)
            if self._explicit_info_keys:
                for key in self._extra_terminal_keys:
                    if key in info:
                        raw = info[key]
                        if _is_scalar_value(raw):
                            ep_terminal[key] = float(raw)
            ep.step_finals = step_finals
            ep.terminal = ep_terminal
            ep.done = True
            self._advance_flush()


def _make_batch1_predictor(
    model: Any, deterministic: bool
) -> tuple[Callable[[Any], np.ndarray], Any]:
    """Build a batch-1 action predictor and its inference context manager.

    For stock SB3 ``BaseAlgorithm`` + ``BasePolicy`` instances operating on
    non-image ``Box`` observations and ``Box`` actions (neither overriding nor
    monkeypatching ``predict``), hoists ``set_training_mode(False)`` and
    ``torch.no_grad()`` outside the step loop while matching
    ``BasePolicy.predict`` bit for bit. Every other model (custom policies,
    Dict/Discrete/Image spaces, monkeypatched or stub test models) uses
    ``model.predict(obs, deterministic=deterministic)`` directly.
    """
    if (
        isinstance(model, BaseAlgorithm)
        and type(model).predict is BaseAlgorithm.predict
        and "predict" not in model.__dict__
    ):
        policy = getattr(model, "policy", None)
        if (
            isinstance(policy, BasePolicy)
            and type(policy).predict is BasePolicy.predict
            and "predict" not in policy.__dict__
            and isinstance(policy.observation_space, gym.spaces.Box)
            and not is_image_space(policy.observation_space)
            and isinstance(policy.action_space, gym.spaces.Box)
        ):
            expected_obs_shape = (1, *policy.observation_space.shape)
            action_reshape = (-1, *policy.action_space.shape)
            device = policy.device
            squash_output = policy.squash_output
            action_low = policy.action_space.low
            action_high = policy.action_space.high
            policy.set_training_mode(False)

            def _fast_predict(obs_1: Any) -> np.ndarray:
                if (
                    not isinstance(obs_1, np.ndarray)
                    or obs_1.shape != expected_obs_shape
                ):
                    action, _ = model.predict(
                        obs_1, deterministic=deterministic
                    )
                    return np.asarray(action)
                obs_tensor = torch.as_tensor(obs_1, device=device)
                actions = policy._predict(
                    obs_tensor, deterministic=deterministic
                )
                actions_np = actions.cpu().numpy().reshape(action_reshape)
                if squash_output:
                    return np.asarray(policy.unscale_action(actions_np))
                return np.asarray(np.clip(actions_np, action_low, action_high))

            return _fast_predict, torch.no_grad()

    def _fallback_predict(obs_1: Any) -> np.ndarray:
        action, _ = model.predict(obs_1, deterministic=deterministic)
        return np.asarray(action)

    return _fallback_predict, nullcontext()


def _predict_active_batch(
    predict_one: Callable[[Any], np.ndarray],
    active_workers: Sequence[int],
    worker_obs: Mapping[int, Any],
) -> np.ndarray:
    """Evaluate active workers at batch size 1 to preserve MKL/CUDA parity."""
    if len(active_workers) == 1:
        return predict_one(worker_obs[active_workers[0]])
    first = predict_one(worker_obs[active_workers[0]])
    actions = np.empty(
        (len(active_workers), *first.shape[1:]), dtype=first.dtype
    )
    actions[0] = first[0]
    for pos in range(1, len(active_workers)):
        actions[pos] = predict_one(worker_obs[active_workers[pos]])[0]
    return actions


def _reset_stock_workers(
    base_env: DummyVecEnv | SubprocVecEnv,
    specs: Sequence[tuple[int, int | None, Mapping[str, Any] | None]],
) -> Any:
    """Reset specific worker slots on a stock SB3 ``DummyVecEnv`` or ``SubprocVecEnv``."""
    from stable_baselines3.common.vec_env.util import obs_space_info

    from courtside_dynamics.callbacks.eval_vec_env import _pack_obs_list

    obs_keys, obs_shapes, obs_dtypes = obs_space_info(
        base_env.observation_space
    )
    obs_list: list[Any] = []
    if isinstance(base_env, DummyVecEnv):
        for worker_idx, seed, options in specs:
            effective_seed = (
                seed if seed is not None else base_env._seeds[worker_idx]
            )
            effective_options = (
                dict(options)
                if options is not None
                else (
                    dict(base_env._options[worker_idx])
                    if base_env._options[worker_idx]
                    else None
                )
            )
            base_env._seeds[worker_idx] = None
            base_env._options[worker_idx] = {}
            maybe_options = (
                {"options": effective_options} if effective_options else {}
            )
            obs, base_env.reset_infos[worker_idx] = base_env.envs[
                worker_idx
            ].reset(seed=effective_seed, **maybe_options)
            base_env._save_obs(worker_idx, obs)
            obs_list.append(obs)
    else:
        for worker_idx, seed, options in specs:
            effective_seed = (
                seed if seed is not None else base_env._seeds[worker_idx]
            )
            effective_options = (
                dict(options)
                if options is not None
                else (
                    dict(base_env._options[worker_idx])
                    if base_env._options[worker_idx]
                    else None
                )
            )
            base_env._seeds[worker_idx] = None
            base_env._options[worker_idx] = {}
            base_env.remotes[worker_idx].send(
                ("reset", (effective_seed, effective_options))
            )
        for worker_idx, _, _ in specs:
            obs, reset_info = base_env.remotes[worker_idx].recv()
            base_env.reset_infos[worker_idx] = reset_info
            obs_list.append(obs)
    return _pack_obs_list(
        base_env.observation_space,
        obs_keys,
        obs_shapes,
        obs_dtypes,
        obs_list,
    )


def _episode_reset_spec(
    worker_idx: int,
    ep_idx: int,
    seed_base: int | None,
    reset_options: Sequence[Mapping[str, Any]] | None,
) -> tuple[int, int | None, Mapping[str, Any] | None]:
    if seed_base is None:
        return (worker_idx, None, None)
    options = (
        None
        if reset_options is None
        else reset_options[ep_idx % len(reset_options)]
    )
    return (worker_idx, seed_base + ep_idx, options)


def collect_episode_metrics(
    model: Any,
    eval_env: VecEnv,
    *,
    n_eval_episodes: int,
    deterministic: bool = True,
    seed_base: int | None = None,
    reset_options: Sequence[Mapping[str, Any]] | None = None,
    info_keys: Sequence[str] | None = None,
    terminal_info_keys: Sequence[str] = (),
    episode_distribution_keys: Sequence[str] = (),
    episode_survival_thresholds: Mapping[str, Sequence[int]] | None = None,
    episode_sum_keys: Sequence[str] | None = None,
    success_key: str | None = None,
    success_threshold: float = 1.0,
    phase_key: str | None = None,
    phase_labels: Mapping[int, str] | None = None,
) -> EvaluationBatch:
    """Roll ``n_eval_episodes`` across ``eval_env``'s workers and aggregate.

    The measurement core of :class:`InfoDictEvalCallback` (its
    ``_collect_metrics`` calls this with its own settings) and of the
    offline harness (``experiments.harness``), so an offline score is
    the in-loop row by construction. ``model`` is anything with SB3's
    ``predict(obs, deterministic=...)``. ``seed_base`` set makes the
    batch paired: episode ``i`` resets with seed ``seed_base + i`` and
    ``reset_options[i % len]``; ``None`` keeps the unpaired stream
    continuing each worker's RNG.

    When ``eval_env`` has multiple workers (``num_envs > 1``), episodes
    ``0 .. n_eval_episodes - 1`` are dynamically scheduled across workers
    with batch-1 policy evaluation per active worker and flushed in strict
    episode order, so paired results match ``num_envs=1`` bit for bit
    regardless of worker count or completion order. On :class:`DummyEvalVecEnv`
    and :class:`SubprocEvalVecEnv` (optionally wrapped in frozen
    ``VecNormalize``), active stepping skips SB3's unseeded auto-reset
    (eliminating paired double-resets and wasted post-final resets) and
    never steps idle workers. Pure measurement: no logging, no files.
    """
    survival_thresholds = dict(episode_survival_thresholds or {})
    labels = dict(phase_labels or {})
    aggregator = _OrderedMetricsAggregator(
        info_keys=info_keys,
        terminal_info_keys=terminal_info_keys,
        episode_distribution_keys=episode_distribution_keys,
        survival_thresholds=survival_thresholds,
        episode_sum_keys=episode_sum_keys,
        success_key=success_key,
        phase_key=phase_key,
    )

    if n_eval_episodes <= 0:
        return EvaluationBatch(
            metrics={"episode_length": 0.0},
            episode_rewards=[],
            episode_lengths=[],
            total_steps=0,
            total_episodes=0,
        )

    num_envs = int(getattr(eval_env, "num_envs", 1))
    if num_envs < 1:
        raise ValueError(f"eval_env.num_envs must be >= 1, got {num_envs}")

    base_env, normalizers = unwrap_frozen_normalizers(eval_env)
    predict_one, infer_ctx = _make_batch1_predictor(model, deterministic)

    with infer_ctx:
        if isinstance(base_env, (DummyEvalVecEnv, SubprocEvalVecEnv)):
            # Fast EvalVecEnv path: in paired mode (and multi-worker mode),
            # auto_reset=False eliminates SB3's unseeded auto-reset before
            # paired re-resets and after the final episode, and skips idle
            # workers. Single-worker unpaired mode keeps auto_reset=True so
            # its RNG advances identically across evaluations to stock
            # DummyVecEnv (preserving SAC-freeze trainer_digest parity).
            keep_unpaired_auto_reset = seed_base is None and num_envs == 1
            n_initial = min(num_envs, n_eval_episodes)
            active_workers = list(range(n_initial))
            worker_episode = {w: w for w in active_workers}
            next_ep = n_initial
            init_specs = [
                _episode_reset_spec(w, w, seed_base, reset_options)
                for w in active_workers
            ]
            init_obs = normalize_eval_obs(
                normalizers, base_env.reset_workers(init_specs)
            )
            worker_obs: dict[int, Any] = {
                w: slice_vec_obs(init_obs, pos)
                for pos, w in enumerate(active_workers)
            }
            while active_workers:
                actions = _predict_active_batch(
                    predict_one, active_workers, worker_obs
                )
                step_obs, rewards, dones, infos = base_env.step_active(
                    active_workers,
                    actions,
                    auto_reset=keep_unpaired_auto_reset,
                )
                step_obs = normalize_eval_obs(normalizers, step_obs)
                rewards = normalize_eval_rewards(normalizers, rewards)

                to_reset: list[
                    tuple[int, int | None, Mapping[str, Any] | None]
                ] = []
                still_active: list[int] = []
                for pos, w in enumerate(active_workers):
                    ep_idx = worker_episode[w]
                    done = bool(dones[pos])
                    aggregator.record_step(
                        ep_idx, float(rewards[pos]), done, infos[pos]
                    )
                    if done:
                        if next_ep < n_eval_episodes:
                            worker_episode[w] = next_ep
                            if keep_unpaired_auto_reset:
                                worker_obs[w] = slice_vec_obs(step_obs, pos)
                            else:
                                to_reset.append(
                                    _episode_reset_spec(
                                        w, next_ep, seed_base, reset_options
                                    )
                                )
                            next_ep += 1
                            still_active.append(w)
                        else:
                            del worker_episode[w]
                            del worker_obs[w]
                    else:
                        worker_obs[w] = slice_vec_obs(step_obs, pos)
                        still_active.append(w)
                active_workers = still_active
                if to_reset:
                    reset_obs = normalize_eval_obs(
                        normalizers, base_env.reset_workers(to_reset)
                    )
                    for pos, (w, _, _) in enumerate(to_reset):
                        worker_obs[w] = slice_vec_obs(reset_obs, pos)
        elif num_envs > 1:
            # Generic multi-worker VecEnv (e.g. stock DummyVecEnv/SubprocVecEnv
            # passed directly by a caller). Paired mode requires per-worker
            # resets through a plain or frozen-VecNormalize stack.
            can_reset_workers = isinstance(
                base_env, (DummyVecEnv, SubprocVecEnv)
            )
            if seed_base is not None and not can_reset_workers:
                raise TypeError(
                    "paired multi-worker evaluation requires DummyEvalVecEnv, "
                    "SubprocEvalVecEnv, DummyVecEnv, or SubprocVecEnv "
                    "(optionally wrapped in frozen VecNormalize)"
                )
            n_initial = min(num_envs, n_eval_episodes)
            active_workers = list(range(n_initial))
            worker_episode = {w: w for w in active_workers}
            next_ep = n_initial
            if seed_base is not None:
                assert isinstance(base_env, (DummyVecEnv, SubprocVecEnv))
                init_specs = [
                    _episode_reset_spec(w, w, seed_base, reset_options)
                    for w in active_workers
                ]
                init_obs = normalize_eval_obs(
                    normalizers, _reset_stock_workers(base_env, init_specs)
                )
                worker_obs = {
                    w: slice_vec_obs(init_obs, pos)
                    for pos, w in enumerate(active_workers)
                }
            else:
                all_obs = eval_env.reset()
                assert not isinstance(all_obs, tuple)
                worker_obs = {
                    w: slice_vec_obs(all_obs, w) for w in active_workers
                }

            while active_workers:
                active_actions = _predict_active_batch(
                    predict_one, active_workers, worker_obs
                )
                if len(active_workers) == num_envs:
                    full_actions = active_actions
                else:
                    # Fill idle slots with an in-bounds action from an active
                    # worker (no RNG draws); idle outputs are ignored below.
                    full_actions = np.empty(
                        (num_envs, *active_actions.shape[1:]),
                        dtype=active_actions.dtype,
                    )
                    full_actions[:] = active_actions[0]
                    for pos, w in enumerate(active_workers):
                        full_actions[w] = active_actions[pos]
                step_obs, rewards, dones, infos = eval_env.step(full_actions)
                assert not isinstance(step_obs, tuple)

                to_reset = []
                still_active = []
                for w in active_workers:
                    ep_idx = worker_episode[w]
                    done = bool(dones[w])
                    aggregator.record_step(
                        ep_idx, float(rewards[w]), done, infos[w]
                    )
                    if done:
                        if next_ep < n_eval_episodes:
                            worker_episode[w] = next_ep
                            if seed_base is not None:
                                to_reset.append(
                                    _episode_reset_spec(
                                        w, next_ep, seed_base, reset_options
                                    )
                                )
                            else:
                                # Stock VecEnv.step already auto-reset slot w.
                                worker_obs[w] = slice_vec_obs(step_obs, w)
                            next_ep += 1
                            still_active.append(w)
                        else:
                            del worker_episode[w]
                            del worker_obs[w]
                    else:
                        worker_obs[w] = slice_vec_obs(step_obs, w)
                        still_active.append(w)
                active_workers = still_active
                if to_reset:
                    assert isinstance(base_env, (DummyVecEnv, SubprocVecEnv))
                    reset_obs = normalize_eval_obs(
                        normalizers, _reset_stock_workers(base_env, to_reset)
                    )
                    for pos, (w, _, _) in enumerate(to_reset):
                        worker_obs[w] = slice_vec_obs(reset_obs, pos)
        else:
            # Generic single-worker VecEnv or test stub: preserve exact
            # reset_eval_episode + eval_env.step calls for compatibility with
            # custom wrappers and spy/stub environments.
            obs = reset_eval_episode(eval_env, seed_base, 0, reset_options)
            assert not isinstance(obs, tuple)
            ep_idx = 0
            while ep_idx < n_eval_episodes:
                action = predict_one(obs)
                obs, rewards, dones, infos = eval_env.step(action)
                assert not isinstance(obs, tuple)
                done = bool(dones[0])
                aggregator.record_step(ep_idx, float(rewards[0]), done, infos[0])
                if done:
                    ep_idx += 1
                    if seed_base is not None and ep_idx < n_eval_episodes:
                        obs = reset_eval_episode(
                            eval_env, seed_base, ep_idx, reset_options
                        )
                        assert not isinstance(obs, tuple)

    sums = aggregator.sums
    counts = aggregator.counts
    finals = aggregator.finals
    maxes = aggregator.maxes
    phase_counts = aggregator.phase_counts
    episode_finals = aggregator.episode_finals
    episode_sums = aggregator.episode_sums
    episode_rewards = aggregator.episode_rewards
    episode_lengths = aggregator.episode_lengths
    total_steps = aggregator.total_steps
    total_episodes = aggregator.total_episodes

    # Fall back to the last seen step if a rollout hit video_length
    # without termination and ``finals`` is empty.
    if not finals and aggregator.last_info is not None:
        scalar_keys = _scalar_info_keys(aggregator.last_info)
        if info_keys is not None:
            scalar_key_set = set(scalar_keys)
            scalar_keys = [
                key for key in info_keys if key in scalar_key_set
            ]
        for key in scalar_keys:
            finals[key] = float(aggregator.last_info[key])

    metrics: dict[str, float] = {
        "episode_length": total_steps / max(1, total_episodes),
    }
    if episode_rewards:
        metrics["episode_reward_mean"] = sum(episode_rewards) / len(
            episode_rewards
        )
    for key, total in sums.items():
        if counts[key] > 0:
            metrics[f"{key}_mean"] = total / counts[key]
        metrics[f"{key}_max"] = maxes[key]
    for key, value in finals.items():
        metrics[f"{key}_final"] = value

    # Per-episode terminal means: average each key's terminal value
    # across episodes. For monotone counters this is the mean
    # end-of-episode total (e.g. avg rallies completed per episode);
    # for the env's ``term_*`` flags it is the fraction of episodes
    # that ended that way (OOB / stall / timeout breakdown).
    if episode_finals:
        ep_keys: set[str] = set()
        for snap in episode_finals:
            ep_keys.update(snap)
        for key in ep_keys:
            vals = [s[key] for s in episode_finals if key in s]
            if vals:
                metrics[f"{key}_ep_mean"] = sum(vals) / len(vals)
        if success_key is not None:
            # Only score episodes whose terminal info actually carried
            # the key. If it never appears (misconfigured success_key),
            # omit success_rate entirely -- a visible gap -- rather than
            # reporting a confident 0.0 indistinguishable from real 0%.
            present = [
                s[success_key]
                for s in episode_finals
                if success_key in s
            ]
            if present:
                successes = [
                    1.0 if v >= success_threshold else 0.0
                    for v in present
                ]
                metrics["success_rate"] = sum(successes) / len(successes)

        for key in episode_distribution_keys:
            values = [
                snapshot[key]
                for snapshot in episode_finals
                if key in snapshot
            ]
            if values:
                metrics[f"{key}_ep_min"] = min(values)
                metrics[f"{key}_ep_p50"] = float(
                    np.quantile(values, 0.5)
                )
                metrics[f"{key}_ep_p90"] = float(
                    np.quantile(values, 0.9)
                )
                metrics[f"{key}_ep_max"] = max(values)

        for key, thresholds in survival_thresholds.items():
            values = [
                snapshot[key]
                for snapshot in episode_finals
                if key in snapshot
            ]
            if values:
                for threshold in thresholds:
                    metrics[f"{key}_ep_ge_{threshold}_rate"] = sum(
                        value >= threshold for value in values
                    ) / len(values)

    # Mean per-episode total for the designated per-step increments:
    # e.g. ``rew_hold_ep_sum_mean`` is the hold escrow's delivered
    # dose per eval episode (review finding §1.6: the reward
    # decomposition was absent from the metrics artifacts). Averaged
    # over the episodes that carried the key, mirroring the
    # ``_ep_mean`` convention above.
    if episode_sums:
        summed_keys: set[str] = set()
        for totals in episode_sums:
            summed_keys.update(totals)
        for key in summed_keys:
            totals_present = [
                totals[key] for totals in episode_sums if key in totals
            ]
            if totals_present:
                metrics[f"{key}_ep_sum_mean"] = sum(
                    totals_present
                ) / len(totals_present)

    if phase_key is not None and phase_counts and total_steps > 0:
        for phase_int, count in phase_counts.items():
            label = labels.get(phase_int, str(phase_int))
            metrics[f"phase_frac_{label}"] = count / total_steps
        # Also surface any declared labels that never appeared so
        # plots don't have surprise gaps.
        for phase_int, label in labels.items():
            if phase_int not in phase_counts:
                metrics.setdefault(f"phase_frac_{label}", 0.0)

    return EvaluationBatch(
        metrics=metrics,
        episode_rewards=episode_rewards,
        episode_lengths=episode_lengths,
        total_steps=total_steps,
        total_episodes=total_episodes,
    )


class InfoDictEvalCallback(BaseCallback):
    """Evaluate the policy and log per-episode ``info`` aggregates.

    Parameters
    ----------
    eval_env:
        A ``VecEnv`` (``num_envs >= 1``) matching the training env's spec.
        The callback schedules ``n_eval_episodes`` across all workers in
        deterministic episode order; it doesn't share with SB3's
        ``EvalCallback``.
    n_eval_episodes:
        Number of episodes to roll out per evaluation.
    eval_freq:
        Trigger the evaluation every ``eval_freq`` training steps.
    log_prefix:
        TensorBoard tag prefix.
    phase_key:
        If provided, ``info[phase_key]`` is treated as a categorical
        integer and logged as ``phase_frac_<label>`` per label. Omit
        when the env has no phase concept.
    phase_labels:
        Mapping from phase integer to human-readable suffix. If omitted,
        labels default to ``"0"``, ``"1"`` etc.
    deterministic:
        Passed to ``model.predict``. Evaluation is almost always
        deterministic, which is the default.
    success_key / success_threshold:
        When ``success_key`` is set, an episode counts as a success if
        its terminal ``info[success_key]`` is ``>= success_threshold``,
        and the fraction of successful episodes is logged as
        ``<prefix>/success_rate``. For WallBall, ``success_key=
        "bounce_count"`` with threshold 1 yields "fraction of eval
        episodes that completed at least one full rally" -- the real task
        metric that mean reward (shaping-dominated) obscures.
    info_keys:
        Optional allowlist of scalar keys to aggregate on every step. The
        default, ``None``, preserves the original all-scalars behaviour.
    terminal_info_keys:
        Scalar keys sampled only from terminal ``info`` snapshots. Each is
        reported as ``<key>_ep_mean``; boolean ``term_*`` flags therefore
        become a fault-type distribution across evaluation episodes.
    episode_distribution_keys:
        Terminal scalar keys for which episode-level min, median, 90th
        percentile, and max metrics are emitted. ``rally_count`` is the
        intended use.
    episode_survival_thresholds:
        Mapping from a terminal counter key to positive integer thresholds.
        For every threshold, the callback logs the fraction of evaluation
        episodes whose terminal counter reached it as
        ``<key>_ep_ge_<threshold>_rate``. For example, WallBall configures
        ``{"bounce_count": (2, 3, 5)}`` so a one-return plateau remains
        visible even when the mean counter improves through rare outliers.
    episode_sum_keys:
        Collected step keys treated as per-step increments and summed
        over each episode; the per-episode totals are averaged across
        eval episodes as ``<key>_ep_sum_mean``. The envs' ``rew_*``
        reward-decomposition components are the intended use: they are
        emitted fresh every step, so no other aggregate recovers the
        episode total a shaping term actually delivered (``_mean`` is
        step-weighted and ``_ep_mean`` reads only the terminal step's
        increment). The default ``None`` applies the repo-wide naming
        convention -- every collected step key with the ``rew_`` prefix
        is summed -- so recipes opt components in simply by listing
        them in ``info_keys``. Pass an explicit allowlist to override,
        or ``()`` to disable. When ``info_keys`` is also set, an
        explicit sum key missing from it would never be collected -- a
        silent no-op -- so that combination is rejected up front.
    csv_path:
        Optional path. When set, every evaluation appends one row per
        metric in long format (``timestep,metric,value``) so the data
        survives outside TensorBoard. The header is written on the
        first call.
    evaluations_npz_path:
        Optional path. When set, every evaluation also appends to an
        ``evaluations.npz`` in SB3 ``EvalCallback``'s exact schema
        (``timesteps``, ``results``, ``ep_lengths``), and the two
        ``eval/mean_reward`` / ``eval/mean_ep_length`` TensorBoard series
        are mirrored. This lets one stream own the reward artifact
        instead of standing up a second evaluator and a second env to
        roll the same distribution again: under headline-metric
        selection the reward ``EvalCallback`` is reporting-only
        (``best_model_save_path=None``) and this callback already
        collects per-episode returns for its own reward tie-break, so
        the extra pass was pure duplication. Writes are atomic and
        failures log-and-continue -- a diagnostic artifact must not take
        a run down (lesson 7).
    best_metric_keys:
        Ordered metric names (as they appear in this callback's metric
        dict, e.g. ``("bounce_count_ep_mean", "success_rate",
        "episode_reward_mean")``) compared lexicographically to decide
        whether an evaluation is a new best. Empty (the default)
        disables selection entirely. A metric absent from an
        evaluation compares as ``-inf`` and is reported on every such
        evaluation; ``train()`` rejects, before training, any key the
        eval env could never produce (see
        :meth:`unresolvable_metrics`).
    best_metric_min_delta:
        Per-key noise threshold for the lexicographic comparison: a key
        only counts as better (or worse) than the stored best when it
        differs by more than this amount, otherwise the comparison
        falls through to the next key. The default ``0.0`` keeps the
        historical strict-``>`` behaviour. Run 20260714_211111 crowned
        its best model (and reset the early-stop patience, extending a
        dead run by 225k steps) on a ~1e-8 reward difference; a delta
        of half the metric's granularity (``0.5 / n_eval_episodes`` for
        episode means and rates) makes a real one-episode change
        register while float noise never does. A scalar applies to
        every key; a mapping sets one delta per key (keys must be a
        subset of ``best_metric_keys``; a missing key means ``0.0``),
        for key sets whose scales differ -- one 0.25 delta sized for a
        crossings count makes a ``success_rate`` tie-break need a
        +25 pp swing. The same per-key deltas define flatness for the
        degenerate-signal guard.
    confirm_best:
        When ``True``, a candidate improvement over an existing best is
        re-evaluated on a second, independent ``n_eval_episodes`` batch
        and only accepted when the improvement holds there too. Run
        20260714_050506's best checkpoint beat its plateau by exactly
        one lucky 2-bounce episode in 30; confirmation makes a
        single-batch fluke twice as unlikely at the cost of one extra
        eval pass per candidate best. The first evaluation is always
        accepted unconfirmed (there is no best to defend yet). Unpaired,
        the stored best is the weaker of the two samples; paired (see
        ``eval_seed``), the best keeps one score per seed block and each
        batch is compared only with its own block's score.
    degenerate_stop_evals:
        When ``> 0``, stop training once this many *consecutive*
        evaluations produced a flat selection score (every
        ``degenerate_flat_keys`` key within its ``best_metric_min_delta``
        of the window's first sample) while
        every ``degenerate_guard_keys`` metric was exactly zero -- the
        signature of a run whose eval signal is dead (run
        20260714_211111 was flat at reward -1.0 with zero paddle
        contact from its second evaluation, yet burned 750k steps
        before patience fired). Independent of, and typically much
        faster than, ``early_stop_patience``; ``0`` (default) disables
        the guard.
    degenerate_guard_keys:
        Metric names that must all be exactly ``0.0`` for the
        degenerate-signal stop to fire. Pick the lowest rung of the
        env's competence ladder (e.g. ``paddle_hit_count_ep_mean`` for
        WallBall: no contact at all means nothing can improve). A key
        missing from an evaluation blocks the guard -- absence of
        evidence is not a dead run.
    degenerate_flat_keys:
        The selection keys that must be flat for the degenerate-signal
        stop to fire; a subset of ``best_metric_keys``. ``None``
        (default) requires every selection key to be flat -- the
        historical guard. A reward tie-break wandering ~0.3 per eval
        on a zero-contact "statue" policy keeps that guard disarmed
        (a dead PaddleTennis run stopped at eval 9-26 instead of the
        designed 5), so a recipe can exclude the continuous reward
        and judge flatness on its count/rate keys alone.
    degenerate_min_evals:
        Warm-up for the degenerate-signal stop: evaluations up to this
        count never enter the guard window, so the stop cannot fire
        before evaluation ``degenerate_min_evals +
        degenerate_stop_evals``. Use it to protect the phase where a
        dead eval signal is expected by design -- e.g. while a reset
        curriculum still holds its start distribution and the eval env
        already runs at full difficulty. ``0`` (default) arms the guard
        from the first evaluation.
    best_model_save_path:
        Directory that receives ``best_model.zip``, the paired
        ``best_vec_normalize.pkl`` (when the model trains under
        ``VecNormalize``), and ``best_model_meta.json`` (the selection
        step, keys, and values, plus the selecting batch's full metrics
        under ``metrics`` — so "which checkpoint is this and why"
        survives on disk) every time ``best_metric_keys`` improves.
    early_stop_patience:
        When set to N, stop training after N consecutive evaluations
        without a new best under ``best_metric_keys`` — the task-metric
        counterpart of SB3's ``StopTrainingOnNoModelImprovement``.
    early_stop_min_evals:
        Warm-up: evaluations completed before the patience counter
        starts. Best-model selection still runs during the warm-up, but
        evaluations without improvement only begin counting against
        ``early_stop_patience`` afterwards, so the earliest possible
        stop is evaluation ``early_stop_min_evals +
        early_stop_patience``. (Run 20260714_211111 predates this
        contract: its counter accrued during warm-up, allowing a stop
        at evaluation ``min_evals + 1``.)
    eval_seed / eval_reset_options:
        Paired evaluation. When ``eval_seed`` is set, standard-batch
        episode ``i`` of *every* evaluation resets with seed
        ``eval_seed + i`` (and, when ``eval_reset_options`` is given,
        reset options ``eval_reset_options[i % len]``, e.g. alternating
        ``{"serve_side": "a"}`` / ``{"serve_side": "b"}``), and the
        ``confirm_best`` batch uses ``eval_seed +
        CONFIRMATION_SEED_OFFSET + i``. Every evaluation then replays
        identical feeds, so a change between two evaluations is the
        policy's, not the draw's. ``None`` (default) keeps the legacy
        unpaired stream: the eval env's reset RNG simply continues
        across evaluations. Options without a seed are refused -- they
        are only applied by the paired resets, so they would be a
        silent no-op.
    record_n_updates:
        When ``True`` (``train()`` sets it for on-policy runs, PPO plan
        Step 6), every evaluation's ``csv_path`` rows include
        ``n_updates``: the model's SB3 ``_n_updates`` when the
        evaluation ran, the count ``progress.csv`` logs as
        ``train/n_updates`` (optimization epochs: ``n_epochs`` per
        rollout, fewer when ``target_kl`` ends a rollout's epochs
        early). An evaluation at ``0`` scored the initial policy. The
        row is written to the CSV only: it is not an evaluation
        metric, so selection, the gate and TensorBoard never see it.
        ``best_model_meta.json`` records the selecting evaluation's
        count as a top-level ``n_updates`` (outside its ``metrics``).
    best_ledger:
        ``train()``'s ``experiments.records.BestSaveLedger``: every best
        save's digests, so the run record can tell a save split between
        its renames even when no meta was renamed (a first save). Only
        read with ``best_model_save_path``.
    """

    def __init__(
        self,
        eval_env: VecEnv,
        n_eval_episodes: int = 5,
        eval_freq: int = 25_000,
        log_prefix: str = "eval_info",
        phase_key: str | None = None,
        phase_labels: Mapping[int, str] | None = None,
        deterministic: bool = True,
        success_key: str | None = None,
        success_threshold: float = 1.0,
        info_keys: Sequence[str] | None = None,
        terminal_info_keys: Sequence[str] = (),
        episode_distribution_keys: Sequence[str] = (),
        csv_path: str | None = None,
        evaluations_npz_path: str | None = None,
        best_metric_keys: Sequence[str] = (),
        best_model_save_path: str | None = None,
        early_stop_patience: int | None = None,
        early_stop_min_evals: int = 0,
        verbose: int = 0,
        episode_survival_thresholds: Mapping[str, Sequence[int]] | None = None,
        best_metric_min_delta: float | Mapping[str, float] = 0.0,
        confirm_best: bool = False,
        degenerate_stop_evals: int = 0,
        degenerate_guard_keys: Sequence[str] = (),
        degenerate_min_evals: int = 0,
        episode_sum_keys: Sequence[str] | None = None,
        degenerate_flat_keys: Sequence[str] | None = None,
        eval_seed: int | None = None,
        eval_reset_options: Sequence[Mapping[str, Any]] | None = None,
        record_n_updates: bool = False,
        best_ledger: BestSaveLedger | None = None,
    ) -> None:
        super().__init__(verbose)
        # ``collect_episode_metrics`` schedules episodes across all workers
        # and flushes aggregates in exact episode order, so any num_envs >= 1
        # is valid. ``getattr`` keeps stub envs in selection-only unit tests
        # working.
        eval_num_envs = getattr(eval_env, "num_envs", None)
        if eval_num_envs is not None and (
            isinstance(eval_num_envs, bool)
            or not isinstance(eval_num_envs, int)
            or eval_num_envs < 1
        ):
            raise ValueError(
                f"eval_env.num_envs must be a positive integer, got "
                f"{eval_num_envs!r}"
            )
        self.eval_env = eval_env
        self.n_eval_episodes = n_eval_episodes
        self.eval_freq = eval_freq
        self.log_prefix = log_prefix
        self.phase_key = phase_key
        self.phase_labels = dict(phase_labels or {})
        self.deterministic = deterministic
        self.success_key = success_key
        self.success_threshold = success_threshold
        self.info_keys = (
            None if info_keys is None else tuple(dict.fromkeys(info_keys))
        )
        self.terminal_info_keys = tuple(dict.fromkeys(terminal_info_keys))
        self.episode_distribution_keys = tuple(
            dict.fromkeys(episode_distribution_keys)
        )
        self.episode_survival_thresholds: dict[str, tuple[int, ...]] = {}
        for key, configured_thresholds in (
            episode_survival_thresholds or {}
        ).items():
            if not isinstance(key, str) or not key:
                raise ValueError(
                    "episode survival metric keys must be non-empty strings"
                )
            thresholds = tuple(dict.fromkeys(configured_thresholds))
            if any(
                isinstance(threshold, bool)
                or not isinstance(threshold, int)
                or threshold <= 0
                for threshold in thresholds
            ):
                raise ValueError(
                    "episode survival thresholds must be positive integers"
                )
            self.episode_survival_thresholds[key] = tuple(sorted(thresholds))
        # ``None`` keeps the ``rew_`` prefix convention (see the class
        # docstring); an explicit tuple pins the summed keys exactly.
        if episode_sum_keys is None:
            self.episode_sum_keys: tuple[str, ...] | None = None
        else:
            self.episode_sum_keys = tuple(dict.fromkeys(episode_sum_keys))
            if self.info_keys is not None:
                missing = [
                    key
                    for key in self.episode_sum_keys
                    if key not in self.info_keys
                ]
                if missing:
                    raise ValueError(
                        f"episode_sum_keys {missing} are absent from "
                        f"info_keys, so they would never be collected"
                    )
        self.csv_path = csv_path
        if not isinstance(record_n_updates, bool):
            raise TypeError("record_n_updates must be a bool")
        self.record_n_updates = record_n_updates
        self.evaluations_npz_path = evaluations_npz_path
        # Rows for ``evaluations.npz``: SB3's EvalCallback schema, so
        # notebook_utils' learning plots and stage_summary's reward block
        # read this stream unchanged.
        self._npz_timesteps: list[int] = []
        self._npz_results: list[list[float]] = []
        self._npz_ep_lengths: list[list[int]] = []
        # Per-episode reward/length samples from the most recent
        # ``_collect_metrics`` call, or None when it did not run (tests
        # monkeypatch that method, so absence must be tolerated).
        self._last_episode_samples: (
            tuple[list[float], list[int]] | None
        ) = None
        self.best_metric_keys = tuple(dict.fromkeys(best_metric_keys))
        self.best_model_save_path = best_model_save_path
        self.best_ledger = best_ledger
        self.early_stop_patience = early_stop_patience
        self.early_stop_min_evals = int(early_stop_min_evals)
        # The configured form (scalar or per-key dict) stays inspectable;
        # selection and the flatness test read the aligned per-key tuple.
        self.best_metric_min_delta, self._min_deltas = _resolve_min_deltas(
            best_metric_min_delta, self.best_metric_keys
        )
        self.confirm_best = bool(confirm_best)
        if isinstance(degenerate_stop_evals, bool) or not isinstance(
            degenerate_stop_evals, int
        ):
            raise TypeError("degenerate_stop_evals must be an integer")
        if degenerate_stop_evals < 0:
            raise ValueError("degenerate_stop_evals must be nonnegative")
        self.degenerate_stop_evals = degenerate_stop_evals
        if isinstance(degenerate_min_evals, bool) or not isinstance(
            degenerate_min_evals, int
        ):
            raise TypeError("degenerate_min_evals must be an integer")
        if degenerate_min_evals < 0:
            raise ValueError("degenerate_min_evals must be nonnegative")
        self.degenerate_min_evals = degenerate_min_evals
        self.degenerate_guard_keys = tuple(
            dict.fromkeys(degenerate_guard_keys)
        )
        if self.degenerate_stop_evals > 0 and not self.degenerate_guard_keys:
            raise ValueError(
                "degenerate_stop_evals requires degenerate_guard_keys"
            )
        if degenerate_flat_keys is None:
            self.degenerate_flat_keys: tuple[str, ...] | None = None
        else:
            flat_keys = _string_keys(
                degenerate_flat_keys, "degenerate_flat_keys"
            )
            if not flat_keys:
                # An empty set would drop the flatness half of the guard
                # entirely; None is the spelling for "every key".
                raise ValueError(
                    "degenerate_flat_keys must name at least one selection "
                    "key (None requires every best_metric_keys key to be "
                    "flat)"
                )
            unknown = [
                key for key in flat_keys if key not in self.best_metric_keys
            ]
            if unknown:
                raise ValueError(
                    f"degenerate_flat_keys {unknown} are not selection "
                    f"keys; best_metric_keys are "
                    f"{list(self.best_metric_keys)}"
                )
            self.degenerate_flat_keys = flat_keys
        # Score indices the flatness test reads (every key by default).
        self._flat_indices = tuple(
            index
            for index, key in enumerate(self.best_metric_keys)
            if self.degenerate_flat_keys is None
            or key in self.degenerate_flat_keys
        )
        if eval_seed is not None and (
            isinstance(eval_seed, bool)
            or not isinstance(eval_seed, (int, np.integer))
        ):
            raise TypeError(f"eval_seed must be an integer, got {eval_seed!r}")
        if eval_seed is not None and eval_seed < 0:
            raise ValueError("eval_seed must be nonnegative")
        self.eval_seed = None if eval_seed is None else int(eval_seed)
        self.eval_reset_options: tuple[dict[str, Any], ...] | None = None
        if eval_reset_options is not None:
            self.eval_reset_options = _reset_options_tuple(eval_reset_options)
            if self.eval_seed is None:
                raise ValueError(
                    "eval_reset_options requires eval_seed: options are "
                    "only applied by the paired-evaluation resets, so "
                    "without a seed they would be a silent no-op"
                )
        # True while the confirm_best batch rolls, which selects the
        # confirmation seed block (see _rollout_seed_base).
        self._confirmation_pass = False
        self._best_score: tuple[float, ...] | None = None
        # Paired evaluation only: the confirmation-block score of the
        # stored best (None until a best was accepted on a
        # confirmation), so each seed block is compared with itself.
        self._best_confirm_score: tuple[float, ...] | None = None
        self._evals_since_best = 0
        self._eval_count = 0
        # Caller-owned scalars merged into every evaluation's metrics
        # (see set_context_metric). Ordered dict so CSV rows stay stable.
        self._context_metrics: dict[str, float] = {}
        # Most recent evaluation's aggregated metrics and a monotonically
        # increasing completion counter, for consumers that react to
        # evaluations (e.g. performance-gated curriculum callbacks).
        self.last_metrics: dict[str, float] | None = None
        # The confirmation batch's metrics when ``confirm_best`` re-sampled
        # a candidate on the most recent evaluation, else None. Published
        # as diagnostic surface: the batch is a full ``n_eval_episodes``
        # rollout that otherwise vanishes except for the copy stored in
        # best_model_meta.json.
        #
        # Deliberately NOT pooled into the curriculum gate's promotion
        # window, though it is tempting to -- see docs/DECISIONS.md. The
        # batch is CONDITIONALLY sampled (it only runs when the primary
        # batch beat the running best), so averaging it in regresses
        # exactly the high draws toward the mean and leaves low draws
        # alone. That biases the window downward, silently raising the
        # gate bar.
        self.last_confirmation_metrics: dict[str, float] | None = None
        self.completed_evals = 0
        # (score, guard values) for the most recent evaluations, sized to
        # the degenerate-signal window.
        self._recent_signal: deque[
            tuple[tuple[float, ...], tuple[float, ...]]
        ] = deque(maxlen=max(1, self.degenerate_stop_evals))
        #: Why this callback ended training, when it did: a
        #: machine-readable line train() persists into
        #: ``stage_summary.txt``. The console print scrolls away with
        #: the Colab runtime; the artifact must be able to say why an
        #: unattended run stopped.
        self.stop_reason: str | None = None

    def _on_step(self) -> bool:
        if self.eval_freq <= 0 or self.n_calls % self.eval_freq != 0:
            return True

        # If the model wraps its training env in VecNormalize, copy the
        # current obs_rms/ret_rms into our eval env so the policy sees
        # observations normalized to the same scale it just trained on.
        get_vec_norm = getattr(self.model, "get_vec_normalize_env", None)
        if get_vec_norm is not None and get_vec_norm() is not None:
            try:
                from stable_baselines3.common.vec_env import (
                    sync_envs_normalization,
                )

                sync_envs_normalization(self.training_env, self.eval_env)
            except (AttributeError, AssertionError) as error:
                # A wrapper-stack mismatch here means every evaluation
                # -- and therefore best-model selection -- scores the
                # policy on stale normalization stats while looking
                # healthy. train() always wraps both sides identically,
                # so this fires only on hand-wired stacks (tests use
                # unwrapped stubs); keep evaluating, but say so loudly
                # every time rather than silently mismeasuring. The
                # message must not touch self.training_env: that
                # property can be the very thing that raised, and
                # re-evaluating it here would escalate the warning into
                # an uncaught crash.
                print(
                    f"[InfoDictEvalCallback] could not sync "
                    f"normalization stats from the training env to the "
                    f"eval env: {error!r}; evaluations are using the "
                    f"eval env's existing statistics"
                )

        self._last_episode_samples = None
        metrics = self._collect_metrics()
        self._merge_context(metrics)
        self.last_metrics = dict(metrics)
        # Cleared per evaluation so a consumer never pools a stale
        # confirmation from an earlier eval.
        self.last_confirmation_metrics = None
        self.completed_evals += 1

        logger = self.logger
        for name, value in metrics.items():
            logger.record(f"{self.log_prefix}/{name}", value)
        if self.evaluations_npz_path is not None:
            # This stream owns evaluations.npz, i.e. it replaced the
            # reward evaluator. Mirror the two series that evaluator
            # published so existing TensorBoard dashboards and any
            # eval/mean_reward consumer keep working.
            if "episode_reward_mean" in metrics:
                logger.record("eval/mean_reward", metrics["episode_reward_mean"])
            if "episode_length" in metrics:
                logger.record("eval/mean_ep_length", metrics["episode_length"])

        if self.csv_path is not None:
            self._append_csv(self._csv_rows(metrics), self.num_timesteps)
        if self.evaluations_npz_path is not None:
            self._append_evaluations_npz(self.num_timesteps)

        return self._update_best_and_maybe_stop(metrics)

    def _csv_rows(self, metrics: Mapping[str, float]) -> Mapping[str, float]:
        """``metrics``, plus the ``n_updates`` row under ``record_n_updates``.

        A collected metric of the same name would make the row
        ambiguous, so it fails loudly at the first evaluation, like a
        context-metric collision.
        """
        if not self.record_n_updates:
            return metrics
        if N_UPDATES_METRIC in metrics:
            raise ValueError(
                f"record_n_updates: an evaluation metric is already named "
                f"'{N_UPDATES_METRIC}'"
            )
        return {**metrics, N_UPDATES_METRIC: float(self._model_n_updates())}

    def _model_n_updates(self) -> int:
        """The model's SB3 ``_n_updates`` (``record_n_updates`` only)."""
        n_updates = getattr(self.model, "_n_updates", None)
        if isinstance(n_updates, bool) or not isinstance(n_updates, int):
            raise TypeError(
                f"record_n_updates: the model's _n_updates is "
                f"{n_updates!r}, not an SB3 update count"
            )
        return n_updates

    def _append_evaluations_npz(self, timestep: int) -> None:
        """Append this evaluation to ``evaluations.npz`` and rewrite it.

        Emits SB3 ``EvalCallback``'s exact schema (``timesteps``,
        ``results``, ``ep_lengths``) so this stream can own the artifact
        when the reward evaluator is retired, and every existing reader
        -- notebook_utils' learning plots, ``stage_summary.txt``'s reward
        block -- keeps working.

        Diagnostic-only, so a failure logs and continues rather than
        taking the run down with it.
        """
        destination = self.evaluations_npz_path
        if destination is None:
            return
        samples = self._last_episode_samples
        if samples is None:
            return
        rewards, lengths = samples
        if not rewards:
            return
        if self._npz_results and len(rewards) != len(self._npz_results[0]):
            # Ragged rows cannot form the rectangular array the schema
            # promises. Say so rather than silently dropping the row.
            print(
                f"[InfoDictEvalCallback] skipping evaluations.npz row at "
                f"{timestep} steps: {len(rewards)} episodes, expected "
                f"{len(self._npz_results[0])}"
            )
            return
        self._npz_timesteps.append(int(timestep))
        self._npz_results.append(list(rewards))
        self._npz_ep_lengths.append(list(lengths))
        temporary = f"{destination}.tmp.npz"
        try:
            parent = os.path.dirname(destination)
            if parent:
                os.makedirs(parent, exist_ok=True)
            np.savez(
                temporary,
                timesteps=np.asarray(self._npz_timesteps, dtype=np.int64),
                results=np.asarray(self._npz_results, dtype=np.float64),
                ep_lengths=np.asarray(self._npz_ep_lengths, dtype=np.int64),
            )
            os.replace(temporary, destination)
        except BaseException as error:
            # Any failure, a KeyboardInterrupt (a stopped Colab cell)
            # included, removes the temporary: a leftover fails the run
            # directory's verification (experiments.records). Only a
            # disk-level failure is logged and survived.
            try:
                os.remove(temporary)
            except OSError:
                pass
            if not isinstance(error, OSError):
                raise
            print(
                f"[InfoDictEvalCallback] could not write "
                f"{destination}: {error}"
            )

    def _collect_metrics(self) -> dict[str, float]:
        """Roll out ``n_eval_episodes`` on the eval env and aggregate.

        Pure measurement -- no TensorBoard/CSV logging and no selection
        side effects -- so ``confirm_best`` can rerun it for an
        independent second sample. The rollout and aggregation are
        :func:`collect_episode_metrics`, which the offline harness
        shares.
        """
        batch = collect_episode_metrics(
            self.model,
            self.eval_env,
            n_eval_episodes=self.n_eval_episodes,
            deterministic=self.deterministic,
            # Paired mode pins every episode's reset (see eval_seed);
            # None keeps the legacy stream, where one reset opens the
            # batch and the VecEnv's own auto-resets continue its RNG.
            seed_base=self._rollout_seed_base(),
            reset_options=self.eval_reset_options,
            info_keys=self.info_keys,
            terminal_info_keys=self.terminal_info_keys,
            episode_distribution_keys=self.episode_distribution_keys,
            episode_survival_thresholds=self.episode_survival_thresholds,
            episode_sum_keys=self.episode_sum_keys,
            success_key=self.success_key,
            success_threshold=self.success_threshold,
            phase_key=self.phase_key,
            phase_labels=self.phase_labels,
        )
        self._last_episode_samples = (
            batch.episode_rewards,
            batch.episode_lengths,
        )
        metrics = batch.metrics
        total_episodes = batch.total_episodes
        total_steps = batch.total_steps

        if self.verbose:
            # One readable line per evaluation, at eval_freq cadence --
            # the periodic progress SB3's EvalCallback used to print
            # before headline selection retired it. ``log_prefix``
            # leads so the matched-stage and final-config streams stay
            # distinguishable when both are verbose. The stage index is
            # read from the context metrics because ``_merge_context``
            # runs after this method returns.
            fields = [
                f"step={self.num_timesteps}",
                f"episodes={total_episodes}",
                f"total_steps={total_steps}",
            ]
            reward = metrics.get("episode_reward_mean")
            if reward is not None:
                fields.append(f"reward={reward:.3f}")
            episode_length = metrics.get("episode_length")
            if episode_length is not None:
                fields.append(f"len={episode_length:.0f}")
            stage = self._context_metrics.get("curriculum_stage_index")
            if stage is not None:
                fields.append(f"stage={stage:.0f}")
            for key in self.best_metric_keys[:1]:
                selection_value = metrics.get(key)
                if selection_value is not None:
                    fields.append(f"{key}={selection_value:.3f}")
            print(f"[{self.log_prefix}] " + " ".join(fields))

        return metrics

    def _rollout_seed_base(self) -> int | None:
        """First reset seed of the batch about to roll, or None (unpaired).

        The standard batch starts at ``eval_seed``; the ``confirm_best``
        batch at ``eval_seed + CONFIRMATION_SEED_OFFSET``, so a
        confirmation is an independent sample yet itself replays the
        same feeds at every evaluation.
        """
        if self.eval_seed is None:
            return None
        if self._confirmation_pass:
            return self.eval_seed + CONFIRMATION_SEED_OFFSET
        return self.eval_seed

    def _reset_for_episode(self, seed_base: int | None, episode: int) -> Any:
        """Reset the eval env for batch episode ``episode``
        (:func:`reset_eval_episode` with this callback's options)."""
        return reset_eval_episode(
            self.eval_env, seed_base, episode, self.eval_reset_options
        )

    def _collect_confirmation_metrics(self) -> dict[str, float]:
        """Roll the ``confirm_best`` batch (its own paired seed block)."""
        self._confirmation_pass = True
        try:
            return self._collect_metrics()
        finally:
            self._confirmation_pass = False

    def _is_episode_sum_key(self, key: str) -> bool:
        """Whether a collected step key is summed per episode
        (:func:`is_episode_sum_key` with this callback's keys)."""
        return is_episode_sum_key(key, self.episode_sum_keys)

    def producible_metric_names(
        self, info_scalar_keys: Iterable[str]
    ) -> frozenset[str]:
        """Metric names an evaluation can emit, given the env's info keys.

        Mirrors :meth:`_collect_metrics`'s naming for an eval env whose
        ``info`` carries the scalar keys ``info_scalar_keys`` (e.g. from
        one probe reset and step), plus the context metrics already
        set. Phase fractions for integer phases without a declared
        label cannot be enumerated; :meth:`unresolvable_metrics`
        accepts those by pattern.
        """
        available = set(info_scalar_keys)
        if self.info_keys is None:
            step_keys = available
        else:
            step_keys = {key for key in self.info_keys if key in available}
        names = {"episode_length", "episode_reward_mean"}
        names.update(self._context_metrics)
        for key in step_keys:
            names.update(
                (f"{key}_mean", f"{key}_max", f"{key}_final", f"{key}_ep_mean")
            )
            if self._is_episode_sum_key(key):
                names.add(f"{key}_ep_sum_mean")
        terminal_requested = {
            *self.terminal_info_keys,
            *self.episode_distribution_keys,
            *self.episode_survival_thresholds,
        }
        if self.success_key is not None:
            terminal_requested.add(self.success_key)
            if self.success_key in available:
                names.add("success_rate")
        names.update(
            f"{key}_ep_mean" for key in terminal_requested & available
        )
        for key in self.episode_distribution_keys:
            if key in available:
                names.update(
                    f"{key}_ep_{suffix}"
                    for suffix in ("min", "p50", "p90", "max")
                )
        for key, thresholds in self.episode_survival_thresholds.items():
            if key in available:
                names.update(
                    f"{key}_ep_ge_{threshold}_rate" for threshold in thresholds
                )
        if self.phase_key is not None and self.phase_key in available:
            names.update(
                f"phase_frac_{label}" for label in self.phase_labels.values()
            )
        return frozenset(names)

    def unresolvable_metrics(
        self,
        names: Iterable[str],
        info_scalar_keys: Iterable[str],
        *,
        context_names: Iterable[str] = (),
    ) -> list[str]:
        """The ``names`` no evaluation of this callback could ever emit.

        ``context_names`` are context metrics a caller will set later
        (a performance gate stamps its stage index at training start).
        A selection key in the result would score ``-inf`` at every
        evaluation -- silently handing selection to the remaining keys
        -- and a guard key in it would keep the degenerate-signal stop
        disarmed for the whole run.
        """
        available = set(info_scalar_keys)
        producible = self.producible_metric_names(available) | set(
            context_names
        )
        phase_prefix = (
            "phase_frac_"
            if self.phase_key is not None and self.phase_key in available
            else None
        )
        return [
            name
            for name in dict.fromkeys(names)
            if name not in producible
            and not (
                phase_prefix is not None
                and name.startswith(phase_prefix)
                and name[len(phase_prefix):].lstrip("-").isdigit()
            )
        ]

    def set_context_metric(self, name: str, value: float) -> None:
        """Attach a caller-owned scalar to every subsequent evaluation.

        The value is merged into the aggregated metrics of each future
        evaluation, so it reaches TensorBoard, the long-format CSV,
        ``last_metrics`` consumers, and ``best_model_meta.json``. The
        canonical use is a performance-gated curriculum stamping its
        stage index onto the matched eval stream: run
        20260721_004722's stage timeline was reconstructible only by
        joining logger columns by timestep, because no eval artifact
        recorded which geometry it measured. Setting the same name again
        overwrites the previous value (a stage advance).
        """
        if not isinstance(name, str) or not name.strip():
            raise ValueError("context metric name must be a non-empty string")
        resolved = float(value)
        if not np.isfinite(resolved):
            raise ValueError("context metric value must be finite")
        self._context_metrics[name] = resolved

    def _merge_context(self, metrics: dict[str, float]) -> None:
        """Merge context scalars, refusing to shadow a collected metric.

        A collision means an env info key and a context name overlap --
        silently preferring either side would corrupt whichever consumer
        expected the other, so fail loudly on the first evaluation.
        """
        for name, value in self._context_metrics.items():
            if name in metrics:
                raise ValueError(
                    f"context metric '{name}' collides with a collected "
                    f"evaluation metric of the same name"
                )
            metrics[name] = value

    def reset_selection_state(self) -> None:
        """Forget the best score, patience, and degenerate-signal window.

        For callers that change the evaluation distribution mid-run (a
        performance-gated curriculum advancing a stage): scores from
        different distributions are not comparable, so a best banked on
        an easier stage must not bar a genuinely better later policy --
        nor should flatness or patience accrued across the boundary
        count. Saved best artifacts stay on disk until a post-reset
        evaluation produces a new best and overwrites them.
        """
        self._best_score = None
        self._best_confirm_score = None
        self._evals_since_best = 0
        self._recent_signal.clear()

    def _warn_missing_selection_metrics(
        self, metrics: Mapping[str, float]
    ) -> None:
        """Say so, every evaluation, when a selection or guard key is absent.

        Scoring is unchanged -- a missing selection key still compares
        as ``-inf`` and a missing guard key still blocks the guard --
        but neither may happen silently: a typo'd key otherwise hands
        selection to the remaining keys (ultimately reward, the
        failure run 20260712_190054 exists to prevent). ``train()``
        rejects such keys before training; this covers callers that
        wire the callback by hand.
        """
        missing_selection = [
            key for key in self.best_metric_keys if key not in metrics
        ]
        if missing_selection:
            print(
                f"[InfoDictEvalCallback] selection key(s) "
                f"{missing_selection} absent from the evaluation at "
                f"{self.num_timesteps} steps: they score as -inf, so "
                f"best-model selection falls through to the remaining "
                f"keys"
            )
        if self.degenerate_stop_evals > 0:
            missing_guard = [
                key for key in self.degenerate_guard_keys if key not in metrics
            ]
            if missing_guard:
                print(
                    f"[InfoDictEvalCallback] degenerate guard key(s) "
                    f"{missing_guard} absent from the evaluation at "
                    f"{self.num_timesteps} steps: the degenerate-signal "
                    f"stop cannot fire while they are missing"
                )

    def _score_of(self, metrics: Mapping[str, float]) -> tuple[float, ...]:
        return tuple(
            float(metrics.get(key, float("-inf")))
            for key in self.best_metric_keys
        )

    def _improves(
        self, score: tuple[float, ...], best: tuple[float, ...] | None
    ) -> bool:
        """Lexicographic improvement with a per-key noise threshold.

        A key only decides the comparison when it differs from the best
        by more than its ``best_metric_min_delta``; within the threshold
        the comparison falls through to the next key, and a full tie is
        not an improvement. With the default delta of 0.0 this is
        exactly the historical strict-``>`` tuple comparison. The
        comparison is ``experiments.select.improves``, the one the
        offline ``select()`` applies.
        """
        return improves(score, best, self._min_deltas)

    def _update_best_and_maybe_stop(
        self, metrics: Mapping[str, float]
    ) -> bool:
        """Task-metric best-model selection + patience-based early stop.

        Scores are compared lexicographically over ``best_metric_keys``
        (see :meth:`_improves`). Returns ``False`` (stopping training)
        once ``early_stop_patience`` consecutive post-warm-up
        evaluations pass without a new best, or as soon as the
        degenerate-signal guard trips.
        """
        if not self.best_metric_keys:
            return True
        self._eval_count += 1
        self._warn_missing_selection_metrics(metrics)
        score = self._score_of(metrics)
        improved = self._improves(score, self._best_score)
        banked_score = score
        confirmation: Mapping[str, float] | None = None
        confirm_score: tuple[float, ...] | None = None
        if improved and self.confirm_best and (
            self._best_score is not None or self.eval_seed is not None
        ):
            # One independent second sample before dethroning the best:
            # with 30-episode evals a single lucky episode moves an
            # episode-mean by 1/30, enough to win a strict comparison.
            # Under paired evaluation (eval_seed is not None), the first
            # best also rolls its confirmation block so every subsequent
            # candidate's confirmation block is compared strictly within
            # the confirmation block (never cross-block against eval 1's
            # standard block), matching experiments.select.select().
            confirmation = self._collect_confirmation_metrics()
            self._merge_context(confirmation)
            # Published whether or not the candidate survives: as
            # evidence about the *policy's* current performance the batch
            # is valid either way, and a gate pooling it must not see a
            # sample set that depends on the selection outcome.
            self.last_confirmation_metrics = dict(confirmation)
            confirm_score = self._score_of(confirmation)
            if self.eval_seed is not None:
                # Paired: the standard and confirmation batches each
                # replay their own fixed seed block, so each is compared
                # only with the stored best's score on the same block
                # (the standard test above already is). Banking the
                # weaker sample would store a confirmation-block score
                # that every later standard batch is then measured
                # against: a policy reading higher on the standard block
                # would pass the first test and re-roll a confirmation
                # at every evaluation, unchanged.
                reference = (
                    None
                    if self._best_score is None
                    else (
                        self._best_score
                        if self._best_confirm_score is None
                        else self._best_confirm_score
                    )
                )
                if not self._improves(confirm_score, reference):
                    improved = False
            elif self._improves(confirm_score, self._best_score):
                # Unpaired: both batches are draws from one stream. Bank
                # the weaker of the two samples symmetrically -- under
                # the delta-tolerant ordering when they differ past
                # delta, and min(score, confirm_score) on a within-delta
                # tie -- without mutating ``score`` so the degenerate
                # guard still sees the standard batch's reading.
                if self._improves(score, confirm_score):
                    banked_score = confirm_score
                elif self._improves(confirm_score, score):
                    banked_score = score
                else:
                    banked_score = min(score, confirm_score)
            else:
                improved = False

        if improved:
            self._best_score = banked_score
            if self.eval_seed is not None:
                self._best_confirm_score = confirm_score
            self._evals_since_best = 0
            self._save_best(metrics, confirmation=confirmation)
        elif self._eval_count > self.early_stop_min_evals:
            # Warm-up evaluations never count against the patience, so
            # the earliest stop is eval min_evals + patience -- the
            # documented "at least 2N evaluations" contract when both
            # are set to N.
            self._evals_since_best += 1

        if self._degenerate_signal(score, metrics):
            flat_keys = "/".join(
                self.best_metric_keys[index] for index in self._flat_indices
            )
            self.stop_reason = (
                f"degenerate_signal: {flat_keys} "
                f"flat and {'/'.join(self.degenerate_guard_keys)} zero "
                f"for the last {self.degenerate_stop_evals} evaluations"
            )
            print(
                f"Stopping training: {flat_keys} "
                f"flat and {'/'.join(self.degenerate_guard_keys)} zero "
                f"for the last {self.degenerate_stop_evals} evaluations "
                f"-- the evaluation signal is dead."
            )
            return False

        if (
            self.early_stop_patience is not None
            and self.early_stop_patience > 0
            and self._evals_since_best >= self.early_stop_patience
        ):
            self.stop_reason = (
                f"early_stop_patience: no improvement in "
                f"{'/'.join(self.best_metric_keys)} for the last "
                f"{self._evals_since_best} evaluations"
            )
            # A run-ending decision is always worth one line, verbose
            # or not (mirrors SB3's StopTrainingOnNoModelImprovement).
            print(
                f"Stopping training: no improvement in "
                f"{'/'.join(self.best_metric_keys)} for the last "
                f"{self._evals_since_best} evaluations."
            )
            return False
        return True

    def _degenerate_signal(
        self, score: tuple[float, ...], metrics: Mapping[str, float]
    ) -> bool:
        """True when the eval signal has been provably dead for the window.

        Dead means: the selection score is flat (every
        ``degenerate_flat_keys`` key -- by default every selection key --
        within its ``best_metric_min_delta`` of the window's first
        sample, so a float-noise key like ``episode_reward_mean`` cannot
        silently disarm the guard) across the last
        ``degenerate_stop_evals`` evaluations AND every guard key (the
        lowest rung of the competence ladder) is exactly zero in all of
        them. Evaluations during the ``degenerate_min_evals`` warm-up
        never enter the window, so a curriculum run cannot be killed
        while its schedule still holds the start distribution. A guard
        key missing from ``metrics`` blocks the guard for that window.
        """
        if self.degenerate_stop_evals <= 0:
            return False
        if self._eval_count <= self.degenerate_min_evals:
            return False
        guard = tuple(
            float(metrics[key]) if key in metrics else float("nan")
            for key in self.degenerate_guard_keys
        )
        self._recent_signal.append((score, guard))
        if len(self._recent_signal) < self.degenerate_stop_evals:
            return False
        first, _ = self._recent_signal[0]
        for recorded, _ in self._recent_signal:
            for index in self._flat_indices:
                value, reference = recorded[index], first[index]
                if value == reference:
                    continue
                if not (abs(value - reference) <= self._min_deltas[index]):
                    return False
        return all(
            all(value == 0.0 for value in recorded_guard)
            for _, recorded_guard in self._recent_signal
        )

    def _save_best(
        self,
        metrics: Mapping[str, float],
        confirmation: Mapping[str, float] | None = None,
    ) -> None:
        """Write best_model.zip + paired normalizer stats + meta json.

        Each file is written under a temporary name beside its target
        and the three are renamed into place together, the meta last
        (``experiments.records.ReplaceTogether``): an interrupt inside a
        write (a stopped Colab cell) leaves the previous best whole and
        no temporary behind. One between two renames leaves a meta whose
        sha256s no longer bind the files, which the run record reports
        instead of the meta's selection (as it reports, through
        ``best_ledger``, a first save split before its meta's rename).
        """
        if self.best_model_save_path is None:
            return
        os.makedirs(self.best_model_save_path, exist_ok=True)
        with ReplaceTogether(self.best_ledger) as staged:
            self._stage_best(staged, metrics, confirmation)
            staged.commit()

    def _stage_best(
        self,
        staged: ReplaceTogether,
        metrics: Mapping[str, float],
        confirmation: Mapping[str, float] | None,
    ) -> None:
        """Write the best triple's temporaries (``_save_best`` renames them)."""
        assert self.best_model_save_path is not None
        model_path = os.path.join(self.best_model_save_path, "best_model.zip")
        # SB3 appends ".zip" only to a path without a suffix; the
        # temporary's ".tmp-<pid>" keeps it as given.
        artifact_paths = {"best_model.zip": staged.stage(model_path)}
        from courtside_dynamics.callbacks.performance_gate import (
            restore_paused_gradient_steps,
        )

        with restore_paused_gradient_steps(self.model):
            self.model.save(artifact_paths["best_model.zip"])
        get_vec_norm = getattr(self.model, "get_vec_normalize_env", None)
        vec_norm = get_vec_norm() if get_vec_norm is not None else None
        if vec_norm is not None:
            # Paired stats snapshot: replaying best_model against
            # end-of-training stats is a silent obs-distribution
            # mismatch (see _SaveBestOnNewBest in train.py).
            normalizer_path = os.path.join(
                self.best_model_save_path, "best_vec_normalize.pkl"
            )
            artifact_paths["best_vec_normalize.pkl"] = staged.stage(
                normalizer_path
            )
            vec_norm.save(artifact_paths["best_vec_normalize.pkl"])
        meta = {
            "timestep": int(self.num_timesteps),
            "selection_keys": list(self.best_metric_keys),
            "selection_values": {
                key: float(metrics[key])
                for key in self.best_metric_keys
                if key in metrics
            },
            # The selecting batch's full aggregate (reward, *_ep_mean
            # counters, rates, ...). stage_summary's best-checkpoint
            # block reports these: under headline selection the reward
            # series in evaluations.npz is a different stream's episodes,
            # and the *_final values in eval_info.csv are one (last)
            # episode, not the batch that won.
            "metrics": {key: float(value) for key, value in metrics.items()},
            # Paired evaluation: the seed block the selecting batch rolled
            # (episode i reset with eval_seed + i), so it can be replayed.
            **(
                {"eval_seed": self.eval_seed}
                if self.eval_seed is not None
                else {}
            ),
            # On-policy runs: the SB3 update count behind the saved
            # policy. An evaluation runs before its rollout's update, so
            # a best selected at 0 is the untrained initial policy, and
            # the run summary says so.
            **(
                {N_UPDATES_METRIC: self._model_n_updates()}
                if self.record_n_updates
                else {}
            ),
            # Present only when confirm_best re-sampled the candidate:
            # the independent second batch that the improvement also won.
            **(
                {
                    "confirmation_values": {
                        key: float(confirmation[key])
                        for key in self.best_metric_keys
                        if key in confirmation
                    }
                }
                if confirmation is not None
                else {}
            ),
            # Context scalars active at selection time (e.g. the
            # curriculum stage this best was measured at), so "best 3.80"
            # is never ambiguous about its geometry again.
            **(
                {"context": dict(self._context_metrics)}
                if self._context_metrics
                else {}
            ),
            # Bind the checkpoint and its observation statistics to this
            # selection event. A same-shape normalizer from another run would
            # otherwise load successfully while silently changing every input.
            # Hashed from the temporaries: the bytes the renames publish.
            "artifacts": {
                name: {"sha256": _sha256_file(path)}
                for name, path in artifact_paths.items()
            },
        }
        meta_path = os.path.join(
            self.best_model_save_path, "best_model_meta.json"
        )
        with open(staged.stage(meta_path), "w") as f:
            json.dump(meta, f, indent=2)
            f.write("\n")

    #: The co-produced triple ``_save_best`` writes; ``archive_best``
    #: copies whichever of these exist (the normalizer is absent when
    #: the model trains without VecNormalize).
    _BEST_ARTIFACT_NAMES = (
        "best_model.zip",
        "best_vec_normalize.pkl",
        "best_model_meta.json",
    )

    def archive_best(self, destination_dir: str) -> dict[str, Any] | None:
        """Copy the current best artifacts into ``destination_dir``.

        For stage-gated curricula, called immediately before
        ``reset_selection_state``: the reset lets the next stage's first
        evaluation overwrite ``best_model.zip``, which destroys the
        departing stage's champion (runs 20260721_142121 and
        20260722_002913 each ended wanting exactly that checkpoint --
        the stage-entry policy was the best either run ever measured at
        the next stage's geometry, and only one of them happened to
        survive as the run-level best). Returns the parsed
        ``best_model_meta.json`` of the archived best, or ``None`` when
        there is nothing to archive (no save path configured, or no
        completed evaluation yet).
        """
        if self.best_model_save_path is None:
            return None
        meta_path = os.path.join(
            self.best_model_save_path, "best_model_meta.json"
        )
        if not os.path.isfile(meta_path):
            return None
        os.makedirs(destination_dir, exist_ok=True)
        for name in self._BEST_ARTIFACT_NAMES:
            source = os.path.join(self.best_model_save_path, name)
            if os.path.isfile(source):
                shutil.copy2(source, os.path.join(destination_dir, name))
        with open(meta_path) as stream:
            return json.load(stream)

    def _append_csv(self, metrics: Mapping[str, float], timestep: int) -> None:
        """Append one (timestep, metric, value) row per metric in long format.

        Diagnostic-only, like the npz writer: an I/O failure (a Google
        Drive FUSE hiccup, a full disk) logs and continues rather than
        propagating out of ``model.learn()`` and losing the run's
        closing artifacts (lesson 7). TensorBoard and ``last_metrics``
        still carry this evaluation's values.
        """
        path = self.csv_path
        if path is None:
            return
        try:
            parent = os.path.dirname(path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            new_file = not os.path.exists(path)
            with open(path, "a", newline="") as f:
                writer = csv.writer(f)
                if new_file:
                    writer.writerow(["timestep", "metric", "value"])
                for name in sorted(metrics):
                    writer.writerow([timestep, name, float(metrics[name])])
        except OSError as error:
            print(
                f"[InfoDictEvalCallback] could not append the evaluation "
                f"at {timestep} steps to {path}: {error!r}; continuing "
                f"(TensorBoard still carries this evaluation)"
            )
