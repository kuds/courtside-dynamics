"""Per-run artifacts: ``config.json`` and ``stage_summary.txt``.

Both files are written by :func:`courtside_dynamics.training.train` so
every ``LOG_DIR`` is self-describing -- you can answer "how was this
``best_model.zip`` produced?" from disk alone, even after the Colab
runtime that produced it is gone.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import numpy as np

from courtside_dynamics.experiments.records import (
    BEST_MODEL_ARTIFACTS,
    REWARD_RULE_VERSION,
    best_model_meta_unbound,
    write_json_atomic,
    write_text_atomic,
)
from courtside_dynamics.experiments.select import SELECTION_RULE_VERSION
from courtside_dynamics.task_identity import task_identity

if TYPE_CHECKING:
    from courtside_dynamics.experiments.seeds import SeedPlan
    from courtside_dynamics.training.train import TrainConfig


def _git_sha_from_checkout() -> str | None:
    # Resolve against the package's own location, not the caller's cwd: a
    # bare ``git rev-parse`` records whatever repository the notebook
    # happens to run from, and returned null on every Colab run (both
    # 20260714 WallBall baselines have ``"git_sha": null``). Git discovers
    # repositories by walking up parent directories, so a site-packages
    # install nested inside an unrelated checkout (a project venv, a
    # dotfiles-managed home) would still find *that* repository -- the
    # ``ls-files`` gate below only accepts a SHA from a repository that
    # actually tracks this file (i.e. an editable install of the
    # courtside-dynamics checkout); anything else yields None.
    this_file = os.path.abspath(__file__)
    package_dir = os.path.dirname(this_file)
    try:
        tracked = subprocess.run(
            ["git", "-C", package_dir, "ls-files", "--error-unmatch",
             this_file],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        if tracked.returncode != 0:
            return None
        out = subprocess.run(
            ["git", "-C", package_dir, "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None
    if out.returncode != 0:
        return None
    return out.stdout.strip() or None


def _git_sha_from_install_metadata() -> str | None:
    """Commit recorded by pip for a VCS install (PEP 610).

    ``pip install "courtside-dynamics @ git+https://..."`` -- the Colab
    flow -- leaves no git checkout at runtime, but pip records the
    resolved commit in the distribution's ``direct_url.json``.
    """
    try:
        from importlib import metadata

        dist = metadata.distribution("courtside-dynamics")
        raw = dist.read_text("direct_url.json")
        if not raw:
            return None
        commit = (
            json.loads(raw).get("vcs_info", {}).get("commit_id")
        )
        if isinstance(commit, str) and commit.strip():
            return commit.strip()
    except Exception:
        return None
    return None


def _git_sha() -> str | None:
    # Provenance chain, most authoritative first: an explicit override
    # (for install flows neither probe can see), the editable-checkout
    # probe, then pip's recorded VCS commit.
    override = os.environ.get("COURTSIDE_DYNAMICS_GIT_SHA", "").strip()
    if override:
        return override
    return _git_sha_from_checkout() or _git_sha_from_install_metadata()


def notebook_release(expected_ref: str | None = None) -> dict[str, str | None]:
    """Identify the imported package before a notebook resumes or writes scores."""
    sha = _git_sha()
    if expected_ref is not None and sha != expected_ref:
        raise RuntimeError(
            f"Notebook requires {expected_ref}, imported {sha or 'unknown revision'}. "
            "Install the pinned package and restart the runtime."
        )
    return {"installed_sha": sha, "selection_rule_version": SELECTION_RULE_VERSION}


def _git_dirty() -> bool | None:
    """Whether the code behind :func:`_git_sha` has uncommitted edits.

    An editable checkout that tracks this file is asked directly
    (``git status --porcelain --untracked-files=no``). A pip VCS install
    (the Colab flow) is its recorded commit's tree, so ``False``.
    ``None`` when neither applies or git cannot answer.
    """
    package_dir = os.path.dirname(os.path.abspath(__file__))
    try:
        tracked = subprocess.run(
            ["git", "-C", package_dir, "ls-files", "--error-unmatch",
             os.path.abspath(__file__)],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        if tracked.returncode == 0:
            status = subprocess.run(
                ["git", "-C", package_dir, "status", "--porcelain",
                 "--untracked-files=no"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if status.returncode != 0:
                return None
            return bool(status.stdout.strip())
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None
    return False if _git_sha_from_install_metadata() else None


def _versions() -> dict[str, str]:
    versions: dict[str, str] = {"python": platform.python_version()}
    for name in (
        "numpy",
        "stable_baselines3",
        "gymnasium",
        "mujoco",
        "torch",
        "courtside_dynamics",
    ):
        try:
            mod = __import__(name)
        except ImportError:
            continue
        version = getattr(mod, "__version__", None)
        if version:
            versions[name] = str(version)
    # The env streams reach the OS libm, and the policy's CPU float32
    # kernels follow MKL's CNR branch: both decide whether another host
    # reproduces this run's numbers (docs/DECISIONS.md, "CPU scores pin
    # MKL's numerics" and "CI pins its runner OS").
    from courtside_dynamics.digests import libc_version
    from courtside_dynamics.numerics import cpu_numerics

    versions["libc"] = libc_version()
    numerics = cpu_numerics()
    versions["mkl_cbwr"] = str(numerics["mkl_cbwr"] or numerics["blas"])
    return versions


def _cpu_threads() -> dict[str, Any]:
    """How many CPU threads torch uses, and the two variables that set it.

    The same seed logs slightly different values at two threads than at
    one (docs/experiments.md, "CPU threads"). A variable that is not set
    is ``None``: torch then picks the count from the machine's cores.
    """
    import torch

    return {
        "torch": torch.get_num_threads(),
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
        "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
    }


def _gpu_info() -> dict[str, Any]:
    """Capture CUDA / GPU details available before training starts."""
    info: dict[str, Any] = {"available": False}
    try:
        import torch
    except ImportError:
        return info
    info["cuda_version"] = torch.version.cuda
    info["available"] = bool(torch.cuda.is_available())
    if not info["available"]:
        return info
    try:
        info["cudnn_version"] = torch.backends.cudnn.version()
    except Exception:
        pass
    count = torch.cuda.device_count()
    info["device_count"] = count
    devices: list[dict[str, Any]] = []
    for i in range(count):
        try:
            props = torch.cuda.get_device_properties(i)
            devices.append(
                {
                    "index": i,
                    "name": props.name,
                    "total_memory_bytes": int(props.total_memory),
                    "capability": f"{props.major}.{props.minor}",
                }
            )
        except Exception:
            devices.append({"index": i, "name": torch.cuda.get_device_name(i)})
    info["devices"] = devices
    return info


def observation_names_sha256(names: Sequence[str]) -> str:
    """Canonical digest of an observation layout (its ordered names).

    The observation fingerprint: shapes alone cannot tell two layouts
    apart when a meaning changes at fixed width (world-frame instead of
    body-frame spin, a counter that becomes scaled), and every
    warm start and demo library would then load silently onto a
    different task. One encoding for every producer -- ``config.json``'s
    env probe, the demo-library harvest -- and every checker.
    """
    payload = json.dumps([str(name) for name in names], separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def env_observation_names(env: Any) -> tuple[str, ...] | None:
    """The env's ``observation_names``, or None when it exposes none.

    Read through Gymnasium's ``get_wrapper_attr`` so a wrapped env (a
    ``TimeLimit``, a test wrapper) still reports its inner layout; a
    missing or malformed attribute yields None rather than a guess.
    """
    getter = getattr(env, "get_wrapper_attr", None)
    try:
        names = (
            getter("observation_names")
            if callable(getter)
            else env.observation_names
        )
    except AttributeError:
        return None
    if isinstance(names, (str, bytes)) or not isinstance(names, Sequence):
        return None
    if not all(isinstance(name, str) for name in names):
        return None
    return tuple(names)


def vec_env_observation_names(venv: Any) -> tuple[str, ...] | None:
    """:func:`env_observation_names` for worker 0 of an SB3 ``VecEnv``."""
    if venv is None:
        return None
    try:
        names = venv.get_attr("observation_names", indices=[0])[0]
    except (AttributeError, IndexError):
        return None
    if isinstance(names, (str, bytes)) or not isinstance(names, Sequence):
        return None
    if not all(isinstance(name, str) for name in names):
        return None
    return tuple(names)


def observation_fingerprint_mismatch(
    *,
    recorded_sha256: str,
    recorded_names: Sequence[str] | None,
    actual_names: Sequence[str],
) -> str | None:
    """Describe how ``actual_names`` differs from a recorded fingerprint.

    Returns None on a match. Otherwise names the first differing index
    (and both names) when the recorded side kept its name list, or the
    two digests when only the digest survives.
    """
    if observation_names_sha256(actual_names) == recorded_sha256:
        return None
    if recorded_names is not None:
        recorded = [str(name) for name in recorded_names]
        actual = list(actual_names)
        for index, (old, new) in enumerate(zip(recorded, actual, strict=False)):
            if old != new:
                return (
                    f"observation index {index} is {old!r} in the recorded "
                    f"layout but {new!r} in this env"
                )
        if len(recorded) != len(actual):
            return (
                f"the recorded layout has {len(recorded)} observation names "
                f"and this env has {len(actual)} (first difference at index "
                f"{min(len(recorded), len(actual))})"
            )
    return (
        f"observation_names_sha256 {recorded_sha256[:12]} recorded, "
        f"{observation_names_sha256(actual_names)[:12]} in this env"
    )


def _probe_env_fn(env_fn: Any) -> dict[str, Any]:
    """Construct one factory's env to capture class + space metadata."""
    return _probe_env_profile(env_fn)[0]


def _probe_env_profile(env_fn: Any) -> tuple[dict[str, Any], type | None]:
    """:func:`_probe_env_fn`'s metadata, plus the env's class (``None``
    when the factory raised), from the one env it constructs."""
    info: dict[str, Any] = {
        "class": None,
        "observation_shape": None,
        "action_shape": None,
    }
    try:
        env = env_fn()
    except Exception:
        return info, None
    try:
        info["class"] = type(env).__name__
        info.update(task_identity(env))
        obs_shape = getattr(env.observation_space, "shape", None)
        act_shape = getattr(env.action_space, "shape", None)
        if obs_shape is not None:
            info["observation_shape"] = list(obs_shape)
        if act_shape is not None:
            info["action_shape"] = list(act_shape)
        observation_names = env_observation_names(env)
        if observation_names is not None:
            # The observation fingerprint warm starts check: a same-shape
            # layout change must not load an old checkpoint silently.
            info["observation_names"] = list(observation_names)
            info["observation_names_sha256"] = observation_names_sha256(
                observation_names
            )
        constructor_kwargs = getattr(env, "_ezpickle_kwargs", None)
        if isinstance(constructor_kwargs, dict):
            # EzPickle captures every resolved constructor default, including
            # environment physics/reward settings that observation/action
            # spaces alone cannot identify. The long-horizon evaluator uses
            # this to reject recipe drift apart from its intentional horizon.
            info["constructor_kwargs"] = dict(constructor_kwargs)
        # The k=2 drill library's consumed hash: the kwargs above pin
        # only the PATH, and hashing that path at audit time proves the
        # file's current content, not what the run loaded — so the env's
        # construction-time digest is banked here (the
        # expected_artifact_sha256 pattern, extended to the drill).
        library_sha = getattr(env, "drill_library_sha256", None)
        if isinstance(library_sha, str):
            info["drill_library_sha256"] = library_sha
        curriculum_metadata = getattr(env, "curriculum_metadata", None)
        if curriculum_metadata is not None:
            info["curriculum"] = dict(curriculum_metadata)
    finally:
        try:
            env.close()
        except Exception:
            pass
    return info, type(env)


def _probe_env(cfg: TrainConfig) -> dict[str, Any]:
    """Capture the training environment profile (legacy helper name)."""
    return _probe_env_fn(cfg.env_fn)


def _resolved_training(cfg: TrainConfig) -> dict[str, Any]:
    """``config.json``'s ``resolved_training`` block (see
    ``train.resolved_training_settings``, its single source)."""
    from courtside_dynamics.training.train import resolved_training_settings

    return resolved_training_settings(cfg)


def algorithm_record(algo: str) -> dict[str, str]:
    """``config.json``'s ``algorithm`` block for ``algo``.

    The registered class's name, its config family (``"SAC"`` for SAC
    and DemoSAC, ``"PPO"``), and the implementation that ran it
    (``"sb3==<version>"``): the GPU stack the PPO design defers to would
    train "PPO" with different code, so the name alone does not say
    what produced a run. Raises ``ValueError`` for an unregistered
    algorithm, like the registry.
    """
    import stable_baselines3

    from courtside_dynamics.training.algos import algo_family, resolve_algo

    return {
        "name": resolve_algo(algo).__name__,
        "family": algo_family(algo),
        "implementation": f"sb3=={stable_baselines3.__version__}",
    }


def comparability_key(
    cfg: TrainConfig,
    env_class: str | None,
    eval_protocol: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """``config.json``'s ``comparability_key`` block (PPO plan Step 11).

    Two runs' scores are comparable only when every field matches: the
    same task, read by the same evaluation protocol, from the same
    algorithm family. ``task`` is the recipe name, else the training
    env's class.
    ``eval_protocol`` is the run's in-loop selection protocol
    (``experiments.protocols.eval_protocol_record``: its fingerprint,
    the device the evaluation runs the policy on, and its registered
    id, such as ``paddle-npoint@v5``, or ``None`` with the nearest
    registered protocol and the fields that differ: a run evaluating on
    CUDA is not a CPU protocol's), ``None`` for a run without an
    info-dict evaluator and for every run recorded before protocols
    were versioned; a versioned run never matches an unversioned one.
    ``algo_family`` keeps SAC and PPO runs of one task
    apart: a reader that groups or ranks runs on the task alone would
    rank an SAC campaign leg against a PPO probe without saying so, so
    it must key on this whole block.
    """
    from courtside_dynamics.training.algos import algo_family

    return {
        "task": cfg.recipe_name or env_class,
        "eval_protocol": dict(eval_protocol) if eval_protocol is not None else None,
        "algo_family": algo_family(cfg.algo),
    }


def write_run_config(
    cfg: TrainConfig, log_dir: str, *, seed_plan: SeedPlan | None = None
) -> str:
    """Snapshot the resolved cfg + provenance to ``log_dir/config.json``.

    When the config was built from a TOML run-configuration file, the
    file's byte-exact content is also copied to
    ``log_dir/run_config.toml`` so the run directory is self-contained
    even if the original file is later edited or deleted.
    """
    if seed_plan is None:
        from courtside_dynamics.training.train import resolve_seed_plan

        seed_plan = resolve_seed_plan(cfg)
    run_file = cfg.run_config_file
    if run_file is not None:
        copy_path = artifact_path(log_dir, "run_config_toml")
        with open(copy_path, "w", encoding="utf-8") as f:
            f.write(run_file.text)
    env_profile = _probe_env(cfg)
    evaluation_env, evaluation_env_cls = _probe_env_profile(
        cfg.eval_env_fn or cfg.env_fn
    )
    # The in-loop selection protocol (design L3), fingerprinted from the
    # evaluation env just probed, so no further env is built, on the
    # device train() will build the model on (train.inloop_eval_device).
    eval_protocol = None
    if evaluation_env_cls is not None:
        from courtside_dynamics.experiments.protocols import eval_protocol_record

        eval_protocol = eval_protocol_record(
            cfg,
            env_cls=evaluation_env_cls,
            env_kwargs=evaluation_env.get("constructor_kwargs"),
        )
    payload: dict[str, Any] = {
        "timestamp_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_sha": _git_sha(),
        "selection_rule_version": (
            SELECTION_RULE_VERSION
            if cfg.info_dict_eval and cfg.headline_key
            else REWARD_RULE_VERSION
        ),
        "versions": _versions(),
        "cpu_threads": _cpu_threads(),
        "gpu": _gpu_info(),
        "run_config_file": (
            {
                "path": run_file.path,
                "sha256": run_file.sha256,
                "content": run_file.raw,
            }
            if run_file is not None
            else None
        ),
        "recipe_name": cfg.recipe_name,
        # What trained the run (name, family, implementation) and what
        # its scores may be compared with: SAC and PPO runs of one task
        # carry different keys.
        "algorithm": algorithm_record(cfg.algo),
        "comparability_key": {
            **comparability_key(cfg, env_profile.get("class"), eval_protocol),
            **task_identity(env_profile),
        },
        "seed_plan": asdict(seed_plan),
        "env": env_profile,
        # Keep ``env`` as the training profile for backwards compatibility.
        # Evaluation may intentionally disable curriculum reset modes while
        # preserving spaces and physics, so record that constructor too.
        "evaluation_env": evaluation_env,
        "train_config": {
            "algo": cfg.algo,
            "total_timesteps": cfg.total_timesteps,
            "log_dir": cfg.log_dir,
            "name_prefix": cfg.name_prefix,
            "n_envs": cfg.n_envs,
            "seed": cfg.seed,
            "verbose": cfg.verbose,
            "eval_verbose": cfg.eval_verbose,
            "eval_freq": cfg.eval_freq,
            "checkpoint_freq": cfg.checkpoint_freq,
            "video_freq": cfg.video_freq,
            "n_eval_episodes": cfg.n_eval_episodes,
            "final_eval_episodes": cfg.final_eval_episodes,
            "early_stop_patience": cfg.early_stop_patience,
            "video_length": cfg.video_length,
            "record_video": cfg.record_video,
            "normalize_obs": cfg.normalize_obs,
            "normalize_reward": cfg.normalize_reward,
            "clip_obs": cfg.clip_obs,
            "clip_reward": cfg.clip_reward,
            "normalize_obs_excluded_indices": list(
                cfg.normalize_obs_excluded_indices
            ),
            "policy": cfg.policy,
            "model_kwargs": cfg.model_kwargs,
            "warm_start": (
                {
                    "source_run_dir": str(cfg.warm_start.source_run_dir),
                    "reset_observation_indices": list(
                        cfg.warm_start.reset_observation_indices
                    ),
                    "transfer_log_ent_coef": cfg.warm_start.transfer_log_ent_coef,
                    "reset_log_std": cfg.warm_start.reset_log_std,
                    "allow_legacy": cfg.warm_start.allow_legacy,
                    "snapshot_step": cfg.warm_start.snapshot_step,
                    "freeze_normalizer": cfg.warm_start.freeze_normalizer,
                    "expected_artifact_sha256": (
                        dict(cfg.warm_start.expected_artifact_sha256)
                        if cfg.warm_start.expected_artifact_sha256 is not None
                        else None
                    ),
                }
                if cfg.warm_start is not None
                else None
            ),
            "csv_header": list(cfg.csv_header) if cfg.csv_header else None,
            "info_dict_eval": cfg.info_dict_eval,
            "info_eval_keys": (
                list(cfg.info_eval_keys)
                if cfg.info_eval_keys is not None
                else None
            ),
            "info_eval_terminal_keys": list(cfg.info_eval_terminal_keys),
            "info_eval_distribution_keys": list(
                cfg.info_eval_distribution_keys
            ),
            "info_eval_survival_thresholds": {
                key: list(thresholds)
                for key, thresholds in cfg.info_eval_survival_thresholds.items()
            },
            "success_key": cfg.success_key,
            "success_threshold": cfg.success_threshold,
            "headline_key": cfg.headline_key,
            "phase_key": cfg.phase_key,
            "phase_labels": (
                {str(k): v for k, v in cfg.phase_labels.items()}
                if cfg.phase_labels
                else None
            ),
            "env_attr_schedules": [
                dict(schedule) for schedule in cfg.env_attr_schedules
            ],
            "best_metric_keys": (
                list(cfg.best_metric_keys)
                if cfg.best_metric_keys is not None
                else None
            ),
            # A scalar or the per-key mapping, exactly as configured.
            "best_metric_min_delta": (
                dict(cfg.best_metric_min_delta)
                if isinstance(cfg.best_metric_min_delta, Mapping)
                else cfg.best_metric_min_delta
            ),
            "confirm_best_eval": cfg.confirm_best_eval,
            "early_stop_degenerate_evals": cfg.early_stop_degenerate_evals,
            "degenerate_guard_keys": list(cfg.degenerate_guard_keys),
            "degenerate_flat_keys": (
                list(cfg.degenerate_flat_keys)
                if cfg.degenerate_flat_keys is not None
                else None
            ),
            "degenerate_min_evals": cfg.degenerate_min_evals,
            # The effective reset seeds live in seed_plan.streams.
            "eval_seed": cfg.eval_seed,
            "eval_reset_options": (
                [dict(options) for options in cfg.eval_reset_options]
                if cfg.eval_reset_options is not None
                else None
            ),
            "monitor_info_keywords": list(cfg.monitor_info_keywords),
            "reuse_log_dir": cfg.reuse_log_dir,
            "performance_gate": (
                {
                    "metric_key": cfg.performance_gate["metric_key"],
                    "threshold": cfg.performance_gate["threshold"],
                    "sustain_evals": cfg.performance_gate["sustain_evals"],
                    # Mirror train()'s resolution defaults so the block
                    # records the gate as actually run whether the keys
                    # came from a recipe, a TOML, or were left unset.
                    "promotion_rule": cfg.performance_gate.get(
                        "promotion_rule", "consecutive"
                    ),
                    "advance_update_pause_steps": cfg.performance_gate.get(
                        "advance_update_pause_steps", 0
                    ),
                    "clear_replay_buffer_on_advance": (
                        cfg.performance_gate.get(
                            "clear_replay_buffer_on_advance", False
                        )
                    ),
                    "reset_entropy_on_advance": cfg.performance_gate.get(
                        "reset_entropy_on_advance", False
                    ),
                    "entropy_reset_value": cfg.performance_gate.get(
                        "entropy_reset_value"
                    ),
                    "stage_eval_budget": cfg.performance_gate.get(
                        "stage_eval_budget"
                    ),
                    "stage_eval_budget_action": cfg.performance_gate.get(
                        "stage_eval_budget_action", "stop"
                    ),
                    "stages": [
                        dict(stage)
                        for stage in cfg.performance_gate["stages"]
                    ],
                }
                if cfg.performance_gate is not None
                else None
            ),
            "ladder_certification": (
                dict(cfg.ladder_certification)
                if cfg.ladder_certification is not None
                else None
            ),
            "checkpoint_diagnosis": (
                dict(cfg.checkpoint_diagnosis)
                if cfg.checkpoint_diagnosis is not None
                else None
            ),
            "final_info_eval": cfg.final_info_eval,
            "require_device": cfg.require_device,
            "min_policy_updates_before_stop": cfg.min_policy_updates_before_stop,
            "vec_env": cfg.vec_env,
            "eval_n_envs": cfg.eval_n_envs,
            "sync_dir": None if cfg.sync_dir is None else str(cfg.sync_dir),
            "snapshot_evals": cfg.snapshot_evals,
            "action_noise_floor": cfg.action_noise_floor,
            "action_bound_cost": cfg.action_bound_cost,
            "action_bound_ramp_steps": cfg.action_bound_ramp_steps,
        },
        # What train() resolves beyond the configured fields: the reward
        # normalization and the normalizer's return discount, the device
        # asked of SB3 and why, an on-policy run's rollout and the
        # evaluation floor of its early stops, and whether each early
        # stop can fire inside the budget at all.
        "resolved_training": _resolved_training(cfg),
    }
    out = artifact_path(log_dir, "config")
    # Atomic write (fsync + os.replace) with default=repr so any callable
    # or non-JSON value in model_kwargs round-trips as a readable string
    # and a Colab interrupt never leaves a truncated config.json.
    write_json_atomic(out, payload)
    return out


def _scalar_or_initial(value: Any) -> Any:
    """Return scalars unchanged; resolve schedule callables at progress=1.0."""
    if isinstance(value, (int, float, str, bool)) or value is None:
        return value
    if callable(value):
        try:
            return float(value(1.0))
        except Exception:
            return repr(value)
    return value


def _model_info(model: Any, *, progress: bool = False) -> dict[str, Any]:
    """Snapshot the SB3-resolved model + policy hyperparameters.

    Captures both what the user passed and what SB3 filled in from its
    defaults (e.g. ``net_arch=[256, 256]`` for ``MlpPolicy``), so the
    ``config.json`` is enough to reconstruct the exact training setup.

    An on-policy model also records what PPO's stability depends on
    (PPO plan Step 11): ``sde_sample_freq`` and the policy's
    ``log_std_init`` / ``ortho_init``. With ``progress`` (``train()``
    re-records an on-policy run when training ends) it adds SB3's
    ``n_updates`` and the env steps trained against the budget: PPO
    trains whole rollouts, so it can overrun ``total_timesteps`` by up
    to one. The off-policy record is unchanged (the trainer digest
    freezes it); SAC has no ``target_kl``, so that key is skipped there.
    """
    from stable_baselines3.common.on_policy_algorithm import OnPolicyAlgorithm

    info: dict[str, Any] = {}
    info["algo_class"] = type(model).__name__
    info["device"] = str(getattr(model, "device", ""))

    policy = getattr(model, "policy", None)
    if policy is not None:
        info["policy_class"] = type(policy).__name__
        net_arch = getattr(policy, "net_arch", None)
        if net_arch is not None:
            info["net_arch"] = net_arch
        activation_fn = getattr(policy, "activation_fn", None)
        if activation_fn is not None:
            info["activation_fn"] = getattr(
                activation_fn, "__name__", repr(activation_fn)
            )
        try:
            num_params = sum(p.numel() for p in policy.parameters())
            info["policy_num_params"] = int(num_params)
        except Exception:
            pass

    # Hyperparameters common across SAC/PPO. Missing attrs are silently
    # skipped so this stays algo-agnostic.
    hyperparam_keys = (
        # Shared
        "learning_rate", "gamma", "batch_size", "max_grad_norm", "seed",
        # Off-policy (SAC, TD3, DQN)
        "tau", "buffer_size", "learning_starts", "train_freq",
        "gradient_steps", "ent_coef", "target_entropy",
        "target_update_interval",
        # Exploration noise: gSDE, and whether it (rather than uniform
        # sampling) drives the learning_starts warmup -- train() turns
        # the latter on for gSDE warm starts, so record the effect.
        "use_sde", "use_sde_at_warmup",
        # On-policy (PPO, A2C)
        "n_steps", "n_epochs", "gae_lambda", "clip_range",
        "clip_range_vf", "vf_coef", "normalize_advantage", "target_kl",
        # Demonstration injection (DemoSAC)
        "demo_library", "demo_fraction", "demo_bc_coef",
        "demo_bc_filter", "demo_window", "demo_transitions",
    )
    hyperparams: dict[str, Any] = {}
    for attr in hyperparam_keys:
        if not hasattr(model, attr):
            continue
        value = getattr(model, attr)
        if attr in ("learning_rate", "clip_range", "clip_range_vf"):
            value = _scalar_or_initial(value)
        elif attr == "train_freq":
            value = repr(value)
        hyperparams[attr] = value
    on_policy = isinstance(model, OnPolicyAlgorithm)
    if on_policy:
        # Off-policy SB3 models carry sde_sample_freq too, but their
        # record is frozen, so it is added for on-policy runs only.
        hyperparams["sde_sample_freq"] = getattr(model, "sde_sample_freq", None)
    info["hyperparameters"] = hyperparams
    if on_policy and policy is not None:
        for attr in ("log_std_init", "ortho_init"):
            if hasattr(policy, attr):
                info[attr] = getattr(policy, attr)
    if on_policy and progress:
        info["n_updates"] = int(getattr(model, "_n_updates", 0))
        info["timesteps"] = {
            "trained": int(model.num_timesteps),
            "budget": int(getattr(model, "_total_timesteps", 0)),
        }
    # The consumed demo library's digest (the model-side analogue of
    # the env probe's drill_library_sha256): what the run loaded, not
    # what the file at the path contains at audit time.
    demo_sha = getattr(model, "demo_library_sha256", None)
    if isinstance(demo_sha, str):
        info["demo_library_sha256"] = demo_sha
    return info


def _read_config_for_update(
    path: str, *, block: str, pinned: Sequence[str]
) -> dict[str, Any] | None:
    """Read ``config.json`` so ``block`` can be merged in; never silently.

    On an I/O or JSON error, returns ``None`` after one
    ``[artifacts]``-prefixed line naming the path, the exception, and
    the block that will be missing -- unless ``pinned`` names
    content-pinned fields the block carries. Those are what a frozen
    plan validates (``validate_run_config_against_plan``), so losing
    them raises: failing at run start is cheaper than discovering an
    unverifiable run after its compute is spent.
    """
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError) as error:
        if pinned:
            raise RuntimeError(
                f"[artifacts] could not read {path} to record the "
                f"{block!r} block ({error!r}); it carries pinned "
                f"provenance {list(pinned)} that a frozen plan validates"
            ) from error
        print(
            f"[artifacts] could not read {path}: {error!r}; config.json "
            f"will lack the {block!r} block"
        )
        return None


def update_run_config_with_model(
    model: Any, log_dir: str, *, progress: bool = False
) -> str | None:
    """Augment ``log_dir/config.json`` with resolved model details.

    Called after the SB3 algorithm is constructed so SB3-default values
    (``net_arch=[256, 256]``, ``learning_rate=3e-4``, ``buffer_size=1e6``,
    etc.) end up on disk even when the user passes an empty
    ``model_kwargs``. No-op if ``config.json`` doesn't exist yet.
    ``progress`` re-records the block with an on-policy run's training
    progress (:func:`_model_info`); ``train()`` passes it when an
    on-policy run's training ends.
    """
    path = locate_artifact(log_dir, "config")
    if path is None:
        return None
    info = _model_info(model, progress=progress)
    payload = _read_config_for_update(
        path,
        block="resolved_model",
        pinned=(
            ("resolved_model.demo_library_sha256",)
            if "demo_library_sha256" in info
            else ()
        ),
    )
    if payload is None:
        return None
    payload["resolved_model"] = info
    write_json_atomic(path, payload)
    return path


def update_run_config_with_initialization(
    initialization: dict[str, Any],
    log_dir: str,
) -> str | None:
    """Bind resolved warm-start provenance to ``config.json``.

    The block is the only record of the source artifacts' digests and
    of whether the entropy temperature transferred, so a failure to
    read ``config.json`` raises rather than launching a warm-started
    run whose frozen plan can no longer be validated.
    """
    path = locate_artifact(log_dir, "config")
    if path is None:
        return None
    payload = _read_config_for_update(
        path,
        block="initialization",
        pinned=(
            "initialization.source_artifacts",
            "initialization.transfer_log_ent_coef",
        ),
    )
    if payload is None:  # unreachable: a pinned block's failed read raises
        return None
    payload["initialization"] = initialization
    write_json_atomic(path, payload)
    return path


def _format_duration(seconds: float) -> str:
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h {m:02d}m {s:02d}s"


def _read_monitor(log_dir: str) -> tuple[list[float], list[int]]:
    """Return ``(rewards, lengths)`` in wall-clock order across workers.

    Uses the shared ``read_monitor_rewards_lengths`` helper so the "Recent
    train" stat reflects the genuinely most-recent episodes (interleaved by
    wall-clock time), not whatever the last per-worker file happened to hold.
    """
    from courtside_dynamics.training.monitor_log import (
        read_monitor_rewards_lengths,
    )

    monitor_dir = locate_artifact(log_dir, "monitor_dir")
    if monitor_dir is None:
        return [], []
    return read_monitor_rewards_lengths(monitor_dir)


def _read_training_health_series(log_dir: str) -> dict[str, list[float]]:
    """Every logged value of each ``train/*`` metric, in row order.

    SB3's CSV logger writes ``LOG_DIR/metrics/progress.csv`` (pre-0.14:
    ``LOG_DIR/tensorboard/progress.csv``) with one column per metric;
    cells are blank when a metric wasn't logged on that row. We discover
    the ``train/*`` columns from the header (so the same code covers SAC
    and PPO, and picks up any metric SB3 adds) and keep each key's
    non-blank floats. This matches ``plot_training_health``'s generic
    ``train/*`` discovery so the static report and the plot never
    disagree on which metrics matter. Returns ``{}`` if the file is
    absent (e.g. CSV logging off).
    """
    path = locate_artifact(log_dir, "progress_csv")
    if path is None:
        return {}
    series: dict[str, list[float]] = {}
    with open(path) as f:
        reader = csv.DictReader(f)
        health_keys = [
            c for c in (reader.fieldnames or []) if c.startswith("train/")
        ]
        for row in reader:
            for key in health_keys:
                value = row.get(key, "")
                if value in ("", None):
                    continue
                try:
                    series.setdefault(key, []).append(float(value))
                except (TypeError, ValueError):
                    continue
    return series


#: On-policy Training Health bounds (PPO plan Step 11). The humanoid
#: probe that motivated them ran with approx_kl 0.22-1.71 and
#: clip_fraction 0.72-0.83 on every stage, and its per-dimension log
#: std drifted under the entropy bonus.
#: approx_kl is flagged above ``max(2 * target_kl, floor)``: SB3 cuts an
#: update's epochs once approx_kl passes 1.5 * target_kl, so a mean
#: above twice the target means the cut is not holding the step inside
#: the trust region (or that there is no target_kl to cut on).
ON_POLICY_APPROX_KL_FLOOR = 0.05
#: Above this fraction of clipped samples, a large share of each
#: minibatch has left the clip range and adds no policy gradient (the
#: BallBalance profile's learning run read about 0.16).
ON_POLICY_CLIP_FRACTION_MAX = 0.3
#: How far, in nats, the policy's log std may move from its
#: ``log_std_init`` before it counts as drifted.
ON_POLICY_LOG_STD_DRIFT_MAX = 1.0
#: Below this fraction of ``n_epochs`` completed per update (SB3 ends an
#: update's epochs once approx_kl passes 1.5 * target_kl), the configured
#: ``n_epochs`` barely acts: the gSDE profiles' first quick tests ended
#: every update inside its first epoch while their mean approx_kl looked
#: healthy, because it only averages the minibatches that ran.
ON_POLICY_EPOCH_FRACTION_MIN = 0.5


def _last_quarter(values: Sequence[float]) -> list[float]:
    """The last quarter of a logged series (at least one value)."""
    return list(values[-math.ceil(len(values) / 4) :])


def epochs_per_update(series: Mapping[str, Sequence[float]]) -> list[float]:
    """Optimization epochs each logged on-policy update completed.

    SB3 logs its cumulative ``_n_updates`` (one per epoch, the epoch a
    ``target_kl`` cut ends included) as ``train/n_updates``, one row per
    update, so its steps are the per-update counts; ``train()`` starts
    every model at 0. Empty when the series was not logged.
    """
    counts = series.get("train/n_updates") or []
    epochs: list[float] = []
    previous = 0.0
    for count in counts:
        epochs.append(count - previous)
        previous = count
    return epochs


def on_policy_health_flags(
    series: Mapping[str, Sequence[float]],
    *,
    target_kl: float | None,
    log_std_init: float | None,
    n_epochs: int | None = None,
    log_std_carried: bool = False,
) -> list[str]:
    """Training Health flags for an on-policy run's ``train/*`` series.

    ``series`` is :func:`_read_training_health_series`'s output (one
    row per PPO update). The flags, each over the last quarter of the
    logged rows so one noisy update neither raises nor clears one:

    - mean ``approx_kl`` above ``max(2 * target_kl, 0.05)`` (0.05 when
      the run sets no ``target_kl``);
    - mean ``clip_fraction`` above 0.3;
    - mean ``explained_variance`` below 0: the value function predicts
      returns worse than their mean, so the advantages are noise;
    - the final ``train/std`` more than 1 nat from ``log_std_init``
      (``train/std`` is SB3's mean of ``exp(log_std)``, so the drift is
      read on the log of that mean). Under ``use_sde`` that is not the
      size of the action noise, so the flag adds the last
      ``train/action_std`` when the run logged it. ``log_std_carried`` (a warm start
      that transferred the source's ``log_std`` rather than resetting
      it) words the flag as a difference from ``log_std_init`` that
      the run started with, not as this run's drift;
    - mean epochs completed per update (:func:`epochs_per_update`)
      below half of ``n_epochs``: ``target_kl`` ends the updates so
      early that the configured epochs never act, while approx_kl,
      averaged over the minibatches that ran, can look healthy.

    A non-finite value in a window is flagged too, never averaged
    away. A metric the run did not log, or a ``log_std_init`` or
    ``n_epochs`` that is unknown (``None``), skips its flag. Returns
    one line per flag.
    """
    flags: list[str] = []

    def window(name: str) -> list[float] | None:
        values = series.get(f"train/{name}")
        if not values:
            return None
        recent = _last_quarter(values)
        if not all(math.isfinite(value) for value in recent):
            flags.append(f"{name}: non-finite values in the last quarter")
            return None
        return recent

    kl_limit = (
        ON_POLICY_APPROX_KL_FLOOR
        if target_kl is None
        else max(2.0 * float(target_kl), ON_POLICY_APPROX_KL_FLOOR)
    )
    kl = window("approx_kl")
    if kl is not None and statistics.fmean(kl) > kl_limit:
        flags.append(
            f"approx_kl {statistics.fmean(kl):.3g} > {kl_limit:.3g} "
            f"(max(2 x target_kl {target_kl}, {ON_POLICY_APPROX_KL_FLOOR})): "
            "updates leave the trust region"
        )
    clip = window("clip_fraction")
    if clip is not None and statistics.fmean(clip) > ON_POLICY_CLIP_FRACTION_MAX:
        flags.append(
            f"clip_fraction {statistics.fmean(clip):.3g} > "
            f"{ON_POLICY_CLIP_FRACTION_MAX}: updates push many samples past "
            "the clip range"
        )
    explained = window("explained_variance")
    if explained is not None and statistics.fmean(explained) < 0.0:
        flags.append(
            f"explained_variance {statistics.fmean(explained):.3g} < 0: "
            "the value function predicts worse than the mean return"
        )
    std = series.get("train/std")
    if std and log_std_init is not None:
        final = std[-1]
        if not (math.isfinite(final) and final > 0.0):
            flags.append(f"std: final value {final} is not a positive number")
        else:
            drift = math.log(final) - float(log_std_init)
            real = series.get("train/action_std")
            noise = (
                f". Real action noise ended at {real[-1]:.3g}"
                if real
                else ". With use_sde this is not the size of the action noise: "
                "action_noise_floor = 0 logs that"
            )
            if abs(drift) > ON_POLICY_LOG_STD_DRIFT_MAX and log_std_carried:
                flags.append(
                    f"log std {math.log(final):+.3g} differs from "
                    f"log_std_init {float(log_std_init):+.3g} by "
                    f"{drift:+.3g} nats (limit "
                    f"{ON_POLICY_LOG_STD_DRIFT_MAX}); log_std was carried "
                    f"from the warm-start source, so this run may have "
                    f"started that far away{noise}"
                )
            elif abs(drift) > ON_POLICY_LOG_STD_DRIFT_MAX:
                flags.append(
                    f"log std {math.log(final):+.3g} vs log_std_init "
                    f"{float(log_std_init):+.3g}: drifted {drift:+.3g} nats "
                    f"(limit {ON_POLICY_LOG_STD_DRIFT_MAX}){noise}"
                )
    epochs = epochs_per_update(series)
    if epochs and n_epochs is not None and n_epochs > 0:
        recent = _last_quarter(epochs)
        mean_epochs = statistics.fmean(recent)
        if mean_epochs < ON_POLICY_EPOCH_FRACTION_MIN * n_epochs:
            flags.append(
                f"epochs per update {mean_epochs:.3g} of n_epochs "
                f"{n_epochs}: target_kl {target_kl} ends the updates early, "
                "so the configured epochs barely act (calibrate the "
                "learning rate against target_kl)"
            )
    return flags


def _read_run_config_payload(log_dir: str) -> dict[str, Any] | None:
    """The run's ``config.json`` as a dict; ``None`` when absent or unreadable."""
    path = locate_artifact(log_dir, "config")
    if path is None:
        return None
    try:
        with open(path) as f:
            payload = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _on_policy_health_reference(
    log_dir: str,
) -> tuple[float | None, float | None, int | None]:
    """``(target_kl, log_std_init, n_epochs)`` from ``config.json``.

    The flags read the run's own record of the model it built
    (``resolved_model``, :func:`_model_info`); ``None`` for each value
    that is unreadable or absent, which leaves the KL flag at its floor
    and skips the drift and epoch flags.
    """
    payload = _read_run_config_payload(log_dir)
    resolved = payload.get("resolved_model") if payload is not None else None
    if not isinstance(resolved, dict):
        return None, None, None
    hyperparameters = resolved.get("hyperparameters")
    if not isinstance(hyperparameters, dict):
        hyperparameters = {}
    target_kl = hyperparameters.get("target_kl")
    log_std_init = resolved.get("log_std_init")
    n_epochs = hyperparameters.get("n_epochs")

    def number(value: Any) -> float | None:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        return float(value)

    if isinstance(n_epochs, bool) or not isinstance(n_epochs, int):
        n_epochs = None
    return number(target_kl), number(log_std_init), n_epochs


def _read_eval_info_at_step(log_dir: str, target_step: int) -> dict[str, float]:
    """Pull metrics logged by ``InfoDictEvalCallback`` at ``target_step``.

    The callback writes a long-format ``timestep,metric,value`` CSV at
    every evaluation. Since it shares ``eval_freq`` with ``EvalCallback``,
    the row at the best-checkpoint step describes the same model snapshot
    that was saved as ``best_model.zip``.
    """
    path = locate_artifact(log_dir, "eval_info_csv")
    if path is None:
        return {}
    metrics: dict[str, float] = {}
    with open(path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                ts = int(row["timestep"])
            except (KeyError, ValueError):
                continue
            if ts != target_step:
                continue
            try:
                metrics[row["metric"]] = float(row["value"])
            except (KeyError, ValueError):
                continue
    return metrics


def _read_eval_info_series(
    log_dir: str, metric: str
) -> list[tuple[int, float]]:
    """All ``(timestep, value)`` points for one metric from ``eval_info.csv``."""
    path = locate_artifact(log_dir, "eval_info_csv")
    if path is None:
        return []
    points: list[tuple[int, float]] = []
    with open(path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("metric") != metric:
                continue
            try:
                points.append((int(row["timestep"]), float(row["value"])))
            except (KeyError, TypeError, ValueError):
                continue
    points.sort(key=lambda p: p[0])
    return points


def _read_best_model_meta(log_dir: str) -> dict[str, Any] | None:
    """Load ``best_model_meta.json`` (the selection provenance of the best).

    Written by ``InfoDictEvalCallback`` when a headline metric owns
    best-model selection, and by ``train._SaveBestOnNewBest``
    (``"selected_by": "reward"``) under reward selection; absent on
    reward-selected runs from before the reward path wrote one.
    """
    path = locate_artifact(log_dir, "best_model_meta")
    if path is None:
        return None
    try:
        with open(path) as f:
            payload = json.load(f)
    except (OSError, json.JSONDecodeError) as error:
        print(
            f"[artifacts] could not read {path}: {error!r}; the summary "
            f"omits the task-metric selection provenance"
        )
        return None
    return payload if isinstance(payload, dict) else None


def _meta_timestep(meta: Mapping[str, Any]) -> int | None:
    """``best_model_meta.json``'s ``timestep`` when it is a step (an int >= 0)."""
    value = meta.get("timestep")
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _selecting_batch_metrics(
    best_meta: Mapping[str, Any], log_dir: str, step: int
) -> dict[str, float]:
    """The aggregate of the evaluation batch that selected the best model.

    ``best_model_meta.json`` carries it under ``metrics`` since the
    2026-10-05 fix batch. Older metas lack it; their selecting batch is
    the selecting evaluator's own ``eval_info.csv`` row at the selected
    step (the same callback wrote both in the same evaluation).
    """
    recorded = best_meta.get("metrics")
    if isinstance(recorded, Mapping):
        metrics: dict[str, float] = {}
        for key, value in recorded.items():
            try:
                metrics[str(key)] = float(value)
            except (TypeError, ValueError):
                continue
        if metrics:
            return metrics
    return _read_eval_info_at_step(log_dir, step)


_PROJECT_NAME = "courtside-dynamics"

#: Single source of truth for where every artifact lives inside a run
#: directory (the 0.14.0 layout). Keys are stable artifact names used by
#: writers (:func:`artifact_path`) and readers (:func:`locate_artifact`);
#: values are run-dir-relative paths. Only the three files a human opens
#: first stay at the root; everything else is one folder deep by
#: audience (model artifacts, machine metrics, human reports, media).
#: Entries whose relative path has no file extension are directories.
RUN_LAYOUT: dict[str, str] = {
    # Root: identity & provenance.
    "config": "config.json",
    "stage_summary": "stage_summary.txt",
    "run_config_toml": "run_config.toml",
    # What ran and how it ended (rewritten on every terminal path), and
    # the sha256 of every other file, written last: a run dir without a
    # manifest that verifies is incomplete (experiments.records).
    "run_record": "run_record.json",
    "sync_manifest": "sync_manifest.json",
    # model/: everything needed to reload a policy.
    "best_model": "model/best_model.zip",
    "best_vec_normalize": "model/best_vec_normalize.pkl",
    "best_model_meta": "model/best_model_meta.json",
    "final_model": "model/final_model.zip",
    "vec_normalize": "model/vec_normalize.pkl",
    # Per-stage champions archived by the performance gate before each
    # advance resets selection state (stage_bests/stage_NN/ holds the
    # same best_model/best_vec_normalize/best_model_meta triple).
    "stage_bests_dir": "model/stage_bests",
    # metrics/: machine-readable training/eval series. ``progress.csv``
    # lives directly in metrics/ (it is pandas-readable metrics, not TB
    # event data), no longer inside the TensorBoard folder.
    "monitor_dir": "metrics/monitor",
    "tensorboard_dir": "metrics/tensorboard",
    "progress_csv": "metrics/progress.csv",
    "evaluations": "metrics/evaluations.npz",
    "eval_info_csv": "metrics/eval_info.csv",
    "eval_info_final_csv": "metrics/eval_info_final.csv",
    # reports/: human-facing plots and post-training audits.
    "learning_curve": "reports/learning_curve.png",
    "training_health_plot": "reports/training_health.png",
    "eval_headline": "reports/eval_headline.png",
    "eval_terminations": "reports/eval_terminations.png",
    "eval_rewards": "reports/eval_rewards.png",
    "eval_diagnostics": "reports/eval_diagnostics.png",
    "best_long_eval": "reports/best_model_long_horizon_eval.json",
    "best_long_eval_episodes": "reports/best_model_long_horizon_episodes.csv",
    "curriculum_stages": "reports/curriculum_stages.json",
    "ladder_certification": "reports/ladder_certification.json",
    # Per-checkpoint behavioral diagnosis reports (PaddleTennis: the
    # exchange/positioning instrument that separated the ground-era
    # pilot's failure hypotheses; one file per checkpoint plus one
    # cached policy-independent oracle reference row).
    "diagnosis_dir": "reports/diagnosis",
    # media/: replay footage.
    "best_model_video": "media/best_model.mp4",
    "videos_dir": "media/videos",
    # checkpoints/: periodic full-state snapshots (unchanged location).
    "checkpoints_dir": "checkpoints",
    # snapshots/: the policy and normalizer at every evaluation
    # (TrainConfig.snapshot_evals), bound by snapshots/index.json, for
    # offline re-scoring (experiments.snapshots, experiments.harness).
    "snapshots_dir": "snapshots",
}

#: Pre-0.14 locations that differ from "same basename at the run root".
#: ``progress.csv`` used to be written inside the TensorBoard folder.
_LEGACY_LAYOUT_OVERRIDES: dict[str, str] = {
    "progress_csv": os.path.join("tensorboard", "progress.csv"),
}


def _legacy_artifact_relpath(name: str) -> str:
    """Pre-0.14 flat location of artifact ``name``, relative to the run dir."""
    return _LEGACY_LAYOUT_OVERRIDES.get(
        name, os.path.basename(RUN_LAYOUT[name])
    )


def artifact_path(run_dir: str | os.PathLike[str], name: str) -> str:
    """Writer-side resolver: the canonical (new-layout) path for ``name``.

    Creates the destination directory (the parent for file artifacts,
    the directory itself for directory artifacts) so writers can open
    the returned path directly. Always returns the new location --
    writers never produce the legacy flat layout.
    """
    rel = RUN_LAYOUT[name]
    path = os.path.join(os.fspath(run_dir), rel)
    if os.path.splitext(rel)[1]:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    else:
        os.makedirs(path, exist_ok=True)
    return path


def locate_artifact(run_dir: str | os.PathLike[str], name: str) -> str | None:
    """Reader-side resolver: find artifact ``name`` under ``run_dir``.

    Returns the new-layout path if it exists, else the legacy flat path
    (pre-0.14 runs, e.g. ``best_model.zip`` at the root or
    ``tensorboard/progress.csv``) if that exists, else ``None``. Every
    existing run directory therefore keeps working unmodified.
    """
    root = os.fspath(run_dir)
    new = os.path.join(root, RUN_LAYOUT[name])
    if os.path.exists(new):
        return new
    legacy = os.path.join(root, _legacy_artifact_relpath(name))
    if os.path.exists(legacy):
        return legacy
    return None


def present_artifacts(run_dir: str | os.PathLike[str]) -> list[dict[str, str]]:
    """The run record's ``artifacts``: the layout's files that are on disk.

    An empty directory is not one, and the record and the manifest do
    not list themselves.
    """
    present = []
    for name in RUN_LAYOUT:
        if name in ("run_record", "sync_manifest"):
            continue
        path = locate_artifact(run_dir, name)
        if path is not None and not is_empty_directory(path):
            present.append({"name": name, "path": os.path.relpath(path, run_dir)})
    return present


def is_empty_directory(path: str | os.PathLike[str]) -> bool:
    """Whether ``path`` is a directory holding no file at any depth.

    A directory artifact (``media/videos``, ``checkpoints``, the
    monitor logs) is created before anything is written into it, so its
    existence alone says nothing: the audit and the summary treat an
    empty one as missing.
    """
    if not os.path.isdir(path):
        return False
    return not any(files for _root, _dirs, files in os.walk(path))


#: Artifacts that only exist for specific configurations (TOML-driven
#: runs, ``final_info_eval`` recipes, WallBall post-training audits) or
#: that nothing audits directly (the TensorBoard event dir, whose useful
#: scalars are mirrored to ``progress.csv``). Excluded from the default
#: expectations below; the notebook passes the WallBall long-horizon
#: extras to ``check_run_artifacts`` explicitly.
_CONDITIONAL_ARTIFACTS: frozenset[str] = frozenset(
    {
        "run_config_toml",
        "tensorboard_dir",
        "eval_info_final_csv",
        "best_long_eval",
        "best_long_eval_episodes",
        # Written only by performance-gated curriculum runs.
        "stage_bests_dir",
        "curriculum_stages",
        # Written only by runs whose recipe opts into startup
        # ladder certification.
        "ladder_certification",
        # Written only by runs with checkpoint diagnosis enabled
        # (``TrainConfig.checkpoint_diagnosis``, PaddleTennis recipe).
        "diagnosis_dir",
        # Written only by runs with ``TrainConfig.snapshot_evals``
        # (PaddleTennis recipe).
        "snapshots_dir",
    }
)

#: ``(name, path relative to log_dir)`` for every artifact a training
#: run (plus the notebook's plotting/replay cells) should produce.
#: Derived from :data:`RUN_LAYOUT` so ``write_run_summary``'s
#: "Artifacts" section and the notebook-facing ``check_run_artifacts``
#: audit helper never drift from the layout registry.
EXPECTED_ARTIFACTS: tuple[tuple[str, str], ...] = tuple(
    (name, rel)
    for name, rel in RUN_LAYOUT.items()
    if name not in _CONDITIONAL_ARTIFACTS
)


def _env_display_name(cfg: TrainConfig) -> str:
    """Friendly env name (e.g. ``WallBallEnv`` -> ``WallBall``)."""
    if cfg.recipe_name:
        return cfg.recipe_name
    info = _probe_env(cfg)
    cls = info.get("class") or ""
    return cls[:-3] if cls.endswith("Env") else (cls or "Unknown")


def _mean_std(values: Sequence[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    mean = statistics.mean(values)
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    return mean, std


def _resolved_reward_norm_line(log_dir: str, configured: Any) -> str | None:
    """The summary's ``reward_norm`` value from ``config.json``.

    Reads ``resolved_training`` (the reward normalization ``train()``
    resolved and the discount of the normalizer's return statistics);
    ``None`` when the block is missing or unreadable.
    """
    payload = _read_run_config_payload(log_dir)
    resolved = payload.get("resolved_training") if payload is not None else None
    if not isinstance(resolved, dict):
        return None
    enabled = resolved.get("normalize_reward_resolved")
    if not isinstance(enabled, bool):
        return None
    text = f"{'on' if enabled else 'off'} (normalize_reward={configured!r})"
    gamma = resolved.get("vec_normalize_gamma")
    if enabled and isinstance(gamma, (int, float)) and not isinstance(gamma, bool):
        source = {
            "model_gamma": "the model's gamma",
            "vec_normalize_default": "VecNormalize's default",
        }.get(str(resolved.get("vec_normalize_gamma_source")), "source unknown")
        text += f", normalizer gamma {gamma:g} ({source})"
    return text


def _kv(label: str, value: str, label_width: int = 16) -> str:
    return f"{(label + ':').ljust(label_width)}{value}"


def _section(title: str) -> list[str]:
    return ["", title, "-" * 40]


def write_run_summary(
    cfg: TrainConfig,
    log_dir: str,
    *,
    final_mean_reward: float | None,
    final_std_reward: float | None,
    duration_seconds: float,
    device: str | None = None,
    status: str = "completed",
    actual_timesteps: int | None = None,
    stop_reason: str | None = None,
    n_updates: int | None = None,
    best_unbound: str | None = None,
) -> str:
    """Write a human-readable end-of-run report to ``log_dir/stage_summary.txt``.

    ``status`` distinguishes a run that reached its full budget
    (``"completed"``) from one cut short by KeyboardInterrupt
    (``"interrupted"``); the eval numbers are real either way. A run
    whose ``learn()`` raised is summarized as ``"crashed"`` with
    ``final_mean_reward``/``final_std_reward`` of ``None``: its closing
    evaluation is skipped, since the env may be what broke.
    ``actual_timesteps`` is the number of env steps actually trained --
    it differs from ``cfg.total_timesteps`` when early stopping or an
    interrupt cut the run short, and it is what the throughput figure
    should be computed from. ``stop_reason`` records *which* guard ended
    a stopped-early run (patience, degenerate signal, stage budget):
    the callbacks print it, but the console vanishes with the Colab
    runtime, and a bare "(stopped early)" sends the run review back to
    the curves to reconstruct why.
    SB3 counts PPO optimization epochs or SAC gradient steps. A callback
    may stop collection at the full sample budget before the first update.
    PPO runs also show resolved reward normalization under
    Hyperparameters, its epochs per update, and
    :func:`on_policy_health_flags` under Training Health, checked
    against the ``target_kl``, ``log_std_init`` and ``n_epochs`` its
    ``config.json`` recorded; flags are printed too. The update count at
    an evaluation comes from ``best_model_meta.json`` or
    ``eval_info.csv``'s ``n_updates`` row; a run that writes neither (a
    reward-selected run with ``info_dict_eval=False``) still gets its
    0 from ``config.json``'s ``resolved_training.rollout_env_steps``:
    an evaluation inside the first rollout precedes every update.
    ``best_unbound`` is ``train()``'s verdict that the best-model files
    are not one save (``records.BestSaveLedger.unbound``, which covers a
    first save split before its meta's rename); with it, or a meta that
    does not bind the files beside it, the best model is reported
    unbound, its files are flagged under Artifacts, and nothing suggests
    deploying it. Under reward selection the best evaluation reported
    (and the Best Checkpoint Evaluation section) is the one
    ``best_model.zip`` holds, by its bound meta's step: after an
    interrupt inside a new-best save, ``evaluations.npz`` already lists
    a better evaluation that no file holds, and the line says so.
    """
    from courtside_dynamics.training.algos import ON_POLICY_ALGOS

    on_policy = cfg.algo.upper() in ON_POLICY_ALGOS
    env_name = _env_display_name(cfg)
    run_config_payload = _read_run_config_payload(log_dir)
    recorded_sha = (
        run_config_payload.get("git_sha")
        if isinstance(run_config_payload, dict)
        else None
    )
    git_sha = (
        recorded_sha
        if isinstance(recorded_sha, str) and recorded_sha
        else _git_sha()
    )
    short_sha = git_sha[:7] if git_sha else "unknown"
    duration_str = _format_duration(duration_seconds)
    steps_trained = (
        actual_timesteps if actual_timesteps is not None else cfg.total_timesteps
    )
    throughput_fps = (
        int(steps_trained / duration_seconds) if duration_seconds > 0 else 0
    )

    lines: list[str] = []
    title = f"{_PROJECT_NAME}: {cfg.algo} on {env_name}"
    lines.append(title)
    lines.append("=" * 50)
    lines.append("")

    lines.append(_kv("Project", _PROJECT_NAME))
    lines.append(_kv("Environment", env_name))
    lines.append(_kv("Algorithm", cfg.algo))
    if cfg.seed is not None:
        lines.append(_kv("Seed", str(cfg.seed)))
    lines.append(
        _kv("Date", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    )
    lines.append(_kv("Status", status))
    if stop_reason is not None:
        lines.append(_kv("Stop reason", stop_reason))
    lines.append(_kv("Git SHA", short_sha))
    if cfg.run_config_file is not None:
        lines.append(
            _kv(
                "Run config",
                f"{os.path.basename(cfg.run_config_file.path)} "
                f"({cfg.run_config_file.sha256[:12]})",
            )
        )
    if steps_trained < cfg.total_timesteps:
        lines.append(
            _kv(
                "Timesteps",
                f"{steps_trained:,} of {cfg.total_timesteps:,} budget "
                "(stopped early)",
            )
        )
    elif on_policy or steps_trained > cfg.total_timesteps:
        # On-policy: the budget is checked between whole rollouts, so
        # the last one can overrun it; the line says by how much.
        lines.append(
            _kv(
                "Timesteps",
                f"{steps_trained:,} of {cfg.total_timesteps:,} budget"
                + (
                    f" (+{steps_trained - cfg.total_timesteps:,}: the last "
                    "rollout ran past it)"
                    if steps_trained > cfg.total_timesteps
                    else ""
                ),
            )
        )
    else:
        lines.append(_kv("Timesteps", f"{cfg.total_timesteps:,}"))
    # A warm-started run starts from its source's policy, not an
    # untrained one: with no update, that is what every model holds.
    initial_policy = (
        "the untrained initial policy"
        if cfg.warm_start is None
        else "the warm-start source's policy, not updated by this run"
    )
    if n_updates is not None:
        unit = "optimization epochs over all rollouts" if on_policy else "gradient steps"
        lines.append(_kv("Samples", f"{steps_trained:,} environment transitions collected"))
        lines.append(
            _kv(
                "SB3 n_updates",
                f"{n_updates:,} ({unit})"
                + (
                    "  <-- WARNING: no update ran; every saved model is "
                    + initial_policy
                    if n_updates == 0
                    else ""
                ),
            )
        )
    lines.append(_kv("Duration", duration_str))
    lines.append(_kv("Throughput", f"{throughput_fps} FPS"))
    # Instrument tags: run 20260821_013700 left three different "final
    # eval" numbers (this closing eval, evaluations.npz's last row,
    # eval_info.csv's last row) that a reader could not tell apart, so
    # every evaluation line names the instrument it reports. "Final
    # eval" is train()'s epilogue evaluate_policy pass -- fresh
    # episodes on the eval env, not a row of either periodic series.
    if final_mean_reward is None or final_std_reward is None:
        lines.append(_kv("Final eval", f"not run (run {status})"))
    else:
        lines.append(
            _kv(
                "Final eval",
                f"{final_mean_reward:.3f} +/- {final_std_reward:.3f}"
                f"  [closing eval, fresh episodes] n={cfg.n_eval_episodes}",
            )
        )

    train_rewards, train_lengths = _read_monitor(log_dir)
    if train_lengths:
        last_n = min(100, len(train_lengths))
        ep_mean, ep_std = _mean_std(train_lengths[-last_n:])
        lines.append(
            _kv("Avg ep length", f"{ep_mean:.1f} +/- {ep_std:.1f} steps")
        )

    # The SB3 update count behind an evaluated policy
    # (eval_info.csv's n_updates row; best_model_meta.json's n_updates
    # under headline selection). An evaluation runs before its
    # rollout's update, so a best chosen at 0 updates is the untrained
    # initial policy, however much the run trained after it: a PPO
    # quick test on BallBalance, whose near-zero initial action
    # balances well, deployed exactly that while its summary read
    # "SB3 n_updates 70" and "deploy best_model.zip". A run that logs
    # neither (reward selection with info_dict_eval=False) still knows
    # the zero: an evaluation inside the first rollout
    # (resolved_training.rollout_env_steps) precedes every update.
    resolved_training = (
        (run_config_payload or {}).get("resolved_training")
        if on_policy and n_updates is not None
        else None
    )
    first_rollout = (
        resolved_training.get("rollout_env_steps")
        if isinstance(resolved_training, dict)
        else None
    )
    if isinstance(first_rollout, bool) or not isinstance(first_rollout, int):
        first_rollout = None

    def updates_at(step: int) -> int | None:
        if n_updates is None:
            return None
        value = _read_eval_info_at_step(log_dir, step).get("n_updates")
        if value is not None:
            return int(value)
        if first_rollout is not None and 0 < step <= first_rollout:
            return 0
        return None

    def updates_note(updates: int | None) -> str:
        return "" if updates is None else f", SB3 n_updates {updates:,}"

    untrained_best_warning = (
        "  <-- WARNING: selected before any update; best_model.zip is "
        + initial_policy
    )
    # Which checkpoint best_model.zip holds: the headline evaluator's
    # selection (best_model_meta.json) or the reward EvalCallback's.
    headline_selection = bool(cfg.info_dict_eval and cfg.headline_key)
    untrained_best_step: int | None = None
    # A meta whose sha256s no longer bind the files beside it (a
    # best-model save interrupted between its renames) describes another
    # save, the previous best; train()'s own check (best_unbound) also
    # catches a split pair no meta binds. Either way the best model is
    # not one save: say so, report no selection, suggest no deploy.
    best_meta = _read_best_model_meta(log_dir)
    meta_path = locate_artifact(log_dir, "best_model_meta")
    meta_unbound = (
        None
        if best_meta is None or meta_path is None
        else best_model_meta_unbound(best_meta, os.path.dirname(meta_path))
    )
    unbound = "; ".join(
        reason
        for reason in dict.fromkeys((best_unbound, meta_unbound))
        if reason is not None
    ) or None
    # Reward selection: the step best_model.zip holds is its bound
    # meta's. SB3 appends an evaluation to evaluations.npz before the
    # new-best save runs, so after an interrupt inside that save the
    # series' best is a step no file holds. A reward-selected best with
    # no binding has no verifiable selected step.
    held_step: int | None = None
    reward_best_known = False
    if not headline_selection and unbound is None and best_meta is not None:
        if best_meta.get("artifacts"):
            held_step = _meta_timestep(best_meta)
            reward_best_known = held_step is not None

    eval_npz = locate_artifact(log_dir, "evaluations")
    best_step: int | None = None
    best_mean: float | None = None
    best_std: float | None = None
    eval_timesteps: np.ndarray | None = None
    eval_means: np.ndarray | None = None
    eval_stds: np.ndarray | None = None
    if eval_npz is not None:
        with np.load(eval_npz) as data:
            timesteps = data["timesteps"]
            results = data["results"]
        if results.size:
            eval_timesteps = timesteps
            eval_means = results.mean(axis=1)
            eval_stds = results.std(axis=1)
            lines.append(
                _kv("Periodic eval", f"batches={len(timesteps):,}, episodes per batch={results.shape[1]}")
            )
            finite = np.flatnonzero(np.isfinite(eval_means))
            if not finite.size:
                lines.append(_kv("Series peak", "unavailable (no finite evaluation)"))
            else:
                peak_idx = best_idx = int(finite[eval_means[finite].argmax()])
                lines.append(
                    _kv("Series peak", f"{eval_means[peak_idx]:.3f} at {timesteps[peak_idx]:,} steps")
                )
                held_note = ""
                if held_step is not None:
                    held = np.flatnonzero(timesteps == held_step)
                    if held.size:
                        best_idx = int(held[0])
                    else:
                        reward_best_known = False
                        held_note = (
                            f"  <-- best_model.zip holds the save at "
                            f"{held_step:,} steps, which evaluations.npz does "
                            f"not list"
                        )
                if best_idx != peak_idx:
                    held_note = (
                        f"  <-- the series peaked at "
                        f"{int(timesteps[peak_idx]):,} steps "
                        f"({float(eval_means[peak_idx]):.3f}), whose best-model "
                        f"save did not complete: best_model.zip holds this one"
                    )
                best_step = int(timesteps[best_idx])
                best_mean = float(eval_means[best_idx])
                best_std = float(eval_stds[best_idx])
                best_eval_updates = updates_at(best_step)
                best_eval_note = held_note
                if best_eval_updates == 0 and reward_best_known:
                    untrained_best_step = best_step
                    best_eval_note += untrained_best_warning
                lines.append(
                    _kv(
                        "Best eval",
                        f"{best_mean:.3f} +/- {best_std:.3f} "
                        f"(at {best_step:,} steps{updates_note(best_eval_updates)})"
                        f"  [periodic eval series]{best_eval_note}",
                    )
                )
                # Make post-best collapse impossible to miss: the first
                # real WallBall run ended 7 points below its best and the
                # operator had to diff two lines to notice. Flag a drop
                # bigger than 2 eval-stds AND 20% of the best mean.
                if final_mean_reward is not None:
                    delta = final_mean_reward - best_mean
                    regressed = delta < -max(2 * best_std, 0.2 * abs(best_mean))
                    note = ""
                    if regressed and best_eval_updates == 0:
                        note = (
                            "  <-- policy regressed after best, but the best "
                            f"scored {initial_policy} (SB3 n_updates 0)"
                        )
                    elif regressed and unbound is not None:
                        note = (
                            "  <-- policy regressed after best; best_model.zip "
                            "is unbound (below)"
                        )
                    elif regressed and headline_selection:
                        note = (
                            "  <-- periodic reward regressed after peak "
                            "(best_model.zip was selected by headline metric, below)"
                        )
                    elif regressed and not reward_best_known:
                        note = (
                            "  <-- policy regressed after best; no best_model.zip "
                            "holds that evaluation"
                        )
                    elif regressed:
                        note = (
                            "  <-- policy regressed after best; deploy best_model.zip"
                        )
                    lines.append(_kv("Final vs best", f"{delta:+.3f}{note}"))

    # Task-metric selection provenance: when best_model.zip was chosen
    # by the headline metric rather than reward, say so -- the reward
    # lines above describe a *different* checkpoint in that case.
    selected_step: int | None = None
    if unbound is not None:
        lines.append(
            _kv(
                "Best model",
                f"unbound: {unbound}  <-- WARNING: do not deploy "
                "best_model.zip",
            )
        )
        best_meta = None
    if held_step is not None and best_meta is not None:
        count = best_meta.get("n_updates")
        lines.append(
            _kv("Best model", f"step {held_step:,}{updates_note(count)}  [reward selection]")
        )
    if best_meta is not None and headline_selection:
        try:
            selected_step = int(best_meta["timestep"])
        except (KeyError, TypeError, ValueError):
            selected_step = None
        if selected_step is not None:
            keys = best_meta.get("selection_keys") or []
            values = best_meta.get("selection_values") or {}
            primary = keys[0] if keys else None
            desc = f"step {selected_step:,}"
            selected_updates: int | None = None
            if n_updates is not None:
                recorded = best_meta.get("n_updates")
                selected_updates = (
                    recorded
                    if isinstance(recorded, int) and not isinstance(recorded, bool)
                    else updates_at(selected_step)
                )
            desc += updates_note(selected_updates)
            if primary is not None and primary in values:
                desc += f" ({primary} {float(values[primary]):.2f})"
            # Curriculum context: a matched-stage score is meaningless
            # without its stage (run 20260721_004722's "best 3.80" took
            # a progress.csv join to attribute to stage-2 geometry).
            context = best_meta.get("context") or {}
            stage = context.get("curriculum_stage_index")
            if isinstance(stage, (int, float)):
                desc += f" [at curriculum stage {int(stage)}]"
            desc += "  [task-metric selection]"
            if selected_updates == 0:
                untrained_best_step = selected_step
                desc += untrained_best_warning
            lines.append(_kv("Best model", desc))

    # Headline task metric. Eval reward can be a poor progress measure
    # (WallBall's is dominated by tracking shaping, and success_rate
    # saturates once every episode completes one exchange), so when the
    # recipe names a headline counter, surface its mean-over-eval-
    # episodes terminal value alongside the reward lines. The best is
    # over the metric's own series -- it need not coincide with the
    # best-reward checkpoint.
    if cfg.headline_key:
        metric = f"{cfg.headline_key}_ep_mean"
        headline = _read_eval_info_series(log_dir, metric)
        if headline:
            final_val = headline[-1][1]
            head_step, head_val = max(headline, key=lambda p: p[1])
            lines.append(_kv("Headline", metric))
            lines.append(
                _kv("Headline final", f"{final_val:.2f}  [eval_info series]")
            )
            lines.append(
                _kv(
                    "Headline best",
                    f"{head_val:.2f} (at {head_step:,} steps)"
                    "  [eval_info series]",
                )
            )
        survival_parts: list[str] = []
        for threshold in cfg.info_eval_survival_thresholds.get(
            cfg.headline_key, ()
        ):
            survival_metric = (
                f"{cfg.headline_key}_ep_ge_{threshold}_rate"
            )
            survival_series = _read_eval_info_series(
                log_dir, survival_metric
            )
            if survival_series:
                survival_parts.append(
                    f">={threshold} {survival_series[-1][1] * 100:.1f}%"
                )
        if survival_parts:
            lines.append(_kv("Survival final", "  ".join(survival_parts)))

    if train_rewards:
        last_n = min(100, len(train_rewards))
        r_mean, r_std = _mean_std(train_rewards[-last_n:])
        lines.append(
            _kv(
                "Recent train",
                f"{r_mean:.3f} +/- {r_std:.3f} "
                f"(last {last_n} episodes)  [train monitor logs]",
            )
        )

    gpu = _gpu_info()
    versions = _versions()
    lines.extend(_section("Device"))
    lines.append(f"  {_kv('Device', device or 'cpu')}")
    if gpu.get("available"):
        devices = gpu.get("devices") or []
        if devices:
            primary = devices[0]
            lines.append(f"  {_kv('GPU', str(primary.get('name', 'unknown')))}")
            total_mem = primary.get("total_memory_bytes")
            if total_mem:
                lines.append(
                    f"  {_kv('VRAM', f'{int(total_mem) // (1024 * 1024)} MB')}"
                )
            cap = primary.get("capability")
            if cap:
                lines.append(f"  {_kv('Compute cap', str(cap))}")
        cuda_version = gpu.get("cuda_version")
        if cuda_version:
            lines.append(f"  {_kv('CUDA', str(cuda_version))}")
        cudnn_version = gpu.get("cudnn_version")
        if cudnn_version:
            lines.append(f"  {_kv('cuDNN', str(cudnn_version))}")
    if "torch" in versions:
        lines.append(f"  {_kv('PyTorch', versions['torch'])}")

    lines.extend(_section("Hyperparameters"))
    hp_items: list[tuple[str, Any]] = [
        ("total_timesteps", cfg.total_timesteps),
        ("n_envs", cfg.n_envs),
    ]
    if on_policy and n_updates is not None:
        # What the run resolved, not the configured field: PPO's
        # normalize_reward=None means on, discounted at the model's
        # gamma (config.json's resolved_training block).
        reward_norm = _resolved_reward_norm_line(log_dir, cfg.normalize_reward)
        if reward_norm is not None:
            hp_items.append(("reward_norm", reward_norm))
    for key, value in (cfg.model_kwargs or {}).items():
        hp_items.append((key, value))
    key_width = max((len(k) for k, _ in hp_items), default=0) + 4
    for key, value in hp_items:
        lines.append(f"  {key.ljust(key_width)}{value}")

    # The section describes the checkpoint that best_model.zip actually
    # holds: the task-metric-selected step, or under reward selection the
    # step its meta binds.
    # nothing when the best is unbound or no save completed (no step is
    # known to be the one on disk).
    if headline_selection:
        section_step = selected_step
    else:
        section_step = held_step
    if unbound is not None:
        section_step = None
    if section_step is not None:
        lines.extend(
            _section(f"Best Checkpoint Evaluation (step {section_step:,})")
        )
        eval_info: dict[str, float]
        if selected_step is not None:
            # Read the selecting batch directly. The NPZ may instead
            # contain the final-task stream under a curriculum.
            assert best_meta is not None
            eval_info = _selecting_batch_metrics(best_meta, log_dir, section_step)
            reward = eval_info.get("episode_reward_mean")
            if reward is not None:
                lines.append(
                    f"  {_kv('Reward', f'{reward:.3f}  [selecting batch]')}"
                )
        else:
            section_mean: float | None = None
            section_std: float | None = None
            if section_step == best_step:
                section_mean, section_std = best_mean, best_std
            elif eval_timesteps is not None:
                matches = np.flatnonzero(eval_timesteps == section_step)
                if matches.size:
                    assert eval_means is not None and eval_stds is not None
                    section_mean = float(eval_means[matches[0]])
                    section_std = float(eval_stds[matches[0]])
            if section_mean is not None and section_std is not None:
                lines.append(
                    f"  {_kv('Reward', f'{section_mean:.3f} +/- {section_std:.3f}')}"
                )
            eval_info = _read_eval_info_at_step(log_dir, section_step)
        if eval_info:
            ep_len = eval_info.get("episode_length")
            if ep_len is not None:
                lines.append(f"  {_kv('Episode length', f'{ep_len:.1f}')}")
            success_rate = eval_info.get("success_rate")
            if success_rate is not None:
                lines.append(
                    f"  {_kv('Success rate', f'{success_rate * 100:.1f}%')}"
                )
            # Counter-style keys: `<key>: ep-mean A  ep-sum-mean S  last-episode B  max C`.
            # ``_ep_mean`` is the batch's mean terminal value; ``_ep_sum_mean``
            # is the batch's mean per-episode sum (for per-step counters such
            # as ``paddle_hit``); ``_final`` is ONE episode's (the batch's
            # last), which an earlier layout printed as an unlabeled "final" --
            # easy to misread as the checkpoint's result.
            counter_bases = sorted(
                {
                    *(
                        k[: -len("_final")]
                        for k in eval_info
                        if k.endswith("_final")
                    ),
                    *(
                        k[: -len("_ep_sum_mean")]
                        for k in eval_info
                        if k.endswith("_ep_sum_mean")
                    ),
                }
            )
            if counter_bases:
                key_width = max(len(k) for k in counter_bases) + 2
                for base in counter_bases:
                    batch_mean = eval_info.get(f"{base}_ep_mean")
                    sum_mean = eval_info.get(f"{base}_ep_sum_mean")
                    final = eval_info.get(f"{base}_final")
                    peak = eval_info.get(f"{base}_max")
                    parts = []
                    if batch_mean is not None:
                        parts.append(f"ep-mean {batch_mean:.2f}")
                    if sum_mean is not None:
                        parts.append(f"ep-sum-mean {sum_mean:.2f}")
                    if final is not None:
                        parts.append(f"last-episode {final:.2f}")
                    if peak is not None:
                        parts.append(f"max {peak:.2f}")
                    lines.append(
                        f"  {(base + ':').ljust(key_width)}{'  '.join(parts)}"
                    )
            if cfg.headline_key:
                survival_parts = []
                for threshold in cfg.info_eval_survival_thresholds.get(
                    cfg.headline_key, ()
                ):
                    metric = (
                        f"{cfg.headline_key}_ep_ge_{threshold}_rate"
                    )
                    if metric in eval_info:
                        survival_parts.append(
                            f">={threshold} {eval_info[metric] * 100:.1f}%"
                        )
                if survival_parts:
                    lines.append(
                        f"  {_kv('Return survival', '  '.join(survival_parts))}"
                    )
            phase_keys = sorted(
                k for k in eval_info if k.startswith("phase_frac_")
            )
            if phase_keys:
                lines.append("  Phase fractions:")
                pf_width = (
                    max(len(k[len("phase_frac_"):]) for k in phase_keys) + 4
                )
                for k in phase_keys:
                    label = k[len("phase_frac_"):]
                    pct = eval_info[k] * 100
                    lines.append(f"    {label.ljust(pf_width)}{pct:.1f}%")

    health_series = _read_training_health_series(log_dir)
    # Each metric's end-of-run value: its last logged float.
    health = {key: values[-1] for key, values in health_series.items()}
    health_flags: list[str] = []
    if health:
        lines.extend(_section("Training Health (final)"))
        hw = max(len(k) for k in health) + 2
        for key in sorted(health):
            lines.append(f"  {(key + ':').ljust(hw)}{health[key]:.4g}")
        if on_policy and n_updates is not None:
            target_kl, log_std_init, n_epochs = _on_policy_health_reference(
                log_dir
            )
            health_flags = on_policy_health_flags(
                health_series,
                target_kl=target_kl,
                log_std_init=log_std_init,
                n_epochs=n_epochs,
                log_std_carried=(
                    cfg.warm_start is not None and not cfg.warm_start.reset_log_std
                ),
            )
            epochs = epochs_per_update(health_series)
            if epochs:
                of_configured = (
                    "" if n_epochs is None else f" of n_epochs {n_epochs}"
                )
                lines.append(
                    f"  Epochs per update: "
                    f"{statistics.fmean(epochs):.2f}{of_configured} "
                    f"(mean over {len(epochs):,} logged updates)"
                )
            lines.append("  On-policy flags (means over the last quarter):")
            lines.extend(f"    FLAG {flag}" for flag in health_flags)
            if not health_flags:
                lines.append("    none")
            if log_std_init is None:
                lines.append(
                    "    (log std drift not checked: no log_std_init in "
                    "config.json's resolved_model)"
                )

    artifact_lines: list[str] = []
    for label, _path in EXPECTED_ARTIFACTS:
        if label == "stage_summary":
            continue  # this report itself; listing it would be circular
        full = locate_artifact(log_dir, label)
        if full is not None:
            relative = os.path.relpath(full, log_dir)
            if is_empty_directory(full):
                # An empty directory is not an artifact: the 1M LT1 run
                # lost all four periodic videos while its media/videos/
                # folder made this section read "present"
                # (repo_review_20261016 training-data-5).
                relative += "  <-- EMPTY: no file was written (missing)"
            elif unbound is not None and label in BEST_MODEL_ARTIFACTS:
                # The run record leaves these out of its artifacts.
                relative += "  <-- UNBOUND: not one save; do not deploy"
            artifact_lines.append(f"  {_kv(label, relative)}")
    if artifact_lines:
        lines.extend(_section("Artifacts"))
        lines.extend(artifact_lines)

    out = artifact_path(log_dir, "stage_summary")
    # Atomic UTF-8 write whatever the locale: the run index reads it as
    # UTF-8, and a non-ASCII character written in another encoding made
    # it unreadable while an interrupt mid-write could truncate it.
    write_text_atomic(out, "\n".join(lines) + "\n")
    if n_updates == 0:
        # Also on the console: the cell output is where a quick test's
        # "completed" is read.
        print(
            f"[train] WARNING: {cfg.algo} ran no update (SB3 n_updates 0) "
            f"in {steps_trained:,} env steps; every saved model is "
            f"{initial_policy} (see {out})"
        )
    if untrained_best_step is not None:
        print(
            f"[train] WARNING: best_model.zip was selected at "
            f"{untrained_best_step:,} steps, before any {cfg.algo} update "
            f"(SB3 n_updates 0): it is {initial_policy} "
            f"(see {out})"
        )
    for flag in health_flags:
        print(f"[train] WARNING: on-policy training health: {flag}")
    return out
