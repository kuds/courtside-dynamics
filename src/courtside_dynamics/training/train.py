"""High-level training entry point shared by every environment notebook.

A typical notebook cell boils down to::

    from courtside_dynamics.training import TrainConfig, train
    from courtside_dynamics.envs import BallBounceEnv

    cfg = TrainConfig(
        env_fn=lambda: BallBounceEnv(render_mode="rgb_array", min_force=100.0),
        algo="SAC",
        total_timesteps=1_500_000,
        log_dir="./logs/BallBounce",
        name_prefix="ball_bounce",
    )
    model = train(cfg)

The helper builds vectorized train / eval envs, wires ``EvalCallback`` and
``VideoRecordCallback``, and runs ``model.learn`` end-to-end.
"""

from __future__ import annotations

import difflib
import functools
import inspect
import json
import math
import os
import time
import uuid
from collections import OrderedDict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from gymnasium import Env, spaces
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.callbacks import (
    BaseCallback,
    CallbackList,
    CheckpointCallback,
    EvalCallback,
    StopTrainingOnNoModelImprovement,
)
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.logger import Logger, make_output_format
from stable_baselines3.common.running_mean_std import RunningMeanStd
from stable_baselines3.common.utils import check_for_correct_spaces
from stable_baselines3.common.vec_env import (
    SubprocVecEnv,
    VecEnv,
    VecNormalize,
    sync_envs_normalization,
)
from stable_baselines3.common.vec_env.util import dict_to_obs, obs_space_info

from courtside_dynamics.callbacks.action_bound import ActionBoundCostCallback
from courtside_dynamics.callbacks.action_noise import ActionNoiseFloorCallback
from courtside_dynamics.callbacks.env_attr_schedule import (
    LinearEnvAttrScheduleCallback,
)
from courtside_dynamics.callbacks.eval_vec_env import (
    DummyEvalVecEnv,
    SubprocEvalVecEnv,
    safe_close_subproc_vec_env,
)
from courtside_dynamics.callbacks.info_dict_eval import (
    CONFIRMATION_SEED_OFFSET,
    InfoDictEvalCallback,
    _reset_options_tuple,
    _resolve_min_deltas,
    _string_keys,
)
from courtside_dynamics.callbacks.performance_gate import (
    STAGE_CONTEXT_METRIC,
    PerformanceGatedEnvStagesCallback,
    restore_paused_gradient_steps,
)
from courtside_dynamics.callbacks.video_record import (
    InfoRowFn,
    VideoRecordCallback,
)
from courtside_dynamics.experiments import records as run_records
from courtside_dynamics.experiments.seeds import SeedPlan, info_episode_count
from courtside_dynamics.experiments.snapshots import (
    SNAPSHOT_INDEX_NAME,
    SNAPSHOTS_DIR_NAME,
    SnapshotWriter,
    snapshot_summary,
    warm_start_artifact_names,
)
from courtside_dynamics.experiments.sync import (
    FinalMirrorError,
    ManifestMismatchError,
    RunDirMirror,
    SyncError,
    validate_sync_target,
)
from courtside_dynamics.seed_ledger import validate_diagnosis_seeds
from courtside_dynamics.task_identity import check_task_identity
from courtside_dynamics.training.algos import (
    OFF_POLICY_ALGOS as _OFF_POLICY_ALGOS,
)
from courtside_dynamics.training.algos import (
    ON_POLICY_ALGOS as _ON_POLICY_ALGOS,
)
from courtside_dynamics.training.algos import (
    algo_family as _algo_family,
)
from courtside_dynamics.training.algos import (
    resolve_algo as _resolve_algo,
)
from courtside_dynamics.training.algos import (
    validate_model_kwargs as _validate_model_kwargs,
)
from courtside_dynamics.training.algos import (
    validate_policy_kwargs as _validate_policy_kwargs,
)
from courtside_dynamics.training.artifacts import (
    RUN_LAYOUT,
    _git_dirty,
    artifact_path,
    is_empty_directory,
    locate_artifact,
    present_artifacts,
    update_run_config_with_initialization,
    update_run_config_with_model,
    write_run_config,
    write_run_summary,
)
from courtside_dynamics.training.demo_sac import DemoSAC


class _SaveBestOnNewBest(BaseCallback):
    """Save ``best_model.zip``, its ``VecNormalize`` stats and a meta on a new best.

    Wired in via ``EvalCallback(best_model_save_path=None,
    callback_on_new_best=...)`` under reward selection, so it runs where
    SB3's own best-model save did, on the same model. SB3 wrote
    ``best_model.zip`` in place: a ``KeyboardInterrupt`` (a stopped Colab
    cell) inside that write left a torn zip that no loader could open
    and that the run directory then sealed. Here every file is written
    under a temporary name and the set is renamed into place together,
    the meta last (``experiments.records.ReplaceTogether``), so an
    interrupt inside a write leaves the previous save whole and nothing
    behind.

    The paired stats snapshot: without it, ``vec_normalize.pkl`` is only
    written at the very end of training, so its running stats reflect
    the *final* train_env state -- not the moment ``best_model.zip`` was
    saved. Replaying ``best_model`` against final-step stats is a silent
    obs-distribution mismatch. ``normalizer_path`` is ``None`` for a run
    without ``VecNormalize``; a model without one writes no stats either.

    ``best_model_meta.json`` (``meta_path``) binds the pair by sha256
    and records the save's step, as the headline evaluator's meta does,
    marked ``"selected_by": "reward"`` with SB3's ``mean_reward`` as its
    one selection key and, with ``record_n_updates``, the SB3 update
    count. SB3 appends the evaluation to
    ``evaluations.npz`` before it calls this callback, so after an
    interrupt inside a save the series' best is a step no file holds:
    the summary, the run record and the harness read the step
    ``best_model.zip`` holds from this meta. ``ledger`` (the run's
    ``records.BestSaveLedger``) keeps every save's digests, so the run
    record also catches a set split between its renames that the meta
    alone could not (a first save with no meta yet).
    """

    def __init__(
        self,
        model_path: str,
        normalizer_path: str | None,
        *,
        meta_path: str,
        ledger: run_records.BestSaveLedger | None = None,
        record_n_updates: bool = False,
    ) -> None:
        super().__init__()
        self.model_path = model_path
        self.normalizer_path = normalizer_path
        self.meta_path = meta_path
        self.ledger = ledger
        self.record_n_updates = record_n_updates

    def _init_callback(self) -> None:
        # Where EvalCallback created its best_model_save_path.
        os.makedirs(os.path.dirname(self.model_path) or ".", exist_ok=True)

    def _on_step(self) -> bool:
        # EvalCallback updates best_mean_reward before it calls back.
        mean_reward = getattr(self.parent, "best_mean_reward", None)
        if isinstance(mean_reward, bool) or not isinstance(mean_reward, (int, float)):
            raise RuntimeError(
                "_SaveBestOnNewBest runs as an EvalCallback's "
                "callback_on_new_best, whose best_mean_reward its meta "
                f"records; its parent holds {mean_reward!r}"
            )
        if not math.isfinite(mean_reward):
            raise ValueError("Cannot save a checkpoint with nonfinite mean_reward")
        get_vec_norm = getattr(self.model, "get_vec_normalize_env", None)
        vec_norm = get_vec_norm() if get_vec_norm is not None else None
        with run_records.ReplaceTogether(self.ledger) as staged:
            # SB3 appends ".zip" only to a path without a suffix; the
            # temporary's ".tmp-<pid>" keeps it as given.
            written = {os.path.basename(self.model_path): staged.stage(self.model_path)}
            with restore_paused_gradient_steps(self.model):
                self.model.save(written[os.path.basename(self.model_path)])
            if vec_norm is not None and self.normalizer_path is not None:
                os.makedirs(
                    os.path.dirname(self.normalizer_path) or ".", exist_ok=True
                )
                name = os.path.basename(self.normalizer_path)
                written[name] = staged.stage(self.normalizer_path)
                vec_norm.save(written[name])
            n_updates = getattr(self.model, "_n_updates", None)
            if self.record_n_updates and (
                isinstance(n_updates, bool) or not isinstance(n_updates, int)
            ):
                raise TypeError(
                    f"record_n_updates: the model's _n_updates is "
                    f"{n_updates!r}, not an SB3 update count"
                )
            meta = {
                "selected_by": run_records.REWARD_SELECTED,
                "selection_rule_version": run_records.REWARD_RULE_VERSION,
                "timestep": int(self.num_timesteps),
                "selection_keys": [run_records.REWARD_SELECTION_KEY],
                "selection_values": {
                    run_records.REWARD_SELECTION_KEY: float(mean_reward)
                },
                **({"n_updates": n_updates} if self.record_n_updates else {}),
                # Hashed from the temporaries: the bytes the renames publish.
                "artifacts": {
                    name: {"sha256": run_records.sha256_file(path)}
                    for name, path in written.items()
                },
            }
            with open(staged.stage(self.meta_path), "w") as stream:
                json.dump(meta, stream, indent=2)
                stream.write("\n")
            staged.commit()
        return True


class _AtomicCheckpointCallback(CheckpointCallback):
    """SB3's ``CheckpointCallback``, each checkpoint written atomically.

    The same files at the same steps with the same contents
    (``<prefix>_<N>_steps.zip``, ``<prefix>_vecnormalize_<N>_steps.pkl``
    and, when asked, the replay buffer), but each is written under a
    temporary name beside its target and renamed into place
    (``experiments.records.ReplaceTogether``), the model last. SB3 wrote
    them in place, so a ``KeyboardInterrupt`` (a stopped Colab cell)
    inside a write left a torn checkpoint that the run then sealed and
    that failed only when loaded. Now an interrupt inside a write leaves
    no file of that checkpoint, and one between the renames leaves its
    normalizer without a model, which no reader pairs with anything
    (the harness enumerates checkpoints by their model files).
    """

    def _on_step(self) -> bool:
        if self.n_calls % self.save_freq != 0:
            return True
        model_path = self._checkpoint_path(extension="zip")
        saved: list[tuple[str, str]] = []
        with run_records.ReplaceTogether() as staged:
            # SB3's own save calls on the temporaries: each keeps the
            # ".tmp-<pid>" suffix it is given (no ".zip"/".pkl" added).
            if (
                self.save_replay_buffer
                and getattr(self.model, "replay_buffer", None) is not None
            ):
                buffer_path = self._checkpoint_path("replay_buffer_", extension="pkl")
                self.model.save_replay_buffer(staged.stage(buffer_path))  # type: ignore[attr-defined]
                saved.append(("model replay buffer checkpoint", buffer_path))
            vec_normalize = (
                self.model.get_vec_normalize_env() if self.save_vecnormalize else None
            )
            if vec_normalize is not None:
                normalizer_path = self._checkpoint_path("vecnormalize_", extension="pkl")
                vec_normalize.save(staged.stage(normalizer_path))
                saved.append(("model VecNormalize", normalizer_path))
            with restore_paused_gradient_steps(self.model):
                self.model.save(staged.stage(model_path))
            saved.insert(0, ("model checkpoint", model_path))
            staged.commit()
        if self.verbose >= 2:
            for label, path in saved:
                print(f"Saving {label} to {path}")
        return True


def _save_final_model(model: BaseAlgorithm, log_dir: str) -> None:
    """``model/final_model.zip``, written atomically.

    Under a temporary name, then renamed into place
    (``records.write_atomically``): ``model.save`` in place left a torn
    zip when an interrupt landed inside it, which the run then sealed.
    """
    with restore_paused_gradient_steps(model):
        run_records.write_atomically(artifact_path(log_dir, "final_model"), model.save)


def _save_final_normalizer(train_env: VecNormalize, log_dir: str) -> None:
    """``model/vec_normalize.pkl``, written atomically (see :func:`_save_final_model`)."""
    run_records.write_atomically(artifact_path(log_dir, "vec_normalize"), train_env.save)


class _SnapshotOnEvaluation(BaseCallback):
    """Save the policy and its normalizer at every evaluation.

    ``TrainConfig.snapshot_evals`` (``experiments.snapshots``): at every
    ``eval_freq`` call -- the evaluators' cadence -- the model and its
    ``VecNormalize`` statistics go to ``snapshots/`` in the format the
    best model uses, bound in ``snapshots/index.json``. ``train()``
    puts this callback first, so the snapshot at step N is taken before
    any evaluator, gate or checkpoint callback runs at N: the policy
    and observation statistics every evaluation at N scores (an
    evaluation only reads the model; a gate's advance may reset the
    entropy temperature after it). Saving only reads the model, so no
    stream or RNG moves. A disk error is printed and listed in the
    index's ``failures``, and training continues, like
    ``evaluations.npz``; any other error propagates.
    """

    def __init__(self, directory: str, *, run_id: str, eval_freq: int) -> None:
        super().__init__()
        self.writer = SnapshotWriter(directory, run_id=run_id)
        self.eval_freq = eval_freq

    def _init_callback(self) -> None:
        self.writer.open()

    def _on_step(self) -> bool:
        if self.eval_freq <= 0 or self.n_calls % self.eval_freq != 0:
            return True
        get_vec_norm = getattr(self.model, "get_vec_normalize_env", None)
        vec_norm = get_vec_norm() if get_vec_norm is not None else None
        n_updates = getattr(self.model, "_n_updates", None)
        try:
            with restore_paused_gradient_steps(self.model):
                self.writer.write(
                    self.num_timesteps,
                    save_model=self.model.save,
                    save_normalizer=None if vec_norm is None else vec_norm.save,
                    n_updates=(
                        n_updates
                        if isinstance(n_updates, int) and not isinstance(n_updates, bool)
                        else None
                    ),
                )
        except OSError as error:
            print(
                f"[train] could not save the evaluation snapshot at "
                f"{self.num_timesteps:,} steps ({error!r}); training "
                f"continues, and snapshots/index.json lists it as failed"
            )
            self.writer.note_failure(self.num_timesteps, error)
        return True


class _StopOnNoRewardImprovement(StopTrainingOnNoModelImprovement):
    """SB3's reward-path early stop, plus the ``stop_reason`` train() persists.

    Reward selection (no ``headline_key``) hands ``early_stop_patience``
    to SB3's ``StopTrainingOnNoModelImprovement`` as the reward
    ``EvalCallback``'s ``callback_after_eval``. It printed why it
    stopped and recorded nothing, so the summary of such a run read a
    bare "(stopped early)" (``repo_review_20261016`` train-1). When it
    stops it now sets ``stop_reason`` like ``InfoDictEvalCallback`` and
    the gate; when it stops is SB3's own rule, unchanged (it fires once
    the count of non-improving evaluations *exceeds* the patience).
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.stop_reason: str | None = None

    def _on_step(self) -> bool:
        continue_training = super()._on_step()
        if not continue_training:
            self.stop_reason = (
                f"early_stop_patience: no new best mean reward for the last "
                f"{self.no_improvement_evals} evaluations (reward selection: "
                f"SB3 StopTrainingOnNoModelImprovement, patience "
                f"{self.max_no_improvement_evals})"
            )
        return continue_training


def _stop_reason_of(callbacks: Iterable[BaseCallback]) -> str | None:
    """The first ``stop_reason`` any callback in ``callbacks`` recorded.

    Walks nested callbacks too: SB3's ``EvalCallback`` holds its
    ``callback_after_eval`` (where the reward-path early stop lives) as
    ``.callback`` and its new-best hook as ``.callback_on_new_best``, and
    a ``CallbackList`` holds ``.callbacks``.
    """
    for callback in callbacks:
        reason = getattr(callback, "stop_reason", None)
        if reason:
            return str(reason)
        nested = [
            child
            for child in (
                getattr(callback, "callback", None),
                getattr(callback, "callback_on_new_best", None),
                *getattr(callback, "callbacks", ()),
            )
            if isinstance(child, BaseCallback)
        ]
        reason = _stop_reason_of(nested)
        if reason:
            return reason
    return None


class _EvalClock:
    """Wall clock spent evaluating, for the run record's eval share.

    :meth:`watch` wraps one evaluation callback's ``_on_step`` on the
    instance and times the calls that evaluate (``n_calls`` a multiple
    of its ``eval_freq``): the selection batch and any ``confirm_best``
    batch, the final-config stream, SB3's reward evaluator.
    ``closing_seconds`` collects the end-of-run closing evaluation. Only
    ``time.monotonic`` is read, so no stream or RNG moves.
    """

    def __init__(self) -> None:
        self.periodic_seconds = 0.0
        self.closing_seconds = 0.0

    def watch(self, callback: BaseCallback) -> None:
        inner = callback._on_step

        def timed() -> bool:
            eval_freq = getattr(callback, "eval_freq", 0)
            if eval_freq <= 0 or callback.n_calls % eval_freq:
                return inner()
            started = time.monotonic()
            try:
                return inner()
            finally:
                self.periodic_seconds += time.monotonic() - started

        setattr(callback, "_on_step", timed)  # noqa: B010 -- instance override


#: Seconds between attempts to mirror a finished run directory to
#: ``sync_dir`` (three attempts in all): a Drive hiccup at the end of a
#: multi-hour run should not cost its durable copy.
_FINAL_SYNC_RETRY_SECONDS: tuple[float, ...] = (5.0, 30.0)


class _RunLifecycle:
    """One ``train()`` call's run record, sync manifest and mirror.

    Created right after ``config.json``, when it writes the
    ``"running"`` record (``experiments.records``). The training body
    hands it the built model and reports how the run ended
    (:meth:`note_outcome`); :meth:`close` runs once the body returned or
    raised -- after every env and the SB3 logger are closed, so no file
    is still being written -- and writes the final record, then
    ``sync_manifest.json`` last, then mirrors the directory to
    ``sync_dir`` when one is set.

    ``sync_dir`` is the mirror target as :func:`validate_sync_target`
    resolved and checked it (``~`` expanded, absolute), so the directory
    validated is the directory mirrored and recorded, whatever the
    working directory does later.
    """

    def __init__(
        self,
        cfg: TrainConfig,
        *,
        preflight_warnings: Sequence[str],
        sync_dir: Path | None,
    ) -> None:
        self.cfg = cfg
        self.log_dir = Path(cfg.log_dir)
        # Unique per-launch id: campaign legs share leaf names like
        # ``attempt_01``, so a bare basename let a misdirected mirror pass
        # the cross-run guard and collided rows in combined rescores.
        self.run_id = f"{self.log_dir.resolve().name}-{uuid.uuid4().hex[:8]}"
        self.created_at = run_records.utc_now()
        self.started = time.monotonic()
        self.preflight_warnings = tuple(preflight_warnings)
        self.git_dirty = _git_dirty()
        self.eval_clock = _EvalClock()
        self.sync_dir = sync_dir
        self.mirror: RunDirMirror | None = (
            None
            if sync_dir is None
            else RunDirMirror(cfg.log_dir, sync_dir, run_id=self.run_id)
        )
        # Every best-model save's digests (both selection paths): the
        # record checks the best files on disk against them.
        best_model = Path(artifact_path(cfg.log_dir, "best_model"))
        self.best_ledger = run_records.BestSaveLedger(
            best_model.parent,
            names=tuple(
                os.path.basename(artifact_path(cfg.log_dir, name))
                for name in sorted(run_records.BEST_MODEL_ARTIFACTS)
            ),
        )
        self.model: BaseAlgorithm | None = None
        self.status: str | None = None
        self.stop_reason: str | None = None
        # The exception the body already recorded as the outcome (the
        # crash salvage re-raises it): close() must not record it twice.
        self.noted_error: BaseException | None = None
        self._write_record(run_records.RUNNING)

    def note_outcome(
        self,
        status: str,
        stop_reason: str | None,
        model: BaseAlgorithm,
        *,
        error: BaseException | None = None,
    ) -> None:
        self.status = status
        self.stop_reason = stop_reason
        self.model = model
        self.noted_error = error

    def _write_record(
        self,
        status: str,
        *,
        finished: bool = False,
        progress: Mapping[str, Any] | None = None,
    ) -> None:
        config_path = locate_artifact(self.log_dir, "config")
        if config_path is None:
            raise FileNotFoundError(f"no config.json under {self.log_dir}")
        config = run_records.read_json_object(config_path)
        best_meta: dict[str, Any] | None = None
        meta_path = locate_artifact(self.log_dir, "best_model_meta")
        if meta_path is not None:
            try:
                best_meta = run_records.read_json_object(meta_path)
            except ValueError as error:
                print(f"[train] run record omits the selection: {error}")
        trained: int | None = None
        n_updates: int | None = None
        if self.model is not None:
            trained = int(self.model.num_timesteps)
            updates = getattr(self.model, "_n_updates", None)
            if isinstance(updates, int) and not isinstance(updates, bool):
                n_updates = updates
        wall_clock: dict[str, Any] | None = None
        if finished:
            total = time.monotonic() - self.started
            evaluating = (
                self.eval_clock.periodic_seconds + self.eval_clock.closing_seconds
            )
            wall_clock = {
                "total_seconds": round(total, 3),
                "periodic_eval_seconds": round(self.eval_clock.periodic_seconds, 3),
                "closing_eval_seconds": round(self.eval_clock.closing_seconds, 3),
                "eval_share": round(evaluating / total, 4) if total > 0 else None,
            }
        sync = (
            None
            if self.mirror is None
            else {
                "dir": str(self.sync_dir),
                "checkpoint_mirrors": self.mirror.passes,
                "failed_mirrors": self.mirror.failures,
            }
        )
        record = run_records.build_run_record(
            config,
            run_id=self.run_id,
            created_at=self.created_at,
            status=status,
            finished_at=run_records.utc_now() if finished else None,
            stop_reason=self.stop_reason if finished else None,
            trained_timesteps=trained,
            n_updates=n_updates,
            git_dirty=self.git_dirty,
            best_model_meta=best_meta,
            # The selection is checked against the files the meta binds:
            # a best-model save interrupted between its renames leaves
            # the previous best's meta beside the new model.
            best_model_dir=(
                None if meta_path is None else os.path.dirname(meta_path)
            ),
            wall_clock=wall_clock,
            preflight_warnings=self.preflight_warnings,
            artifacts=present_artifacts(self.log_dir),
            sync=sync,
            progress=progress,
            snapshots=snapshot_summary(self.log_dir),
            # The files on disk against the saves this run committed:
            # the only check of a first save interrupted before its
            # meta's rename (no meta is on disk to bind it).
            best_unbound=self.best_ledger.unbound(),
        )
        selection = record["selection"]
        if (
            finished
            and selection is not None
            and selection["bindings"] == run_records.BINDINGS_UNBOUND
        ):
            print(
                f"[train] WARNING: the best model is unbound -- "
                f"{selection['unbound_reason']}. The run record marks its "
                f"selection unbound and leaves best_model / best_vec_normalize "
                f"/ best_model_meta out of its artifacts; do not deploy "
                f"best_model.zip from {self.log_dir}"
            )
        run_records.write_run_record(self.log_dir, record)

    def checkpoint_sync(self, num_timesteps: int) -> None:
        """Refresh the running record's progress and mirror the run dir.

        Never raises: a failed pass is printed, training continues, and
        the mirror keeps its previous manifest until a pass succeeds.
        """
        assert self.mirror is not None
        try:
            self._write_record(
                run_records.RUNNING,
                progress={
                    "trained_timesteps": int(num_timesteps),
                    "updated_at": run_records.utc_now(),
                },
            )
            self.mirror.sync()
        except Exception as error:
            print(
                f"[train] mirroring {self.log_dir} to {self.sync_dir} "
                f"failed at {num_timesteps:,} steps ({error!r}); training "
                f"continues, and the mirror stays incomplete until a later "
                f"pass succeeds"
            )

    def close(self, error: BaseException | None) -> None:
        """Write the final record, the manifest, then the final mirror.

        ``error`` is the exception ``train()`` is about to re-raise, or
        ``None``. A run that never reported an outcome failed outside
        ``learn()`` (after ``config.json`` existed): ``"crashed"``, or
        ``"interrupted"`` for a ``KeyboardInterrupt``. A run that did
        report one and then raised something else -- an env, the SB3
        logger's TensorBoard flush or a salvage step failing after a
        completed run -- is recorded the same way, its ``stop_reason``
        quoting the outcome it had reached: ``train()`` raises, so the
        record must not read ``completed``. While ``error`` propagates,
        a failure here is printed and never masks it; otherwise it
        raises, because a run directory that cannot seal itself is
        incomplete and the caller must know.
        """
        if error is not None and error is not self.noted_error:
            reached = (
                ""
                if self.status is None
                else f" after the run ended as {self.status}"
                + (f" ({self.stop_reason})" if self.stop_reason else "")
            )
            if isinstance(error, KeyboardInterrupt):
                self.status = run_records.INTERRUPTED
                self.stop_reason = (
                    f"interrupted outside learn(){reached}: KeyboardInterrupt"
                )
            else:
                self.status = run_records.CRASHED
                self.stop_reason = f"crashed{reached}: {error!r}"
        elif self.status is None:
            # Unreachable through train() (a body that returns noted an
            # outcome), but a record must never be left "running".
            self.status = run_records.CRASHED
            self.stop_reason = "crashed: the run reported no outcome"
        status = self.status
        if self.cfg.checkpoint_diagnosis is not None and self.model is not None:
            # SB3 learns why training stopped after the checkpoint callbacks.
            # Complete the last scheduled report before sealing or mirroring it.
            try:
                from courtside_dynamics.training.paddle_diagnosis import (
                    finalize_diagnosis,
                )

                finalize_diagnosis(
                    artifact_path(self.log_dir, "diagnosis_dir"),
                    step=int(self.model.num_timesteps),
                    stop_reason=self.stop_reason,
                    run_id=self.run_id,
                )
            except (OSError, ValueError) as exc:
                print(f"[train] could not finalize checkpoint diagnosis ({exc})")
        for label, action in (
            (
                run_records.RUN_RECORD_NAME,
                lambda: self._write_record(status, finished=True),
            ),
            (
                run_records.SYNC_MANIFEST_NAME,
                lambda: run_records.write_sync_manifest(
                    self.log_dir, run_id=self.run_id
                ),
            ),
        ):
            try:
                action()
            except Exception as close_error:
                if error is None:
                    raise
                print(
                    f"  could not write {label} ({close_error!r}); "
                    f"{self.log_dir} stays incomplete"
                )
                return
        if self.mirror is not None:
            try:
                self._final_sync(error)
            except KeyboardInterrupt:
                # The local directory is sealed (its record may well say
                # completed); only the mirror is unfinished, and the
                # caller gets the interrupt with the way to finish it.
                print(
                    f"[train] mirroring {self.log_dir} to {self.sync_dir} "
                    f"was interrupted: {self.log_dir} is complete, but the "
                    f"mirror does not verify. {self._resync_hint()}"
                )
                raise

    def _final_pass(self) -> dict[str, Any]:
        """One final mirror pass, checked against the local manifest.

        The pass trusts its change cache (size, mtime); a file rewritten
        with both unchanged would keep a stale copy whose cached digest
        the mirror's manifest repeats. So the mirror's file list must
        equal the sealed local ``sync_manifest.json``'s, path, bytes and
        sha256, checked *before* ``destination/sync_manifest.json`` is
        written; when it does not, the pass is redone with the cache
        off, and a mirror that still differs raises without sealing a
        drifted copy.
        """
        assert self.mirror is not None
        local = run_records.read_json_object(
            self.log_dir / run_records.SYNC_MANIFEST_NAME
        ).get("files")
        try:
            return self.mirror.sync(expected_files=local)
        except ManifestMismatchError:
            print(
                f"[train] the mirror's {run_records.SYNC_MANIFEST_NAME} "
                f"differs from {self.log_dir}'s; re-copying every file"
            )
            try:
                return self.mirror.sync(use_cache=False, expected_files=local)
            except ManifestMismatchError as error:
                raise SyncError(
                    f"the mirror's {run_records.SYNC_MANIFEST_NAME} still "
                    f"differs from {self.log_dir}'s after re-copying every "
                    f"file: the run directory changed after it was sealed"
                ) from error

    def _resync_hint(self) -> str:
        return (
            f"Re-run: from courtside_dynamics.experiments.sync import "
            f"sync_run_dir; sync_run_dir({str(self.log_dir)!r}, "
            f"{str(self.sync_dir)!r})"
        )

    def _final_sync(self, error: BaseException | None) -> None:
        assert self.mirror is not None and self.sync_dir is not None
        last: Exception | None = None
        delays = (0.0, *_FINAL_SYNC_RETRY_SECONDS)
        for attempt, delay in enumerate(delays, start=1):
            if delay > 0:
                time.sleep(delay)
            try:
                manifest = self._final_pass()
            except Exception as sync_error:
                last = sync_error
                print(
                    f"[train] mirroring {self.log_dir} to {self.sync_dir} "
                    f"failed (attempt {attempt} of {len(delays)}): "
                    f"{sync_error!r}"
                )
                continue
            print(
                f"[train] mirrored {manifest['file_count']} file(s) to "
                f"{self.sync_dir}, sealed by its {run_records.SYNC_MANIFEST_NAME}"
            )
            return
        message = (
            f"{self.log_dir} is complete, but mirroring it to sync_dir "
            f"{self.sync_dir} failed {len(delays)} times (last: "
            f"{last!r}), so the mirror does not verify. {self._resync_hint()}"
        )
        if error is not None:
            print(f"[train] {message}")
            return
        raise FinalMirrorError(
            message, local_dir=self.log_dir, sync_dir=self.sync_dir
        ) from last


class _MirrorRunDirCallback(BaseCallback):
    """Mirror the run directory to ``sync_dir`` at checkpoint cadence.

    Ordered after the checkpoint (and diagnosis) callbacks, so each pass
    carries the checkpoint just written. Never stops training; the
    lifecycle prints a failed pass and the next one retries.
    """

    def __init__(self, lifecycle: _RunLifecycle, save_freq: int) -> None:
        super().__init__()
        self.lifecycle = lifecycle
        self.save_freq = save_freq

    def _on_step(self) -> bool:
        if self.n_calls % self.save_freq == 0:
            self.lifecycle.checkpoint_sync(self.num_timesteps)
        return True


#: Every key ``train()`` reads from a ``performance_gate`` mapping.
#: ``run_config.py`` derives its TOML allowlist from this constant and
#: a drift test pins it to the gate callback's constructor signature --
#: the 0.24.0 ``stage_eval_budget`` pair was accepted here but rejected
#: by the loader for two releases because the two lists were maintained
#: by hand.
PERFORMANCE_GATE_KEYS = frozenset(
    {
        "stages",
        "metric_key",
        "threshold",
        "sustain_evals",
        "promotion_rule",
        "advance_update_pause_steps",
        "clear_replay_buffer_on_advance",
        "reset_entropy_on_advance",
        "entropy_reset_value",
        "stage_eval_budget",
        "stage_eval_budget_action",
    }
)


@dataclass(frozen=True, slots=True)
class WarmStartConfig:
    """Policy-only initialization from one prior run's saved policy.

    The source directory must contain the paired ``best_model.zip`` and
    ``best_vec_normalize.pkl`` artifacts (or the snapshot pair that
    ``snapshot_step`` names) plus that run's ``config.json``.
    The source and target must run the same algorithm (PPO or SAC). Only
    policy tensors and observation running statistics transfer -- for SAC
    that includes actor, critics, and critic targets via the policy
    state dict, plus the auto-tuned entropy temperature when both sides
    use auto entropy (a fresh ``"auto"`` restarts at ent_coef 1.0, which
    would churn a converged policy). The new run deliberately starts
    with fresh optimizer, reward-normalization, schedule, timestep,
    buffer, logger, and callback state.

    ``reset_observation_indices`` identifies deterministic observation fields
    whose semantics changed between fixed stages (notably newly active mask
    entries). Their carried mean is replaced with the target environment's
    seeded reset value and their variance with one, so the initial normalized
    value is zero instead of clipping against stale near-zero variance.

    ``transfer_log_ent_coef=False`` skips the SAC temperature hand-over so
    the target's own ``ent_coef`` init (e.g. ``auto_0.02``) stands -- the
    "temperature-skip" warm start the PaddleTennis campaign routed to
    (``paddle_tennis_postswing_targets_20260822.md`` section 6). The
    auto-vs-fixed mismatch still fails loudly either way. An on-policy
    run has no temperature on either side, so ``False`` there is
    refused rather than ignored: its exploration lives in
    ``policy.log_std``, which ``reset_log_std`` restarts.

    ``reset_log_std=True`` (on-policy only, PPO plan Step 9) refills the
    transferred ``policy.log_std`` with the target policy's own
    ``log_std_init`` after the weights load, so a stage starts from its
    configured exploration noise instead of the source's: the source's
    std is whatever its own entropy bonus drifted it to (under
    ``ent_coef`` 0.01 every humanoid action column's log std rose by
    0.04 to 0.18 within 26.6k steps, and masked dimensions feel only
    that term, so the drift accumulates stage over stage). Every other
    transferred tensor is untouched. The SAC family refuses it: its log
    std is a network output, not a parameter, and its exploration
    restart is ``transfer_log_ent_coef=False``.

    ``snapshot_step`` starts from the policy that the source run saved at
    that step under ``snapshots/`` (``TrainConfig.snapshot_evals``) instead
    of its best one, for example to start every arm of a comparison from the
    same trained policy.

    ``freeze_normalizer=True`` keeps the observation scaling at the source's
    statistics for the whole run. Without it the statistics keep moving with
    the new run's play, so the transferred policy sees changed inputs even
    where its weights stay the same. Every normalizer that the run evaluates
    with or saves has the source's statistics, and SAC's replayed
    observations use them too. Fields in ``reset_observation_indices`` keep
    the values they were reset to. The same SB3 switch would also stop the
    reward statistics, so a run that normalizes rewards (the PPO default) is
    refused. The choice is this run's own: in a later warm start from it, the
    statistics move again unless that run sets the option too.

    ``allow_legacy=True`` permits a historical run that predates checkpoint
    bindings. Use this only for a trusted source, ideally with artifact
    pins. It never overrides an invalid or interrupted save.

    ``expected_artifact_sha256`` pins source artifacts by content: a mapping
    from artifact name (``best_model.zip``, ``best_vec_normalize.pkl``,
    ``config.json``, or a snapshot's own file names) to the expected
    sha256 -- the full 64-char digest or a
    lowercase-hex prefix of at least 8 chars (the campaign docs record
    truncated digests). A mismatch aborts before any output is written,
    turning the pre-registration convention "re-pin the SHA" from a process
    step into an enforced one.
    """

    source_run_dir: str | Path
    reset_observation_indices: tuple[int, ...] = ()
    transfer_log_ent_coef: bool = True
    expected_artifact_sha256: Mapping[str, str] | None = None
    reset_log_std: bool = False
    allow_legacy: bool = False
    snapshot_step: int | None = None
    freeze_normalizer: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.source_run_dir, (str, os.PathLike)):
            raise TypeError("source_run_dir must be a path")
        if not str(self.source_run_dir).strip():
            raise ValueError("source_run_dir must not be empty")
        indices = tuple(self.reset_observation_indices)
        if any(
            isinstance(index, bool) or not isinstance(index, int) for index in indices
        ):
            raise TypeError("reset_observation_indices must contain integers")
        if any(index < 0 for index in indices):
            raise ValueError("reset_observation_indices must be non-negative")
        if len(set(indices)) != len(indices):
            raise ValueError("reset_observation_indices must be unique")
        object.__setattr__(self, "reset_observation_indices", tuple(sorted(indices)))
        if not isinstance(self.transfer_log_ent_coef, bool):
            raise TypeError("transfer_log_ent_coef must be a bool")
        if not isinstance(self.reset_log_std, bool):
            raise TypeError("reset_log_std must be a bool")
        if not isinstance(self.allow_legacy, bool):
            raise TypeError("allow_legacy must be a bool")
        if not isinstance(self.freeze_normalizer, bool):
            raise TypeError("freeze_normalizer must be a bool")
        if self.snapshot_step is not None and not _positive_int(self.snapshot_step):
            raise ValueError(
                f"snapshot_step must be a positive integer or None, got "
                f"{self.snapshot_step!r}"
            )
        if self.expected_artifact_sha256 is not None:
            if not isinstance(self.expected_artifact_sha256, Mapping):
                raise TypeError(
                    "expected_artifact_sha256 must be a mapping of "
                    "artifact name to sha256 (or None)"
                )
            allowed = warm_start_artifact_names(self.snapshot_step)
            pins: dict[str, str] = {}
            for name, value in self.expected_artifact_sha256.items():
                if name not in allowed:
                    raise ValueError(
                        f"expected_artifact_sha256 has an unknown artifact "
                        f"{name!r}; allowed: {', '.join(allowed)}"
                    )
                if (
                    not isinstance(value, str)
                    or not 8 <= len(value) <= 64
                    or any(c not in "0123456789abcdef" for c in value)
                ):
                    raise ValueError(
                        "expected_artifact_sha256 values must be lowercase "
                        "hex, 8 to 64 chars"
                    )
                pins[name] = value
            object.__setattr__(self, "expected_artifact_sha256", pins)


@dataclass(frozen=True, slots=True)
class _WarmStartArtifacts:
    source_run_dir: Path
    model_path: Path
    normalizer_path: Path
    config_path: Path
    source_config: dict[str, Any]
    source_hashes: dict[str, str]
    checkpoint_verified: bool
    source_run_id: str | None
    target_env_class: str
    target_curriculum: dict[str, Any] | None
    reset_observation_values: tuple[float, ...]
    # How the observation fingerprint check resolved: "verified",
    # "source_lacks_fingerprint" (a pre-fingerprint source config: the
    # shape check alone stands).
    observation_fingerprint: str = "verified"


class SelectiveVecNormalize(VecNormalize):
    """VecNormalize that leaves selected one-dimensional observations raw.

    Humanoid-tennis' semantic/discrete tail is already bounded and should not
    inherit stale running statistics across stages.  Exclusions are symmetric:
    ``normalize_obs`` restores raw values and ``unnormalize_obs`` restores the
    corresponding normalized inputs, so both methods remain inverses.

    The exclusion tuple is ordinary pickle state.  ``VecNormalize.save/load``
    therefore preserves this subclass and its exact normalization contract.
    """

    def __init__(
        self,
        venv: VecEnv,
        *,
        normalize_obs_excluded_indices: Sequence[int] = (),
        **kwargs: Any,
    ) -> None:
        self.normalize_obs_excluded_indices = _validate_observation_indices(
            normalize_obs_excluded_indices,
            name="normalize_obs_excluded_indices",
        )
        super().__init__(venv, **kwargs)
        if self.normalize_obs_excluded_indices:
            shape = self.observation_space.shape
            if shape is None or len(shape) != 1:
                raise ValueError(
                    "normalize_obs_excluded_indices require a one-dimensional "
                    "Box observation"
                )
            if self.normalize_obs_excluded_indices[-1] >= shape[0]:
                raise ValueError(
                    "normalize_obs_excluded_indices exceed the observation size"
                )

    def set_venv(self, venv: VecEnv) -> None:
        """Validate saved statistics before SB3 attaches a new environment."""
        check_task_identity(
            self.observation_space, venv.observation_space, label="normalizer"
        )
        super().set_venv(venv)

    def normalize_obs(self, obs: Any) -> Any:
        normalized = super().normalize_obs(obs)
        if not self.norm_obs or not self.normalize_obs_excluded_indices:
            return normalized
        if isinstance(normalized, dict):
            raise TypeError("selective normalization requires a Box observation")
        result = np.asarray(normalized).copy()
        raw = np.asarray(obs)
        result[..., self.normalize_obs_excluded_indices] = raw[
            ..., self.normalize_obs_excluded_indices
        ]
        return result

    def unnormalize_obs(self, obs: Any) -> Any:
        unnormalized = super().unnormalize_obs(obs)
        if not self.norm_obs or not self.normalize_obs_excluded_indices:
            return unnormalized
        if isinstance(unnormalized, dict):
            raise TypeError("selective normalization requires a Box observation")
        result = np.asarray(unnormalized).copy()
        normalized = np.asarray(obs)
        result[..., self.normalize_obs_excluded_indices] = normalized[
            ..., self.normalize_obs_excluded_indices
        ]
        return result


class DummyDtypeSubprocVecEnv(SubprocVecEnv):
    """``SubprocVecEnv`` that returns exactly what ``DummyVecEnv`` returns.

    ``DummyVecEnv`` writes every step into preallocated buffers: rewards
    into a float32 array, observations into arrays of the observation
    space's dtype. ``SubprocVecEnv`` stacks what the workers send back,
    so an env returning Python-float rewards yields float64 rewards
    there. Training does not round those away: ``VecNormalize`` updates
    its return statistics from the raw vector rewards, so a stock
    subprocess run drifts from the identical in-process run from its
    first step (measured on BallBalance, BallBounce, WallBall,
    PaddleTennis and humanoid Stage 0: the reward dtype differs at
    step 1). This class casts both through the same buffer assignment
    ``DummyVecEnv`` uses, so ``TrainConfig.vec_env`` changes where the
    envs step, never what training sees.
    """

    def __init__(
        self,
        env_fns: list[Callable[[], Any]],
        start_method: str | None = None,
    ) -> None:
        super().__init__(env_fns, start_method)
        self._obs_keys, self._obs_shapes, self._obs_dtypes = obs_space_info(
            self.observation_space
        )

    def _as_dummy_obs(self, obs: Any) -> Any:
        # The same buffers DummyVecEnv allocates, filled by the same
        # numpy assignment cast.
        buffers = OrderedDict(
            (
                key,
                np.zeros(
                    (self.num_envs, *tuple(self._obs_shapes[key])),
                    dtype=self._obs_dtypes[key],
                ),
            )
            for key in self._obs_keys
        )
        for key in self._obs_keys:
            buffers[key][...] = obs if key is None else obs[key]
        return dict_to_obs(self.observation_space, buffers)

    def reset(self) -> Any:
        return self._as_dummy_obs(super().reset())

    def step_wait(self) -> Any:
        obs, rewards, dones, infos = super().step_wait()
        return (
            self._as_dummy_obs(obs),
            np.asarray(rewards, dtype=np.float32),
            np.asarray(dones, dtype=bool),
            list(infos),
        )

    def close(self) -> None:
        safe_close_subproc_vec_env(self)


#: ``TrainConfig.vec_env`` values: the training workers' VecEnv.
VEC_ENV_KINDS = ("dummy", "subproc")

#: ``TrainConfig.min_policy_updates_before_stop``'s default, and the
#: only value an off-policy run may carry.
DEFAULT_MIN_POLICY_UPDATES_BEFORE_STOP = 20


@dataclass
class TrainConfig:
    """All knobs for a single training run.

    Attributes
    ----------
    env_fn:
        Zero-arg factory returning a fresh Gymnasium env. The helper runs
        ``check_env`` on the first instance it builds and replicates the
        factory across ``n_envs`` workers.
    eval_env_fn:
        Optional zero-arg factory used exclusively for evaluation, final
        scoring, and milestone videos. When omitted, ``env_fn`` is reused.
        Curriculum recipes should provide a factory with curriculum resets
        disabled so checkpoint selection always measures complete episodes
        from the canonical starting state.
    algo:
        A registered algorithm (``training.algos.ALGOS``, matched
        case-insensitively): ``"SAC"``, ``"DemoSAC"`` (SAC with optional
        demonstration injection; SAC family) or ``"PPO"`` (on-policy).
        The family decides what applies: an on-policy run is checked in
        whole rollouts before any output (``_validate_on_policy_config``),
        floors its early stops at ``min_policy_updates_before_stop``
        updates, changes curriculum stages and schedules only between
        rollouts, defaults reward normalization on with the model's
        gamma, and trains on the CPU unless a device is set. ``config.json``
        records the algorithm, its family, its implementation and the
        run's comparability key, and every loader reads that record
        (``algos.load_run_model``).
    total_timesteps:
        Total env steps to train for (summed across workers).
    log_dir:
        Directory for monitor logs, TensorBoard, evaluation results,
        videos, and the final/best model checkpoints.
    name_prefix:
        Filename prefix used by the video recording callback.
    n_envs:
        Number of parallel training workers.
    seed:
        Master RNG seed. When set it is forwarded to the SB3 algorithm
        (seeding policy init, action sampling, and the training env) and
        used to derive distinct, deterministic seeds for the eval,
        info-eval, and video-recording envs, making a run reproducible
        end-to-end. Leave ``None`` (default) for nondeterministic runs.
        Set this field directly. A seed in ``model_kwargs`` is rejected.
    eval_freq:
        Run ``EvalCallback`` every ``eval_freq`` *environment* steps
        (summed across workers). The helper converts this to SB3's
        per-vec-step ``n_calls`` semantics by dividing by ``n_envs``,
        so the cadence is independent of how many workers are used.
    checkpoint_freq:
        Save a full ``CheckpointCallback`` snapshot every
        ``checkpoint_freq`` environment steps. Same n_envs-independent
        semantics as ``eval_freq``. Set ``<= 0`` to skip checkpointing.
    checkpoint_diagnosis:
        Run the PaddleTennis behavioral-diagnosis instrument
        (``training.paddle_diagnosis``) against the live model at
        every checkpoint save, writing per-checkpoint reports plus a
        cached oracle reference row to ``reports/diagnosis/``. ``None``
        disables. Mapping keys: ``episodes`` (default 30) and
        ``seed_start`` (default 5200, the diagnosis calibration
        block). Requires ``checkpoint_freq > 0``; the callback is
        exception-isolated and disables itself on failure.
    video_freq:
        Record a rollout video every ``video_freq`` environment steps.
        Same n_envs-independent semantics. Set ``<= 0`` to skip videos
        (or use ``record_video=False``).
    n_eval_episodes:
        Episodes per ``EvalCallback`` evaluation.
    early_stop_patience:
        When set to N, stop training after N consecutive evaluations
        without a new best. "Best" follows the same metric as model
        selection: the headline task metric when ``headline_key`` is
        set (see below), otherwise mean eval reward via SB3's
        ``StopTrainingOnNoModelImprovement``. The same count is used
        as the warm-up (``min_evals``) and warm-up evaluations never
        count against the patience, so a run gets at least 2N
        evaluations before it can stop. When ``env_attr_schedules``
        are configured, the warm-up is extended to cover the longest
        schedule so the run always trains for a full patience window
        at the final scheduled distribution (run 20260714_211111's
        schedule endpoint coincided exactly with its earliest
        reachable stop, guaranteeing zero time at the target
        distribution). An on-policy run also floors the warm-up at
        ``min_policy_updates_before_stop`` policy updates (see there).
        ``None`` (default) trains for the full budget. A patience (or
        degenerate guard) whose earliest stop lies past the budget's last
        evaluation is warned about before any output and recorded
        (:func:`early_stop_reachability`); a stop that fires once the
        run has trained its whole budget (``num_timesteps >=
        total_timesteps``: at the final evaluation of a budget that is a
        multiple of ``eval_freq``, say) records the run as
        ``completed``, and one that leaves steps untrained (the final
        scheduled evaluation of any other budget) as ``early_stop``.
        Motivation: the first real WallBall run kept training for 10+
        GPU-hours after its best checkpoint while the policy
        collapsed; run 20260712_190054 then spent 525k steps
        confirming a reward plateau of a degenerate policy -- both the
        selection and the stop must watch the metric that matters.
    video_length:
        Max steps per recorded rollout from ``VideoRecordCallback``.
    record_video:
        Whether to attach the video recording callback.
    normalize_obs:
        When ``True`` (default), wrap envs in ``VecNormalize`` with a
        running observation mean/std so the policy sees inputs on a
        consistent scale. Stats are saved to
        ``LOG_DIR/model/vec_normalize.pkl`` and alongside each
        ``CheckpointCallback`` snapshot.
    normalize_reward:
        Tri-state. ``True`` / ``False`` force VecNormalize's return
        normalization on/off. ``None`` (default) picks the per-algo
        default: on for PPO (stabilizes value-function learning), off
        for SAC (interacts poorly with auto-tuned entropy temperature).
        An on-policy run that normalizes rewards discounts the
        normalizer's running return with the model's own ``gamma``
        (SB3's ``VecNormalize`` otherwise uses 0.99 whatever the model
        discounts at, PPO plan Step 7); every other run keeps
        VecNormalize's default. ``config.json``'s ``resolved_training``
        block records the resolved choice and the normalizer's gamma.
    clip_obs / clip_reward:
        Forwarded to ``VecNormalize``. Defaults match SB3 (10.0 each).
    normalize_obs_excluded_indices:
        Indices in a one-dimensional observation that remain raw while all
        other coordinates use VecNormalize. The same exclusion tuple must be
        used by a source and target warm-start run.
    policy:
        SB3 policy name, usually ``"MlpPolicy"``.
    model_kwargs:
        Extra kwargs forwarded to the SB3 algorithm constructor.
    warm_start:
        Optional policy-only initialization from a prior run directory of
        the same algorithm (PPO or SAC). The canonical best checkpoint, or
        the snapshot that ``snapshot_step`` names, and its matching
        VecNormalize statistics are validated and their
        policy/observation state is transferred into a fresh target
        model (for SAC, also the auto-tuned entropy temperature). This
        is intentionally not a training resume: optimizers, buffers,
        timesteps, and callback state start fresh. An off-policy
        continuation typically raises ``learning_starts`` so the fresh
        replay buffer refills before the first update -- but note WHO
        acts during that refill: SB3 samples *uniform-random* actions
        for the first ``learning_starts`` steps unless ``use_sde`` and
        ``use_sde_at_warmup`` are both on. So for an SAC-family warm
        start with ``use_sde=True`` and ``learning_starts > 0``,
        ``train()`` defaults ``use_sde_at_warmup=True`` (unless
        ``model_kwargs`` sets it), and the transferred policy -- with
        its gSDE exploration noise -- collects the refill; without
        gSDE the refill stays uniform-random and ``train()`` says so.
        The effective choice is recorded in ``config.json``
        (``initialization.warmup``). The source run's observation
        fingerprint (``env.observation_names_sha256``) must match the
        target env's ``observation_names`` when both exist.
    csv_header / info_row_fn:
        Passed through to ``VideoRecordCallback`` so envs can log their
        custom info rows.
    info_dict_eval:
        When ``True`` (default), attaches an ``InfoDictEvalCallback`` that
        logs per-episode aggregates of every scalar ``info`` key from
        eval rollouts to TensorBoard. Set ``False`` to skip this pass
        (e.g. for envs that emit no interesting ``info`` scalars).
    info_eval_keys / info_eval_terminal_keys:
        Optional compact evaluation schema. ``info_eval_keys`` limits
        per-step aggregation to an allowlist; ``None`` keeps the historical
        all-scalars behaviour. ``info_eval_terminal_keys`` records selected
        terminal values only, such as mutually exclusive fault flags.
    info_eval_distribution_keys:
        Terminal counters for which the evaluator reports episode
        min/median/90th-percentile/max values.
    info_eval_survival_thresholds:
        Mapping from terminal counters to positive integer thresholds. The
        info evaluator reports the fraction of episodes reaching every
        threshold as ``<key>_ep_ge_<threshold>_rate``.
    success_key / success_threshold:
        Forwarded to ``InfoDictEvalCallback``. When ``success_key`` is
        set, the fraction of eval episodes whose terminal
        ``info[success_key]`` >= ``success_threshold`` is logged as
        ``eval_info/success_rate`` -- the real task metric for sparse
        objectives (e.g. ``"bounce_count"`` for WallBall).
    headline_key:
        Info counter treated as the run's headline task metric. The
        stage summary surfaces ``<headline_key>_ep_mean`` (the
        mean-over-eval-episodes terminal value logged by
        ``InfoDictEvalCallback``) next to the reward lines, and
        ``plot_eval_info`` puts its panel first. Use this when eval
        reward is a poor progress measure -- WallBall's reward is
        dominated by tracking shaping, and its success_rate saturates
        as soon as every episode completes one exchange, so runs are
        compared on ``bounce_count_ep_mean`` (rally exchanges per
        episode) instead.

        When set (and ``info_dict_eval`` is on), the headline metric
        also *owns model selection and early stopping*:
        ``best_model.zip`` / ``best_vec_normalize.pkl`` are saved by
        ``InfoDictEvalCallback`` on a new best
        ``(<headline_key>_ep_mean, success_rate,
        episode_reward_mean)`` lexicographic score (reward is only the
        final tie-break), a ``best_model_meta.json`` records which
        step won and why, and ``early_stop_patience`` counts
        evaluations without improvement of that score. Run
        20260712_190054 is the cautionary tale: reward-based selection
        crowned a catch-and-stall policy with zero completed rallies
        as ``best_model.zip`` while ``bounce_count_ep_mean`` sat at 0.
        The info-dict evaluator then runs the full
        ``n_eval_episodes`` (not the /4 reporting sample) so
        selection isn't keyed to a noisy 7-episode estimate.
    verbose:
        SB3 ``verbose`` level for the algorithm; when non-zero, the
        per-rollout training table is also streamed to stdout (useful on
        long Colab runs). Independent of the CSV/TensorBoard logging that
        is always on.
    eval_verbose:
        Verbosity for the info-dict evaluation streams only, so a run
        can print one progress line per *evaluation* without SB3's
        per-rollout table. ``None`` (default) follows ``verbose``.
        Motivation: headline selection retired the reward
        ``EvalCallback``, and with it the only periodic progress a run
        printed; SB3's own table is not a substitute because SAC logs
        it every ``log_interval`` (4) episodes -- thousands of tables
        over a multi-million-step run. Set ``eval_verbose=1`` with
        ``verbose=0`` for a heartbeat at ``eval_freq`` cadence.
    phase_key / phase_labels:
        Forwarded to ``InfoDictEvalCallback`` so envs with a state
        machine get per-phase time-fraction logs.
    extra_callbacks:
        Additional callbacks to run alongside eval / video recording.
    env_attr_schedules:
        Declarative linear schedules for numeric attributes on every training
        environment. Each mapping is forwarded to
        ``LinearEnvAttrScheduleCallback`` and is driven by SB3's global
        timestep count. Evaluation environments are never modified. An
        on-policy run moves the value only at rollout starts, so no
        rollout (and no GAE estimate) mixes two settings.
    best_metric_keys:
        Optional override of the lexicographic selection score used when
        ``headline_key`` owns model selection. ``None`` (default) keeps
        the historical ``(<headline_key>_ep_mean, success_rate,
        episode_reward_mean)`` composition. WallBall runs
        20260714_050506/211111 showed why a recipe may want to drop the
        reward tie-break: eval reward there was ~88% tracking shaping
        in one run and pure penalty float-noise in the other, and the
        noise crowned a best model.
    best_metric_min_delta:
        Minimum per-key improvement for the selection score (see
        ``InfoDictEvalCallback.best_metric_min_delta``). The default
        ``0.0`` keeps the historical strict-``>`` semantics, which is
        right for selection keys that include a continuous reward
        tie-break. Recipes whose keys are all episode means/rates over
        ``n`` episodes should set roughly half that granularity
        (``0.5 / n``) so a real one-episode change registers while
        float noise (run 20260714_211111's 1e-8 reward "improvement")
        cannot crown a best model or reset the early-stop patience.
        A mapping sets one delta per selection key (keys must be a
        subset of the resolved selection keys; missing keys mean
        ``0.0``) for key sets of different scale; it requires headline
        selection, since without it there are no selection keys.
    degenerate_flat_keys:
        Selection keys that must be flat for the degenerate-signal stop
        (see ``InfoDictEvalCallback.degenerate_flat_keys``). ``None``
        (default) keeps the historical "every selection key flat";
        otherwise a non-empty subset of the resolved selection keys --
        e.g. leaving out a wandering ``episode_reward_mean``.
    eval_seed / eval_reset_options:
        Paired evaluation (see ``InfoDictEvalCallback.eval_seed``):
        every evaluation of the matched info-dict stream replays the
        same per-episode reset seeds (``eval_seed + i``; the
        ``confirm_best`` batch ``eval_seed + 100_000 + i``) and, when
        given, cycles ``eval_reset_options`` (e.g.
        ``({"serve_side": "a"}, {"serve_side": "b"})``). The
        ``final_info_eval`` stream stays fresh-random (unpaired) even
        then: it is the unbiased final-config estimate, not a
        comparison (docs/DECISIONS.md, "Unpaired evaluation is the root
        of the gate noise"). Before any output is written, ``train()``
        resets a throwaway evaluation env once per distinct options
        mapping (with the resolved eval seed), so an option the env's
        ``reset`` rejects fails the launch rather than the first
        evaluation; an env whose ``reset`` ignores options accepts
        any. Pairing is opt-in: an explicit
        ``eval_seed`` always pairs, and ``eval_seed=None`` (default)
        derives ``seed + EVAL_SEED_OFFSET`` only for a seeded run that
        sets ``eval_reset_options`` (the options are applied by the
        paired resets alone, so setting them asks for pairing). Every
        other run keeps the legacy unpaired stream, whose unseeded
        auto-resets alternate an env's serve side; a seeded reset
        restarts that alternation, so a paired run of an alternating
        env needs the options to cover both sides. Setting
        ``eval_reset_options=None`` (TOML ``"none"``) therefore opts a
        recipe out of derived pairing. The reward ``EvalCallback`` and
        the closing evaluation stay unpaired. The resolved seed is
        recorded in ``config.json`` (``seed_plan.streams``).
    monitor_info_keywords:
        Scalar ``info`` keys the training workers' SB3 ``Monitor``
        appends as extra columns of every ``*.monitor.csv`` row, read
        from each episode's final step (e.g. episode-cumulative
        counters). Every key must be a scalar the training env emits;
        ``train()`` probes the env and refuses others before any output
        is written (``Monitor`` would raise ``KeyError`` at the first
        episode end otherwise). Default ``()`` keeps the plain
        ``r,l,t`` rows.
    reuse_log_dir:
        ``log_dir`` holding a previous attempt's evaluation rows
        (``metrics/eval_info*.csv``) is refused by default: those CSVs
        append, so a second attempt used to mix its rows into the
        first's, and the stage summary joined the two by timestep;
        the best-model triple and checkpoints of the earlier attempt
        would also sit beside the new ``config.json``. A previous
        attempt's ``run_record.json`` is refused the same way (every
        attempt writes one first, so an attempt that died before its
        first evaluation is caught too). ``True`` opts in to reusing the
        directory: every run-layout artifact the previous attempt left
        but ``config.json`` is rotated aside with a loud message
        (``metrics/eval_info.attempt_<UTC time>.csv``,
        ``metrics/monitor.attempt_<UTC time>``,
        ``model/best_model.attempt_<UTC time>.zip``, ...), so the new
        attempt's run record, manifest and summary describe it alone.
        The monitor and TensorBoard directories move whole (SB3's
        ``Monitor`` only overwrites the CSVs of this attempt's workers,
        and TensorBoard reads every event file in its folder, so both
        were read back into the new attempt's curves), and the model
        files move too (an attempt that crashed before its first
        evaluation recorded the previous attempt's selection as its
        own). ``config.json`` is overwritten as this attempt starts.
    confirm_best_eval:
        When ``True``, a candidate best must also win an independent
        second eval batch before ``best_model.zip`` is overwritten
        (see ``InfoDictEvalCallback.confirm_best``). Default ``False``.
    performance_gate:
        Optional performance-gated curriculum, a mapping with keys
        ``stages`` (ordered sequence of {env attribute: value} dicts),
        ``metric_key``, ``threshold``, and ``sustain_evals``, forwarded
        to ``PerformanceGatedEnvStagesCallback``. Stage 0 is applied at
        training start to the training env AND the info-eval env (so
        selection/guard metrics stay matched to the training stage); the
        ladder advances one stage each time the metric holds the
        threshold for the sustained number of consecutive evaluations.
        Requires ``info_dict_eval``. The evaluator must produce the
        promotion key. The gate and schedules can change only settings
        the env supports live. For example, PaddleTennis needs a new
        instance to change ``volley_rule``. Unlike ``env_attr_schedules`` this
        is earned progression, not a timestep clock. An on-policy run
        applies an earned advance at the end of the rollout its
        evaluation landed in, never inside one.
    ladder_certification:
        Optional startup certification for the ``performance_gate``
        ladder (wall-ball recipes only), a mapping with keys
        ``oracle_probes`` (required, one ``{"run_up": x}``,
        ``{"charge_gap": y}``, or ``{"lead_charge": z}`` per stage)
        plus optional ``episodes``,
        ``seed_start``, ``max_episode_steps``, and ``enforce``. Before
        any training env is vectorized, every gate stage is applied to
        a fresh ``env_fn()`` instance and swept with the scripted
        reference cells; the verdict lands in
        ``reports/ladder_certification.json`` and is printed. Advisory
        by default: run ``20260727_233859`` trained 17 hours on a
        ladder whose standalone sweep tool still encoded the previous
        geometry, so certification is derived from the live gate spec
        instead of a second stage table — but the stock probes are
        index-calibrated, so failures warn rather than abort unless
        ``enforce`` is set. Requires ``performance_gate`` with stages.
    final_eval_episodes:
        Episode count for the ``final_info_eval`` stream. ``None``
        (default) resolves to the full ``n_eval_episodes`` when the reward
        evaluator was merged into this stream, and to the historical
        ``n_eval_episodes // 2`` reporting sample when both streams still
        run.

        The full count is the right default for a merged stream because
        it is then the *only* stream scoring the campaign's goal task
        during training. At run 20260721_004722's per-episode spread the
        old 5-episode reward stream had a standard error of ~0.8-1.1
        bounces -- it could not resolve the transfer curve
        (0.30 -> 0.98 -> 1.76) that the depth campaign exists to buy.
        Set this explicitly to trade that resolution back for wall clock.
    final_info_eval:
        When ``True``, attach a second ``InfoDictEvalCallback`` running
        on the *unmodified* evaluation env (the recipe's
        ``eval_env_overrides`` configuration -- for a curriculum, the
        final stage) under the ``eval_info_final`` prefix and
        ``eval_info_final.csv``. With a performance gate active, the
        matched stream drives selection while this stream is the honest
        final-task progress metric; the gap between them is the
        transfer deficit, visible per evaluation instead of
        post-mortem. Requires ``info_dict_eval``. The stream is never
        paired: every evaluation draws fresh episodes, so it stays an
        unbiased estimate of final-config performance whatever
        ``eval_seed`` / ``eval_reset_options`` say.
    early_stop_degenerate_evals / degenerate_guard_keys /
    degenerate_min_evals:
        Enable ``InfoDictEvalCallback``'s degenerate-signal stop: end
        the run once ``early_stop_degenerate_evals`` consecutive
        evaluations produce a flat selection score (within
        ``best_metric_min_delta``) while every
        ``degenerate_guard_keys`` metric is exactly zero. Kills runs
        whose eval signal is provably dead (zero task competence, flat
        score) within a handful of evaluations instead of a full
        patience window. ``degenerate_min_evals`` warms the guard up;
        when ``None`` (default) and ``env_attr_schedules`` exist, it
        is derived to cover the longest schedule's hold phase, where a
        dead full-difficulty eval is still expected by design. An
        on-policy run floors it at ``min_policy_updates_before_stop``
        policy updates either way.
        Defaults (0 / empty) disable the guard.
    require_device:
        Opt-in device assertion. ``"cuda"`` makes ``train()`` fail in
        milliseconds -- before any env is built or artifact written --
        when ``torch.cuda.is_available()`` is false, or when
        ``model_kwargs["device"]`` names a non-CUDA device, and checks
        the constructed model actually landed on CUDA. ``None``
        (default) keeps SB3's ``device="auto"``, which silently resolves
        to CPU: runs ``20260828_114038`` and ``20260828_114815`` were
        shape-conformant launches on a CPU-only runtime (a ``+cpu``
        torch build passes the ``nvidia-smi`` check ``setup_colab``
        makes) that could not finish in wall-clock. One exception
        (PPO plan Step 8): an on-policy run with SB3's MLP
        actor-critic policy and no ``model_kwargs["device"]`` trains
        on the CPU, where SB3 itself says it belongs (its MLP updates
        are too small to use a GPU, so ``"auto"`` on a GPU runtime only
        adds transfers). ``config.json``'s ``resolved_training`` block
        records the device asked for and why.
    min_policy_updates_before_stop:
        On-policy runs only (PPO plan Step 6). An on-policy model
        updates once per rollout of ``n_steps * n_envs`` env steps, so
        an early stop sized in evaluations can fire after almost no
        updates: WallBall's degenerate stop at 5 evaluations of 25k fired
        after 0 to 7 updates at 8 workers x 2,048 steps, and a quick
        test could stop "completed" with none. ``train()`` floors the
        early-stop warm-up (``early_stop_patience``'s ``min_evals``) and
        ``degenerate_min_evals`` at
        ``ceil(K * n_steps * n_envs / eval_freq)`` evaluations for
        ``K = min_policy_updates_before_stop``, so no early stop can fire
        before the policy has had K updates (whole-rollout cadences
        make evaluation ``e`` see ``e * rollouts_per_eval - 1``). A
        performance gate's ``stage_eval_budget`` stop has no warm-up to
        floor, so the pre-flight refuses a budget at or below that many
        evaluations instead. ``0`` disables the floor. Off-policy runs
        update every step and must leave the default (20); any other
        value is refused.
    vec_env:
        The training workers' VecEnv: ``"dummy"`` (default; every worker
        steps in this process) or ``"subproc"`` (one process per worker,
        :class:`DummyDtypeSubprocVecEnv`), which scales env collection
        with cores -- collection, not the update, bounds CPU training
        (632-832 steps/s measured on 4 shared cores). Both return
        identical arrays for the same seeds, so a run trains the same
        either way. Evaluation, video and diagnosis envs stay
        single-worker and in-process. The factory is pickled to the
        workers (cloudpickle), and ``check_env`` runs on a throwaway
        instance in this process instead of on worker 0. A plain script
        that calls ``train()`` with ``"subproc"`` must do so under
        ``if __name__ == "__main__":``: SB3 starts the workers with
        ``forkserver`` (``spawn`` where that is unavailable), which
        re-imports the main module, and an unguarded script fails in
        the VecEnv constructor (``EOFError``) after ``config.json`` is
        written. Notebooks need no guard.
    sync_dir:
        Opt-in local-then-sync (``experiments.sync``). ``None``
        (default) keeps every artifact where ``log_dir`` puts it. Set to
        a directory (a Google Drive folder on Colab) and ``train()``
        still writes everything under ``log_dir`` -- point that at local
        disk -- but mirrors the run directory to it (``~`` expanded and
        resolved once, before any output, so a later change of working
        directory cannot move the mirror) at every checkpoint
        (``checkpoint_freq``) and once more at the end, after the local
        ``sync_manifest.json``. The mirror's own manifest is written
        last, only after every copied file re-hashes correctly, so a
        mirror cut short (a disconnected runtime, a Drive error) never
        verifies as complete. It must be absent or empty at launch,
        outside ``log_dir``, with an existing parent (checked before any
        output). A failed checkpoint pass is printed and training
        continues; a final mirror that still fails after three attempts
        raises once the local run directory is complete (a run that is
        already failing keeps its own exception, and the mirror failure
        is printed).
    action_noise_floor:
        On-policy runs only. Keep each action's real noise (its standard
        deviation, in action units) at or above this value
        (:class:`~courtside_dynamics.callbacks.ActionNoiseFloorCallback`)
        and log it as ``train/action_std``. ``0`` only logs. ``None``
        (default) does neither. With ``use_sde`` SB3's own ``train/std``
        is several times smaller than the real noise.
    action_bound_cost:
        On-policy runs only. Add this weight times the policy's squared
        distance beyond 1.1 times the action limits to its loss
        (:class:`~courtside_dynamics.callbacks.ActionBoundCostCallback`),
        and log that cost as ``train/action_bound_cost``. ``0`` only
        logs. ``None`` (default) does neither. SB3's ``train/loss`` leaves
        the cost out.
    action_bound_ramp_steps:
        Raise that weight in a straight line from 0 over this many steps
        (default 0: full weight from the start). For runs that continue a
        policy trained without the cost, which the full weight can
        overwrite in its first update.
    snapshot_evals:
        Save the policy and its ``VecNormalize`` statistics at every
        evaluation (``eval_freq``) under ``snapshots/``
        (``experiments.snapshots``): ``snapshot_<N>_steps.zip`` and
        ``snapshot_vecnormalize_<N>_steps.pkl``, the format
        ``best_model.zip`` / ``best_vec_normalize.pkl`` use (no replay
        buffer), each pair bound by sha256 in ``snapshots/index.json``
        and written atomically. Saved before that step's evaluations
        run, so a snapshot is exactly the policy (and normalizer) the
        in-loop evaluators score at that step; the offline harness
        (``python -m courtside_dynamics.experiments.rescore``) re-scores
        them under any evaluation protocol. Saving reads the model and
        consumes no RNG, so training is unchanged. A PaddleTennis SAC
        snapshot is about 3.5 MB (the zip carries the critics, their
        targets and the optimizer states besides the policy), so about
        140 MB per 1M steps at the recipe's 25k cadence. A snapshot that
        fails on a disk error is printed and listed in the index's
        ``failures``, and training continues. Default off; the
        PaddleTennis recipe turns it on.
    eval_n_envs:
        Number of parallel evaluation workers for the info-dict
        evaluators. ``None`` (default) follows ``vec_env``: when
        ``vec_env == "subproc"`` and ``n_envs > 1``, paired evaluations
        automatically run across ``min(n_envs, n_eval_episodes)``
        subprocess workers (:class:`SubprocEvalVecEnv`), reproducing
        single-worker paired metrics bit for bit while scaling MuJoCo
        stepping with CPU cores; unpaired evaluations and
        ``vec_env == "dummy"`` stay single-worker (:class:`DummyEvalVecEnv`).
        Set ``1`` to force single-worker in-process evaluation even under
        ``vec_env == "subproc"``. Larger values request subprocess workers
        for paired streams only, capped at the stream's episode count.
        Unpaired streams, including ``final_info_eval``, always use one
        worker so a single reset RNG determines the episode sequence.

    Every run directory also carries ``run_record.json`` (written right
    after ``config.json`` with status ``"running"`` and rewritten on every
    terminal path: completed, early stop, interrupted, crashed) and,
    written last, ``sync_manifest.json`` (``experiments.records``); a run
    directory without a manifest that verifies is incomplete
    (``python -m courtside_dynamics.experiments.verify <run_dir>``).
    """

    env_fn: Callable
    algo: str = "SAC"
    total_timesteps: int = 1_000_000
    log_dir: str = "./logs/run"
    name_prefix: str = "rl_model"
    n_envs: int = 4
    seed: int | None = None
    eval_freq: int = 25_000
    checkpoint_freq: int = 250_000
    video_freq: int = 250_000
    n_eval_episodes: int = 30
    early_stop_patience: int | None = None
    video_length: int = 10_000
    record_video: bool = True
    normalize_obs: bool = True
    normalize_reward: bool | None = None
    clip_obs: float = 10.0
    clip_reward: float = 10.0
    normalize_obs_excluded_indices: tuple[int, ...] = ()
    policy: str = "MlpPolicy"
    verbose: int = 0
    eval_verbose: int | None = None
    model_kwargs: dict = field(default_factory=dict)
    warm_start: WarmStartConfig | None = None
    csv_header: Sequence[str] | None = None
    info_row_fn: InfoRowFn | None = None
    info_dict_eval: bool = True
    info_eval_keys: Sequence[str] | None = None
    info_eval_terminal_keys: Sequence[str] = field(default_factory=tuple)
    info_eval_distribution_keys: Sequence[str] = field(default_factory=tuple)
    success_key: str | None = None
    success_threshold: float = 1.0
    headline_key: str | None = None
    phase_key: str | None = None
    phase_labels: dict[int, str] | None = None
    extra_callbacks: Iterable[BaseCallback] = field(default_factory=tuple)
    # New fields stay after the original public dataclass fields so existing
    # positional TrainConfig construction keeps its historical meaning.
    eval_env_fn: Callable | None = None
    recipe_name: str | None = None
    info_eval_survival_thresholds: Mapping[str, Sequence[int]] = field(
        default_factory=dict
    )
    env_attr_schedules: Sequence[Mapping[str, Any]] = field(
        default_factory=tuple
    )
    best_metric_keys: Sequence[str] | None = None
    best_metric_min_delta: float | Mapping[str, float] = 0.0
    confirm_best_eval: bool = False
    early_stop_degenerate_evals: int = 0
    degenerate_guard_keys: Sequence[str] = field(default_factory=tuple)
    degenerate_min_evals: int | None = None
    performance_gate: Mapping[str, Any] | None = None
    ladder_certification: Mapping[str, Any] | None = None
    # Behavioral diagnosis at checkpoint cadence (PaddleTennis: the
    # exchange/positioning instrument). None disables; a mapping with
    # optional keys {"episodes", "seed_start"} enables it alongside
    # CheckpointCallback (requires checkpoint_freq > 0).
    checkpoint_diagnosis: Mapping[str, Any] | None = None
    final_info_eval: bool = False
    final_eval_episodes: int | None = None
    # Parsed TOML run-configuration file (courtside_dynamics.run_config
    # .RunFileConfig), attached by build_train_config(config_file=...)
    # so artifacts can record its provenance and copy it into the run
    # directory. ``Any`` to keep this module free of a run_config import.
    run_config_file: Any = None
    require_device: str | None = None
    degenerate_flat_keys: Sequence[str] | None = None
    eval_seed: int | None = None
    eval_reset_options: Sequence[Mapping[str, Any]] | None = None
    monitor_info_keywords: Sequence[str] = field(default_factory=tuple)
    reuse_log_dir: bool = False
    min_policy_updates_before_stop: int = DEFAULT_MIN_POLICY_UPDATES_BEFORE_STOP
    vec_env: str = "dummy"
    sync_dir: str | os.PathLike[str] | None = None
    snapshot_evals: bool = False
    eval_n_envs: int | None = None
    action_noise_floor: float | None = None
    action_bound_cost: float | None = None
    action_bound_ramp_steps: int = 0


#: Offset of the derived paired-evaluation seed block from ``cfg.seed``
#: (``TrainConfig.eval_seed=None`` with a seeded run that sets
#: ``eval_reset_options``): far past the training workers
#: (``seed + i``) and the helper envs (``seed + n_envs + k``), and past
#: every ``SEED + k * 10_000`` stage/leg seed the notebooks derive and
#: every held-out audit block (the WallBall long-horizon audit's
#: 10,000-10,049 and 20,000-20,199, the ladder certification's 30,000+,
#: the probe ledger's 3,000-9,299). At 10_000 a seed-0 run's selection
#: batch replayed the long-horizon audit's "held-out" seeds and a leg's
#: block coincided with the next leg's training seeds.
EVAL_SEED_OFFSET = 1_000_000


def resolve_eval_seed(cfg: TrainConfig) -> int | None:
    """The paired-evaluation seed ``train()`` uses, or None (unpaired).

    An explicit ``cfg.eval_seed`` wins. Otherwise pairing is opt-in
    through ``cfg.eval_reset_options``: a seeded run that sets them
    derives ``cfg.seed + EVAL_SEED_OFFSET``, and every other run --
    unseeded, or seeded without options -- keeps the legacy unpaired
    stream. Deriving for every seeded run silently changed the
    evaluation protocol of recipes that never asked for it: a seeded
    reset restarts an alternating env's serve schedule, so every
    paired episode of the humanoid curricula served from side A (the
    learned returner was always B), and the WallBall selection batch
    replayed its long-horizon audit's held-out seeds.
    """
    if cfg.eval_seed is not None:
        return int(cfg.eval_seed)
    if cfg.seed is None or cfg.eval_reset_options is None:
        return None
    return int(cfg.seed) + EVAL_SEED_OFFSET


def _merges_reward_eval_into_final(cfg: TrainConfig) -> bool:
    """Whether the reward ``EvalCallback`` is retired into ``final_info_eval``.

    Under headline selection the reward stream is reporting-only and
    rolls the same distribution as the final-config info-eval stream,
    which already collects per-episode returns -- so the duplicate pass
    is dropped and that stream owns ``evaluations.npz``.
    """
    return bool(cfg.info_dict_eval and cfg.headline_key and cfg.final_info_eval)


def _retires_reward_eval(cfg: TrainConfig) -> bool:
    """Whether SB3's reward ``EvalCallback`` is retired under headline selection.

    Under headline selection (``info_dict_eval`` + ``headline_key``),
    ``EvalCallback`` owns neither best-model selection nor early stopping:
    it ran solely to write ``evaluations.npz`` and mirror
    ``eval/mean_reward`` / ``eval/mean_ep_length``. Since
    ``InfoDictEvalCallback`` already collects per-episode returns and
    lengths on the evaluation batch, ``EvalCallback`` is retired and
    ``evaluations.npz`` is owned by ``final_info_eval`` when enabled,
    otherwise by ``info_eval`` itself.
    """
    return bool(cfg.info_dict_eval and cfg.headline_key)


def _resolved_eval_n_envs(
    cfg: TrainConfig, *, paired: bool, n_episodes: int
) -> int:
    """Effective worker count for an info-dict evaluation stream.

    Only paired streams have a worker-independent episode schedule.
    Their default follows the training subprocess count, with an optional
    explicit override. Each worker needs at least one episode.
    """
    if not paired:
        return 1
    if cfg.eval_n_envs is not None:
        return max(1, min(cfg.eval_n_envs, n_episodes))
    if cfg.vec_env == "subproc" and cfg.n_envs > 1:
        return max(1, min(cfg.n_envs, n_episodes))
    return 1


def evaluation_stream_seeding(cfg: TrainConfig) -> dict[str, int | None]:
    """Every evaluation stream ``train()`` wires for ``cfg``, and its seeding.

    Maps each stream that runs to the first reset seed of its paired
    block (episode ``i`` of every evaluation resets with ``start + i``),
    or to ``None`` for an unpaired, fresh-random stream. A stream the
    configuration does not wire is absent:

    ``eval_info``
        The info-dict evaluator (``info_dict_eval``): it selects the
        best model under headline selection and only reports otherwise.
    ``eval_info_confirmation``
        Its ``confirm_best`` batch, wired only under headline selection
        with ``confirm_best_eval``.
    ``eval_info_final``
        The ``final_info_eval`` stream, never paired.
    ``reward_eval``
        SB3's reward ``EvalCallback``, unpaired; retired under headline
        selection (owned by ``eval_info_final`` when enabled, otherwise
        by ``eval_info``).
    ``closing_eval``
        The end-of-training ``evaluate_policy`` pass, unpaired.

    The plan records this map directly in ``config.json``.
    """
    eval_seed = resolve_eval_seed(cfg)
    headline_selection = bool(cfg.info_dict_eval and cfg.headline_key)
    streams: dict[str, int | None] = {}
    if cfg.info_dict_eval:
        streams["eval_info"] = eval_seed
        if headline_selection and cfg.confirm_best_eval:
            streams["eval_info_confirmation"] = (
                None if eval_seed is None else eval_seed + CONFIRMATION_SEED_OFFSET
            )
        if cfg.final_info_eval:
            streams["eval_info_final"] = None
    if not _retires_reward_eval(cfg):
        streams["reward_eval"] = None
    streams["closing_eval"] = None
    return streams


def _offset_seed(seed: int | None, offset: int) -> int | None:
    """Derive a distinct child seed, or ``None`` when seeding is disabled.

    Each helper env (eval, info-eval, video) gets its own offset so they
    don't all replay the identical stream the training env saw, while the
    whole run still reproduces exactly from a single master ``seed``.

    Callers must keep helper offsets *past the training-worker block*:
    ``make_vec_env(seed=s, n_envs=n)`` seeds worker ``i`` with ``s + i``,
    so any offset below ``n_envs`` would hand a helper env the exact seed
    (and reset stream) of one of the training workers -- the eval env
    would then score the policy on state sequences it trained on.
    """
    return None if seed is None else seed + offset


def resolve_seed_plan(cfg: TrainConfig) -> SeedPlan:
    """Allocate and check complete worker and episode ranges before any reset."""
    streams = evaluation_stream_seeding(cfg)
    episodes = 0
    workers = 0
    if cfg.info_dict_eval:
        episodes = info_episode_count(cfg.n_eval_episodes, selecting=bool(cfg.headline_key))
        workers = _resolved_eval_n_envs(
            cfg, paired=streams["eval_info"] is not None, n_episodes=episodes
        )

    # SB3 assigns worker i the vector's initial seed + i.
    info_offset = cfg.n_envs + 1
    video_offset = info_offset + workers
    return SeedPlan(
        trainer=cfg.seed,
        train_workers=tuple(_offset_seed(cfg.seed, i) for i in range(cfg.n_envs)),
        reward_and_closing_worker=_offset_seed(cfg.seed, cfg.n_envs),
        info_workers=tuple(_offset_seed(cfg.seed, info_offset + i) for i in range(workers)),
        final_info_worker=(
            _offset_seed(cfg.seed, video_offset + 1) if "eval_info_final" in streams else None
        ),
        video=(
            _offset_seed(cfg.seed, video_offset)
            if cfg.record_video and cfg.video_freq > 0
            else None
        ),
        info_episodes=episodes,
        streams=streams,
    )


def _env_steps_to_calls(env_steps: int, n_envs: int) -> int:
    """Convert an env-step cadence into SB3's per-vec-step ``n_calls``.

    SB3 callbacks fire on ``n_calls`` (one per vec-env step, i.e. per
    ``n_envs`` environment steps), so a cadence of N environment steps
    means ``max(N // n_envs, 1)`` calls. This keeps eval/checkpoint/video
    frequency independent of how many workers a run uses.
    """
    return max(env_steps // max(n_envs, 1), 1)


def _build_algo(
    name: str,
    env,
    log_dir: str,
    *,
    policy: str = "MlpPolicy",
    **model_kwargs,
) -> BaseAlgorithm:
    cls = _resolve_algo(name)

    # SAC defaults to ``gradient_steps=1`` with ``train_freq=1``: each
    # rollout adds ``n_envs`` transitions to the replay buffer but runs only
    # ONE gradient update -- an update:data ratio of 1:n_envs that starves
    # the policy as ``n_envs`` grows. ``gradient_steps=-1`` runs as many
    # updates as steps collected, restoring a 1:1 ratio independent of
    # ``n_envs``. Applied only when the caller didn't pin it explicitly.
    if name.upper() in _OFF_POLICY_ALGOS:
        model_kwargs.setdefault("gradient_steps", -1)

    # A TOML ``train_freq = [64, "step"]`` arrives as a list, which SB3
    # rejects only at construction time deep inside ``train()``; a TOML
    # file cannot express the tuple SB3 wants, so coerce it here at the
    # single chokepoint every config path flows through.
    if isinstance(model_kwargs.get("train_freq"), list):
        model_kwargs["train_freq"] = tuple(model_kwargs["train_freq"])

    # ``verbose`` flows through ``model_kwargs`` (not an explicit param) so a
    # caller-supplied ``model_kwargs["verbose"]`` can't collide with a second
    # ``verbose=`` keyword and raise TypeError at construction.
    return cls(
        policy,
        env,
        tensorboard_log=artifact_path(log_dir, "tensorboard_dir"),
        **model_kwargs,
    )


def _validate_observation_indices(
    indices: Sequence[int],
    *,
    name: str,
) -> tuple[int, ...]:
    resolved = tuple(indices)
    if any(isinstance(index, bool) or not isinstance(index, int) for index in resolved):
        raise TypeError(f"{name} must contain integers")
    if any(index < 0 for index in resolved):
        raise ValueError(f"{name} must be non-negative")
    if len(set(resolved)) != len(resolved):
        raise ValueError(f"{name} must be unique")
    return tuple(sorted(resolved))


def _resolved_norm_reward(cfg: TrainConfig) -> bool:
    """``normalize_reward``, with ``None`` resolved per algorithm family:
    on for the on-policy PPO family, off for the SAC family (DemoSAC
    included)."""
    return (
        cfg.normalize_reward
        if cfg.normalize_reward is not None
        else _algo_family(cfg.algo) == "PPO"
    )


def _is_on_policy(cfg: TrainConfig) -> bool:
    return cfg.algo.upper() in _ON_POLICY_ALGOS


def _algo_setting(cfg: TrainConfig, key: str) -> Any:
    """The constructor setting ``key`` that ``cfg.algo`` will be built with.

    ``model_kwargs[key]`` when given, else the algorithm constructor's
    default (``inspect.signature``), else ``None`` (no such argument).
    """
    if key in cfg.model_kwargs:
        return cfg.model_kwargs[key]
    parameters = inspect.signature(_resolve_algo(cfg.algo).__init__).parameters
    parameter = parameters.get(key)
    if parameter is None or parameter.default is inspect.Parameter.empty:
        return None
    return parameter.default


def _reward_normalizer_gamma(cfg: TrainConfig) -> float | None:
    """The discount the training ``VecNormalize`` must use, or ``None``.

    PPO plan Step 7 (static-4). VecNormalize normalizes rewards by the
    running std of a return it discounts with its own ``gamma``, 0.99
    unless told otherwise, so a 0.995 run scaled its rewards by the
    statistics of a 100-step horizon instead of its 200-step one. An
    on-policy run that normalizes rewards gets the model's own gamma.
    ``None`` keeps VecNormalize's default for every other run: SB3
    updates the return statistics even with ``norm_reward=False``, so
    passing the model's gamma to an SAC run would change its pickled
    normalizer, and those paths stay bit-identical.
    """
    if not (_is_on_policy(cfg) and _resolved_norm_reward(cfg)):
        return None
    gamma = _algo_setting(cfg, "gamma")
    if isinstance(gamma, bool) or not isinstance(gamma, (int, float)):
        raise ValueError(
            f"{cfg.algo}'s gamma must be a number to discount the reward "
            f"normalizer with, got {gamma!r}"
        )
    return float(gamma)


def _device_request(cfg: TrainConfig) -> tuple[str, str]:
    """The ``device`` ``train()`` builds the model with, and why.

    PPO plan Step 8 (static-5). Returns ``(device, source)``: the
    caller's ``model_kwargs["device"]`` (``"model_kwargs"``); ``"cpu"``
    for an on-policy run with SB3's MLP actor-critic policy when
    ``require_device`` is ``None`` (``"on_policy_mlp_cpu_default"``);
    else SB3's ``"auto"`` (``"sb3_default"``). SB3 itself warns that
    PPO/A2C with ``ActorCriticPolicy`` belong on the CPU (its
    ``_maybe_recommend_cpu`` checks that exact class name, so CNN and
    multi-input policies keep ``"auto"``); a GPU runtime only adds
    host-device copies to updates this small. The off-policy family
    always keeps ``"auto"``.
    """
    if "device" in cfg.model_kwargs:
        return str(cfg.model_kwargs["device"]), "model_kwargs"
    if _is_on_policy(cfg) and cfg.require_device is None:
        policy_class: Any = cfg.policy
        if isinstance(policy_class, str):
            policy_class = _resolve_algo(cfg.algo).policy_aliases.get(policy_class)
        if (
            isinstance(policy_class, type)
            and policy_class.__name__ == "ActorCriticPolicy"
        ):
            return "cpu", "on_policy_mlp_cpu_default"
    return "auto", "sb3_default"


def inloop_eval_device(cfg: TrainConfig) -> str:
    """The device type ``train(cfg)`` builds the model on: ``"cpu"`` or ``"cuda"``.

    The in-loop evaluators run the policy there, so it is the device of
    the run's in-loop evaluation protocol (``config.json``'s
    ``comparability_key.eval_protocol``, written before the model
    exists). Resolved as SB3 resolves it (``get_device``: ``"auto"`` is
    CUDA when torch sees a GPU, and a CUDA request without one falls
    back to the CPU) from :func:`_device_request`; ``train()`` checks
    the built model against it (:func:`_check_inloop_eval_device`).
    """
    from stable_baselines3.common.utils import get_device

    device, _source = _device_request(cfg)
    return get_device(device).type


def _check_inloop_eval_device(model: BaseAlgorithm, recorded: str) -> None:
    """The built model's device must be the one ``config.json`` recorded.

    ``recorded`` is :func:`inloop_eval_device`'s answer, which
    ``write_run_config`` fingerprinted the in-loop protocol on before
    the model existed; a model elsewhere would leave the run claiming a
    protocol it never evaluated under.
    """
    device = getattr(model, "device", None)
    built = getattr(device, "type", None)
    if built != recorded:
        raise RuntimeError(
            f"config.json records the in-loop evaluation protocol on "
            f"{recorded!r}, but the model was built on {device}: the run "
            f"would claim a protocol it never evaluated under"
        )


def _rollout_env_steps(cfg: TrainConfig) -> int | None:
    """An on-policy run's rollout, ``n_steps * n_envs``; ``None`` otherwise."""
    if not _is_on_policy(cfg):
        return None
    n_steps = _algo_setting(cfg, "n_steps")
    if not _positive_int(n_steps):
        return None
    return int(n_steps) * cfg.n_envs


def _policy_update_floor_evals(cfg: TrainConfig) -> int:
    """Evaluations an on-policy run must complete before an early stop.

    PPO plan Step 6 (static-3, empirical-1):
    ``ceil(K * n_steps * n_envs / eval_freq)`` for
    ``K = cfg.min_policy_updates_before_stop``. Both stop warm-ups are
    floored at it, and each stop needs at least one evaluation past its
    warm-up, so with the whole-rollout cadences the pre-flight enforces
    (``R = eval_freq / rollout`` rollouts per evaluation; evaluation
    ``e`` runs before its rollout's update and so sees ``e * R - 1``
    updates) the earliest stop sees at least
    ``(ceil(K / R) + 1) * R - 1 >= K`` updates. ``0`` for the off-policy
    family, for ``K = 0``, and for a run without a rollout length.
    """
    rollout = _rollout_env_steps(cfg)
    updates = cfg.min_policy_updates_before_stop
    if rollout is None or updates <= 0 or cfg.eval_freq <= 0:
        return 0
    return math.ceil(updates * rollout / cfg.eval_freq)


def _floor_stop_warmup(cfg: TrainConfig, evals: int) -> int:
    """An early stop's warm-up after the on-policy update floor."""
    floor = _policy_update_floor_evals(cfg)
    return evals if floor == 0 or evals >= floor else floor


def _degenerate_warmup_evals(
    cfg: TrainConfig, schedules: Sequence[LinearEnvAttrScheduleCallback]
) -> int:
    """``degenerate_min_evals`` as ``train()`` arms it, before the floor.

    The configured value; when that is ``None`` and ``env_attr_schedules``
    exist, the evaluations up to the longest schedule's hold: while a
    reset curriculum still holds its start distribution, a dead
    full-difficulty eval is expected by design, so the guard arms only
    once every schedule has begun tapering. Else 0.
    """
    evals = cfg.degenerate_min_evals
    if evals is None and schedules:
        evals = math.ceil(
            max(schedule.hold_until_timesteps for schedule in schedules)
            / cfg.eval_freq
        )
    return evals or 0


def _headline_patience_warmup_evals(
    cfg: TrainConfig, schedules: Sequence[LinearEnvAttrScheduleCallback]
) -> int:
    """The headline patience's warm-up (``min_evals``), before the floor.

    The patience itself; with ``env_attr_schedules``, at least the
    evaluations up to the last schedule's end, which guarantees a full
    patience window of training at the final scheduled distribution:
    without it, a schedule ending at the earliest reachable stop gets
    zero post-taper training (run 20260714_211111's design flaw).
    """
    assert cfg.early_stop_patience is not None
    min_evals = cfg.early_stop_patience
    if schedules:
        schedule_end = max(schedule.end_timesteps for schedule in schedules)
        min_evals = max(min_evals, math.ceil(schedule_end / cfg.eval_freq))
    return min_evals


def _scheduled_evaluations(cfg: TrainConfig) -> int:
    """How many evaluations ``cfg``'s budget runs.

    Every evaluation stream fires when its callback's call count (one
    per vec step) is a multiple of ``eval_freq // n_envs``.
    ``learn()`` checks the budget between collections: an on-policy run
    collects whole rollouts of ``n_steps`` vec steps, an off-policy run
    ``train_freq`` vec steps at a time (one by default; a ``train_freq``
    counted in episodes is taken as one step, which can only undercount).
    """
    n_envs = max(cfg.n_envs, 1)
    rollout = _rollout_env_steps(cfg)
    if rollout is not None:
        vec_steps = math.ceil(cfg.total_timesteps / rollout) * (rollout // n_envs)
    else:
        chunk = 1
        train_freq = _algo_setting(cfg, "train_freq")
        if isinstance(train_freq, (tuple, list)) and len(train_freq) == 2:
            if train_freq[1] == "step" and _positive_int(train_freq[0]):
                chunk = int(train_freq[0])
        elif _positive_int(train_freq):
            chunk = int(train_freq)
        vec_steps = math.ceil(math.ceil(cfg.total_timesteps / n_envs) / chunk) * chunk
    return vec_steps // _env_steps_to_calls(cfg.eval_freq, cfg.n_envs)


def early_stop_reachability(cfg: TrainConfig) -> dict[str, Any]:
    """Whether each configured early stop can fire inside the budget.

    Nothing said when a budget was too small for a stop to fire
    (``repo_review_20261016`` train-3): BallBalance's reward-path
    patience of 20 can never stop its 1M-step run at an evaluation every
    25k steps (its earliest stop is evaluation 41 of 40). For the
    early-stop patience (headline or reward selection) and the
    degenerate-signal guard this returns the warm-up ``train()`` arms,
    the earliest evaluation the stop can fire at, and whether that is
    past the last evaluation the budget runs (``inert``); ``warnings``
    words each inert one. ``train()`` prints the warnings before any
    output, and ``config.json``'s ``resolved_training`` and the run
    record carry them.
    """
    result: dict[str, Any] = {
        "scheduled_evaluations": None,
        "guards": {},
        "warnings": [],
    }
    if cfg.eval_freq <= 0:
        return result
    schedules = tuple(
        LinearEnvAttrScheduleCallback(**dict(schedule))
        for schedule in cfg.env_attr_schedules
    )
    scheduled = _scheduled_evaluations(cfg)
    result["scheduled_evaluations"] = scheduled
    headline = bool(cfg.info_dict_eval and cfg.headline_key)
    guards: dict[str, dict[str, Any]] = {}
    patience = cfg.early_stop_patience
    if _positive_int(patience):
        assert patience is not None
        if headline:
            warmup = _floor_stop_warmup(
                cfg, _headline_patience_warmup_evals(cfg, schedules)
            )
            earliest = warmup + patience
        else:
            # SB3's StopTrainingOnNoModelImprovement counts from
            # evaluation min_evals + 1 and stops once the count exceeds
            # the patience.
            warmup = _floor_stop_warmup(cfg, patience)
            earliest = warmup + patience + 1
        guards["early_stop_patience"] = {
            "selection": "headline" if headline else "reward",
            "warmup_evals": warmup,
            "earliest_stop_evaluation": earliest,
            "inert": earliest > scheduled,
        }
    degenerate_evals = cfg.early_stop_degenerate_evals
    if (
        headline
        and _positive_int(degenerate_evals)
        and (
            cfg.degenerate_min_evals is None
            or isinstance(cfg.degenerate_min_evals, int)
        )
    ):
        warmup = _floor_stop_warmup(cfg, _degenerate_warmup_evals(cfg, schedules))
        earliest = warmup + degenerate_evals
        guards["degenerate_signal"] = {
            "warmup_evals": warmup,
            "earliest_stop_evaluation": earliest,
            "inert": earliest > scheduled,
        }
    result["guards"] = guards
    result["warnings"] = [
        f"{name} can never fire: its earliest stop is evaluation "
        f"{guard['earliest_stop_evaluation']} (after a warm-up of "
        f"{guard['warmup_evals']}), but total_timesteps "
        f"{cfg.total_timesteps:,} at eval_freq {cfg.eval_freq:,} runs "
        f"{scheduled} evaluation(s); this run trains its full budget "
        f"whatever its evaluations read"
        for name, guard in guards.items()
        if guard["inert"]
    ]
    return result


def resolved_training_settings(cfg: TrainConfig) -> dict[str, Any]:
    """What ``train()`` resolves from ``cfg`` beyond its fields.

    ``config.json``'s ``resolved_training`` block (the ``train_config``
    block records the fields as configured, and ``resolved_model`` what
    the built model reports): the reward normalization and the
    discount of the normalizer's return statistics (``None`` without a
    VecNormalize), the device asked of SB3 and why, for an on-policy
    run the rollout and the evaluation floor the early stops get from
    ``min_policy_updates_before_stop``, and whether each early stop can
    fire inside the budget (:func:`early_stop_reachability`).
    """
    norm_reward = _resolved_norm_reward(cfg)
    use_vec_normalize = bool(cfg.normalize_obs or norm_reward)
    matched_gamma = _reward_normalizer_gamma(cfg)
    gamma: float | None = None
    gamma_source: str | None = None
    if matched_gamma is not None:
        gamma, gamma_source = matched_gamma, "model_gamma"
    elif use_vec_normalize:
        # VecNormalize's own default: what every other run pickles.
        default = inspect.signature(VecNormalize.__init__).parameters["gamma"]
        gamma, gamma_source = float(default.default), "vec_normalize_default"
    device, device_source = _device_request(cfg)
    return {
        "normalize_reward_resolved": norm_reward,
        "vec_normalize": use_vec_normalize,
        "vec_normalize_gamma": gamma,
        "vec_normalize_gamma_source": gamma_source,
        "device_request": device,
        "device_request_source": device_source,
        "rollout_env_steps": _rollout_env_steps(cfg),
        "policy_update_floor_evals": (
            _policy_update_floor_evals(cfg) if _is_on_policy(cfg) else None
        ),
        "early_stop_reachability": early_stop_reachability(cfg),
    }


#: Devices ``TrainConfig.require_device`` can demand (``None`` disables).
_REQUIRABLE_DEVICES = ("cuda",)


def _check_required_device(cfg: TrainConfig) -> None:
    """Fail fast when ``cfg.require_device`` cannot be honored.

    Runs before any env is built or artifact written, so a CPU-only
    runtime costs milliseconds and leaves no half-made run directory.
    """
    required = cfg.require_device
    if required is None:
        return
    if required not in _REQUIRABLE_DEVICES:
        raise ValueError(
            f"require_device must be None or one of "
            f"{list(_REQUIRABLE_DEVICES)}, got {required!r}"
        )
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(
            f"require_device={required!r} but torch.cuda.is_available() "
            f"is False (torch {torch.__version__}, CUDA build "
            f"{torch.version.cuda}): this run would silently train on "
            f"CPU. On Colab, pick a GPU runtime (Runtime -> Change "
            f"runtime type); a '+cpu' torch build fails this check even "
            f"on a GPU runtime. Set require_device=None to train on CPU "
            f"deliberately."
        )
    requested = cfg.model_kwargs.get("device", "auto")
    if requested != "auto" and torch.device(requested).type != required:
        raise ValueError(
            f"model_kwargs['device']={requested!r} contradicts "
            f"require_device={required!r}"
        )


def _check_model_device(model: BaseAlgorithm, required: str | None) -> None:
    """Assert the constructed model landed on the required device."""
    if required is None:
        return
    device = getattr(model, "device", None)
    if device is None or device.type != required:
        raise RuntimeError(
            f"require_device={required!r} but the model was built on "
            f"{device}"
        )


def _selection_metric_keys(cfg: TrainConfig) -> tuple[str, ...]:
    """The lexicographic selection keys ``train()`` hands the info evaluator.

    Empty when the headline metric does not own selection (no
    ``headline_key`` or ``info_dict_eval`` off): there are then no
    selection keys for a per-key delta or a flatness subset to name.
    """
    if not (cfg.info_dict_eval and cfg.headline_key):
        return ()
    if cfg.best_metric_keys:
        return _string_keys(cfg.best_metric_keys, "best_metric_keys")
    return (
        f"{cfg.headline_key}_ep_mean",
        *(("success_rate",) if cfg.success_key else ()),
        "episode_reward_mean",
    )


def _validate_evaluation_config(cfg: TrainConfig) -> None:
    """Refuse malformed selection/pairing/monitor settings up front.

    Runs before any env is built or artifact written, like the algo and
    device checks: these values otherwise fail (or, worse, silently do
    nothing) only once the callbacks are constructed or the first
    episode ends.
    """
    for field_name in (
        "total_timesteps",
        "n_envs",
        "eval_freq",
        "n_eval_episodes",
    ):
        value = getattr(cfg, field_name)
        if not _positive_int(value):
            raise ValueError(
                f"{field_name} must be a positive integer, got {value!r}"
            )
    selection_keys = _selection_metric_keys(cfg)
    if isinstance(cfg.best_metric_min_delta, Mapping) and not selection_keys:
        raise ValueError(
            "a per-key best_metric_min_delta mapping requires headline-"
            "metric selection (info_dict_eval + headline_key): without it "
            "there are no selection keys for the mapping to name"
        )
    # Same validation the callback applies, so a bad delta fails here
    # (before output) with the resolved key set in the message.
    _resolve_min_deltas(cfg.best_metric_min_delta, selection_keys)
    if cfg.degenerate_flat_keys is not None:
        flat_keys = _string_keys(
            cfg.degenerate_flat_keys, "degenerate_flat_keys"
        )
        if not selection_keys:
            raise ValueError(
                "degenerate_flat_keys requires headline-metric selection "
                "(info_dict_eval + headline_key): the degenerate guard only "
                "runs on the selecting evaluator"
            )
        if not flat_keys:
            raise ValueError(
                "degenerate_flat_keys must name at least one selection key "
                "(None requires every selection key to be flat)"
            )
        unknown = [key for key in flat_keys if key not in selection_keys]
        if unknown:
            raise ValueError(
                f"degenerate_flat_keys {unknown} are not selection keys; "
                f"the resolved best_metric_keys are {list(selection_keys)}"
            )
    if cfg.seed is not None:
        if isinstance(cfg.seed, bool) or not isinstance(cfg.seed, int):
            raise TypeError(f"seed must be an integer or None, got {cfg.seed!r}")
        # SB3 seeds NumPy's legacy global RNG as well as the envs.
        if not 0 <= cfg.seed < 2**32:
            raise ValueError("seed must be between 0 and 2**32 - 1")
    if cfg.eval_seed is not None:
        if isinstance(cfg.eval_seed, bool) or not isinstance(cfg.eval_seed, int):
            raise TypeError(
                f"eval_seed must be an integer or None, got {cfg.eval_seed!r}"
            )
        if cfg.eval_seed < 0:
            raise ValueError("eval_seed must be nonnegative")
    resolved_eval_seed = resolve_eval_seed(cfg)
    if cfg.eval_reset_options is not None:
        if not cfg.info_dict_eval:
            raise ValueError(
                "eval_reset_options requires info_dict_eval: only the "
                "info-dict evaluators apply them"
            )
        if resolved_eval_seed is None:
            raise ValueError(
                "eval_reset_options requires paired evaluation: set "
                "eval_seed (or seed, from which it derives); unpaired "
                "evaluations never apply reset options"
            )
        _reset_options_tuple(cfg.eval_reset_options)
    _string_keys(cfg.monitor_info_keywords, "monitor_info_keywords")
    if not isinstance(cfg.reuse_log_dir, bool):
        raise TypeError(
            f"reuse_log_dir must be a bool, got {cfg.reuse_log_dir!r}"
        )
    if not isinstance(cfg.snapshot_evals, bool):
        raise TypeError(
            f"snapshot_evals must be a bool, got {cfg.snapshot_evals!r}"
        )


#: Keys a ``performance_gate`` mapping must set (the rest default).
_PERFORMANCE_GATE_REQUIRED_KEYS = ("stages", "metric_key", "threshold", "sustain_evals")

#: Keys a ``checkpoint_diagnosis`` mapping may set.
_CHECKPOINT_DIAGNOSIS_KEYS = frozenset({"episodes", "seed_start"})


def _positive_int(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, int) and value >= 1


def _validate_callback_config(cfg: TrainConfig) -> None:
    """Refuse malformed eval-stream, diagnosis and gate settings up front.

    Config-only checks, so they run before any env is built or artifact
    written. They used to sit in ``train()``'s callback wiring -- after
    ``config.json`` was written and, under ``reuse_log_dir=True``, after
    the previous attempt's evaluation CSVs were rotated aside -- so a
    misconfigured retry overwrote the earlier attempt's provenance and
    moved its logs before failing.
    """
    if cfg.early_stop_patience is not None:
        if isinstance(cfg.early_stop_patience, bool) or not isinstance(
            cfg.early_stop_patience, int
        ):
            raise TypeError(
                f"early_stop_patience must be None or an integer, got "
                f"{cfg.early_stop_patience!r}"
            )
        if cfg.early_stop_patience < 0:
            raise ValueError(
                f"early_stop_patience must be nonnegative, got "
                f"{cfg.early_stop_patience}"
            )
    if isinstance(cfg.early_stop_degenerate_evals, bool) or not isinstance(
        cfg.early_stop_degenerate_evals, int
    ):
        raise TypeError(
            f"early_stop_degenerate_evals must be an integer, got "
            f"{cfg.early_stop_degenerate_evals!r}"
        )
    if cfg.early_stop_degenerate_evals < 0:
        raise ValueError(
            f"early_stop_degenerate_evals must be nonnegative, got "
            f"{cfg.early_stop_degenerate_evals}"
        )
    _string_keys(cfg.degenerate_guard_keys, "degenerate_guard_keys")
    if cfg.degenerate_min_evals is not None:
        # InfoDictEvalCallback refuses these too, but only once train()
        # has written config.json -- and an on-policy run's update floor
        # used to accept a negative value silently, printing it as
        # "raised from -1".
        if isinstance(cfg.degenerate_min_evals, bool) or not isinstance(
            cfg.degenerate_min_evals, int
        ):
            raise TypeError(
                f"degenerate_min_evals must be None or an integer, got "
                f"{cfg.degenerate_min_evals!r}"
            )
        if cfg.degenerate_min_evals < 0:
            raise ValueError(
                f"degenerate_min_evals must be nonnegative, got "
                f"{cfg.degenerate_min_evals}"
            )
    if cfg.final_eval_episodes is not None:
        if not _positive_int(cfg.final_eval_episodes):
            raise ValueError("final_eval_episodes must be a positive integer")
        if not (cfg.info_dict_eval and cfg.final_info_eval):
            raise ValueError(
                "final_eval_episodes requires info_dict_eval and "
                "final_info_eval: it sizes the final-config eval "
                "stream, which only exists when both are on"
            )
    if cfg.checkpoint_diagnosis is not None:
        if not isinstance(cfg.checkpoint_diagnosis, Mapping):
            raise TypeError(
                f"checkpoint_diagnosis must be a mapping or None, got "
                f"{cfg.checkpoint_diagnosis!r}"
            )
        unknown_keys = set(cfg.checkpoint_diagnosis) - _CHECKPOINT_DIAGNOSIS_KEYS
        if unknown_keys:
            raise ValueError(
                "checkpoint_diagnosis has unknown keys "
                f"{sorted(unknown_keys)}; allowed: episodes, "
                "seed_start"
            )
        if cfg.checkpoint_freq <= 0:
            raise ValueError(
                "checkpoint_diagnosis requires checkpoint_freq > 0 "
                "(it runs at checkpoint cadence)"
            )
        raw_episodes = cfg.checkpoint_diagnosis.get("episodes", 30)
        raw_seed_start = cfg.checkpoint_diagnosis.get("seed_start", 5200)
        if (
            isinstance(raw_episodes, bool)
            or not isinstance(raw_episodes, int)
            or isinstance(raw_seed_start, bool)
            or not isinstance(raw_seed_start, int)
        ):
            raise ValueError(
                "checkpoint_diagnosis episodes/seed_start must be integers: "
                f"episodes={raw_episodes!r}, seed_start={raw_seed_start!r}"
            )
        if raw_episodes <= 0:
            raise ValueError("checkpoint_diagnosis episodes must be positive")
        if raw_seed_start < 0:
            raise ValueError("checkpoint_diagnosis seed_start must be nonnegative")
        validate_diagnosis_seeds(raw_seed_start, raw_episodes)
    if not cfg.info_dict_eval and (
        cfg.performance_gate is not None or cfg.final_info_eval
    ):
        raise ValueError(
            "performance_gate and final_info_eval require info_dict_eval"
        )
    if cfg.performance_gate is not None:
        if not isinstance(cfg.performance_gate, Mapping):
            raise TypeError(
                f"performance_gate must be a mapping or None, got "
                f"{cfg.performance_gate!r}"
            )
        unknown_gate_keys = sorted(
            set(cfg.performance_gate) - PERFORMANCE_GATE_KEYS
        )
        if unknown_gate_keys:
            # A typo'd gate key was previously a silent no-op --
            # exactly the failure class this repo bans.
            raise ValueError(
                f"unknown performance_gate key(s) {unknown_gate_keys}"
            )
        missing_gate_keys = [
            key
            for key in _PERFORMANCE_GATE_REQUIRED_KEYS
            if key not in cfg.performance_gate
        ]
        if missing_gate_keys:
            raise ValueError(
                f"performance_gate must set {missing_gate_keys}"
            )
        metric_key = cfg.performance_gate["metric_key"]
        if not isinstance(metric_key, str) or not metric_key.strip():
            raise ValueError("performance_gate.metric_key must be a non-empty string")
    if cfg.ladder_certification is not None:
        from courtside_dynamics.training.ladder_certification import (
            validate_ladder_certification_spec,
        )

        validate_ladder_certification_spec(cfg)


def _validate_worker_and_stop_config(cfg: TrainConfig) -> None:
    """Refuse a malformed worker, stop-floor or action-option setting.

    Config-only, so it runs with the checks above, before any output.
    ``min_policy_updates_before_stop`` acts on on-policy runs only; an
    off-policy run updates every step, so any value but the default
    there would be a silent no-op and is refused instead.
    """
    if cfg.vec_env not in VEC_ENV_KINDS:
        raise ValueError(
            f"vec_env must be one of {list(VEC_ENV_KINDS)}, got {cfg.vec_env!r}"
        )
    if cfg.eval_n_envs is not None and not _positive_int(cfg.eval_n_envs):
        raise ValueError(
            f"eval_n_envs must be a positive integer or None, got "
            f"{cfg.eval_n_envs!r}"
        )
    floor = cfg.action_noise_floor
    if floor is not None:
        ActionNoiseFloorCallback(floor)  # refuses a malformed value
        if not _is_on_policy(cfg):
            raise ValueError(
                f"action_noise_floor={floor} applies to on-policy runs only: "
                f"{cfg.algo} tunes its own noise through the entropy "
                f"temperature. A run file sets it in [train.algo.ppo]"
            )
        policy_kwargs = cfg.model_kwargs.get("policy_kwargs") or {}
        for name in ("use_expln", "squash_output"):
            if cfg.model_kwargs.get("use_sde") and policy_kwargs.get(name):
                raise ValueError(
                    f"action_noise_floor cannot be combined with "
                    f"policy_kwargs {name}: it could not set the noise exactly"
                )
    weight, ramp_steps = cfg.action_bound_cost, cfg.action_bound_ramp_steps
    if weight is None and ramp_steps != 0:
        raise ValueError(f"action_bound_ramp_steps={ramp_steps} needs action_bound_cost")
    if weight is not None:
        ActionBoundCostCallback(weight, ramp_steps)  # refuses malformed values
        if not _is_on_policy(cfg):
            raise ValueError(
                f"action_bound_cost={weight} applies to on-policy runs only: "
                f"{cfg.algo} squashes its actions into their limits. A run "
                f"file sets it in [train.algo.ppo]"
            )
        if (cfg.model_kwargs.get("policy_kwargs") or {}).get("squash_output"):
            raise ValueError(
                "action_bound_cost cannot be combined with policy_kwargs "
                "squash_output, which already keeps actions in their limits"
            )
    updates = cfg.min_policy_updates_before_stop
    if isinstance(updates, bool) or not isinstance(updates, int) or updates < 0:
        raise ValueError(
            f"min_policy_updates_before_stop must be a nonnegative integer "
            f"(0 disables the floor), got {updates!r}"
        )
    if not _is_on_policy(cfg) and updates != DEFAULT_MIN_POLICY_UPDATES_BEFORE_STOP:
        raise ValueError(
            f"min_policy_updates_before_stop={updates} applies to on-policy "
            f"runs only: {cfg.algo} updates at every step, so its early "
            f"stops are not counted in rollouts. Leave the default "
            f"({DEFAULT_MIN_POLICY_UPDATES_BEFORE_STOP}); a run file sets "
            f"it in [train.algo.ppo]"
        )


def _flush_training_log(model: BaseAlgorithm) -> None:
    """Publish one row at the step that produced it, if anything is pending."""
    logger = model.logger
    if logger.name_to_value:
        logger.record("time/total_timesteps", model.num_timesteps, exclude="tensorboard")
        logger.dump(step=model.num_timesteps)


class _TrainingLogger(Logger):
    """Let all scheduled streams contribute before SB3 clears the row."""

    defer_dump = False

    def dump(self, step: int = 0) -> None:
        # EvalCallback dumps immediately, before matched and final info
        # evaluations. Ordinary SB3 rollout dumps remain independent.
        if not self.defer_dump:
            super().dump(step=step)


class _TrainingCallbacks(CallbackList):
    """Flush after the complete callback chain, including a requested stop."""

    def __init__(
        self,
        callbacks: list[BaseCallback],
        eval_freq: int,
        reward_eval: EvalCallback | None,
    ) -> None:
        super().__init__(callbacks)
        self.eval_freq = eval_freq
        self.reward_eval = reward_eval

    def _on_step(self) -> bool:
        if self.n_calls % self.eval_freq:
            return super()._on_step()
        logger = self.logger
        assert isinstance(logger, _TrainingLogger)
        logger.defer_dump = True
        try:
            keep_training = super()._on_step()
        finally:
            logger.defer_dump = False
            if self.reward_eval is not None and "eval/mean_reward" in logger.name_to_value:
                episodes = self.reward_eval.evaluations_results[-1]
                logger.record("eval/n_episodes", len(episodes))
                logger.record("eval/n_updates", self.model._n_updates)
        _flush_training_log(self.model)
        return keep_training


#: Performance-gate levers that act on state only an off-policy model
#: has: the update pause sets ``gradient_steps``, the wipe clears the
#: replay buffer, and the reset restores an auto-tuned entropy
#: temperature.
_OFF_POLICY_GATE_LEVERS = (
    "advance_update_pause_steps",
    "clear_replay_buffer_on_advance",
    "reset_entropy_on_advance",
)


def _validate_on_policy_config(cfg: TrainConfig) -> None:
    """Refuse on-policy settings that cannot train as configured.

    PPO plan Step 4 (static-2, static-8, static-3(1)). An on-policy
    algorithm updates once per rollout of ``n_steps * n_envs`` env
    steps and then discards it, so its geometry, cadences and budget
    are counted in rollouts. Config-only, like the checks beside it, so
    ``train()`` runs it before any env is built or artifact written, and
    ``build_train_config`` runs it too. Off-policy algorithms return at
    once. A setting absent from ``model_kwargs`` takes the algorithm
    constructor's default (``inspect.signature``). Refused:

    - the performance gate's SAC-only levers
      (:data:`_OFF_POLICY_GATE_LEVERS`); the gate callback refused them
      only at training start, after ``config.json`` was written;
    - ``n_steps``/``batch_size`` that are not positive integers,
      ``batch_size <= 1`` with advantage normalization (NaN advantages),
      ``n_steps * n_envs <= 1``, and a rollout ``batch_size`` does not
      divide (SB3 only warns, then trains a truncated minibatch in every
      epoch);
    - an evaluation every fewer env steps than one rollout
      (``eval_freq // n_envs < n_steps``: evaluations repeat on an
      unchanged policy) and a budget shorter than one rollout
      (``learn()`` would still collect the whole rollout);
    - evaluation and checkpoint cadences that are not whole rollouts:
      every evaluation (which selects ``best_model.zip`` and drives the
      stops) and every checkpoint must follow the same whole number of
      updates, so the stops' update floor, the gate's advances and the
      checkpoint series line up with updates (SB3 runs a whole-rollout
      evaluation on the rollout's last step, after its data and before
      its update);
    - a performance gate whose ``stage_eval_budget`` stop would fire
      before ``min_policy_updates_before_stop`` updates (a budget at or
      below :func:`_policy_update_floor_evals`);
    - ``policy_kwargs`` the policy class does not accept
      (``algos.validate_policy_kwargs``);
    - a non-numeric ``gamma`` when rewards are normalized (the
      normalizer discounts with it, :func:`_reward_normalizer_gamma`).
    """
    name = cfg.algo.upper()
    if name not in _ON_POLICY_ALGOS:
        return

    def setting(key: str) -> Any:
        return _algo_setting(cfg, key)

    if isinstance(cfg.performance_gate, Mapping):
        levers = [
            lever
            for lever in _OFF_POLICY_GATE_LEVERS
            if cfg.performance_gate.get(lever)
        ]
        if levers:
            raise ValueError(
                f"performance_gate sets {levers}, which act on an "
                f"off-policy model's gradient steps, replay buffer or "
                f"entropy temperature; {name} has none of them (it "
                f"discards each rollout after its update). Drop them for "
                f"a {name} run"
            )

    n_envs = cfg.n_envs
    n_steps = setting("n_steps")
    batch_size = setting("batch_size")
    for key, value in (("n_steps", n_steps), ("batch_size", batch_size)):
        if value is not None and not _positive_int(value):
            raise ValueError(
                f"model_kwargs['{key}'] must be a positive integer for "
                f"{name}, got {value!r}"
            )
    if n_steps is None:
        # An on-policy class without a rollout length has no rollout
        # geometry to check (none is registered today).
        return
    rollout = n_steps * n_envs
    if rollout <= 1:
        raise ValueError(
            f"n_steps * n_envs = {n_steps} * {n_envs} = {rollout}: a "
            f"{name} rollout needs at least two transitions"
        )
    if batch_size is not None:
        if setting("normalize_advantage") and batch_size <= 1:
            raise ValueError(
                f"batch_size {batch_size} with normalize_advantage: a "
                f"one-sample minibatch has no advantage spread to "
                f"normalize by (NaN advantages)"
            )
        if rollout % batch_size:
            raise ValueError(
                f"batch_size {batch_size} does not divide the rollout of "
                f"n_steps * n_envs = {n_steps} * {n_envs} = {rollout} "
                f"transitions: every epoch would end on a truncated "
                f"minibatch of {rollout % batch_size}. Pick a batch_size "
                f"that divides {rollout}"
            )
    if cfg.total_timesteps < rollout:
        raise ValueError(
            f"total_timesteps {cfg.total_timesteps:,} is shorter than one "
            f"rollout (n_steps * n_envs = {rollout:,} env steps): learn() "
            f"would still collect the whole rollout, overrunning the "
            f"budget, for a single update"
        )
    per_worker = cfg.eval_freq // max(n_envs, 1)
    if per_worker < n_steps:
        raise ValueError(
            f"eval_freq {cfg.eval_freq:,} is {per_worker} steps per worker, "
            f"fewer than one rollout (n_steps {n_steps}): evaluations "
            f"would repeat on a policy no update has changed. Evaluate "
            f"every whole number of rollouts ({rollout:,} env steps each)"
        )
    cadences = (
        ("eval_freq", cfg.eval_freq, "each evaluation (selection, early stops)"),
        ("checkpoint_freq", cfg.checkpoint_freq, "each checkpoint"),
    )
    for field_name, cadence, consumer in cadences:
        if field_name == "checkpoint_freq" and cadence <= 0:
            continue
        if cadence % rollout:
            nearest = max(rollout, round(cadence / rollout) * rollout)
            raise ValueError(
                f"{field_name} {cadence:,} is not a whole number of "
                f"rollouts (n_steps * n_envs = {n_steps} * {n_envs} = "
                f"{rollout:,} env steps): {consumer} must follow the same "
                f"whole number of updates, so the stop floor, gate advances "
                f"and checkpoints line up with updates. Use "
                f"a multiple of {rollout:,}, e.g. {nearest:,}"
            )
    if isinstance(cfg.performance_gate, Mapping):
        # The gate's budget stop counts a stage's own evaluations, with
        # no warm-up for the update floor to raise: a stage-0 budget at
        # or below the floor would stop the run before K updates. Each
        # other stop fires at least one evaluation past the floor, so
        # the budget must exceed it too. (The final stage has no budget,
        # so a one-stage gate's never fires.)
        budget = cfg.performance_gate.get("stage_eval_budget")
        stages = cfg.performance_gate.get("stages")
        floor_evals = _policy_update_floor_evals(cfg)
        if (
            cfg.performance_gate.get("stage_eval_budget_action", "stop") == "stop"
            and isinstance(stages, Sequence)
            and len(stages) > 1
            and isinstance(budget, int)
            and _positive_int(budget)
            and budget <= floor_evals
        ):
            raise ValueError(
                f"performance_gate stage_eval_budget {budget} would stop the "
                f"run at evaluation {budget}, before "
                f"min_policy_updates_before_stop="
                f"{cfg.min_policy_updates_before_stop} policy updates "
                f"(rollouts of {rollout:,} env steps, an evaluation every "
                f"{cfg.eval_freq:,}: the other early stops wait "
                f"{floor_evals} evaluations and fire after one more). Use a "
                f"budget of at least {floor_evals + 1}, the 'advance' "
                f"action, or a lower min_policy_updates_before_stop"
            )
    policy_kwargs = cfg.model_kwargs.get("policy_kwargs")
    if policy_kwargs:
        _validate_policy_kwargs(name, cfg.policy, policy_kwargs)
    # The reward normalizer's discount (Step 7): a gamma it cannot use
    # fails here, not inside write_run_config's record of it.
    _reward_normalizer_gamma(cfg)


def _validate_live_settings(
    cfg: TrainConfig, schedules: Sequence[LinearEnvAttrScheduleCallback]
) -> None:
    """Exercise every stage and both schedule endpoints on disposable envs.

    A rejected setter on a subprocess worker can terminate it. Validate
    the complete ladder locally, including later stages and any distinct
    evaluation factory, before writing output or starting workers.
    """
    gate = cfg.performance_gate
    if gate is None and not schedules:
        return
    stages: list[tuple[str, Mapping[str, Any]]] = []
    if gate is not None:
        for index, stage in enumerate(gate["stages"]):
            if not isinstance(stage, Mapping) or not stage:
                raise ValueError(
                    f"performance_gate stage {index} must be a nonempty mapping"
                )
            stages.append((f"performance_gate stage {index}", stage))
    endpoints = [
        ("env_attr_schedules", {schedule.attr_name: value})
        for schedule in schedules
        for value in (schedule.start_value, schedule.end_value)
    ]
    probes = [("training", cfg.env_fn, stages + endpoints)]
    if stages and cfg.eval_env_fn is not None:
        probes.append(("evaluation", cfg.eval_env_fn, stages))
    for role, factory, checks in probes:
        env = factory()
        try:
            for source, settings in checks:
                for key, value in settings.items():
                    if not env.set_wrapper_attr(key, value, force=False):
                        raise ValueError(
                            f"{source}: {role} env does not support live changes "
                            f"to {key!r}. Configure it at construction."
                        )
                # A fence and start can move together in either key order.
                validate = getattr(env.unwrapped, "validate_live_settings", None)
                if validate is not None:
                    validate()
        finally:
            env.close()


def _validate_monitor_info_keywords(cfg: TrainConfig) -> tuple[str, ...]:
    """The training ``Monitor``'s extra columns, checked against the env.

    ``Monitor`` reads ``info[key]`` at every episode end and raises
    ``KeyError`` for a key the env does not emit -- an hour into a run,
    after artifacts exist. Probe one fresh training env (reset + one
    step, the same probe the selection keys use) instead.
    """
    keywords = _string_keys(cfg.monitor_info_keywords, "monitor_info_keywords")
    if not keywords:
        return ()
    available = _probe_eval_info_keys(cfg.env_fn)
    missing = [key for key in keywords if key not in available]
    if missing:
        hints = []
        for key in missing:
            suggestion = difflib.get_close_matches(key, sorted(available), n=1)
            hint = f" (did you mean {suggestion[0]!r}?)" if suggestion else ""
            hints.append(f"{key!r}{hint}")
        raise ValueError(
            f"monitor_info_keywords {', '.join(hints)} are not scalar info "
            f"keys the training env emits, so Monitor would raise KeyError "
            f"at the first episode end; scalar keys: {sorted(available)}"
        )
    return keywords


def _same_reset_options(first: Mapping[str, Any], second: Mapping[str, Any]) -> bool:
    """Equality of two option mappings; incomparable values count as distinct.

    ``==`` on mappings holding numpy arrays raises (ambiguous truth
    value), and an extra probe reset is harmless, so "unsure" means
    "distinct".
    """
    try:
        return bool(first == second)
    except (TypeError, ValueError):
        return False


def _validate_eval_reset_options(cfg: TrainConfig, eval_seed: int | None) -> None:
    """Reset a throwaway evaluation env once per distinct reset option.

    ``_validate_evaluation_config`` only checks the options' shape; which
    keys and values are valid is decided inside the env's ``reset``. An
    invalid entry (``serve_side="c"``, a misspelled key) therefore passed
    pre-flight, wrote ``config.json``, and crashed ``model.learn()`` at
    the first evaluation. Mirror the paired reset (the resolved eval
    seed plus the options) on a fresh instance of the evaluation factory
    -- not the real evaluation envs, whose streams stay untouched -- so
    such an entry fails before any output is written.

    An env whose ``reset`` ignores ``options`` (BallBalance, WallBall)
    accepts any mapping here: whether a key means anything is not
    observable from outside the env, and refusing would need a per-env
    option schema. Envs that take options (PaddleTennis, the humanoid
    tennis envs) reject unknown keys and bad values themselves.
    """
    if cfg.eval_reset_options is None or eval_seed is None:
        return
    distinct: list[dict[str, Any]] = []
    for options in _reset_options_tuple(cfg.eval_reset_options):
        if not any(_same_reset_options(options, seen) for seen in distinct):
            distinct.append(options)
    env = (cfg.eval_env_fn or cfg.env_fn)()
    try:
        for options in distinct:
            try:
                env.reset(seed=eval_seed, options=dict(options))
            except Exception as error:
                raise ValueError(
                    f"eval_reset_options entry {options!r}: the evaluation "
                    f"env's paired reset (seed={eval_seed}) raised "
                    f"{error!r}, so every paired evaluation would crash, "
                    f"the first one after config.json is written"
                ) from error
    finally:
        env.close()


def _has_data_rows(path: str) -> bool:
    """Whether a long-format CSV holds at least one row past its header."""
    try:
        with open(path) as stream:
            stream.readline()
            return any(line.strip() for line in stream)
    except OSError:
        return False


def _check_log_dir_reuse(cfg: TrainConfig) -> None:
    """Refuse (or, opted in, rotate) a previous attempt's records and logs.

    ``InfoDictEvalCallback`` appends to ``eval_info.csv`` /
    ``eval_info_final.csv`` -- correct within one run, but a second
    attempt in the same ``log_dir`` silently appended its rows after
    the first attempt's, and ``stage_summary`` then joined the two
    attempts by timestep. Refusing is the default because the CSVs are
    not the only leftover: the earlier attempt's best-model triple and
    checkpoints would sit beside the new ``config.json`` until (if
    ever) the new attempt overwrites them. Every shipped caller already
    starts in a fresh directory (``resolve_run_dir`` timestamps one,
    the campaign's ``next_stage_attempt_dir`` numbers one). A previous
    attempt is recognized by its evaluation rows, by its
    ``run_record.json``, which every attempt writes first, or by its
    ``snapshots/index.json`` (whose entries a new attempt would
    otherwise refuse mid-launch, ``TrainConfig.snapshot_evals``).

    Under ``reuse_log_dir=True`` every run-layout artifact the previous
    attempt left (``RUN_LAYOUT``: summary, run record, sync manifest,
    the model files, the metrics, reports, media, checkpoints and
    snapshots) but
    ``config.json``, which this attempt rewrites first, rotates aside as
    ``<name>.attempt_<UTC time>`` (a directory whole). The monitor and
    TensorBoard directories were the first (``repo_review_20261016``
    train-5): SB3's ``Monitor`` overwrites only the CSVs of the workers
    this attempt has, and TensorBoard reads every event file in its
    folder, so both were read back into the new attempt's curves and
    summary; a directory moves whole because a renamed event file is
    still read (TensorBoard matches any name containing ``tfevents``).
    The rest followed: an attempt that crashed before its first
    evaluation recorded the previous attempt's ``best_model_meta.json``
    as its selection and listed the previous best, final model and
    normalizer as its own artifacts, sealed by its manifest.
    """
    stale = [
        path
        for path in (
            locate_artifact(cfg.log_dir, name)
            for name in ("eval_info_csv", "eval_info_final_csv")
        )
        if path is not None and _has_data_rows(path)
    ]
    previous_record = locate_artifact(cfg.log_dir, "run_record")
    snapshots_dir = locate_artifact(cfg.log_dir, "snapshots_dir")
    previous_snapshots = (
        os.path.join(snapshots_dir, SNAPSHOT_INDEX_NAME)
        if snapshots_dir is not None
        and os.path.isfile(os.path.join(snapshots_dir, SNAPSHOT_INDEX_NAME))
        else None
    )
    if not stale and previous_record is None and previous_snapshots is None:
        return
    if not cfg.reuse_log_dir:
        evidence = (
            stale
            + ([previous_record] if previous_record else [])
            + ([previous_snapshots] if previous_snapshots else [])
        )
        raise ValueError(
            f"log_dir {cfg.log_dir} already holds a previous training "
            f"attempt ({', '.join(evidence)}); a new run would append to its "
            f"evaluation rows and mix two attempts' artifacts. Use a fresh "
            f"log_dir (resolve_run_dir() timestamps one), or pass "
            f"reuse_log_dir=True to rotate its run-layout artifacts aside "
            f"and overwrite its config.json"
        )
    rotated: list[str] = []
    for name in RUN_LAYOUT:
        if name == "config":
            continue
        path = locate_artifact(cfg.log_dir, name)
        if path is None:
            continue
        if os.path.isdir(path) and is_empty_directory(path):
            continue
        if any(path.startswith(os.path.join(parent, "")) for parent in rotated):
            continue  # moves with its directory (pre-0.14 tensorboard/)
        rotated.append(path)
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    for path in rotated:
        root, extension = os.path.splitext(path)
        destination = f"{root}.attempt_{stamp}{extension}"
        suffix = 1
        while os.path.exists(destination):
            suffix += 1
            destination = f"{root}.attempt_{stamp}_{suffix}{extension}"
        os.replace(path, destination)
        print(
            f"[train] reuse_log_dir=True: rotated the previous attempt's "
            f"{path} to {destination}"
        )
    print(
        f"[train] reuse_log_dir=True: {len(rotated)} artifact(s) of the "
        f"previous attempt rotated aside; this attempt overwrites "
        f"config.json in {cfg.log_dir}, and files outside the run layout "
        f"stay as they are"
    )


def _resolve_warm_start_warmup(
    cfg: TrainConfig, model_kwargs: dict[str, Any]
) -> dict[str, Any] | None:
    """Pick (and record) who acts during an SAC-family warm start's warmup.

    SB3 samples uniform-random actions for the first ``learning_starts``
    steps unless ``use_sde`` and ``use_sde_at_warmup`` are both on, so
    every warm-started leg used to spend its replay refill on random
    actions instead of the transferred policy (known since the
    2026-08-28 review; docs/repo_review_20261005.md §5b #7). With gSDE
    on, default ``use_sde_at_warmup=True`` -- unless the caller pinned
    it -- so the transferred policy plus its gSDE noise collects the
    refill. Mutates ``model_kwargs``; returns the provenance block for
    ``config.json``'s ``initialization.warmup`` (None when not an
    SAC-family warm start).
    """
    if cfg.warm_start is None or cfg.algo.upper() not in _OFF_POLICY_ALGOS:
        return None
    from stable_baselines3 import SAC

    defaults = inspect.signature(SAC.__init__).parameters
    use_sde = bool(model_kwargs.get("use_sde", defaults["use_sde"].default))
    learning_starts = int(
        model_kwargs.get("learning_starts", defaults["learning_starts"].default)
    )
    if "use_sde_at_warmup" in model_kwargs:
        source = "model_kwargs"
    elif use_sde and learning_starts > 0:
        model_kwargs["use_sde_at_warmup"] = True
        source = "warm_start_default"
    else:
        source = "sb3_default"
    use_sde_at_warmup = bool(
        model_kwargs.get(
            "use_sde_at_warmup", defaults["use_sde_at_warmup"].default
        )
    )
    if learning_starts <= 0:
        warmup_actions = "none"
    elif use_sde and use_sde_at_warmup:
        warmup_actions = "policy_with_gsde_noise"
    else:
        warmup_actions = "uniform_random"
        print(
            f"[train] warning: this warm start's first {learning_starts:,} "
            f"steps (learning_starts) take uniform-random actions, not the "
            f"transferred policy's: SB3 only acts with the policy during "
            f"warmup under use_sde=True with use_sde_at_warmup=True "
            f"(use_sde={use_sde}, use_sde_at_warmup={use_sde_at_warmup})"
        )
    return {
        "learning_starts": learning_starts,
        "use_sde": use_sde,
        "use_sde_at_warmup": use_sde_at_warmup,
        "use_sde_at_warmup_source": source,
        "warmup_actions": warmup_actions,
    }


def _probe_eval_info_keys(env_fn: Callable) -> set[str]:
    """Scalar ``info`` keys a fresh eval env emits on reset and one step.

    A throwaway instance, so the real evaluation envs' reset streams
    are untouched. Every shipped env emits its full scalar schema by
    the first step -- later and terminal steps add no keys -- which is
    what makes one step a faithful probe of what an evaluation can
    aggregate.
    """
    from courtside_dynamics.callbacks._info import _scalar_info_keys

    env = env_fn()
    try:
        _, reset_info = env.reset()
        keys = set(_scalar_info_keys(reset_info))
        step_info = env.step(env.action_space.sample())[-1]
        keys.update(_scalar_info_keys(step_info))
    finally:
        env.close()
    return keys


def _validate_eval_metric_keys(
    cfg: TrainConfig,
    info_eval: InfoDictEvalCallback,
    info_keys: set[str],
    *,
    context_names: Sequence[str] = (),
) -> None:
    """Refuse selection, guard, headline, success and gate keys no eval emits.

    A missing selection key invalidates the entire candidate. Catch
    configuration errors before training by checking the keys produced
    by :func:`_probe_eval_info_keys`.
    """
    wanted: list[tuple[str, str, str]] = []
    if cfg.headline_key:
        wanted.append(
            ("headline_key", cfg.headline_key, f"{cfg.headline_key}_ep_mean")
        )
    if info_eval.success_key is not None:
        wanted.append(("success_key", info_eval.success_key, "success_rate"))
    if cfg.performance_gate is not None:
        key = cfg.performance_gate["metric_key"]
        wanted.append(("performance_gate.metric_key", key, key))
    wanted.extend(
        ("best_metric_keys", key, key) for key in info_eval.best_metric_keys
    )
    if info_eval.degenerate_stop_evals > 0:
        wanted.extend(
            ("degenerate_guard_keys", key, key)
            for key in info_eval.degenerate_guard_keys
        )
    unresolved = set(
        info_eval.unresolvable_metrics(
            (metric for _, _, metric in wanted),
            info_keys,
            context_names=context_names,
        )
    )
    # A numeric phase fraction may occur incidentally in diagnostic
    # output. A gate needs a declared label, emitted even when its
    # phase was absent. A named phase also replaces its numeric alias.
    if cfg.performance_gate is not None:
        gate_key = cfg.performance_gate["metric_key"]
        if (
            gate_key not in context_names
            and gate_key not in info_eval.producible_metric_names(info_keys)
        ):
            unresolved.add(gate_key)
    if not unresolved:
        return
    producible = sorted(
        info_eval.producible_metric_names(info_keys) | set(context_names)
    )
    problems: list[str] = []
    for field_name, value, metric in wanted:
        if metric not in unresolved:
            continue
        if field_name in ("headline_key", "success_key"):
            if value in info_keys:
                reason = (
                    f"the eval env emits it, but info_eval_keys filters "
                    f"it out, so {metric} is never emitted"
                )
            else:
                reason = (
                    f"it is not a scalar info key the eval env emits, so "
                    f"{metric} is never emitted"
                )
            candidates = sorted(info_keys)
        elif field_name == "performance_gate.metric_key" and metric.startswith(
            "phase_frac_"
        ):
            reason = "a phase gate requires a metric declared in phase_labels"
            candidates = producible
        else:
            reason = "no evaluation emits a metric of that name"
            candidates = producible
        suggestion = difflib.get_close_matches(value, candidates, n=1)
        hint = f" (did you mean {suggestion[0]!r}?)" if suggestion else ""
        problems.append(f"{field_name} {value!r}: {reason}{hint}")
    raise ValueError(
        "evaluation metric keys that no evaluation will produce:\n"
        + "\n".join(f"  - {problem}" for problem in problems)
        + f"\nmetrics the info evaluator can emit: {producible}"
    )


def _salvage_crashed_run(
    cfg: TrainConfig,
    model: BaseAlgorithm,
    train_env: VecEnv,
    *,
    gate_callback: PerformanceGatedEnvStagesCallback | None,
    start_time: float,
    error: BaseException,
    best_unbound: Callable[[], str | None] = lambda: None,
) -> None:
    """Best-effort epilogue for a run whose ``learn()`` raised.

    Saves what does not depend on the crashed machinery -- the policy,
    its normalizer, the gate's stage history, and a ``stage_summary``
    marked ``crashed`` -- skipping the closing evaluation (the env may
    be the thing that broke). Every step is isolated: a salvage
    failure is printed and never masks the original exception, which
    the caller re-raises. ``best_unbound`` is the run's best-model
    verdict (``records.BestSaveLedger.unbound``), for the summary.
    """
    steps: list[tuple[str, Callable[[], object]]] = [
        ("final_model", lambda: _save_final_model(model, cfg.log_dir)),
        ("progress log", lambda: _flush_training_log(model)),
    ]
    if isinstance(train_env, VecNormalize):
        steps.append(
            (
                "vec_normalize",
                lambda: _save_final_normalizer(train_env, cfg.log_dir),
            )
        )
    if gate_callback is not None:
        steps.append(
            (
                "performance-gate stage history",
                functools.partial(gate_callback.finalize, salvage=True),
            )
        )
    if _is_on_policy(cfg):
        steps.append(
            (
                "config.json training progress",
                lambda: update_run_config_with_model(
                    model, cfg.log_dir, progress=True
                ),
            )
        )
    steps.append(
        (
            "stage_summary",
            lambda: write_run_summary(
                cfg,
                cfg.log_dir,
                final_mean_reward=None,
                final_std_reward=None,
                duration_seconds=time.monotonic() - start_time,
                device=str(getattr(model, "device", "")) or None,
                status="crashed",
                actual_timesteps=int(model.num_timesteps),
                stop_reason=f"crashed: {error!r}",
                n_updates=model._n_updates,
                best_unbound=best_unbound(),
            ),
        )
    )
    for label, action in steps:
        try:
            action()
        except Exception as salvage_error:
            print(f"  could not salvage {label}: {salvage_error!r}")


def _salvage_interrupted_run(
    cfg: TrainConfig,
    model: BaseAlgorithm,
    train_env: VecEnv,
    eval_env: VecEnv,
    *,
    gate_callback: PerformanceGatedEnvStagesCallback | None,
    start_time: float,
    stop_reason: str,
    eval_clock: _EvalClock,
    best_unbound: Callable[[], str | None] = lambda: None,
) -> None:
    """Epilogue for a run stopped by ``KeyboardInterrupt``.

    A stopped Colab cell must not vaporize hours of training, and one
    I/O error in its epilogue must not either: the gate's ``finalize``
    (which copies the best triple on the Drive mount) used to run first
    and unguarded, so an ``OSError`` there lost the model, its
    normalizer and the summary (``repo_review_20261016`` train-2). Like
    :func:`_salvage_crashed_run`, the policy and its normalizer are
    saved first and every step is isolated: a failure is printed and the
    next step runs. Unlike it, the closing evaluation still runs (the
    env stepped fine until the interrupt, and the tennis event sampler
    now discards a control step the interrupt left open), and the
    summary is marked ``interrupted``, reporting ``best_unbound``'s
    verdict on the best model (an interrupt is when a best-model save
    is split between its renames).
    """
    closing: dict[str, float] = {}

    def closing_evaluation() -> None:
        if isinstance(train_env, VecNormalize):
            # The last evaluation synced eval_env's statistics up to
            # eval_freq steps ago; normalize with the final ones.
            sync_envs_normalization(train_env, eval_env)
        started = time.monotonic()
        try:
            mean_reward, std_reward = evaluate_policy(
                model, eval_env, n_eval_episodes=cfg.n_eval_episodes
            )
        finally:
            eval_clock.closing_seconds += time.monotonic() - started
        closing["mean"] = (
            sum(mean_reward) / len(mean_reward)
            if isinstance(mean_reward, list)
            else float(mean_reward)
        )
        closing["std"] = (
            sum(std_reward) / len(std_reward)
            if isinstance(std_reward, list)
            else float(std_reward)
        )
        print(f"Mean reward: {closing['mean']:.2f} +/- {closing['std']:.2f}")

    steps: list[tuple[str, Callable[[], object]]] = [
        ("final_model", lambda: _save_final_model(model, cfg.log_dir)),
        ("progress log", lambda: _flush_training_log(model)),
    ]
    if _is_on_policy(cfg):
        steps.append(
            (
                "config.json training progress",
                lambda: update_run_config_with_model(
                    model, cfg.log_dir, progress=True
                ),
            )
        )
    if isinstance(train_env, VecNormalize):
        steps.append(
            (
                "vec_normalize",
                lambda: _save_final_normalizer(train_env, cfg.log_dir),
            )
        )
    if gate_callback is not None:
        # SB3 only calls on_training_end after a clean training loop, so
        # the gate's in-flight stage row and final-stage archive come
        # from here; a pending advance that fails to apply is reported,
        # not raised (finalize(salvage=True)).
        steps.append(
            (
                "performance-gate stage history",
                functools.partial(gate_callback.finalize, salvage=True),
            )
        )
    steps.append(("closing evaluation", closing_evaluation))
    steps.append(
        (
            "stage_summary",
            lambda: write_run_summary(
                cfg,
                cfg.log_dir,
                final_mean_reward=closing.get("mean"),
                final_std_reward=closing.get("std"),
                duration_seconds=time.monotonic() - start_time,
                device=str(getattr(model, "device", "")) or None,
                status="interrupted",
                actual_timesteps=int(model.num_timesteps),
                stop_reason=stop_reason,
                n_updates=model._n_updates,
                best_unbound=best_unbound(),
            ),
        )
    )
    for label, action in steps:
        try:
            action()
        except Exception as salvage_error:
            print(f"  could not salvage {label}: {salvage_error!r}")


def _config_norm_reward(train_config: dict[str, Any]) -> bool:
    """A recorded ``train_config``'s resolved reward normalization.

    Mirrors :func:`_resolved_norm_reward` on ``config.json`` data, where
    the algorithm is an unvalidated string: an unknown or missing one
    resolves to off, as the hand-written ``== "PPO"`` test did.
    """
    configured = train_config.get("normalize_reward")
    if configured is None:
        return str(train_config.get("algo", "")).upper() in _ON_POLICY_ALGOS
    if not isinstance(configured, bool):
        raise ValueError("source normalize_reward must be bool or null")
    return configured


#: The algorithm families a policy-only warm start supports.
_WARM_START_FAMILIES = ("PPO", "SAC")


def _prepare_warm_start(cfg: TrainConfig) -> _WarmStartArtifacts | None:
    """Resolve and cheaply validate a canonical prior run before writing output."""
    warm_start = cfg.warm_start
    if warm_start is None:
        return None
    algo = cfg.algo.upper()
    # train() resolves the algo first; a direct caller with an
    # unregistered one belongs to no family and gets the same refusal.
    try:
        family: str | None = _algo_family(algo)
    except ValueError:
        family = None
    if family not in _WARM_START_FAMILIES:
        raise ValueError(
            "policy-only warm start currently supports PPO and the SAC "
            f"family ({', '.join(sorted(_OFF_POLICY_ALGOS))}) only"
        )
    # Each family's exploration restart (PPO plan Step 9): an option of
    # the other family would be a silent no-op, so it is refused here,
    # before any output.
    if algo in _ON_POLICY_ALGOS:
        if not warm_start.transfer_log_ent_coef:
            raise ValueError(
                f"transfer_log_ent_coef=False skips an entropy temperature "
                f"{algo} does not have; its exploration noise is the "
                f"policy's own log_std, which transfers with the weights. "
                f"To restart exploration at the target's log_std_init, set "
                f"WarmStartConfig(reset_log_std=True) and leave "
                f"transfer_log_ent_coef at True"
            )
    elif warm_start.reset_log_std:
        raise ValueError(
            f"reset_log_std applies to on-policy warm starts only: {algo}'s "
            f"log std is an output of the actor network, not a parameter "
            f"to refill. The SAC family restarts exploration with "
            f"transfer_log_ent_coef=False"
        )
    if not cfg.normalize_obs:
        raise ValueError("policy-only warm start requires normalize_obs=True")
    if warm_start.freeze_normalizer and _resolved_norm_reward(cfg):
        raise ValueError(
            "freeze_normalizer=True would also stop the reward statistics, "
            "which start fresh in every run. Set normalize_reward=False, "
            "here and in the source run (PPO normalizes rewards by default)"
        )

    source_dir = Path(warm_start.source_run_dir).expanduser().resolve()
    target_dir = Path(cfg.log_dir).expanduser().resolve()
    if source_dir == target_dir:
        raise ValueError("warm-start source and target log directories must differ")
    if not source_dir.is_dir():
        raise ValueError(f"warm-start source run does not exist: {source_dir}")

    # Use the same evidence as replay and rescoring, including the record
    # writer's verdict when a first best save never published its metadata.
    names = warm_start_artifact_names(warm_start.snapshot_step)
    model_name, normalizer_name, config_name = names
    try:
        if warm_start.snapshot_step is None:
            checkpoint = run_records.resolve_best_checkpoint(
                source_dir, allow_legacy=warm_start.allow_legacy
            )
        else:
            checkpoint = run_records.resolve_checkpoint(
                source_dir / SNAPSHOTS_DIR_NAME / model_name,
                allow_legacy=warm_start.allow_legacy,
            )
    except (FileNotFoundError, ValueError) as error:
        raise ValueError(f"warm-start source {source_dir}: {error}") from error
    model_path = checkpoint.model
    normalizer_path = checkpoint.normalizer
    config_path = source_dir / RUN_LAYOUT["config"]
    source_config = checkpoint.config
    source_train = source_config.get("train_config")
    source_env = source_config.get("env")
    if not isinstance(source_train, dict) or not isinstance(source_env, dict):
        raise ValueError("warm-start config lacks train_config/env provenance")
    source_algo = str(source_train.get("algo", "")).upper()
    # Same family: the policy container (actor/critics/targets/
    # log_ent_coef) is shared across the SAC family, so a DemoSAC pilot
    # may start from a plain-SAC lineage and vice versa. PPO never
    # crosses. An unknown recorded algo belongs to no family.
    try:
        source_family: str | None = _algo_family(source_algo)
    except ValueError:
        source_family = None
    same_family = source_family == family
    if not same_family:
        raise ValueError(
            f"warm-start source algo must match the target "
            f"({algo}) or share its SAC family, got {source_train.get('algo')!r}"
        )
    if source_train.get("normalize_obs") is not True:
        raise ValueError("warm-start source must have normalize_obs=True")
    if normalizer_path is None or checkpoint.normalizer_sha256 is None:
        raise ValueError(f"warm-start source needs {normalizer_name}")
    try:
        source_exclusions = _validate_observation_indices(
            source_train.get("normalize_obs_excluded_indices", ()),
            name="source normalize_obs_excluded_indices",
        )
    except TypeError as error:
        raise ValueError(str(error)) from error
    target_exclusions = _validate_observation_indices(
        cfg.normalize_obs_excluded_indices,
        name="normalize_obs_excluded_indices",
    )
    if source_exclusions != target_exclusions:
        raise ValueError("source and target normalize_obs_excluded_indices differ")
    if _config_norm_reward(source_train) != _resolved_norm_reward(cfg):
        raise ValueError("source and target reward-normalization settings differ")
    for name, target in (("clip_obs", cfg.clip_obs), ("clip_reward", cfg.clip_reward)):
        try:
            source = float(source_train[name])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"warm-start source config lacks valid {name}") from error
        if not math.isclose(source, float(target), rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(f"source and target {name} settings differ")

    target_env = cfg.env_fn()
    try:
        target_class = type(target_env).__name__
        target_observation_shape = list(target_env.observation_space.shape or ())
        target_action_shape = list(target_env.action_space.shape or ())
        if warm_start.reset_log_std and not isinstance(
            target_env.action_space, spaces.Box
        ):
            raise ValueError(
                f"reset_log_std needs a continuous (Box) action space, whose "
                f"Gaussian policy carries a log_std; the target's is "
                f"{target_env.action_space}"
            )
        if not source_env.get("class"):
            raise ValueError("warm-start config lacks the source environment class")
        run_records.check_checkpoint_environment(source_config, target_env)
        target_curriculum_value = getattr(target_env, "curriculum_metadata", None)
        target_curriculum = (
            dict(target_curriculum_value)
            if isinstance(target_curriculum_value, Mapping)
            else None
        )
        reset_values: tuple[float, ...] = ()
        if warm_start.reset_observation_indices:
            result = target_env.reset(seed=cfg.seed)
            if not isinstance(result, tuple) or len(result) != 2:
                raise TypeError("target reset must return (observation, info)")
            observation = np.asarray(result[0])
            if observation.ndim != 1:
                raise ValueError(
                    "reset_observation_indices require a one-dimensional observation"
                )
            if warm_start.reset_observation_indices[-1] >= observation.size:
                raise ValueError(
                    "reset_observation_indices exceed the observation size"
                )
            reset_values = tuple(
                float(observation[index])
                for index in warm_start.reset_observation_indices
            )
            if not all(math.isfinite(value) for value in reset_values):
                raise ValueError("target reset observation values must be finite")
    finally:
        target_env.close()

    if source_env.get("observation_shape") != target_observation_shape:
        raise ValueError("source and target observation spaces differ")
    if source_env.get("action_shape") != target_action_shape:
        raise ValueError("source and target action spaces differ")
    observation_fingerprint = "verified"
    if source_env.get("observation_names_sha256") is None:
        observation_fingerprint = "source_lacks_fingerprint"
        print(
            "[train] warm-start source config.json predates the observation "
            "fingerprint (no env.observation_names_sha256); only the "
            "observation shape was checked"
        )

    source_hashes = {
        model_name: checkpoint.model_sha256,
        normalizer_name: checkpoint.normalizer_sha256,
        config_name: run_records.sha256_file(config_path),
    }
    # Enforce the pre-registration pins before any output is written: a
    # pinned artifact whose content moved voids the pairing, so fail the
    # launch rather than record a mismatched provenance.
    for name, expected in (warm_start.expected_artifact_sha256 or {}).items():
        actual = source_hashes[name]
        matches = actual == expected if len(expected) == 64 else actual.startswith(
            expected
        )
        if not matches:
            raise ValueError(
                f"warm-start artifact {name} does not match its pinned "
                f"sha256: expected {expected}, found {actual}"
            )

    return _WarmStartArtifacts(
        source_run_dir=source_dir,
        model_path=model_path,
        normalizer_path=normalizer_path,
        config_path=config_path,
        source_config=source_config,
        source_hashes=source_hashes,
        checkpoint_verified=checkpoint.verified,
        source_run_id=checkpoint.run_id,
        target_env_class=target_class,
        target_curriculum=target_curriculum,
        reset_observation_values=reset_values,
        observation_fingerprint=observation_fingerprint,
    )


def _load_warm_start_normalizer(
    base_env: VecEnv,
    artifacts: _WarmStartArtifacts,
    cfg: TrainConfig,
    *,
    norm_reward: bool,
    gamma: float | None = None,
) -> VecNormalize:
    """Attach source observation statistics and reset target-task state.

    ``gamma`` (:func:`_reward_normalizer_gamma`; ``None`` keeps the
    pickled value) replaces the source normalizer's return discount, so
    the target's fresh return statistics accumulate at the target
    model's horizon rather than whatever the source pickled.

    With ``freeze_normalizer`` no statistic moves after this function. The
    flag is set either way, because a source that was frozen itself pickled
    ``training=False``.
    """
    normalizer = VecNormalize.load(str(artifacts.normalizer_path), base_env)
    check_task_identity(
        normalizer.observation_space, base_env.observation_space, label="normalizer"
    )
    if normalizer.norm_obs is not True:
        raise ValueError("warm-start normalizer must have norm_obs=True")
    source_exclusions = _validate_observation_indices(
        getattr(normalizer, "normalize_obs_excluded_indices", ()),
        name="source normalize_obs_excluded_indices",
    )
    target_exclusions = _validate_observation_indices(
        cfg.normalize_obs_excluded_indices,
        name="normalize_obs_excluded_indices",
    )
    if source_exclusions != target_exclusions:
        raise ValueError("source and target normalizer observation exclusions differ")
    if normalizer.norm_reward != norm_reward:
        raise ValueError("source and target normalizer norm_reward settings differ")
    for name, target in (("clip_obs", cfg.clip_obs), ("clip_reward", cfg.clip_reward)):
        source = float(getattr(normalizer, name))
        if not math.isclose(source, float(target), rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(f"source and target normalizer {name} settings differ")
    if isinstance(normalizer.obs_rms, dict):
        raise ValueError("policy-only warm start currently requires a Box observation")
    mean = np.asarray(normalizer.obs_rms.mean)
    variance = np.asarray(normalizer.obs_rms.var)
    expected_shape = tuple(normalizer.observation_space.shape or ())
    if mean.shape != expected_shape or variance.shape != expected_shape:
        raise ValueError("warm-start observation statistics have the wrong shape")
    if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(variance)):
        raise ValueError("warm-start observation statistics must be finite")
    if np.any(variance < 0.0):
        raise ValueError("warm-start observation variance must be non-negative")

    indices = cfg.warm_start.reset_observation_indices if cfg.warm_start else ()
    if indices:
        index_array = np.asarray(indices, dtype=np.intp)
        mean[index_array] = artifacts.reset_observation_values
        variance[index_array] = 1.0

    # Observation scale is the only running state intentionally transferred.
    # A new fixed stage gets a fresh return distribution and rollout state.
    normalizer.ret_rms = RunningMeanStd(shape=())
    normalizer.returns = np.zeros(normalizer.num_envs)
    normalizer.old_reward = np.array([])
    normalizer.old_obs = np.array([])
    frozen = cfg.warm_start is not None and cfg.warm_start.freeze_normalizer
    normalizer.training = not frozen
    if gamma is not None:
        normalizer.gamma = gamma
    return normalizer


def _reset_policy_log_std(model: BaseAlgorithm) -> float:
    """Refill a warm-started on-policy policy's ``log_std`` from its init.

    SB3's Gaussian and gSDE action distributions create ``log_std`` as
    ``ones(shape) * log_std_init`` (the policy's ``policy_kwargs``
    value); the transferred state dict replaced it with the source's.
    The refill is in place (``detach`` shares storage), so the
    optimizer's param group keeps pointing at the same parameter. gSDE
    resamples its exploration matrix from the new std at the next
    rollout start. Returns the value written.
    """
    import torch

    policy: Any = model.policy
    log_std = getattr(policy, "log_std", None)
    log_std_init = getattr(policy, "log_std_init", None)
    if not isinstance(log_std, torch.nn.Parameter) or log_std_init is None:
        raise ValueError(
            f"reset_log_std: the {type(policy).__name__} policy has no "
            f"log_std parameter (and log_std_init) to refill"
        )
    log_std.detach().fill_(float(log_std_init))
    return float(log_std_init)


def train(
    cfg: TrainConfig,
    *,
    train_worker_wrapper: Callable[[Env], Env] | None = None,
    closing_eval_callback: Callable[[dict[str, Any], dict[str, Any]], None] | None = None,
) -> BaseAlgorithm:
    """Run an end-to-end training loop for one ``TrainConfig``.

    Optional experiment hooks run only on the named streams. The worker
    wrapper is applied once per training environment after the Monitor.
    The closing callback receives SB3 evaluate_policy step locals and globals
    on normal completion. Experiments supplying hooks must record their
    settings alongside the run. Both are independent of checkpoint selection.

    Returns the trained model. Side effects: writes monitor logs,
    TensorBoard events, evaluation npz, video MP4s, ``best_model`` /
    ``final_model`` checkpoints, plus ``config.json`` (provenance
    snapshot at start) and ``stage_summary.txt`` (eval / wall-clock
    report at end) under ``cfg.log_dir``; ``run_record.json`` (written
    right after ``config.json`` as ``"running"`` and rewritten on every
    terminal path) and, last of all, ``sync_manifest.json``; and, with
    ``cfg.sync_dir``, a verified mirror of the whole directory there.

    The SB3 logger ``train()`` installs (``progress.csv`` + TensorBoard)
    is closed on return; a caller that trains the returned model further
    must ``set_logger`` a fresh one first.
    """
    # Validate the algo name up front, before any envs are built or
    # artifacts written -- a typo'd ``algo`` should fail in milliseconds,
    # not after constructing (and checking) a fleet of MuJoCo envs.
    _resolve_algo(cfg.algo)
    # Same for model_kwargs: recipes validate theirs in
    # build_train_config, but a direct TrainConfig would otherwise hit
    # a cross-algorithm key (or PPO's string ent_coef) only inside the
    # SB3 constructor, after the env fleet is built and artifacts are
    # written -- or, for the string ent_coef, a full rollout later.
    _validate_model_kwargs(cfg.algo, cfg.model_kwargs)
    policy_kwargs = cfg.model_kwargs.get("policy_kwargs")
    _validate_policy_kwargs(
        cfg.algo, cfg.policy, {} if policy_kwargs is None else policy_kwargs
    )
    _check_required_device(cfg)
    _validate_evaluation_config(cfg)
    _validate_callback_config(cfg)
    _validate_worker_and_stop_config(cfg)
    _validate_on_policy_config(cfg)
    seed_plan = resolve_seed_plan(cfg)
    env_attr_schedule_callbacks = tuple(
        LinearEnvAttrScheduleCallback(**dict(schedule))
        for schedule in cfg.env_attr_schedules
    )
    cfg.normalize_obs_excluded_indices = _validate_observation_indices(
        cfg.normalize_obs_excluded_indices,
        name="normalize_obs_excluded_indices",
    )
    if cfg.normalize_obs_excluded_indices and not cfg.normalize_obs:
        raise ValueError("normalize_obs_excluded_indices require normalize_obs=True")
    warm_start_artifacts = _prepare_warm_start(cfg)
    _validate_live_settings(cfg, env_attr_schedule_callbacks)
    monitor_info_keywords = _validate_monitor_info_keywords(cfg)
    _validate_eval_reset_options(cfg, seed_plan.streams.get("eval_info"))
    # The resolved target is the one mirrored and recorded: a "~" or a
    # relative sync_dir means the same directory for the whole run.
    sync_target = validate_sync_target(cfg.log_dir, cfg.sync_dir)
    # An early stop the budget cannot reach is a silent no-op: say so
    # now (config.json's resolved_training and the run record keep it).
    reachability = early_stop_reachability(cfg)
    for warning in reachability["warnings"]:
        print(f"[train] warning: {warning}")
    # Last pre-output check: a refusal leaves the directory untouched,
    # and an opted-in rotation only happens once every config-only check
    # above passed (algo, model kwargs, device, evaluation, eval-stream,
    # diagnosis and gate settings, worker kind and update floor,
    # on-policy rollout geometry, warm start, monitor keys, reset
    # options, sync target), so a misconfigured retry cannot strand the
    # previous attempt. Checks that need the constructed evaluators (the
    # selection-metric probe, the gate callback's value checks) and the
    # ladder certification still run after config.json is written.
    _check_log_dir_reuse(cfg)

    os.makedirs(cfg.log_dir, exist_ok=True)
    write_run_config(cfg, cfg.log_dir, seed_plan=seed_plan)
    run = _RunLifecycle(
        cfg, preflight_warnings=reachability["warnings"], sync_dir=sync_target
    )
    try:
        model = _train_in_log_dir(
            cfg,
            run,
            env_attr_schedule_callbacks=env_attr_schedule_callbacks,
            warm_start_artifacts=warm_start_artifacts,
            monitor_info_keywords=monitor_info_keywords,
            seed_plan=seed_plan,
            train_worker_wrapper=train_worker_wrapper,
            closing_eval_callback=closing_eval_callback,
        )
    except BaseException as error:
        run.close(error)
        raise
    run.close(None)
    return model


def _train_in_log_dir(
    cfg: TrainConfig,
    run: _RunLifecycle,
    *,
    env_attr_schedule_callbacks: tuple[LinearEnvAttrScheduleCallback, ...],
    warm_start_artifacts: _WarmStartArtifacts | None,
    monitor_info_keywords: tuple[str, ...],
    seed_plan: SeedPlan,
    train_worker_wrapper: Callable[[Env], Env] | None,
    closing_eval_callback: Callable[[dict[str, Any], dict[str, Any]], None] | None,
) -> BaseAlgorithm:
    """``train()`` once ``config.json`` and the running record exist.

    Builds the envs, callbacks and model, runs ``learn()`` and its
    epilogue (or the interrupt / crash salvage), and reports the
    outcome to ``run``; every env and the SB3 logger are closed before
    it returns or raises, so ``train()`` can seal the directory next.
    """
    start_time = time.monotonic()

    if cfg.ladder_certification is not None:
        # Certify the gate's ladder against fresh env_fn() instances
        # BEFORE any worker fleet is built: the report must exist even
        # if the run later dies, and a malformed spec (or enforce=true
        # on a failing ladder) should stop the run in seconds, not
        # after a fleet of MuJoCo envs has been constructed.
        from courtside_dynamics.training.ladder_certification import (
            run_startup_certification,
        )

        run_startup_certification(
            cfg, artifact_path(cfg.log_dir, "ladder_certification")
        )

    # ``check_env`` replays several reset/step cycles; running it on every
    # worker repeats the same verdict. Training and evaluation factories may
    # intentionally differ in reset distribution, though, so check the first
    # instance from each profile independently.
    train_env_checked = False
    eval_env_checked = False
    resolved_eval_env_fn = cfg.eval_env_fn or cfg.env_fn

    def checked_train_env_fn():
        nonlocal train_env_checked
        env = cfg.env_fn()
        if not train_env_checked:
            check_env(env)
            train_env_checked = True
        return env

    def checked_eval_env_fn():
        nonlocal eval_env_checked
        env = resolved_eval_env_fn()
        if not eval_env_checked:
            check_env(env)
            eval_env_checked = True
        return env

    opened_envs: list[VecEnv] = []
    sb3_logger: Logger | None = None
    try:
        # Extra per-episode columns (e.g. episode-cumulative counters)
        # in every worker's monitor CSV; None keeps SB3's plain r,l,t
        # rows.
        train_monitor_kwargs = (
            {"info_keywords": monitor_info_keywords}
            if monitor_info_keywords
            else None
        )
        if cfg.vec_env == "subproc":
            # The workers build their envs in their own processes, so
            # the one-time check runs here on a throwaway instance (a
            # seeded reset fully re-initializes every shipped env, so
            # the workers' streams match the in-process run's, whose
            # worker 0 is the checked instance).
            probe_env = cfg.env_fn()
            try:
                check_env(probe_env)
            finally:
                probe_env.close()
            train_env = make_vec_env(
                cfg.env_fn,
                n_envs=cfg.n_envs,
                seed=seed_plan.trainer,
                monitor_dir=artifact_path(cfg.log_dir, "monitor_dir"),
                monitor_kwargs=train_monitor_kwargs,
                wrapper_class=train_worker_wrapper,
                vec_env_cls=DummyDtypeSubprocVecEnv,
            )
        else:
            train_env = make_vec_env(
                checked_train_env_fn,
                n_envs=cfg.n_envs,
                seed=seed_plan.trainer,
                monitor_dir=artifact_path(cfg.log_dir, "monitor_dir"),
                monitor_kwargs=train_monitor_kwargs,
                wrapper_class=train_worker_wrapper,
            )
        opened_envs.append(train_env)

        # PPO benefits from return normalization; SAC's auto-tuned alpha
        # interacts poorly with it. ``normalize_reward=None`` picks the
        # per-algo default; True/False forces the choice.
        norm_reward = _resolved_norm_reward(cfg)
        use_vec_normalize = cfg.normalize_obs or norm_reward
        # An on-policy run that normalizes rewards discounts the
        # normalizer's return at the model's gamma (PPO plan Step 7);
        # every other run keeps VecNormalize's default, so the SAC
        # family's pickled statistics are untouched. All four
        # normalizers get it, so a synced evaluation normalizer never
        # disagrees with the one it copies.
        normalizer_gamma = _reward_normalizer_gamma(cfg)
        gamma_kwargs: dict[str, Any] = (
            {} if normalizer_gamma is None else {"gamma": normalizer_gamma}
        )
        if use_vec_normalize:
            if warm_start_artifacts is not None:
                train_env = _load_warm_start_normalizer(
                    train_env,
                    warm_start_artifacts,
                    cfg,
                    norm_reward=norm_reward,
                    gamma=normalizer_gamma,
                )
            else:
                train_env = SelectiveVecNormalize(
                    train_env,
                    norm_obs=cfg.normalize_obs,
                    norm_reward=norm_reward,
                    clip_obs=cfg.clip_obs,
                    clip_reward=cfg.clip_reward,
                    normalize_obs_excluded_indices=(cfg.normalize_obs_excluded_indices),
                    **gamma_kwargs,
                )
            opened_envs[-1] = train_env

        def _build_eval_vec_env(
            n_workers: int, seed: int | None, *, use_eval_vec_env: bool = True
        ) -> VecEnv:
            # Eval envs always read the env's true reward (norm_reward=False)
            # and freeze the running stats (training=False); each evaluator
            # syncs obs_rms/ret_rms from train_env before running.
            nonlocal eval_env_checked
            if n_workers > 1:
                if not eval_env_checked:
                    probe = resolved_eval_env_fn()
                    try:
                        check_env(probe)
                    finally:
                        probe.close()
                    eval_env_checked = True
                base: VecEnv = make_vec_env(
                    resolved_eval_env_fn,
                    n_envs=n_workers,
                    seed=seed,
                    vec_env_cls=SubprocEvalVecEnv,
                )
            elif use_eval_vec_env:
                base = make_vec_env(
                    checked_eval_env_fn,
                    n_envs=1,
                    seed=seed,
                    vec_env_cls=DummyEvalVecEnv,
                )
            else:
                base = make_vec_env(
                    checked_eval_env_fn,
                    n_envs=1,
                    seed=seed,
                )
            opened_envs.append(base)
            if use_vec_normalize:
                wrapped = SelectiveVecNormalize(
                    base,
                    norm_obs=cfg.normalize_obs,
                    norm_reward=False,
                    clip_obs=cfg.clip_obs,
                    training=False,
                    normalize_obs_excluded_indices=(
                        cfg.normalize_obs_excluded_indices
                    ),
                    **gamma_kwargs,
                )
                opened_envs[-1] = wrapped
                return wrapped
            return base

        # SB3's EvalCallback warns if type(eval_env) != type(training_env),
        # and neither EvalCallback nor closing evaluate_policy uses EvalVecEnv
        # primitives, so keep eval_env a stock DummyVecEnv.
        eval_env = _build_eval_vec_env(
            1, seed_plan.reward_and_closing_worker, use_eval_vec_env=False
        )

        def _calls(env_steps: int) -> int:
            return _env_steps_to_calls(env_steps, cfg.n_envs)

        # When a headline task metric is declared (and the info-dict
        # evaluator is on), InfoDictEvalCallback owns best-model
        # selection, early stopping, and evaluations.npz; SB3's reward
        # EvalCallback is retired (otherwise historical reward-based
        # selection stands). Rationale: run 20260712_190054's
        # reward-selected "best" model completed zero rallies -- reward
        # and the task metric can diverge, and the artifacts must follow
        # the task metric when the recipe names one.
        headline_selection = bool(cfg.info_dict_eval and cfg.headline_key)

        # Evaluation-stream verbosity is decoupled from the algorithm's
        # so a run can get one line per evaluation without SB3's
        # per-rollout table; None follows cfg.verbose.
        eval_verbose = (
            cfg.verbose if cfg.eval_verbose is None else cfg.eval_verbose
        )

        # Under headline selection, SB3's reward EvalCallback is
        # reporting-only while InfoDictEvalCallback already collects
        # per-episode returns and lengths for its reward tie-break.
        # Retire EvalCallback unconditionally under headline selection:
        # ``final_info_eval`` owns evaluations.npz when enabled (the
        # goal-task stream on a gated curriculum), and ``info_eval``
        # owns it otherwise -- eliminating the redundant rollout pass
        # and upgrading evaluations.npz to the full episode budget.
        retire_reward_eval = _retires_reward_eval(cfg)
        merge_reward_eval_into_final = _merges_reward_eval_into_final(cfg)
        final_eval_episodes = cfg.final_eval_episodes
        if final_eval_episodes is None:
            if merge_reward_eval_into_final:
                # One stream now scores the goal task, so give it the full
                # episode budget rather than the // 2 reporting sample the
                # split streams used. The old reward stream's 5 episodes
                # had a standard error of ~0.8-1.1 bounces at run
                # 20260721_004722's per-episode spread -- it could not
                # resolve the 0.30 -> 0.98 -> 1.76 transfer curve at all.
                # Costs ~10 episodes per evaluation over the two streams
                # it replaces, for a 6x larger sample on the campaign's
                # actual target metric.
                final_eval_episodes = cfg.n_eval_episodes
            else:
                # Two streams still split the work: keep the historical
                # reporting-sample size so unmerged runs are unchanged.
                final_eval_episodes = max(1, cfg.n_eval_episodes // 2)

        on_new_best: BaseCallback | None = None
        if not headline_selection:
            on_new_best = _SaveBestOnNewBest(
                artifact_path(cfg.log_dir, "best_model"),
                (
                    artifact_path(cfg.log_dir, "best_vec_normalize")
                    if use_vec_normalize
                    else None
                ),
                meta_path=artifact_path(cfg.log_dir, "best_model_meta"),
                ledger=run.best_ledger,
                record_n_updates=True,
            )

        # PPO plan Step 6: an on-policy run's early stops wait until its
        # policy has had min_policy_updates_before_stop updates. 0 for
        # the off-policy family, whose warm-ups stay exactly as wired.
        update_floor_evals = _policy_update_floor_evals(cfg)

        def _floored_warmup(label: str, evals: int) -> int:
            # No floor (the off-policy family, K = 0): the warm-up goes
            # to its callback untouched, which validates it as before.
            if update_floor_evals == 0 or evals >= update_floor_evals:
                return evals
            print(
                f"[train] {label} raised from {evals} to "
                f"{update_floor_evals} evaluations: no early stop may fire "
                f"before {cfg.min_policy_updates_before_stop} policy "
                f"updates (rollouts of {_rollout_env_steps(cfg):,} env "
                f"steps, an evaluation every {cfg.eval_freq:,})"
            )
            return update_floor_evals

        after_eval: BaseCallback | None = None
        if (
            not headline_selection
            and cfg.early_stop_patience is not None
            and cfg.early_stop_patience > 0
        ):
            # min_evals = patience gives the run a warm-up of the same
            # length as the patience window, so at least 2N evaluations
            # happen before the stop can fire. verbose=1 so the stop
            # reason is visible in the Colab cell output (and the
            # subclass records it for the summary and the run record).
            after_eval = _StopOnNoRewardImprovement(
                max_no_improvement_evals=cfg.early_stop_patience,
                min_evals=_floored_warmup(
                    "early_stop_patience's warm-up (min_evals)",
                    cfg.early_stop_patience,
                ),
                verbose=1,
            )

        # InfoDictEvalCallback joins ``best_model.zip`` onto its save
        # directory itself, so it is pointed at the layout's model/
        # folder; EvalCallback writes ``evaluations.npz`` inside
        # ``log_path``, i.e. metrics/. EvalCallback never saves the best
        # model itself: under reward selection on_new_best does, without
        # SB3's in-place write.
        best_model_dir = os.path.dirname(artifact_path(cfg.log_dir, "best_model"))
        eval_callback: EvalCallback | None = None
        if not retire_reward_eval:
            eval_callback = EvalCallback(
                eval_env,
                best_model_save_path=None,
                log_path=os.path.dirname(
                    artifact_path(cfg.log_dir, "evaluations")
                ),
                render=False,
                deterministic=True,
                n_eval_episodes=cfg.n_eval_episodes,
                eval_freq=_calls(cfg.eval_freq),
                callback_on_new_best=on_new_best,
                callback_after_eval=after_eval,
                verbose=eval_verbose,
            )

        callbacks: list[BaseCallback] = []
        if cfg.snapshot_evals:
            # First: each snapshot is taken before any evaluator, gate
            # or checkpoint callback runs at its step.
            callbacks.append(
                _SnapshotOnEvaluation(
                    artifact_path(cfg.log_dir, "snapshots_dir"),
                    run_id=run.run_id,
                    eval_freq=_calls(cfg.eval_freq),
                )
            )
        if eval_callback is not None:
            callbacks.append(eval_callback)
        # Bound outside the gated-construction branch so the interrupt
        # salvage path can finalize the gate's stage history (or skip
        # cleanly for non-gated runs).
        gate_callback: PerformanceGatedEnvStagesCallback | None = None
        if cfg.checkpoint_freq > 0:
            callbacks.append(
                _AtomicCheckpointCallback(
                    save_freq=_calls(cfg.checkpoint_freq),
                    save_path=artifact_path(cfg.log_dir, "checkpoints_dir"),
                    name_prefix=cfg.name_prefix,
                    save_vecnormalize=use_vec_normalize,
                )
            )
        if cfg.checkpoint_diagnosis is not None:
            # Keys and checkpoint_freq validated by the pre-flight
            # _validate_callback_config.
            diagnosis_cfg = dict(cfg.checkpoint_diagnosis)
            from courtside_dynamics.training.paddle_diagnosis import (
                DiagnosisProbeCallback,
            )

            callbacks.append(
                DiagnosisProbeCallback(
                    run_id=run.run_id,
                    save_dir=artifact_path(cfg.log_dir, "diagnosis_dir"),
                    save_freq=_calls(cfg.checkpoint_freq),
                    episodes=int(diagnosis_cfg.get("episodes", 30)),
                    seed_start=int(diagnosis_cfg.get("seed_start", 5200)),
                    # The run's own evaluation factory, so an [env]
                    # override reaches the diagnosis env too (the
                    # instrument must measure the task this run trains
                    # on, not the stock definition).
                    env_fn=resolved_eval_env_fn,
                    verbose=cfg.verbose,
                )
            )
        if run.mirror is not None and cfg.checkpoint_freq > 0:
            # After the checkpoint and its diagnosis, so each mirror
            # pass carries them (experiments.sync; TrainConfig.sync_dir).
            callbacks.append(
                _MirrorRunDirCallback(run, save_freq=_calls(cfg.checkpoint_freq))
            )
        if cfg.record_video and cfg.video_freq > 0:
            callbacks.append(
                VideoRecordCallback(
                    env_fn=resolved_eval_env_fn,
                    save_path=artifact_path(cfg.log_dir, "videos_dir"),
                    video_length=cfg.video_length,
                    save_freq=_calls(cfg.video_freq),
                    name_prefix=cfg.name_prefix,
                    csv_header=cfg.csv_header,
                    info_row_fn=cfg.info_row_fn,
                    seed=seed_plan.video,
                )
            )
        info_eval_env = None
        if cfg.info_dict_eval:
            info_eval_env = _build_eval_vec_env(
                len(seed_plan.info_workers), seed_plan.info_workers[0]
            )
            if headline_selection:
                # Selection duty: full episode count (a //4 sample
                # quantizes bounce_count_ep_mean into sevenths at the
                # default 30 episodes -- too noisy to pick checkpoints
                # by), plus the lexicographic best score with reward
                # as the last tie-break unless the recipe overrides
                # the keys.
                selection_kwargs: dict[str, Any] = {
                    "best_metric_keys": _selection_metric_keys(cfg),
                    "best_model_save_path": best_model_dir,
                    "best_ledger": run.best_ledger,
                    "best_metric_min_delta": cfg.best_metric_min_delta,
                    "confirm_best": cfg.confirm_best_eval,
                    "degenerate_flat_keys": cfg.degenerate_flat_keys,
                }
                if cfg.early_stop_degenerate_evals > 0:
                    selection_kwargs["degenerate_stop_evals"] = (
                        cfg.early_stop_degenerate_evals
                    )
                    selection_kwargs["degenerate_guard_keys"] = tuple(
                        cfg.degenerate_guard_keys
                    )
                    # Derived from the schedules' hold when unset (see
                    # _degenerate_warmup_evals, which the run record's
                    # reachability check shares).
                    selection_kwargs["degenerate_min_evals"] = (
                        _floored_warmup(
                            "degenerate_min_evals",
                            _degenerate_warmup_evals(
                                cfg, env_attr_schedule_callbacks
                            ),
                        )
                    )
                if (
                    cfg.early_stop_patience is not None
                    and cfg.early_stop_patience > 0
                ):
                    selection_kwargs["early_stop_patience"] = (
                        cfg.early_stop_patience
                    )
                    # At least a full patience window at the final
                    # scheduled distribution (see
                    # _headline_patience_warmup_evals).
                    selection_kwargs["early_stop_min_evals"] = (
                        _floored_warmup(
                            "early_stop_patience's warm-up (min_evals)",
                            _headline_patience_warmup_evals(
                                cfg, env_attr_schedule_callbacks
                            ),
                        )
                    )
            else:
                # Reporting only: a quarter of the eval budget keeps
                # the extra rollout pass cheap.
                selection_kwargs = {}
            info_eval_callback = InfoDictEvalCallback(
                eval_env=info_eval_env,
                n_eval_episodes=seed_plan.info_episodes,
                eval_freq=_calls(cfg.eval_freq),
                phase_key=cfg.phase_key,
                phase_labels=cfg.phase_labels,
                success_key=cfg.success_key,
                success_threshold=cfg.success_threshold,
                info_keys=cfg.info_eval_keys,
                terminal_info_keys=cfg.info_eval_terminal_keys,
                episode_distribution_keys=cfg.info_eval_distribution_keys,
                episode_survival_thresholds=(
                    cfg.info_eval_survival_thresholds
                ),
                csv_path=artifact_path(cfg.log_dir, "eval_info_csv"),
                # Owns evaluations.npz under headline selection whenever
                # final_info_eval is off (replacing the retired reward
                # EvalCallback without extra rollouts).
                evaluations_npz_path=(
                    artifact_path(cfg.log_dir, "evaluations")
                    if (retire_reward_eval and not merge_reward_eval_into_final)
                    else None
                ),
                # Headline selection retired the reward EvalCallback,
                # and with it the only periodic progress line a run
                # printed. Forward the evaluation verbosity so
                # `eval_verbose=1` restores a per-evaluation heartbeat.
                verbose=eval_verbose,
                # Paired evaluation: every evaluation replays the same
                # feeds. None (no explicit eval_seed, and no
                # eval_reset_options to derive one for; see
                # resolve_eval_seed) keeps the legacy unpaired stream.
                eval_seed=seed_plan.streams["eval_info"],
                eval_reset_options=cfg.eval_reset_options,
                # Count updates already applied to the evaluated policy.
                record_n_updates=True,
                **selection_kwargs,
            )
            if (
                headline_selection
                or cfg.success_key is not None
                or cfg.performance_gate is not None
            ):
                # Refuse a misspelled key before the first rollout.
                # The gate stamps its
                # stage index as a context metric at training start.
                _validate_eval_metric_keys(
                    cfg,
                    info_eval_callback,
                    _probe_eval_info_keys(resolved_eval_env_fn),
                    context_names=(
                        (STAGE_CONTEXT_METRIC,)
                        if cfg.performance_gate is not None
                        else ()
                    ),
                )
            callbacks.append(info_eval_callback)
            if cfg.performance_gate is not None:
                # Ordered after the info-eval callback so a trigger sees
                # that same trigger's fresh metrics. Unknown and missing
                # keys were refused by the pre-flight
                # _validate_callback_config.
                gate_spec = dict(cfg.performance_gate)
                gate_callback = PerformanceGatedEnvStagesCallback(
                    stages=gate_spec["stages"],
                    metric_key=gate_spec["metric_key"],
                    threshold=gate_spec["threshold"],
                    sustain_evals=gate_spec["sustain_evals"],
                    promotion_rule=gate_spec.get(
                        "promotion_rule", "consecutive"
                    ),
                    advance_update_pause_steps=gate_spec.get(
                        "advance_update_pause_steps", 0
                    ),
                    clear_replay_buffer_on_advance=gate_spec.get(
                        "clear_replay_buffer_on_advance", False
                    ),
                    reset_entropy_on_advance=gate_spec.get(
                        "reset_entropy_on_advance", False
                    ),
                    entropy_reset_value=gate_spec.get(
                        "entropy_reset_value"
                    ),
                    stage_eval_budget=gate_spec.get("stage_eval_budget"),
                    stage_eval_budget_action=gate_spec.get(
                        "stage_eval_budget_action", "stop"
                    ),
                    info_eval=info_eval_callback,
                    # Per-stage champion archive + history report:
                    # without these, every advance's selection reset
                    # lets the next stage's first eval overwrite the
                    # departing stage's best_model.zip. config.json is
                    # copied alongside each archived triple so a stage
                    # dir is a valid warm-start source.
                    stage_bests_dir=artifact_path(
                        cfg.log_dir, "stage_bests_dir"
                    ),
                    stage_history_path=artifact_path(
                        cfg.log_dir, "curriculum_stages"
                    ),
                    run_config_path=artifact_path(cfg.log_dir, "config"),
                    verbose=cfg.verbose,
                )
                callbacks.append(gate_callback)
            if cfg.final_info_eval:
                # Honest final-task metrics on the recipe's unmodified
                # eval configuration; deliberately NOT registered with
                # the performance gate.
                final_info_env = _build_eval_vec_env(1, seed_plan.final_info_worker)
                callbacks.append(
                    InfoDictEvalCallback(
                        eval_env=final_info_env,
                        n_eval_episodes=final_eval_episodes,
                        eval_freq=_calls(cfg.eval_freq),
                        log_prefix="eval_info_final",
                        record_n_updates=True,
                        # Owns evaluations.npz when the reward evaluator
                        # was retired into this stream.
                        evaluations_npz_path=(
                            artifact_path(cfg.log_dir, "evaluations")
                            if merge_reward_eval_into_final
                            else None
                        ),
                        phase_key=cfg.phase_key,
                        phase_labels=cfg.phase_labels,
                        success_key=cfg.success_key,
                        success_threshold=cfg.success_threshold,
                        info_keys=cfg.info_eval_keys,
                        terminal_info_keys=cfg.info_eval_terminal_keys,
                        episode_distribution_keys=(
                            cfg.info_eval_distribution_keys
                        ),
                        episode_survival_thresholds=(
                            cfg.info_eval_survival_thresholds
                        ),
                        csv_path=artifact_path(
                            cfg.log_dir, "eval_info_final_csv"
                        ),
                        # Same heartbeat on the goal-task stream; the
                        # callback's log_prefix keeps the two lines
                        # apart in the cell output.
                        verbose=eval_verbose,
                        # Deliberately unpaired (no eval_seed, hence no
                        # reset options): pairing is for the matched
                        # stream's eval-to-eval comparisons, while this
                        # stream is the unbiased final-config estimate
                        # and must draw fresh episodes every evaluation
                        # (docs/DECISIONS.md, "Unpaired evaluation is
                        # the root of the gate noise"; review
                        # rl_pipeline_review_20260828 section 2.8).
                        eval_seed=None,
                        eval_reset_options=None,
                    )
                )
        # (performance_gate / final_info_eval without info_dict_eval were
        # refused by the pre-flight _validate_callback_config.)
        callbacks.extend(env_attr_schedule_callbacks)
        if cfg.action_noise_floor is not None:
            callbacks.append(ActionNoiseFloorCallback(cfg.action_noise_floor))
        bound_cost: ActionBoundCostCallback | None = None
        if cfg.action_bound_cost is not None:
            bound_cost = ActionBoundCostCallback(
                cfg.action_bound_cost, cfg.action_bound_ramp_steps
            )
            callbacks.append(bound_cost)
        callbacks.extend(cfg.extra_callbacks)
        # Evaluation wall clock for the run record's eval share.
        for callback in callbacks:
            if isinstance(callback, (EvalCallback, InfoDictEvalCallback)):
                run.eval_clock.watch(callback)

        # The trainer owns the RNG. Verbosity remains overridable.
        model_kwargs = dict(cfg.model_kwargs)
        if seed_plan.trainer is not None:
            model_kwargs["seed"] = seed_plan.trainer
        model_kwargs.setdefault("verbose", cfg.verbose)
        effective_verbose = model_kwargs["verbose"]
        # Who acts while a warm start's fresh replay buffer refills
        # (may set use_sde_at_warmup; None unless SAC-family warm start).
        warm_start_warmup = _resolve_warm_start_warmup(cfg, model_kwargs)

        # Load the source before constructing the target. SB3 restores the saved
        # source seed while loading; constructing the fresh target afterwards
        # re-establishes cfg.seed for the new run's stochastic sequence.
        source_model: BaseAlgorithm | None = None
        if warm_start_artifacts is not None:
            source_algo_name = str(
                warm_start_artifacts.source_config["train_config"]["algo"]
            )
            source_model = _resolve_algo(source_algo_name).load(
                str(warm_start_artifacts.model_path),
                device="cpu",
            )
            check_task_identity(
                source_model.observation_space, train_env.observation_space, label="policy"
            )
            check_for_correct_spaces(
                train_env,
                source_model.observation_space,
                source_model.action_space,
            )

        # PPO plan Step 8: an on-policy MLP run with no device asked for
        # trains on the CPU (recorded in config.json's resolved_training).
        device, device_source = _device_request(cfg)
        if device_source == "on_policy_mlp_cpu_default":
            model_kwargs["device"] = device
        model = _build_algo(
            cfg.algo,
            train_env,
            cfg.log_dir,
            policy=cfg.policy,
            **model_kwargs,
        )
        run.model = model
        if model.seed != seed_plan.trainer:
            raise RuntimeError(
                f"model seed {model.seed!r} differs from the recorded trainer "
                f"seed {seed_plan.trainer!r}"
            )
        _check_model_device(model, cfg.require_device)
        if cfg.info_dict_eval and not cfg.performance_gate:
            _check_inloop_eval_device(model, inloop_eval_device(cfg))
        if normalizer_gamma is not None:
            # The normalizer was built before the model it serves; fail
            # rather than train on a horizon the model does not use.
            assert isinstance(train_env, VecNormalize)
            model_gamma = float(getattr(model, "gamma", float("nan")))
            if train_env.gamma != model_gamma:
                raise RuntimeError(
                    f"the reward normalizer discounts at gamma "
                    f"{train_env.gamma}, but the built model uses "
                    f"{model_gamma}"
                )
        transferred_log_ent_coef: float | None = None
        if source_model is not None:
            if type(source_model.policy) is not type(model.policy):
                raise ValueError("source and target policy classes differ")
            # PPO policies own a single optimizer; SAC splits actor and
            # critic. Either way the fresh target's optimizers must be
            # stateless before the weight transfer -- optimizer moments
            # are deliberately NOT carried over. (``Any``-typed access:
            # nn.Module.__getattr__ erases the submodule types.)
            policy_any: Any = model.policy
            fresh_optimizers = (
                (policy_any.actor.optimizer, policy_any.critic.optimizer)
                if hasattr(model.policy, "actor")
                else (policy_any.optimizer,)
            )
            if any(optimizer.state for optimizer in fresh_optimizers):
                raise RuntimeError(
                    "fresh target optimizer unexpectedly has state"
                )
            # For SAC, policy.state_dict() covers actor, critic, AND the
            # critic target networks, so the transfer resumes from a
            # self-consistent TD state rather than fresh random targets.
            model.policy.load_state_dict(source_model.policy.state_dict(), strict=True)
            assert cfg.warm_start is not None
            # PPO plan Step 9: an on-policy target may restart its
            # exploration noise at its own log_std_init (refused for the
            # SAC family by _prepare_warm_start).
            log_std_reset_to: float | None = None
            if cfg.warm_start.reset_log_std:
                log_std_reset_to = _reset_policy_log_std(model)
            # SAC's auto-tuned entropy temperature lives on the algorithm,
            # not the policy. A fresh "auto" restarts at ent_coef=1.0 --
            # a huge entropy bonus that would churn a converged policy
            # (run 20260721_004722's coefficient sat at ~0.0009) -- so a
            # matching auto source hands its temperature over. Mixing
            # auto and fixed entropy across the boundary is a config
            # contradiction; fail rather than guess.
            source_log_ent = getattr(source_model, "log_ent_coef", None)
            target_log_ent = getattr(model, "log_ent_coef", None)
            if (source_log_ent is None) != (target_log_ent is None):
                raise ValueError(
                    "warm-start source and target entropy configurations "
                    "differ (auto-tuned vs fixed ent_coef)"
                )
            log_ent_coef_skipped = False
            if source_log_ent is not None and target_log_ent is not None:
                if cfg.warm_start.transfer_log_ent_coef:
                    target_log_ent.data.copy_(
                        source_log_ent.data.to(target_log_ent.device)
                    )
                    transferred_log_ent_coef = float(
                        target_log_ent.detach().exp().item()
                    )
                else:
                    # The temperature-skip warm start: keep the target's own
                    # auto init so exploration restarts live instead of
                    # inheriting the source's collapsed temperature.
                    log_ent_coef_skipped = True

            assert warm_start_artifacts is not None
            assert isinstance(train_env, VecNormalize)
            source_env = warm_start_artifacts.source_config["env"]
            source_curriculum = source_env.get("curriculum")
            assert not isinstance(train_env.obs_rms, dict)
            # An on-policy policy's exploration noise is its log_std
            # parameter: named apart from the rest of the state dict as
            # transferred or reset (PPO plan Step 9).
            on_policy_log_std: dict[str, Any] = {}
            if _is_on_policy(cfg):
                on_policy_log_std["reset_log_std"] = cfg.warm_start.reset_log_std
                if log_std_reset_to is not None:
                    on_policy_log_std["log_std_reset_value"] = log_std_reset_to
            initialization = {
                "mode": "policy_and_observation_stats",
                "source_run_dir": str(warm_start_artifacts.source_run_dir),
                "snapshot_step": cfg.warm_start.snapshot_step,
                "source_artifacts": {
                    name: {
                        # The located path: model/ for new-layout sources,
                        # the flat root for legacy runs.
                        "path": str(path),
                        "sha256": warm_start_artifacts.source_hashes[name],
                    }
                    for name, path in zip(
                        warm_start_artifact_names(cfg.warm_start.snapshot_step),
                        (
                            warm_start_artifacts.model_path,
                            warm_start_artifacts.normalizer_path,
                            warm_start_artifacts.config_path,
                        ),
                        strict=True,
                    )
                },
                "source": {
                    # The source's OWN algo (a DemoSAC target may start
                    # from a plain-SAC lineage; provenance says which).
                    "algo": str(
                        warm_start_artifacts.source_config["train_config"]["algo"]
                    ).upper(),
                    "checkpoint_verified": warm_start_artifacts.checkpoint_verified,
                    "run_id": warm_start_artifacts.source_run_id,
                    "environment_class": source_env.get("class"),
                    "curriculum": source_curriculum,
                    "model_num_timesteps": int(source_model.num_timesteps),
                    "policy_class": type(source_model.policy).__name__,
                },
                "target": {
                    "algo": cfg.algo.upper(),
                    "environment_class": warm_start_artifacts.target_env_class,
                    "curriculum": warm_start_artifacts.target_curriculum,
                    "policy_class": type(model.policy).__name__,
                },
                "transferred": [
                    "policy.state_dict",
                    *(
                        ["policy.log_std"]
                        if on_policy_log_std and log_std_reset_to is None
                        else []
                    ),
                    "vec_normalize.obs_rms",
                    *(
                        ["log_ent_coef"]
                        if transferred_log_ent_coef is not None
                        else []
                    ),
                ],
                "reset": [
                    "policy.optimizer_state",
                    "learning_rate_and_progress_schedule",
                    "num_timesteps",
                    (
                        "replay_buffer"
                        if cfg.algo.upper() in _OFF_POLICY_ALGOS
                        else "rollout_buffer"
                    ),
                    "vec_normalize.ret_rms",
                    "vec_normalize.returns",
                    "logger_and_callback_state",
                    *(["log_ent_coef"] if log_ent_coef_skipped else []),
                    *(["policy.log_std"] if log_std_reset_to is not None else []),
                ],
                "transfer_log_ent_coef": (
                    cfg.warm_start.transfer_log_ent_coef
                    if cfg.warm_start is not None
                    else True
                ),
                **on_policy_log_std,
                **(
                    {"transferred_ent_coef": transferred_log_ent_coef}
                    if transferred_log_ent_coef is not None
                    else {}
                ),
                "normalize_obs_excluded_indices": list(
                    cfg.normalize_obs_excluded_indices
                ),
                "reset_observation_indices": list(
                    cfg.warm_start.reset_observation_indices
                    if cfg.warm_start is not None
                    else ()
                ),
                "reset_observation_values": list(
                    warm_start_artifacts.reset_observation_values
                ),
                "observation_rms_count": float(train_env.obs_rms.count),
                "freeze_normalizer": cfg.warm_start.freeze_normalizer,
                "reward_statistics_reset": True,
                "optimizer_state_transferred": False,
                # "verified", or why only the shape check stood.
                "observation_fingerprint": (
                    warm_start_artifacts.observation_fingerprint
                ),
                # Who acted during the learning_starts refill (SAC
                # family only; PPO has no warmup phase).
                **(
                    {"warmup": warm_start_warmup}
                    if warm_start_warmup is not None
                    else {}
                ),
            }
            update_run_config_with_initialization(initialization, cfg.log_dir)
            del source_model

        # Route SB3's own diagnostics (SAC ent_coef/actor/critic losses, PPO
        # explained_variance/approx_kl, ...) to a CSV alongside TensorBoard so
        # the run directory is self-diagnosing after the Colab runtime is gone.
        # ``progress.csv`` is read back by stage_summary + plot_training_health;
        # it lives directly in metrics/ (pandas-readable metrics, not TB event
        # data) while the event files go to metrics/tensorboard, so the two
        # formats get their own directories instead of SB3's shared folder.
        # set_logger marks the logger custom, so SB3's learn() leaves it intact
        # instead of resetting to its default (TensorBoard-only) configuration.
        tensorboard_dir = artifact_path(cfg.log_dir, "tensorboard_dir")
        output_formats = [
            make_output_format(
                "csv",
                os.path.dirname(artifact_path(cfg.log_dir, "progress_csv")),
            ),
            make_output_format("tensorboard", tensorboard_dir),
        ]
        if effective_verbose:
            output_formats.append(make_output_format("stdout", tensorboard_dir))
        sb3_logger = _TrainingLogger(folder=tensorboard_dir, output_formats=output_formats)
        model.set_logger(sb3_logger)
        if isinstance(model, DemoSAC):
            # DemoSAC builds its demo buffer lazily at the first learn()
            # (so inference loaders never need the library file), and
            # demo_transitions is only known once it has. learn() is
            # next anyway, so build it now: the resolved_model block
            # written below must record the transitions this run
            # actually trains on, not the pre-load 0. A no-op with the
            # demo surface off.
            model._ensure_demo_loaded()
        update_run_config_with_model(model, cfg.log_dir)

        interrupted = False
        try:
            try:
                model.learn(
                    total_timesteps=cfg.total_timesteps,
                    callback=_TrainingCallbacks(callbacks, _calls(cfg.eval_freq), eval_callback),
                    reset_num_timesteps=True,
                    progress_bar=False,
                )
            except KeyboardInterrupt:
                # A stopped Colab cell / ^C shouldn't vaporize hours of
                # training. Salvage the run below: the model, normalization
                # stats, the gate's stage history, final eval, and summary
                # (marked "interrupted") so the run dir stays
                # self-describing.
                interrupted = True
                print(
                    "Training interrupted -- saving final_model and summary "
                    "for the partial run."
                )
            except Exception as error:
                # Any other exception out of learn() -- an I/O error on
                # the Drive mount, an env or callback bug -- used to skip
                # the whole epilogue and lose hours of training. Salvage
                # the policy, normalizer, and a "crashed" summary, then
                # re-raise: the run must still fail loudly.
                print(
                    f"Training crashed ({error!r}) -- saving final_model "
                    f"and the normalizer before re-raising."
                )
                run.note_outcome(
                    run_records.CRASHED, f"crashed: {error!r}", model, error=error
                )
                _salvage_crashed_run(
                    cfg,
                    model,
                    train_env,
                    gate_callback=gate_callback,
                    start_time=start_time,
                    error=error,
                    best_unbound=run.best_ledger.unbound,
                )
                raise
            if interrupted:
                # Saves the model and normalizer before anything else,
                # each salvage step isolated (repo_review_20261016 train-2).
                interrupt_reason = (
                    f"interrupted: KeyboardInterrupt at "
                    f"{model.num_timesteps:,} of {cfg.total_timesteps:,} steps"
                )
                run.note_outcome(run_records.INTERRUPTED, interrupt_reason, model)
                _salvage_interrupted_run(
                    cfg,
                    model,
                    train_env,
                    eval_env,
                    gate_callback=gate_callback,
                    start_time=start_time,
                    stop_reason=interrupt_reason,
                    eval_clock=run.eval_clock,
                    best_unbound=run.best_ledger.unbound,
                )
                return model
            # Both algorithms may finish after their last scheduled dump.
            _flush_training_log(model)
            _save_final_model(model, cfg.log_dir)
            if _is_on_policy(cfg):
                # The training progress (SB3 n_updates, env steps trained
                # against the budget) exists only now; the off-policy
                # record stays the construction-time one.
                update_run_config_with_model(model, cfg.log_dir, progress=True)
            if use_vec_normalize:
                assert isinstance(train_env, VecNormalize)
                _save_final_normalizer(train_env, cfg.log_dir)
                # EvalCallback last synced eval_env's running stats up to
                # eval_freq steps ago; re-sync so the final eval normalizes
                # observations with the end-of-training statistics.
                sync_envs_normalization(train_env, eval_env)

            closing_started = time.monotonic()
            mean_reward, std_reward = evaluate_policy(
                model, eval_env, n_eval_episodes=cfg.n_eval_episodes,
                callback=closing_eval_callback,
            )
            run.eval_clock.closing_seconds += time.monotonic() - closing_started
            mean_reward_value = (
                sum(mean_reward) / len(mean_reward)
                if isinstance(mean_reward, list)
                else float(mean_reward)
            )
            std_reward_value = (
                sum(std_reward) / len(std_reward)
                if isinstance(std_reward, list)
                else float(std_reward)
            )
            print(
                f"Collected {model.num_timesteps:,} steps. SB3 n_updates "
                f"{model._n_updates:,}. Closing reward {mean_reward_value:.2f} "
                f"+/- {std_reward_value:.2f} over {cfg.n_eval_episodes} fresh episodes."
            )
            # Which guard ended a stopped-early run (patience on either
            # selection path, degenerate signal, stage budget). The
            # stopping callback printed it, but the console vanishes with
            # the Colab runtime; the summary and run record are the
            # durable record.
            stop_reason = _stop_reason_of(callbacks)
            status = run_records.COMPLETED
            if int(model.num_timesteps) >= cfg.total_timesteps:
                if stop_reason is not None and _is_on_policy(cfg):
                    # SB3 stops an on-policy run inside collect_rollouts,
                    # before the update that consumes the rollout: the
                    # final evaluation's rollout was collected, never
                    # trained on.
                    stop_reason = (
                        f"full_budget: collected all "
                        f"{cfg.total_timesteps:,} steps; the stop condition "
                        f"held at the final evaluation ({stop_reason}), so "
                        f"the last rollout's update was skipped "
                        f"(SB3 n_updates {model._n_updates})"
                    )
                elif stop_reason is not None:
                    # A callback can stop SAC before it consumes its
                    # last vector step or applies any gradient update.
                    stop_reason = (
                        f"full_budget: collected all {model.num_timesteps:,} "
                        f"steps. The stop condition held at the final "
                        f"evaluation ({stop_reason}), before the last rollout's "
                        f"update (SB3 n_updates {model._n_updates})"
                    )
            else:
                status = run_records.EARLY_STOP
                if stop_reason is None:
                    stop_reason = (
                        f"stopped_early: a callback ended training at "
                        f"{model.num_timesteps:,} of {cfg.total_timesteps:,} "
                        f"steps without recording a stop_reason"
                    )
            # stage_summary.txt keeps "completed" for an early stop (the
            # campaign resumes a leg only from that status); the run
            # record says which.
            write_run_summary(
                cfg,
                cfg.log_dir,
                final_mean_reward=mean_reward_value,
                final_std_reward=std_reward_value,
                duration_seconds=time.monotonic() - start_time,
                device=str(getattr(model, "device", "")) or None,
                status="completed",
                actual_timesteps=int(model.num_timesteps),
                stop_reason=stop_reason,
                n_updates=model._n_updates,
                best_unbound=run.best_ledger.unbound(),
            )
            run.note_outcome(status, stop_reason, model)
        finally:
            if bound_cost is not None:
                bound_cost.detach()  # SB3 does not after an interrupt or crash
            # Drain every opened VecEnv (including final_info_eval) exactly
            # once so the outer finally never double-closes them, and isolate
            # per-env errors so every remaining env closes before any error
            # propagates to the outer finally where sb3_logger still closes.
            close_error: Exception | None = None
            while opened_envs:
                opened_env = opened_envs.pop()
                try:
                    opened_env.close()
                except Exception as error:
                    if close_error is None:
                        close_error = error
            if close_error is not None:
                raise close_error

        return model
    finally:
        outer_close_error: Exception | None = None
        try:
            while opened_envs:
                opened_env = opened_envs.pop()
                try:
                    opened_env.close()
                except Exception as error:
                    if outer_close_error is None:
                        outer_close_error = error
        finally:
            if sb3_logger is not None:
                # Releases progress.csv and the TensorBoard event writer; a
                # campaign notebook runs several legs in one process and
                # would otherwise hold every earlier leg's handles open.
                sb3_logger.close()
        if outer_close_error is not None:
            raise outer_close_error
