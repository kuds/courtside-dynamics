"""Performance-gated curriculum stages for environment attributes.

Where :class:`LinearEnvAttrScheduleCallback` moves one attribute on a
timestep clock, this callback advances through a discrete ladder of
*stages* -- each a mapping of environment attributes to values -- and only
steps forward when an evaluation metric has cleared a threshold for a
sustained number of consecutive evaluations. Run 20260714_211111's
timestep schedule annealed difficulty regardless of whether the policy had
learned anything; a gated ladder advances exactly when the current stage
is mastered, and the sustain requirement keeps a single lucky evaluation
batch from promoting a policy that then faces the next stage from
weakness.
"""

from __future__ import annotations

import json
import numbers
import os
import shutil
import weakref
from collections import deque
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.on_policy_algorithm import OnPolicyAlgorithm
from stable_baselines3.common.vec_env import VecEnv

from courtside_dynamics.callbacks.info_dict_eval import InfoDictEvalCallback

if TYPE_CHECKING:
    from stable_baselines3.common.off_policy_algorithm import (
        OffPolicyAlgorithm,
    )

_PROMOTION_RULES = ("consecutive", "window_mean")

#: Active post-advance pause map: ``id(model) -> resume_gradient_steps``.
#: Kept out-of-band (never on ``model.__dict__``) so SB3's ``model.save``
#: neither serializes extra attributes nor freezes ``gradient_steps = 0``
#: into checkpoints saved during a pause.
_PAUSED_GRADIENT_STEPS: dict[int, int] = {}


def _mark_gradient_steps_paused(model: Any, resume_gradient_steps: int) -> None:
    """Record ``model``'s pre-pause ``gradient_steps`` until resumed."""
    if resume_gradient_steps == 0:
        return
    model_id = id(model)
    _PAUSED_GRADIENT_STEPS[model_id] = resume_gradient_steps
    try:
        weakref.finalize(model, _PAUSED_GRADIENT_STEPS.pop, model_id, None)
    except TypeError:
        pass  # slotted test stub without __weakref__


def _clear_gradient_steps_paused(model: Any) -> None:
    """Remove any active pause entry for ``model``."""
    _PAUSED_GRADIENT_STEPS.pop(id(model), None)


@contextmanager
def restore_paused_gradient_steps(model: Any) -> Iterator[None]:
    """Temporarily restore a paused model's ``gradient_steps`` while saving.

    During a post-advance update pause, ``PerformanceGatedEnvStagesCallback``
    sets ``model.gradient_steps = 0`` so SB3 collects fresh transitions without
    running gradient updates. Any checkpoint, best-model, snapshot, or final
    model saved during that pause must still serialize the real configured
    ``gradient_steps`` so a resumed run does not silently perform zero updates.
    """
    saved = _PAUSED_GRADIENT_STEPS.get(id(model))
    if saved is None or getattr(model, "gradient_steps", None) != 0:
        yield
        return
    model.gradient_steps = saved
    try:
        yield
    finally:
        model.gradient_steps = 0


#: Name under which the current stage index is attached to the driving
#: evaluator's metrics, so every eval_info.csv row batch, TensorBoard
#: eval scalar set, and best_model_meta.json records which geometry it
#: was measured at (run 20260721_004722's stage timeline had to be
#: reconstructed by joining serve-speed logger columns by timestep).
STAGE_CONTEXT_METRIC = "curriculum_stage_index"


def _configured_ent_coef_init(model: Any) -> float:
    """The initial alpha SAC's ``ent_coef`` string asks for.

    SB3 keeps the constructor argument on ``model.ent_coef`` and parses it
    in ``_setup_model``: ``"auto"`` starts the temperature at 1.0 and
    ``"auto_<value>"`` at ``<value>``. Re-deriving it here -- rather than
    sampling the live tensor -- is what makes the reset target independent
    of whatever the temperature currently happens to be.
    """
    configured = getattr(model, "ent_coef", None)
    if not isinstance(configured, str) or not configured.startswith("auto"):
        raise TypeError(
            "reset_entropy_on_advance requires a string ent_coef of the "
            f"form 'auto' or 'auto_<init>', got {configured!r}"
        )
    if "_" not in configured:
        return 1.0
    # Mirror SB3's own parse (``float(self.ent_coef.split("_")[1])``)
    # exactly. ``partition`` would hand "auto_1_0" the tail "1_0", which
    # float() reads as 10.0 via Python's numeric underscores while SB3
    # initializes at 1.0 -- a restore target that silently disagrees with
    # what the run actually started from.
    raw = configured.split("_")[1]
    try:
        value = float(raw)
    except ValueError as error:
        raise ValueError(
            f"could not read the initial entropy coefficient from "
            f"ent_coef={configured!r}"
        ) from error
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError(
            f"the initial entropy coefficient in ent_coef={configured!r} "
            f"must be finite and positive"
        )
    return value


class PerformanceGatedEnvStagesCallback(BaseCallback):
    """Advance env attributes through stages as eval performance allows.

    Under an off-policy model an earned advance applies at once, at the
    step of the evaluation that earned it. Under an on-policy model
    (PPO plan Step 6) it waits for the end of the rollout that
    evaluation landed in: the rollout's update estimates advantages
    over all of its steps (GAE), so a stage change inside it would mix
    two tasks into one estimate. With the whole-rollout evaluation
    cadences ``train()`` requires there, no step falls between the two.
    An advance still waiting when training ends (another callback
    stopped the run at that evaluation) is applied by :meth:`finalize`,
    so ``curriculum_stages.json`` reads as it would for an off-policy
    run. Detected from the model at training start.

    Parameters
    ----------
    stages:
        Ordered ladder of stage definitions. Each stage is a mapping of
        attribute name to value, applied with
        ``env_method("set_wrapper_attr", ..., force=False)`` to every
        target environment, so a typo'd attribute fails loudly instead of
        shadow-writing a wrapper. Stage 0 is applied at training start.
    metric_key:
        Key into the driving evaluator's aggregated metrics (e.g.
        ``"bounce_count_ep_mean"``).
    threshold:
        The stage is considered mastered while
        ``metrics[metric_key] >= threshold``.
    sustain_evals:
        Number of evaluations the promotion decision is based on. Under
        the ``"consecutive"`` rule, that many consecutive evaluations
        must each clear the threshold. Under ``"window_mean"``, the mean
        of the last ``sustain_evals`` evaluations must clear it. Either
        way the window restarts on a stage advance, so it also absorbs
        the transient dip expected right after a stage change
        (off-policy learners replay some transitions from the previous
        stage's fence/dynamics).
    promotion_rule:
        ``"consecutive"`` (default, the historical rule) requires every
        evaluation in the sustain window to clear the threshold
        independently; a single miss restarts the window.
        ``"window_mean"`` promotes when the *mean* of the window clears
        the threshold: with 30-episode batches the per-eval standard
        error (~0.4 bounces near the WallBall gate bar) makes
        "twice consecutively >= 3.0" a coin flip for a policy whose true
        mean sits at the bar -- run 20260721_004722 cleared 3.0 in four
        separate stage-2 evaluations without ever being promoted. The
        mean of the window estimates the same quantity with the
        variance of a batch ``sustain_evals`` times larger and does not
        lower the bar. An absent or nonfinite metric clears the
        window under both rules: advancement must be certified by
        evidence, not by absent data.
    info_eval:
        The :class:`InfoDictEvalCallback` whose evaluations drive the
        gate. Its eval environment receives every stage application too,
        keeping the selection/guard metrics *matched* to the training
        stage, and its metrics gain a ``curriculum_stage_index`` context
        entry so CSV/TensorBoard/best-model artifacts record the stage
        they were measured at. Order this callback AFTER it in the
        callback list so a trigger sees the same trigger's fresh
        metrics.
    advance_update_pause_steps:
        When ``> 0``, every stage advance pauses gradient updates for
        this many timesteps by setting the model's ``gradient_steps`` to
        0 (restored automatically afterwards), so the learner collects
        on-policy data at the new geometry before resuming updates.
        Requires an off-policy model exposing ``gradient_steps``
        (checked loudly at training start). This is half of the
        promotion warm-up package motivated by run 20260721_004722's
        promotion shocks (matched eval 3.37 -> 1.43 and 3.10 -> 1.70,
        each costing ~0.5-1M steps of recovery).
    clear_replay_buffer_on_advance:
        When ``True``, every stage advance drops the replay buffer. On
        promotion day the buffer is otherwise ~100% previous-stage
        data, and a stage's ``paddle_x_fence`` participates in dynamics
        (target clamping), so replayed old-stage transitions train the
        critic on physics that no longer hold. Requires
        ``advance_update_pause_steps > 0`` -- clearing without a pause
        would have SAC immediately optimizing against a near-empty
        buffer -- and a model exposing ``replay_buffer`` (both checked
        loudly).
    reset_entropy_on_advance:
        When ``True``, every stage advance restores SAC's auto-tuned
        entropy temperature to the value it was initialized with and
        clears the temperature optimizer's moment buffers, so the tuner
        can actually climb again. Run 20260721_004722 ended with
        ``train/ent_coef`` at 9.2e-4 and never re-inflated it after a
        promotion, so the policy met each new geometry very nearly
        deterministic -- and ``advance_update_pause_steps`` sets
        ``gradient_steps = 0``, which freezes ``log_ent_coef`` along
        with everything else, so the tuner cannot recover during the
        pause either. That run's review queued this as a watch item;
        run 20260724_152530 fired the trigger it named (stage 1 spent
        >1.4M steps without promoting).

        This restores the *pressure* to re-expand entropy; it does not
        widen the action distribution on the spot. Sampling noise comes
        from the policy's own learned ``log_std``, which re-expands over
        the gradient steps that follow -- so expect a ramp, not a step.

        Requires an auto-tuned coefficient (``ent_coef`` left at
        ``"auto"`` / ``"auto_<init>"``, which is what gives SAC a
        ``log_ent_coef`` tensor and an ``ent_coef_optimizer``). A fixed
        float ``ent_coef`` has nothing to reset and raises at training
        start rather than silently doing nothing.

        The restore target is read from the *configured* ``ent_coef``
        string, not from the live tensor. This matters for the warm-start
        continuation path: ``train()`` deliberately transfers the source
        run's ``log_ent_coef`` so a fresh ``"auto"`` does not restart at
        1.0, so a continuation begins already collapsed. Sampling the
        tensor at training start would capture ~1e-3 and make every later
        "reset" restore exactly the collapse it exists to undo.
    entropy_reset_value:
        Alpha to restore instead of the configured initial value. Requires
        ``reset_entropy_on_advance=True``. Use it when the configured
        ``"auto"`` initial value (1.0) is more exploration than a
        mid-campaign continuation wants -- e.g. ``0.02`` to match the
        exploration package the 0.11.0 bootstrap calibrated.
    extra_target_envs:
        Additional vectorized environments to keep in sync (the training
        env from ``self.training_env`` and ``info_eval.eval_env`` are
        always synced; final-config evaluators must NOT be listed here).
    stage_bests_dir:
        When set, every stage's best artifacts are archived to
        ``<stage_bests_dir>/stage_NN/`` -- on each advance for the
        departing stage (immediately before ``reset_selection_state``
        lets the next stage's first evaluation overwrite them) and at
        training end for the final stage. Without this, per-stage
        champions are destroyed by design: runs 20260721_142121 and
        20260722_002913 each needed a stage champion afterwards, and
        only luck (the stage-entry eval becoming the next stage's first
        best) preserved one of them.
    stage_history_path:
        When set, a per-stage history report is written here -- refreshed
        atomically on every stage close (so completed stages survive a
        hard runtime death) and finalized at training end or interrupt:
        entry/exit timesteps, evaluation counts, promotion windows, and
        each stage's archived best selection values -- the table every
        campaign review previously reconstructed by hand from
        ``eval_info.csv``.
    run_config_path:
        Optional path to the run's ``config.json``; when set, it is
        copied into each archived stage directory, which makes
        ``stage_bests/stage_NN/`` a valid legacy-flat-layout
        ``WarmStartConfig.source_run_dir`` -- continuations really can
        seed from any stage's champion without hand-assembling files.
    stage_eval_budget:
        When set to N, a stage that records N evaluations without
        promoting exhausts its budget and triggers
        ``stage_eval_budget_action``. Run ``20260727_233859`` sat on
        stage 1 for 181 consecutive evaluations (~4.5M steps, 75% of
        its budget) with nothing able to notice: early stopping tracks
        best-model improvement, not promotion, and ordinary eval noise
        kept resetting it. Promotion staleness needs its own clock.
        The final stage is exempt -- it has nothing to promote to, and
        ``early_stop_patience`` already governs terminal convergence.
    stage_eval_budget_action:
        ``"stop"`` (default) ends training when the budget exhausts --
        the honest choice when a promotion bar is load-bearing and a
        stall means the campaign's premise failed. ``"advance"`` forces
        the promotion instead (recorded as ``promoted: false`` with
        ``advance_reason: "stage_eval_budget"`` in the history), so a
        ladder whose stages change only the reset distribution -- where
        an under-mastered advance costs little and guarantees the
        anneal completes inside the budget -- degrades to
        earned-or-scheduled progression rather than silently parking.
        A forced advance runs the exact advance package a gated one
        does (selection reset, pause/clear/entropy as configured).
    """

    def __init__(
        self,
        stages: Sequence[Mapping[str, Any]],
        *,
        metric_key: str,
        threshold: float,
        sustain_evals: int,
        info_eval: InfoDictEvalCallback,
        promotion_rule: str = "consecutive",
        advance_update_pause_steps: int = 0,
        clear_replay_buffer_on_advance: bool = False,
        reset_entropy_on_advance: bool = False,
        entropy_reset_value: float | None = None,
        extra_target_envs: Sequence[VecEnv] = (),
        stage_bests_dir: str | None = None,
        stage_history_path: str | None = None,
        run_config_path: str | None = None,
        stage_eval_budget: int | None = None,
        stage_eval_budget_action: str = "stop",
        verbose: int = 0,
    ) -> None:
        super().__init__(verbose)
        resolved_stages = tuple(dict(stage) for stage in stages)
        if not resolved_stages:
            raise ValueError("stages must be a non-empty sequence")
        for stage in resolved_stages:
            if not stage:
                raise ValueError("each stage must set at least one attribute")
            for name in stage:
                if not isinstance(name, str) or not name.strip():
                    raise ValueError(
                        "stage attribute names must be non-empty strings"
                    )
        if not isinstance(metric_key, str) or not metric_key.strip():
            raise ValueError("metric_key must be a non-empty string")
        if not isinstance(threshold, numbers.Real) or not np.isfinite(
            threshold
        ):
            raise ValueError("threshold must be a finite number")
        if (
            isinstance(sustain_evals, bool)
            or not isinstance(sustain_evals, int)
            or sustain_evals < 1
        ):
            raise ValueError("sustain_evals must be a positive integer")
        if promotion_rule not in _PROMOTION_RULES:
            raise ValueError(
                f"promotion_rule must be one of {_PROMOTION_RULES}, "
                f"got {promotion_rule!r}"
            )
        if (
            isinstance(advance_update_pause_steps, bool)
            or not isinstance(advance_update_pause_steps, int)
            or advance_update_pause_steps < 0
        ):
            raise ValueError(
                "advance_update_pause_steps must be a nonnegative integer"
            )
        if not isinstance(clear_replay_buffer_on_advance, bool):
            raise ValueError(
                "clear_replay_buffer_on_advance must be a boolean"
            )
        if not isinstance(reset_entropy_on_advance, bool):
            raise ValueError("reset_entropy_on_advance must be a boolean")
        if entropy_reset_value is not None:
            if (
                isinstance(entropy_reset_value, bool)
                or not isinstance(entropy_reset_value, numbers.Real)
                or not np.isfinite(entropy_reset_value)
                or entropy_reset_value <= 0.0
            ):
                raise ValueError(
                    "entropy_reset_value must be a finite positive number"
                )
            if not reset_entropy_on_advance:
                raise ValueError(
                    "entropy_reset_value requires "
                    "reset_entropy_on_advance=True"
                )
        if clear_replay_buffer_on_advance and advance_update_pause_steps <= 0:
            raise ValueError(
                "clear_replay_buffer_on_advance requires "
                "advance_update_pause_steps > 0: without a pause the "
                "learner's next update would sample a near-empty buffer"
            )
        for name, value in (
            ("stage_bests_dir", stage_bests_dir),
            ("stage_history_path", stage_history_path),
            ("run_config_path", run_config_path),
        ):
            if value is not None and (
                not isinstance(value, str) or not value.strip()
            ):
                raise ValueError(f"{name} must be None or a non-empty string")
        if stage_eval_budget is not None and (
            isinstance(stage_eval_budget, bool)
            or not isinstance(stage_eval_budget, int)
            or stage_eval_budget < 1
        ):
            raise ValueError(
                "stage_eval_budget must be None or a positive integer"
            )
        if (
            stage_eval_budget is not None
            and stage_eval_budget < sustain_evals
        ):
            raise ValueError(
                "stage_eval_budget must be >= sustain_evals: a budget "
                "smaller than the promotion window can never be earned"
            )
        if stage_eval_budget_action not in ("stop", "advance"):
            raise ValueError(
                "stage_eval_budget_action must be 'stop' or 'advance', "
                f"got {stage_eval_budget_action!r}"
            )
        self.stages: tuple[dict[str, Any], ...] = resolved_stages
        self.metric_key: str = metric_key
        self.threshold: float = float(threshold)
        self.sustain_evals: int = sustain_evals
        self.promotion_rule: str = promotion_rule
        self.advance_update_pause_steps: int = advance_update_pause_steps
        self.clear_replay_buffer_on_advance: bool = (
            clear_replay_buffer_on_advance
        )
        self.reset_entropy_on_advance: bool = reset_entropy_on_advance
        self.entropy_reset_value: float | None = (
            None if entropy_reset_value is None else float(entropy_reset_value)
        )
        self.info_eval: InfoDictEvalCallback = info_eval
        self.extra_target_envs: tuple[VecEnv, ...] = tuple(extra_target_envs)
        self._stage_index: int = 0
        self._streak: int = 0
        self._seen_evals: int = 0
        # Rolling metric window for the "window_mean" rule; cleared on
        # every advance and on any evaluation missing the metric.
        self._metric_window: deque[float] = deque(maxlen=sustain_evals)
        # End of the current post-advance update pause (None = not
        # paused) and the gradient_steps value to restore when it ends.
        self._update_pause_until: int | None = None
        self._resume_gradient_steps: int | None = None
        # log(alpha) the run was initialized with, captured at training
        # start (before any gradient step), and how many advances have
        # restored it.
        self._initial_log_ent_coef: float | None = None
        self._entropy_resets: int = 0
        self.stage_bests_dir: str | None = stage_bests_dir
        self.stage_history_path: str | None = stage_history_path
        self.run_config_path: str | None = run_config_path
        self.stage_eval_budget: int | None = stage_eval_budget
        self.stage_eval_budget_action: str = stage_eval_budget_action
        #: Why the gate ended training, when it did (mirrors
        #: ``InfoDictEvalCallback.stop_reason``); train() persists it
        #: into ``stage_summary.txt`` so the artifact can explain an
        #: unattended stop after the console is gone.
        self.stop_reason: str | None = None
        self._finalized: bool = False
        self._stage_entry_timestep: int = 0
        self._stage_eval_count: int = 0
        self._stage_history: list[dict[str, Any]] = []
        # True once the current stage has exhausted stage_eval_budget
        # (recorded on the history row either way; drives the stop).
        self._budget_exhausted: bool = False
        # On-policy models (set at training start): an earned advance
        # waits in _pending_advance (its reason) for the rollout's end.
        self._rollout_boundaries: bool = False
        self._pending_advance: str | None = None

    @property
    def stage_index(self) -> int:
        """Index of the currently applied stage."""
        return self._stage_index

    @property
    def stages_metadata(self) -> list[dict[str, Any]]:
        """JSON-serializable copy of the stage ladder."""
        return [dict(stage) for stage in self.stages]

    def _target_envs(self) -> tuple[VecEnv, ...]:
        return (
            self.training_env,
            self.info_eval.eval_env,
            *self.extra_target_envs,
        )

    def _apply_stage(self, index: int) -> None:
        stage = self.stages[index]
        for env in self._target_envs():
            for attr_name, value in stage.items():
                applied = env.env_method(
                    "set_wrapper_attr", attr_name, value, force=False
                )
                if not all(applied):
                    raise AttributeError(
                        f"cannot apply live attribute '{attr_name}' "
                        f"(stage {index}, applied per worker: "
                        f"{applied}); the curriculum would silently stall"
                    )

    def _stamp_stage(self) -> None:
        # Stamp the stage onto the driving evaluator's metrics so every
        # downstream artifact records the geometry it measured.
        self.info_eval.set_context_metric(
            STAGE_CONTEXT_METRIC, float(self._stage_index)
        )
        self._record()

    def _record(self) -> None:
        logger = getattr(self.model, "logger", None)
        if logger is None:
            return
        logger.record("curriculum/stage_index", self._stage_index)
        logger.record("curriculum/stage_streak", self._streak)
        logger.record("curriculum/stage_eval_count", self._stage_eval_count)
        if self.promotion_rule == "window_mean" and self._metric_window:
            logger.record(
                "curriculum/gate_window_mean",
                sum(self._metric_window) / len(self._metric_window),
            )
        if self._update_pause_until is not None:
            logger.record(
                "curriculum/update_pause_until",
                float(self._update_pause_until),
            )
        if self.reset_entropy_on_advance:
            logger.record("curriculum/entropy_resets", self._entropy_resets)
        for attr_name, value in self.stages[self._stage_index].items():
            if isinstance(value, numbers.Real):
                logger.record(f"curriculum/{attr_name}", float(value))

    def _on_training_start(self) -> None:
        # Fail before any training if the warm-up package is configured
        # against a model that cannot honor it -- a silently ignored
        # pause/clear is exactly the no-op failure mode this repo bans.
        if self.advance_update_pause_steps > 0:
            gradient_steps = getattr(self.model, "gradient_steps", None)
            if gradient_steps is None or isinstance(gradient_steps, bool):
                raise TypeError(
                    "advance_update_pause_steps requires an off-policy "
                    "model exposing an integer 'gradient_steps' attribute"
                )
            self._resume_gradient_steps = int(gradient_steps)
        if self.clear_replay_buffer_on_advance:
            buffer = getattr(self.model, "replay_buffer", None)
            if buffer is None or not callable(getattr(buffer, "reset", None)):
                raise TypeError(
                    "clear_replay_buffer_on_advance requires a model with "
                    "a resettable 'replay_buffer'"
                )
        if self.reset_entropy_on_advance:
            log_ent_coef = getattr(self.model, "log_ent_coef", None)
            optimizer = getattr(self.model, "ent_coef_optimizer", None)
            if log_ent_coef is None or optimizer is None:
                raise TypeError(
                    "reset_entropy_on_advance requires a model with an "
                    "auto-tuned entropy coefficient (ent_coef='auto' or "
                    "'auto_<init>', which creates 'log_ent_coef' and "
                    "'ent_coef_optimizer'); a fixed float ent_coef has "
                    "no temperature state to restore, so the reset would "
                    "silently do nothing"
                )
            # Resolve the target from the CONFIGURED ent_coef, not from
            # the live tensor. A warm-started continuation deliberately
            # inherits the source run's collapsed log_ent_coef (train.py
            # transfers it so a fresh "auto" does not restart at 1.0), so
            # reading the tensor here would capture ~1e-3 and make every
            # later "reset" restore the collapse it exists to undo.
            self._initial_log_ent_coef = float(
                np.log(
                    self.entropy_reset_value
                    if self.entropy_reset_value is not None
                    else _configured_ent_coef_init(self.model)
                )
            )
        self._rollout_boundaries = isinstance(self.model, OnPolicyAlgorithm)
        self._stage_entry_timestep = int(self.num_timesteps)
        self._apply_stage(self._stage_index)
        self._stamp_stage()

    @property
    def advances_at_rollout_ends(self) -> bool:
        """Whether advances wait for the rollout's end (on-policy model)."""
        return self._rollout_boundaries

    def _close_stage_record(
        self, *, promoted: bool, advance_reason: str | None = None
    ) -> None:
        """Archive the departing/final stage's best and append its history row.

        Must run BEFORE ``reset_selection_state`` on an advance: the
        reset lets the next stage's first evaluation overwrite
        ``best_model.zip``, and the departing stage's champion would be
        gone. The archived ``best_model_meta.json`` payload (selection
        values, timestep, sha256s, stage context) rides on the history
        row so ``curriculum_stages.json`` is self-contained.
        """
        best_meta = None
        # Zero stage evaluations means any on-disk best triple predates
        # this stage (the reset leaves the previous champion on disk
        # until the next evaluation overwrites it): archiving it here
        # would file the PREVIOUS stage's champion under this stage's
        # label. One-or-more evaluations guarantees the triple was
        # written in-stage -- the first post-reset eval always saves.
        if self.stage_bests_dir is not None and self._stage_eval_count > 0:
            destination = os.path.join(
                self.stage_bests_dir, f"stage_{self._stage_index:02d}"
            )
            best_meta = self.info_eval.archive_best(destination)
            if best_meta is not None and self.run_config_path is not None:
                # With config.json alongside the triple, the stage dir
                # is a valid legacy-flat-layout warm-start source.
                if os.path.isfile(self.run_config_path):
                    shutil.copy2(
                        self.run_config_path,
                        os.path.join(destination, "config.json"),
                    )
        self._stage_history.append(
            {
                "stage_index": self._stage_index,
                "stage": dict(self.stages[self._stage_index]),
                "entry_timestep": self._stage_entry_timestep,
                "exit_timestep": int(self.num_timesteps),
                "evals": self._stage_eval_count,
                "promoted": promoted,
                # How the stage was left: "gate" (earned promotion),
                # "stage_eval_budget" (forced advance on staleness), or
                # None (training ended in this stage).
                "advance_reason": advance_reason,
                "stage_eval_budget_exhausted": self._budget_exhausted,
                "promotion_window": [float(v) for v in self._metric_window],
                "streak": self._streak,
                "best": best_meta,
            }
        )
        # Refresh the report on every stage close: completed-stage rows
        # then survive even a hard runtime death that skips both
        # _on_training_end and train()'s interrupt salvage.
        self._write_stage_history()

    def _write_stage_history(self) -> None:
        if self.stage_history_path is None:
            return
        payload = {
            "metric_key": self.metric_key,
            "threshold": self.threshold,
            "sustain_evals": self.sustain_evals,
            "promotion_rule": self.promotion_rule,
            "advance_update_pause_steps": self.advance_update_pause_steps,
            "clear_replay_buffer_on_advance": (
                self.clear_replay_buffer_on_advance
            ),
            "reset_entropy_on_advance": self.reset_entropy_on_advance,
            "entropy_reset_value": self.entropy_reset_value,
            "stage_eval_budget": self.stage_eval_budget,
            "stage_eval_budget_action": self.stage_eval_budget_action,
            "stage_count": len(self.stages),
            "final_stage_index": self._stage_index,
            "stages": self._stage_history,
        }
        parent = os.path.dirname(self.stage_history_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        temporary = self.stage_history_path + ".tmp"
        try:
            with open(temporary, "w") as stream:
                json.dump(payload, stream, indent=2)
                stream.write("\n")
            os.replace(temporary, self.stage_history_path)
        except BaseException:
            # A failed or interrupted write leaves no temporary behind: a
            # leftover fails the run directory's verification.
            try:
                os.remove(temporary)
            except OSError:
                pass
            raise

    def finalize(self, *, salvage: bool = False) -> None:
        """Close out the current stage and write the history -- once.

        Called from ``_on_training_end`` on a normal ``learn()`` exit
        and from train()'s KeyboardInterrupt and crash salvage paths
        (SB3 does not run ``on_training_end`` when an exception
        propagates out of the training loop, and the whole point of the
        salvage path is that the run dir stays self-describing), which
        pass ``salvage=True``. Idempotent so the interrupt path plus a
        later normal close cannot append a duplicate row.

        The final stage's best is also the run-level canonical best;
        duplicating it under ``stage_bests/`` keeps the per-stage index
        complete (skipped when the final stage recorded no evaluation:
        the on-disk best would belong to the previous stage), so a
        continuation can seed from ANY archived stage's champion
        without special-casing the last one.
        """
        if self._finalized:
            return
        self._finalized = True
        # An advance earned by the run's last evaluation but stopped
        # before its rollout ended: an off-policy run would already
        # have applied it, so apply it now for the same history. If it
        # fails, the history is still closed and written without it;
        # then a normal training end raises (a stage application that
        # fails is a broken run, not a footnote), while a salvage
        # reports it and carries on saving what it can.
        failure: Exception | None = None
        try:
            self._apply_pending_advance()
        except Exception as error:
            failure = error
            print(
                f"[PerformanceGatedEnvStagesCallback] could not apply the "
                f"advance pending at training end: {error!r}; closing the "
                f"stage history without it"
            )
        if (
            self._update_pause_until is not None
            and self._resume_gradient_steps is not None
        ):
            cast("OffPolicyAlgorithm", self.model).gradient_steps = (
                self._resume_gradient_steps
            )
            self._update_pause_until = None
        _clear_gradient_steps_paused(self.model)
        self._close_stage_record(promoted=False)
        self._write_stage_history()
        if failure is not None and not salvage:
            raise failure

    def _on_training_end(self) -> None:
        self.finalize()

    def _maybe_resume_updates(self) -> None:
        """Restore ``gradient_steps`` once the post-advance pause ends."""
        if (
            self._update_pause_until is not None
            and self.num_timesteps >= self._update_pause_until
        ):
            assert self._resume_gradient_steps is not None
            # Duck-typed off-policy access, validated at training start.
            cast("OffPolicyAlgorithm", self.model).gradient_steps = (
                self._resume_gradient_steps
            )
            self._update_pause_until = None
            _clear_gradient_steps_paused(self.model)
            if self.verbose:
                print(
                    f"[PerformanceGatedEnvStagesCallback] resuming gradient "
                    f"updates at {self.num_timesteps} steps "
                    f"(gradient_steps={self._resume_gradient_steps})."
                )

    def _reset_entropy_temperature(self) -> None:
        """Restore log(alpha) to its initial value and clear its optimizer.

        Clearing the optimizer state matters as much as the value: Adam's
        first/second-moment buffers are what a 1.4M-step decay to ~1e-3
        leaves behind, and without dropping them the restored coefficient
        is pushed straight back down.
        """
        assert self._initial_log_ent_coef is not None
        log_ent_coef = getattr(self.model, "log_ent_coef", None)
        optimizer = getattr(self.model, "ent_coef_optimizer", None)
        if log_ent_coef is None or optimizer is None:
            # Validated at training start; a model that loses the
            # attributes mid-run is a bug, not something to paper over.
            raise TypeError(
                "reset_entropy_on_advance: the model no longer exposes "
                "'log_ent_coef'/'ent_coef_optimizer'"
            )
        # ``detach()`` shares storage with the leaf, so this writes the
        # value in place without replacing the tensor the optimizer's
        # param group points at.
        log_ent_coef.detach().fill_(self._initial_log_ent_coef)
        # Same parameter object, so the optimizer keeps its param group;
        # only the accumulated moments go.
        optimizer.state.clear()
        self._entropy_resets += 1

    def _promotion_earned(self, metrics: Mapping[str, Any]) -> bool:
        """Update the sustain state with a fresh eval; True when mastered."""
        value = metrics.get(self.metric_key)
        resolved = None if value is None else float(value)
        if resolved is None or not np.isfinite(resolved):
            # An absent or nonfinite metric cannot certify mastery.
            self._streak = 0
            self._metric_window.clear()
            return False
        # The streak is maintained under both rules -- it drives the
        # "consecutive" decision and stays a logged diagnostic under
        # "window_mean". The metric window is likewise kept under both:
        # under "consecutive" it never drives promotion, but at a stage
        # close it holds the last ``sustain_evals`` measurements (all
        # threshold-clearing at a promotion, since the streak spans
        # them), so curriculum_stages.json records promotion evidence
        # for consecutive-rule gates too.
        self._streak = self._streak + 1 if resolved >= self.threshold else 0
        self._metric_window.append(resolved)
        if self.promotion_rule == "consecutive":
            return self._streak >= self.sustain_evals
        if len(self._metric_window) < self.sustain_evals:
            return False
        window_mean = sum(self._metric_window) / len(self._metric_window)
        return window_mean >= self.threshold

    def _advance_stage(self, reason: str) -> None:
        """Advance one stage -- shared by gated and budget-forced paths."""
        # A rejected setter must never leave a promotion in the history.
        self._apply_stage(self._stage_index + 1)
        # Archive the departing stage's champion and close its
        # history row while the window/streak still describe the
        # promotion evidence and best_model.zip still holds it.
        self._close_stage_record(
            promoted=(reason == "gate"), advance_reason=reason
        )
        self._stage_index += 1
        self._stage_entry_timestep = int(self.num_timesteps)
        self._stage_eval_count = 0
        self._streak = 0
        self._metric_window.clear()
        self._budget_exhausted = False
        self._stamp_stage()
        # Scores from different stage distributions are not
        # comparable: without this reset, a best banked on an easier
        # stage permanently bars genuinely better later policies
        # (measured ~0.6-0.7 bounce_count_ep_mean inflation between
        # the narrowest and the full serve, ~40x the selection
        # min_delta) and stale patience/flatness windows leak across
        # the boundary.
        self.info_eval.reset_selection_state()
        # Promotion warm-up: drop stale-stage replay data and hold
        # gradient updates until fresh-frontier transitions exist.
        # Clearing is validated to imply a pause at construction;
        # both attributes were validated at training start.
        off_policy_model = cast("OffPolicyAlgorithm", self.model)
        if self.clear_replay_buffer_on_advance:
            assert off_policy_model.replay_buffer is not None
            off_policy_model.replay_buffer.reset()
        if self.advance_update_pause_steps > 0:
            assert self._resume_gradient_steps is not None
            off_policy_model.gradient_steps = 0
            _mark_gradient_steps_paused(
                off_policy_model, self._resume_gradient_steps
            )
            self._update_pause_until = (
                self.num_timesteps + self.advance_update_pause_steps
            )
        # After the pause is armed: gradient_steps == 0 freezes
        # log_ent_coef too, so the restored temperature is what the
        # learner resumes with rather than something the paused
        # tuner immediately undoes.
        if self.reset_entropy_on_advance:
            self._reset_entropy_temperature()
        if reason == "gate":
            rule = (
                f"{self.metric_key} held >= {self.threshold} for "
                f"{self.sustain_evals} consecutive evaluations"
                if self.promotion_rule == "consecutive"
                else f"{self.metric_key} averaged >= {self.threshold} over "
                f"the last {self.sustain_evals} evaluations"
            )
        else:
            rule = (
                f"stage_eval_budget ({self.stage_eval_budget} evaluations) "
                f"exhausted without promotion; forced advance"
            )
        warmup = (
            f" Warm-up: replay buffer "
            f"{'cleared' if self.clear_replay_buffer_on_advance else 'kept'}, "
            f"updates paused until {self._update_pause_until} steps."
            if self.advance_update_pause_steps > 0
            else ""
        )
        if self.reset_entropy_on_advance:
            assert self._initial_log_ent_coef is not None
            warmup += (
                f" Entropy temperature restored to "
                f"{np.exp(self._initial_log_ent_coef):.4g}."
            )
        print(
            f"[PerformanceGatedEnvStagesCallback] advancing to stage "
            f"{self._stage_index}/{len(self.stages) - 1} at "
            f"{self.num_timesteps} steps: {rule}.{warmup}"
        )
        self._record()

    def _request_advance(self, reason: str) -> None:
        """Advance now (off-policy) or at the rollout's end (on-policy)."""
        if not self._rollout_boundaries:
            self._advance_stage(reason)
            return
        self._pending_advance = reason
        if self.verbose:
            print(
                f"[PerformanceGatedEnvStagesCallback] stage "
                f"{self._stage_index + 1} earned at {self.num_timesteps} "
                f"steps ({reason}); applied at the end of this rollout."
            )
        self._record()

    def _apply_pending_advance(self) -> None:
        if self._pending_advance is None:
            return
        reason, self._pending_advance = self._pending_advance, None
        self._advance_stage(reason)

    def _on_rollout_end(self) -> None:
        self._apply_pending_advance()

    def _on_step(self) -> bool:
        self._maybe_resume_updates()
        if self.info_eval.completed_evals == self._seen_evals:
            return True
        self._seen_evals = self.info_eval.completed_evals
        self._stage_eval_count += 1
        metrics = self.info_eval.last_metrics or {}
        promotion = self._promotion_earned(metrics)
        if self._pending_advance is not None:
            # A second evaluation inside the rollout an advance waits
            # on (a cadence under one rollout, which train() refuses
            # for on-policy runs) still measured the departing stage:
            # it counts there, but the advance is already decided.
            self._record()
            return True
        on_final_stage = self._stage_index >= len(self.stages) - 1
        if promotion and not on_final_stage:
            self._request_advance("gate")
            return True
        if (
            not on_final_stage
            and self.stage_eval_budget is not None
            and self._stage_eval_count >= self.stage_eval_budget
        ):
            self._budget_exhausted = True
            if self.stage_eval_budget_action == "advance":
                self._request_advance("stage_eval_budget")
                return True
            self.stop_reason = (
                f"stage_eval_budget: stage {self._stage_index} recorded "
                f"{self._stage_eval_count} evaluations without promoting "
                f"(budget {self.stage_eval_budget})"
            )
            print(
                f"[PerformanceGatedEnvStagesCallback] stopping training at "
                f"{self.num_timesteps} steps: stage {self._stage_index} "
                f"recorded {self._stage_eval_count} evaluations without "
                f"promoting (stage_eval_budget={self.stage_eval_budget}). "
                f"Run 20260727_233859 burned ~4.5M steps in exactly this "
                f"state with no guard."
            )
            self._record()
            return False
        self._record()
        return True
