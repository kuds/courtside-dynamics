"""The offline evaluation harness: score any saved policy under any protocol.

``docs/design_env_ladder_and_structure_20261016.md`` section 4 ("Harness")
and M3; ``docs/design_campaign_structure_20261016.md`` step L2.

- :func:`evaluate` scores one model (and its ``VecNormalize``
  statistics) under an :class:`~courtside_dynamics.experiments.protocols.EvalProtocol`
  and returns the metrics row. It runs the in-loop evaluator's own
  measurement core (``callbacks.info_dict_eval.collect_episode_metrics``)
  on an evaluation env built the way ``train()`` builds the info
  evaluator's (``make_vec_env``, one worker, Monitor-wrapped, the
  normalizer frozen with raw rewards). So, on the same device, a
  snapshot's row under the run's own protocol (``inloop``) equals that
  evaluation's ``eval_info.csv`` row bit for bit for an ungated run:
  every evaluation's when the run evaluated paired, only the first
  one's when it evaluated unpaired (its in-loop stream continues
  across evaluations, and its confirmation block is a fresh block with
  no in-loop counterpart). A performance-gated run has no such
  protocol (``protocols.GatedEvaluationError``).
- :func:`rescore` scores a run's saved artifacts -- its best model, its
  evaluation snapshots (``snapshots/``), its periodic checkpoints,
  including the pre-snapshot layout of the August runs
  (``checkpoints/<prefix>_<N>_steps.zip`` with
  ``<prefix>_vecnormalize_<N>_steps.pkl``) -- and writes one row per
  artifact to ``<run_dir>/scores/<protocol>.jsonl`` (or one combined
  file under ``out_dir``). Models load through the class the run
  recorded (``training.algos.load_run_model``). Before anything is
  scored, the best and snapshot pairs are checked against the sha256s
  that bind them (and the best model against the run record's
  verdict), every model's zip is opened whole and checked against the
  run's recorded algorithm, and modern checkpoints are checked against
  the run manifest. Historical checkpoints without producer bindings
  require explicit legacy mode. A torn or truncated zip is refused. A snapshot the run
  failed to save is a gap in the series (:func:`snapshot_gaps`), which
  the rescore CLI and the notebook print beside a ``select()`` pick.
- :func:`validated_scores` checks each cached row against the current
  protocol, run artifacts, seeds and runtime before reuse or reporting.
- ``experiments.select.select`` picks a best from those rows.

CLI: ``python -m courtside_dynamics.experiments.rescore --protocol
<id> <run_dir>... [--which best,snapshots,checkpoints] [--steps N,...]
[--out DIR]``; ``notebooks/rescore_runs.ipynb`` drives it over a Drive
runs folder.

Not here yet: the lever "audit mode" (scoring with a reward term
logged but not paid) arrives with the levers themselves (design L6).
"""

from __future__ import annotations

import json
import os
import pickle
import platform
import re
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from courtside_dynamics.experiments.protocols import (
    INLOOP,
    EvalProtocol,
    SeedBlock,
    device_type,
    get_protocol,
    protocol_for_run,
    resolve_seed_block,
)
from courtside_dynamics.experiments.records import (
    RUN_RECORD_NAME,
    SYNC_MANIFEST_NAME,
    check_checkpoint_environment,
    read_json_object,
    resolve_checkpoint,
    sealed_entries,
    sha256_file,
    temporary_path,
)
from courtside_dynamics.experiments.select import (
    SCORE_SCHEMA,
    SELECTION_RULE_VERSION,
    selection_score,
)
from courtside_dynamics.experiments.snapshots import (
    MODEL_FILE_PATTERN,
    SNAPSHOT_INDEX_NAME,
    SNAPSHOTS_DIR_NAME,
    SnapshotIndex,
    read_snapshot_index,
    unindexed_files,
)
from courtside_dynamics.task_identity import check_task_identity

#: The directory rescored rows go to (``records.POST_TRAINING_DIRS``
#: tolerates it beside a sealed run).
SCORES_DIR_NAME = "scores"

# Per-run readers share a failure boundary, including truncated normalizers.
RESCORE_ERRORS = (
    OSError, KeyError, TypeError, ValueError, RuntimeError, EOFError, pickle.UnpicklingError
)

#: The evaluation blocks a protocol defines.
BLOCKS = ("standard", "confirm")

#: The artifact kinds :func:`rescore` reads, in this order.
ARTIFACT_KINDS = ("best", "snapshots", "checkpoints")

#: The env step in a snapshot or checkpoint file name (``..._<N>_steps.zip``
#: or ``.pkl``).
_STEP_IN_NAME = re.compile(r"_(?P<step>\d+)_steps\.[a-z]+$")


@dataclass(frozen=True)
class ScoredModel:
    """One model scored on one or more blocks of a protocol."""

    metrics: Mapping[str, Mapping[str, float]]
    seed_block: SeedBlock
    algo: str
    bindings_verified: bool


def _resolve_eval_n_envs(protocol: EvalProtocol, n_envs: int) -> int:
    """Validate and cap ``n_envs`` for offline scoring under ``protocol``."""
    from courtside_dynamics.callbacks.eval_vec_env import active_worker_count

    return active_worker_count(
        n_envs,
        n_episodes=protocol.n_episodes,
        paired=protocol.paired,
        deterministic=protocol.deterministic,
    )


def _make_base_eval_env(
    protocol: EvalProtocol, seed: int, *, n_envs: int = 1
) -> Any:
    """Build the unwrapped ``EvalVecEnv`` for ``protocol``."""
    from stable_baselines3.common.env_util import make_vec_env

    from courtside_dynamics.callbacks.eval_vec_env import (
        DummyEvalVecEnv,
        SubprocEvalVecEnv,
    )

    vec_env_cls = SubprocEvalVecEnv if n_envs > 1 else DummyEvalVecEnv
    return make_vec_env(
        protocol.make_env, n_envs=n_envs, seed=seed, vec_env_cls=vec_env_cls
    )


def _wrap_eval_normalizer(
    base_venv: Any, normalizer_path: str | None, *, close_on_error: bool
) -> Any:
    """Wrap ``base_venv`` with the saved frozen normalizer (raw rewards)."""
    if normalizer_path is None:
        return base_venv
    from stable_baselines3.common.vec_env import VecNormalize

    try:
        normalizer = VecNormalize.load(normalizer_path, base_venv)
        check_task_identity(
            normalizer.observation_space, base_venv.observation_space, label="normalizer"
        )
    except BaseException:
        if close_on_error:
            base_venv.close()
        raise
    normalizer.training = False
    normalizer.norm_reward = False
    return normalizer


def _eval_env(
    protocol: EvalProtocol,
    normalizer_path: str | None,
    seed: int,
    *,
    n_envs: int = 1,
) -> Any:
    """The evaluation VecEnv, built as ``train()`` builds the info evaluator's.

    ``make_vec_env`` (Monitor-wrapped, seeded so the first reset is the
    block's; a paired batch reseeds every episode anyway) using
    ``DummyEvalVecEnv`` for 1 worker or ``SubprocEvalVecEnv`` for ``> 1``,
    wrapped in the saved normalizer frozen as the in-loop evaluator's is:
    ``training=False``, raw rewards.
    """
    venv = _make_base_eval_env(protocol, seed, n_envs=n_envs)
    return _wrap_eval_normalizer(venv, normalizer_path, close_on_error=True)


def score_model(
    model_path: str | os.PathLike[str],
    normalizer_path: str | os.PathLike[str] | None,
    protocol: EvalProtocol,
    *,
    algo: str | None = None,
    device: str = "cpu",
    blocks: Sequence[str] = ("standard",),
    seed_start: int | None = None,
    raw_observations: bool = False,
    allow_legacy: bool = False,
    n_envs: int = 1,
    _shared_venv: Any | None = None,
    _planned: RunArtifact | None = None,
) -> ScoredModel:
    """Load ``model_path`` once and score it on each of ``blocks``.

    The seed block is :func:`~courtside_dynamics.experiments.protocols.resolve_seed_block`'s:
    ``seed_start``, the protocol's own, or the block of the run the
    model belongs to. ``device`` must be the protocol's. ``n_envs > 1``
    runs paired, deterministic protocols across subprocess workers
    (``SubprocEvalVecEnv``), matching ``n_envs=1`` bit for bit. Unpaired
    protocols require ``n_envs=1``, and stochastic policies require one
    active worker. A policy scored on raw observations
    is not that policy, so without a normalizer: a model whose run
    recorded observation normalization is refused, and one outside any
    run (no ``config.json`` to say) is refused unless
    ``allow_legacy=True`` acknowledges the missing run bindings and
    ``raw_observations=True`` vouches that it trained without
    ``VecNormalize`` (the zip cannot say).
    """
    from stable_baselines3.common.utils import check_for_correct_spaces

    from courtside_dynamics.callbacks.info_dict_eval import collect_episode_metrics
    from courtside_dynamics.training.algos import (
        load_run_model,
        recorded_run_algo,
        resolve_algo,
    )

    _check_device(protocol, device)
    eff_n_envs = _resolve_eval_n_envs(protocol, n_envs)
    unknown = [block for block in blocks if block not in BLOCKS]
    if unknown or not blocks:
        raise ValueError(f"blocks must be drawn from {BLOCKS}, got {list(blocks)}")
    if "confirm" in blocks and not protocol.confirm:
        raise ValueError(f"protocol {protocol.id} defines no confirmation block")
    model_path = os.fspath(model_path)
    if normalizer_path is not None and raw_observations:
        raise ValueError(
            "raw_observations=True scores without a normalizer: drop one or "
            "the other"
        )
    checkpoint = resolve_checkpoint(
        model_path,
        normalizer_path=normalizer_path,
        allow_legacy=allow_legacy,
        raw_observations=raw_observations,
    )
    if _planned is not None and (
        checkpoint.run_id != _planned.run_id
        or checkpoint.step != _planned.step
        or checkpoint.model_sha256 != _planned.model_sha256
        or checkpoint.normalizer_sha256 != _planned.normalizer_sha256
        or checkpoint.verified != _planned.verified
    ):
        raise ValueError(f"{model_path}: checkpoint changed since rescore preflight")
    run_config = checkpoint.config or None
    if normalizer_path is None and checkpoint.config.get("train_config", {}).get("normalize_obs"):
        raise ValueError(
            f"{model_path}'s run recorded normalize_obs=True: pass its "
            f"normalizer {checkpoint.normalizer}"
        )
    check_checkpoint_environment(checkpoint.config, protocol.env_cls)
    model_path = str(checkpoint.model)
    seeds = resolve_seed_block(
        protocol, run_config=run_config, seed_start=seed_start, blocks=blocks
    )
    model = load_run_model(model_path, algo=algo, device=device)
    check_task_identity(model.observation_space, protocol.env_cls, label="policy")
    # The class name config.json's algorithm.name records ("DemoSAC",
    # not "DEMOSAC"), so a score row joins its run record on it.
    named = recorded_run_algo(model_path) or algo
    resolved_algo = resolve_algo(named).__name__ if named else ""
    norm_str = str(checkpoint.normalizer) if normalizer_path is not None else None
    metrics: dict[str, dict[str, float]] = {}

    # Reuse one SubprocEvalVecEnv across blocks (and across artifacts when
    # rescore() supplies _shared_venv) for paired multi-worker scoring so
    # worker processes are not respawned per block.
    owned_shared = (
        _make_base_eval_env(
            protocol, seeds.for_block(protocol, blocks[0]), n_envs=eff_n_envs
        )
        if _shared_venv is None and protocol.paired and eff_n_envs > 1
        else None
    )
    shared = _shared_venv if _shared_venv is not None else owned_shared
    try:
        for block in blocks:
            start = seeds.for_block(protocol, block)
            if shared is not None:
                venv = _wrap_eval_normalizer(
                    shared, norm_str, close_on_error=False
                )
            else:
                venv = _eval_env(protocol, norm_str, start, n_envs=eff_n_envs)
            try:
                check_for_correct_spaces(
                    venv, model.observation_space, model.action_space
                )
                batch = collect_episode_metrics(
                    model,
                    venv,
                    seed_base=start if protocol.paired else None,
                    **protocol.measurement_kwargs(),
                )
            finally:
                if shared is None:
                    venv.close()
            metrics[block] = batch.metrics
    finally:
        if owned_shared is not None:
            owned_shared.close()
    return ScoredModel(
        metrics=metrics, seed_block=seeds, algo=resolved_algo,
        bindings_verified=checkpoint.verified,
    )


def _device_problem(protocol: EvalProtocol, device: str) -> str | None:
    """Why scoring on ``device`` would not be ``protocol``'s score, or ``None``.

    A CPU protocol also needs pinned CPU numerics: unpinned, MKL's
    float32 kernels follow the host's instruction set, and the same
    snapshot scores differently on AVX2 and AVX-512 hosts.
    """
    if device_type(device) == protocol.device:
        if protocol.device == "cpu":
            from courtside_dynamics.numerics import cpu_numerics_problem

            return cpu_numerics_problem()
        return None
    problem = (
        f"protocol {protocol.id} scores on {protocol.device!r}; a score on "
        f"{device!r} is not this protocol's (float32 kernels differ by device)"
    )
    if protocol.id.startswith(f"{INLOOP}:"):
        problem += (
            f": the run's in-loop evaluation ran on {protocol.device!r} (its "
            f"config.json says so), so score it there, or under its recipe's "
            f"registered protocol on {device!r} (comparability_key."
            f"eval_protocol.nearest) for a comparable number"
        )
    return problem


def _check_device(protocol: EvalProtocol, device: str) -> None:
    problem = _device_problem(protocol, device)
    if problem is not None:
        raise ValueError(problem)


def evaluate(
    model_path: str | os.PathLike[str],
    normalizer_path: str | os.PathLike[str] | None,
    protocol: EvalProtocol | str,
    *,
    algo: str | None = None,
    device: str = "cpu",
    block: str = "standard",
    seed_start: int | None = None,
    raw_observations: bool = False,
    allow_legacy: bool = False,
    n_envs: int = 1,
) -> dict[str, float]:
    """One model's metrics row under ``protocol`` on ``block``.

    ``protocol`` is an :class:`EvalProtocol` or a registered id. The
    row is what ``InfoDictEvalCallback`` computes for an evaluation
    (its ``eval_info.csv`` row without the context metrics and the
    ``n_updates`` row). ``block`` is ``"standard"`` or
    ``"confirm"`` (the confirmation block, ``confirm_seed_offset`` on).
    See :func:`score_model` for the seed block, ``algo``, ``device``,
    ``n_envs``, and ``raw_observations``.
    """
    resolved = get_protocol(protocol) if isinstance(protocol, str) else protocol
    scored = score_model(
        model_path,
        normalizer_path,
        resolved,
        algo=algo,
        device=device,
        blocks=(block,),
        seed_start=seed_start,
        raw_observations=raw_observations,
        allow_legacy=allow_legacy,
        n_envs=n_envs,
    )
    return dict(scored.metrics[block])


# -- run artifacts ---------------------------------------------------------------


@dataclass(frozen=True)
class RunArtifact:
    """One scorable model of a run, its normalizer and their digests.

    ``kind`` is ``"best"``, ``"snapshot"`` or ``"checkpoint"``; ``step``
    the env steps it was saved at (``None`` for a best without a meta: a
    reward-selected run from before the reward path wrote one). Paths
    are relative to the run.
    """

    kind: str
    step: int | None
    model: str
    model_sha256: str
    normalizer: str | None
    normalizer_sha256: str | None
    n_updates: int | None = None
    verified: bool = True
    run_id: str | None = None


def _sealed_inventory(root: Path) -> dict[str, tuple[int, str]]:
    if not (root / SYNC_MANIFEST_NAME).is_file():
        return {}
    run_id = read_json_object(root / RUN_RECORD_NAME).get("run_id")
    if not isinstance(run_id, str) or not run_id.strip():
        raise ValueError(f"{RUN_RECORD_NAME}: missing run_id")
    return sealed_entries(root, run_id)


def _snapshot_index(root: Path) -> SnapshotIndex | None:
    """Detect a vanished or emptied series even when there is no pair to resolve."""
    directory = root / SNAPSHOTS_DIR_NAME
    path = directory / SNAPSHOT_INDEX_NAME
    index = read_snapshot_index(directory) if path.is_file() else None
    if index is None or not index.entries:
        relative = path.relative_to(root).as_posix()
        entry = _sealed_inventory(root).get(relative)
        if entry and (index is None or sha256_file(path) != entry[1]):
            raise ValueError(f"missing or changed sealed {relative}")
    return index


def _periodic_models(root: Path) -> list[tuple[int, str, Path]]:
    """Include sealed saves missing on disk and unlisted saves needing verification."""
    from courtside_dynamics.training.artifacts import RUN_LAYOUT

    relative = Path(RUN_LAYOUT["checkpoints_dir"])
    directory = root / relative
    paths = {path for path in directory.glob("*.zip") if path.is_file()}
    paths.update(
        root / name for name in _sealed_inventory(root) if Path(name).parent == relative
    )
    return sorted(
        (int(match.group("step")), match.group("prefix"), path)
        for path in paths
        if (match := MODEL_FILE_PATTERN.match(path.name))
    )


def series_steps(run_dir: str | os.PathLike[str], kind: str) -> list[int]:
    """The env steps of a run's ``"snapshots"`` or ``"checkpoints"``, sorted.

    Read from the snapshot index or the checkpoint names on disk and
    in the run manifest, without hashing files. A malformed index or
    manifest raises ``ValueError``.
    """
    root = Path(run_dir)
    if kind == "snapshots":
        index = _snapshot_index(root)
        return sorted(entry.timestep for entry in index.entries) if index else []
    if kind == "checkpoints":
        return [step for step, _, _ in _periodic_models(root)]
    raise ValueError(f"kind must be 'snapshots' or 'checkpoints', got {kind!r}")


def snapshot_gaps(run_dir: str | os.PathLike[str]) -> list[str]:
    """Notes on the evaluation snapshots a run's index lists as failed.

    ``train()`` lists a snapshot whose save failed (a disk error) in
    ``snapshots/index.json``'s ``failures`` and trains on, so the
    snapshot series has a gap at that step that the in-loop evaluation
    has no gap at: a ``select()`` over the series, compared with the
    run's in-loop pick, must say so. One note per failure, naming the
    step and the error; one for an index that cannot be read now; none
    for a run without snapshots. Never raises.
    """
    root = Path(run_dir)
    directory = root / SNAPSHOTS_DIR_NAME
    if not (directory / SNAPSHOT_INDEX_NAME).is_file():
        return []
    try:
        index = read_snapshot_index(directory)
    except ValueError as error:
        return [f"{root.name}: {error}, so its gaps are unknown"]
    notes = []
    for failure in index.failures:
        step = failure.get("timestep")
        where = f"{step:,} steps" if isinstance(step, int) else f"step {step!r}"
        notes.append(
            f"{root.name}: the snapshot at {where} failed during training "
            f"({failure.get('error')}); the snapshot series has a gap there "
            f"that the in-loop evaluation does not"
        )
    return notes


def preview_reasons(
    rows: Sequence[Mapping[str, Any]],
    *,
    sample: str | None = None,
    gaps: Sequence[str] = (),
) -> list[str]:
    """Explain why a verified score file can only supply a preview."""
    reasons = [sample] if sample else []
    if any(row.get("bindings_verified") is not True for row in rows):
        reasons.append("unverified checkpoint bindings")
    if gaps:
        reasons.append("snapshot gaps")
    return reasons


def _run_config(root: Path) -> dict[str, Any]:
    from courtside_dynamics.training.artifacts import locate_artifact

    config_path = locate_artifact(root, "config")
    if config_path is None:
        raise ValueError(f"{root.name}: no config.json")
    return read_json_object(config_path, label=f"{root.name}/config.json")


def run_artifacts(
    run_dir: str | os.PathLike[str],
    which: Iterable[str] = ARTIFACT_KINDS,
    *,
    config: Mapping[str, Any] | None = None,
    steps: Collection[int] | None = None,
    allow_legacy: bool = False,
) -> tuple[list[RunArtifact], list[str]]:
    """The run's scorable artifacts of the kinds in ``which``, and problems.

    ``steps`` keeps only the snapshots and checkpoints saved at those
    env steps (the best model is kept whatever its step); a step that
    names no snapshot or checkpoint of the run is a problem, so a
    subset is never smaller than asked without saying so.

    - ``best``: ``best_model.zip`` and ``best_vec_normalize.pkl`` (the
      0.14 ``model/`` layout or the flat root); its step is
      ``best_model_meta.json``'s. A meta that does not bind the pair
      (``records.best_model_meta_unbound``) is a problem, as the loaders
      refuse it, and so is a run record whose selection is ``unbound``
      (the trainer's own check, which also covers a first save split
      before its meta's rename) or that cannot be read.
    - ``snapshots``: ``snapshots/index.json``'s entries, each checked
      against its sha256s; a snapshot file the index does not bind, or
      a ``snapshots/`` holding files but no index (a snapshot interrupted
      between its renames), is a problem, never silently skipped.
    - ``checkpoints``: ``checkpoints/<prefix>_<N>_steps.zip`` with
      ``<prefix>_vecnormalize_<N>_steps.pkl`` (SB3's naming; the August
      runs' ``paddle_tennis_sac_<N>_steps.zip`` are these), hashed and
      checked against the run manifest. Historical periodic checkpoints
      without a manifest require explicit ``allow_legacy=True``.

    A kind the run does not have yields nothing (the August runs have
    no snapshots); a pair whose normalizer is missing although the run
    normalized observations is a problem, never a raw-observation score;
    so is a model whose zip cannot be read whole
    (``algos.checkpoint_zip_problem``: a checkpoint torn by an interrupt
    before ``train()`` staged them, or truncated by a sync), and one
    whose zip holds a policy of another algorithm family than the run
    recorded (``algos.checkpoint_family_mismatch``): either load would
    fail inside SB3, mid-rescore.
    """
    from courtside_dynamics.training.algos import (
        checkpoint_family_mismatch,
        checkpoint_zip_problem,
    )
    from courtside_dynamics.training.artifacts import locate_artifact

    root = Path(os.path.abspath(run_dir))
    if config is None:
        try:
            config = _run_config(root)
        except ValueError as error:
            return [], [str(error)]
    recorded = config.get("train_config")
    recorded_algo = (
        recorded.get("algo") if isinstance(recorded, Mapping) else None
    )
    kinds = tuple(dict.fromkeys(which))
    unknown = [kind for kind in kinds if kind not in ARTIFACT_KINDS]
    if unknown:
        raise ValueError(f"which must be drawn from {ARTIFACT_KINDS}, got {unknown}")
    if steps is not None and not {"snapshots", "checkpoints"} & set(kinds):
        raise ValueError("steps select snapshots or checkpoints; which names neither")
    artifacts: list[RunArtifact] = []
    problems: list[str] = []
    wanted = None if steps is None else {int(step) for step in steps}
    seen_steps: set[int] = set()

    def kept(step: int) -> bool:
        """Whether a snapshot or checkpoint at ``step`` is scored."""
        if wanted is None:
            return True
        if step in wanted:
            seen_steps.add(step)
            return True
        return False

    def relative(path: str | Path) -> str:
        return Path(path).relative_to(root).as_posix()

    def pair(kind: str, model: Path) -> None:
        try:
            checkpoint = resolve_checkpoint(model, allow_legacy=allow_legacy)
        except (OSError, ValueError) as error:
            label = "best model not scored: " if kind == "best" else ""
            problems.append(f"{root.name}: {label}{error}")
            return
        if checkpoint.config != config:
            problems.append(f"{root.name}: config changed while resolving {model.name}")
            return
        if not isinstance(recorded_algo, str) or not recorded_algo:
            problems.append(
                f"{root.name}: config.json records no train_config.algo, so "
                f"{relative(model)} cannot load through its run's class"
            )
            return
        unreadable = checkpoint_zip_problem(model, label=relative(model))
        if unreadable is not None:
            problems.append(f"{root.name}: {unreadable}")
            return
        mismatch = checkpoint_family_mismatch(
            model, recorded_algo, label=relative(model)
        )
        if mismatch is not None:
            problems.append(f"{root.name}: {mismatch}")
            return
        artifacts.append(
            RunArtifact(
                kind=kind,
                step=checkpoint.step,
                model=relative(checkpoint.model),
                model_sha256=checkpoint.model_sha256,
                normalizer=(
                    relative(checkpoint.normalizer) if checkpoint.normalizer else None
                ),
                normalizer_sha256=checkpoint.normalizer_sha256,
                n_updates=checkpoint.n_updates,
                verified=checkpoint.verified,
                run_id=checkpoint.run_id,
            )
        )

    if "best" in kinds:
        model = locate_artifact(root, "best_model")
        if model is not None:
            pair("best", Path(model))
        elif any(locate_artifact(root, name) for name in ("best_vec_normalize", "best_model_meta")):
            problems.append(f"{root.name}: incomplete best save without best_model.zip")
        elif (root / RUN_RECORD_NAME).is_file():
            try:
                record = read_json_object(root / RUN_RECORD_NAME)
            except ValueError as error:
                problems.append(f"{root.name}: {error}")
            else:
                if record.get("selection") is not None:
                    problems.append(f"{root.name}: selected best_model.zip is missing")
    if "snapshots" in kinds:
        directory = root / SNAPSHOTS_DIR_NAME
        orphans = (
            unindexed_files(directory, None)
            if directory.is_dir() and not (directory / SNAPSHOT_INDEX_NAME).is_file()
            else []
        )
        if orphans:
            problems.append(
                f"{root.name}: {SNAPSHOTS_DIR_NAME}/ holds {len(orphans)} "
                f"file(s) but no {SNAPSHOT_INDEX_NAME} (the first snapshot "
                f"was interrupted between its renames): none is bound, so "
                f"none is scored; rescore without snapshots"
            )
        else:
            try:
                index = _snapshot_index(root)
            except (OSError, ValueError) as error:
                problems.append(f"{root.name}: {error}")
                index = None
            if index is not None:
                for name in unindexed_files(directory, index):
                    match = _STEP_IN_NAME.search(name)
                    if match is not None and not kept(int(match.group("step"))):
                        continue
                    problems.append(
                        f"{root.name}: {SNAPSHOTS_DIR_NAME}/{name} is not in "
                        f"{SNAPSHOT_INDEX_NAME} (a snapshot interrupted between "
                        f"its renames): not bound, so not scored; pass steps "
                        f"the index binds, or rescore without snapshots"
                    )
                for entry in index.entries:
                    if not kept(entry.timestep):
                        continue
                    pair("snapshot", directory / entry.model)
    if "checkpoints" in kinds:
        try:
            models = _periodic_models(root)
        except (OSError, ValueError) as error:
            problems.append(f"{root.name}: {error}")
        else:
            for step_value, _, path in models:
                if not kept(step_value):
                    continue
                if not path.is_file():
                    problems.append(f"{root.name}: missing sealed checkpoint {relative(path)}")
                    continue
                pair("checkpoint", path)
    if wanted is not None and wanted - seen_steps:
        problems.append(
            f"{root.name}: no {'/'.join(k for k in kinds if k != 'best')} "
            f"artifact at step(s) {sorted(wanted - seen_steps)}"
        )
    if not artifacts and not problems:
        problems.append(f"{root.name}: no {'/'.join(kinds)} artifact to score")
    return artifacts, problems


# -- rescoring ---------------------------------------------------------------------


def _versions() -> dict[str, Any]:
    """The libraries, C library and CPU numerics a score row was made with.

    ``libc`` and ``cpu_numerics`` say what the env streams' libm and the
    policy's float32 kernels were (docs/DECISIONS.md, "CPU scores pin
    MKL's numerics"), so rows from different hosts can be told apart.
    """
    import mujoco
    import numpy
    import stable_baselines3
    import torch

    from courtside_dynamics.digests import libc_version
    from courtside_dynamics.numerics import cpu_numerics
    from courtside_dynamics.training.artifacts import notebook_release

    return {
        "installed_sha": notebook_release()["installed_sha"],
        "python": platform.python_version(),
        "numpy": numpy.__version__,
        "mujoco": mujoco.__version__,
        "torch": torch.__version__,
        "stable_baselines3": stable_baselines3.__version__,
        "libc": libc_version(),
        "cpu_numerics": cpu_numerics(),
    }


def _score_identity(
    root: Path,
    artifact: RunArtifact,
    protocol: EvalProtocol,
    *,
    algo: str,
    device: str,
    versions: Mapping[str, Any],
    seeds: SeedBlock,
    confirmed: bool,
) -> dict[str, Any]:
    """The evidence a fresh score writes and a cached score must match."""
    return {
        "schema": SCORE_SCHEMA,
        "selection_rule_version": SELECTION_RULE_VERSION,
        "run_id": artifact.run_id or root.resolve().name,
        "artifact": artifact.kind,
        "bindings_verified": artifact.verified,
        "step": artifact.step,
        "n_updates": artifact.n_updates,
        "model": {"path": artifact.model, "sha256": artifact.model_sha256},
        "normalizer": (
            None
            if artifact.normalizer is None
            else {"path": artifact.normalizer, "sha256": artifact.normalizer_sha256}
        ),
        "algo": algo,
        "protocol": protocol.id,
        "protocol_fingerprint": protocol.fingerprint,
        "device": device,
        "n_episodes": protocol.n_episodes,
        "seed_start": seeds.start,
        "seed_source": seeds.source,
        "confirm_seed_start": seeds.for_block(protocol, "confirm") if confirmed else None,
        "versions": versions,
    }


def _resolve_protocol(root: Path, protocol: EvalProtocol | str) -> EvalProtocol:
    if isinstance(protocol, EvalProtocol):
        return protocol
    return protocol_for_run(root) if protocol == INLOOP else get_protocol(protocol)


def _score_blocks(protocol: EvalProtocol, blocks: Sequence[str] | None) -> tuple[str, ...]:
    available = BLOCKS if protocol.confirm else ("standard",)
    if blocks is None:
        return available
    if "standard" not in blocks or any(block not in available for block in blocks):
        raise ValueError(
            f"blocks {list(blocks)} must hold 'standard' and only blocks of "
            f"protocol {protocol.id} ({', '.join(available)})"
        )
    return tuple(dict.fromkeys(blocks))


def _check_score_metrics(
    row: Mapping[str, Any], keys: Sequence[str], *, confirmed: bool, label: str
) -> None:
    for field in ("metrics", "confirm_metrics"):
        if field == "confirm_metrics" and not confirmed:
            if field not in row or row[field] is not None:
                raise ValueError(f"{label}: expected null confirm_metrics")
            continue
        metrics = row.get(field)
        if not isinstance(metrics, dict) or not metrics:
            raise ValueError(f"{label}: missing or invalid {field}")
        selection_score(metrics, keys, label=f"{label} {field}")


def _write_rows(path: Path, rows: Sequence[Mapping[str, Any]]) -> Path:
    """Write ``rows`` as JSON lines, atomically (temporary file + rename)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = temporary_path(path)
    try:
        with open(temporary, "w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, sort_keys=True) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            temporary.unlink()
        except OSError:
            pass
        raise
    return path


def scores_file_name(protocol: EvalProtocol) -> str:
    """``<protocol id>.jsonl``; ``inloop.jsonl`` for a run's own protocol."""
    stem = INLOOP if protocol.id.startswith(f"{INLOOP}:") else protocol.id
    return f"{stem}.jsonl"


def run_id_of(run_dir: str | os.PathLike[str]) -> str:
    """The run's recorded ``run_id`` from ``run_record.json``, else its basename."""
    root = Path(run_dir)
    record_path = root / RUN_RECORD_NAME
    if record_path.is_file():
        try:
            payload = read_json_object(record_path, label=RUN_RECORD_NAME)
        except ValueError:
            payload = None
        if isinstance(payload, dict):
            recorded = payload.get("run_id")
            if isinstance(recorded, str) and recorded:
                return recorded
    return root.resolve().name


def _partial_overwrite_problem(
    root: Path,
    resolved: EvalProtocol,
    artifacts: Sequence[RunArtifact],
    run_blocks: Sequence[str],
) -> str | None:
    """Refuse clobbering a fuller in-place score file with a partial rescore."""
    target = root / SCORES_DIR_NAME / scores_file_name(resolved)
    if not target.is_file():
        return None
    try:
        existing = read_scores(target)
    except (OSError, ValueError):
        return None
    if not existing:
        return None
    rel = target.relative_to(root).as_posix()
    new_keys = {(artifact.kind, artifact.step) for artifact in artifacts}
    missing = [
        (row.get("artifact"), row.get("step"))
        for row in existing
        if (row.get("artifact"), row.get("step")) not in new_keys
    ]
    if missing:
        return (
            f"{root.name}: {rel} already holds {len(missing)} scored row(s) "
            f"not covered by this partial rescore; pass out_dir (CLI --out) "
            f"so the existing full score file is not overwritten"
        )
    if "confirm" not in run_blocks and any(
        row.get("confirm_metrics") is not None for row in existing
    ):
        return (
            f"{root.name}: {rel} already holds confirmation-block scores that "
            f"blocks={list(run_blocks)} would drop; pass out_dir (CLI --out) "
            f"to keep them intact"
        )
    return None


def rescore(
    run_dirs: Iterable[str | os.PathLike[str]],
    protocol: EvalProtocol | str,
    *,
    which: Iterable[str] = ARTIFACT_KINDS,
    out_dir: str | os.PathLike[str] | None = None,
    blocks: Sequence[str] | None = None,
    device: str = "cpu",
    seed_start: int | None = None,
    steps: Collection[int] | None = None,
    allow_legacy: bool = False,
    n_envs: int = 1,
) -> list[Path]:
    """Score every artifact of ``run_dirs`` under ``protocol``; write the rows.

    ``protocol`` is an :class:`EvalProtocol`, a registered id, or
    ``"inloop"``: each run's own in-loop evaluation, rebuilt from its
    ``config.json`` (``protocols.protocol_for_run``). Under it a paired
    run's snapshot rows equal its ``eval_info.csv`` rows, an unpaired
    run's only at the first evaluation (see the module docstring), and a
    performance-gated run is refused: no protocol is its staged
    evaluation. ``blocks`` defaults to both
    blocks when the protocol confirms, so ``select()`` can confirm
    within block. ``steps`` scores only the snapshots and checkpoints
    saved at those env steps, besides the best model (a quick look; see
    :func:`run_artifacts`). ``n_envs > 1`` scores paired, deterministic
    protocols across reused parallel subprocess workers
    (``SubprocEvalVecEnv``), matching ``n_envs=1`` bit for bit. Unpaired
    protocols require ``n_envs=1``, and stochastic policies require one
    active worker.
    Every run's artifacts are enumerated and checked against their digests
    before anything is scored, and any problem (including an in-place
    partial rescore that would overwrite a fuller
    ``scores/<protocol>.jsonl``) raises ``ValueError`` naming all of them,
    so a rescore never writes a partial set silently.

    Rows go to ``<run_dir>/scores/<protocol>.jsonl`` (one file per run,
    rewritten whole), or, with ``out_dir``, to one
    ``<out_dir>/scores/<protocol>.jsonl`` holding every run's rows. Each
    row: the run id, the artifact (kind, step, relative paths and
    sha256s, SB3 update count), the protocol id and fingerprint, the
    seed block, the algorithm, the device and library versions, and
    ``metrics`` (standard block) / ``confirm_metrics`` (or ``None``).
    Returns the files written.
    """
    roots = [Path(run_dir) for run_dir in run_dirs]
    if not roots:
        raise ValueError("rescore needs at least one run directory")
    if isinstance(n_envs, bool) or not isinstance(n_envs, int) or n_envs < 1:
        raise ValueError(f"n_envs must be a positive integer, got {n_envs!r}")
    kinds = tuple(which)
    planned: list[tuple[Path, EvalProtocol, tuple[str, ...], list[RunArtifact]]] = []
    problems: list[str] = []
    for root in roots:
        try:
            resolved = _resolve_protocol(root, protocol)
        except (OSError, ValueError) as error:
            problems.append(f"{root.name}: {error}")
            continue
        try:
            _resolve_eval_n_envs(resolved, n_envs)
        except ValueError as error:
            problems.append(f"{root.name}: {error}")
        device_problem = _device_problem(resolved, device)
        if device_problem is not None:
            problems.append(f"{root.name}: {device_problem}")
        try:
            run_blocks = _score_blocks(resolved, blocks)
            config = _run_config(root)
            resolve_seed_block(
                resolved, run_config=config, seed_start=seed_start, blocks=run_blocks
            )
        except (OSError, ValueError) as error:
            problems.append(f"{root.name}: {error}")
            continue
        artifacts, found = run_artifacts(
            root, kinds, config=config, steps=steps, allow_legacy=allow_legacy
        )
        problems.extend(found)
        if out_dir is None and not found:
            overwrite_problem = _partial_overwrite_problem(
                root, resolved, artifacts, run_blocks
            )
            if overwrite_problem is not None:
                problems.append(overwrite_problem)
        planned.append((root, resolved, run_blocks, artifacts))
    if problems:
        raise ValueError(
            "rescore refused before scoring anything:\n  " + "\n  ".join(problems)
        )
    versions = _versions()
    written: list[Path] = []
    combined: list[dict[str, Any]] = []
    combined_protocol: EvalProtocol | None = None
    for root, resolved, run_blocks, artifacts in planned:
        eff_n_envs = _resolve_eval_n_envs(resolved, n_envs)
        shared_venv = (
            _make_base_eval_env(resolved, seed=0, n_envs=eff_n_envs)
            if resolved.paired and eff_n_envs > 1 and artifacts
            else None
        )
        rows: list[dict[str, Any]] = []
        try:
            for artifact in artifacts:
                scored = score_model(
                    root / artifact.model,
                    None if artifact.normalizer is None else root / artifact.normalizer,
                    resolved,
                    device=device,
                    blocks=run_blocks,
                    seed_start=seed_start,
                    n_envs=eff_n_envs,
                    allow_legacy=allow_legacy,
                    _shared_venv=shared_venv,
                    _planned=artifact,
                )
                identity = _score_identity(
                    root, artifact, resolved,
                    algo=scored.algo,
                    device=device,
                    versions=versions,
                    seeds=scored.seed_block,
                    confirmed="confirm" in run_blocks,
                )
                row = {
                    **identity,
                    "metrics": dict(scored.metrics["standard"]),
                    "confirm_metrics": (
                        dict(scored.metrics["confirm"]) if "confirm" in run_blocks else None
                    ),
                }
                _check_score_metrics(
                    row, resolved.selection_keys, confirmed="confirm" in run_blocks,
                    label=f"{root.name}/{artifact.model}",
                )
                rows.append(row)
        finally:
            if shared_venv is not None:
                shared_venv.close()
        if out_dir is None:
            written.append(
                _write_rows(root / SCORES_DIR_NAME / scores_file_name(resolved), rows)
            )
        else:
            combined.extend(rows)
            combined_protocol = combined_protocol or resolved
    if out_dir is not None:
        assert combined_protocol is not None
        written.append(
            _write_rows(
                Path(out_dir) / SCORES_DIR_NAME / scores_file_name(combined_protocol),
                combined,
            )
        )
    return written


def read_scores(path: str | os.PathLike[str]) -> list[dict[str, Any]]:
    """Parse rows only. Use :func:`validated_scores` for cache reuse."""
    rows: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as stream:
        for number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict) or row.get("schema") != SCORE_SCHEMA:
                raise ValueError(f"{path}:{number} is not a {SCORE_SCHEMA} row")
            rows.append(row)
    return rows


def validated_scores(
    path: str | os.PathLike[str],
    run_dir: str | os.PathLike[str],
    protocol: EvalProtocol | str,
    *,
    which: Iterable[str],
    steps: Collection[int] | None = None,
    allow_legacy: bool = False,
    device: str = "cpu",
    seed_start: int | None = None,
    required_metrics: Iterable[str] = (),
    blocks: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Read one complete, reusable score series for the specified run.

    Recheck the artifact bindings and compare against the same evidence a
    fresh rescore writes. A confirming protocol requires both batches on
    every artifact, even if a particular candidate would never win. An
    explicit standard-only query validates a partial report, never a pick.
    ``required_metrics`` adds any plot or report inputs to the selection
    metrics. An incomplete or stale series raises ``ValueError`` so the
    caller can rescore or exclude that run independently.
    """
    from courtside_dynamics.training.algos import resolve_algo

    rows = read_scores(path)
    if not rows:
        raise ValueError(f"{path}: empty score file")
    root = Path(run_dir)
    resolved = _resolve_protocol(root, protocol)
    _check_device(resolved, device)
    config = _run_config(root)
    check_checkpoint_environment(config, resolved.env_cls)
    run_blocks = _score_blocks(resolved, blocks)
    seeds = resolve_seed_block(
        resolved, run_config=config, seed_start=seed_start, blocks=run_blocks
    )
    artifacts, problems = run_artifacts(
        root, which, config=config, steps=steps, allow_legacy=allow_legacy
    )
    if problems:
        raise ValueError(f"{path}: " + "; ".join(problems))
    if len(rows) != len(artifacts):
        raise ValueError(f"{path}: expected {len(artifacts)} artifacts, found {len(rows)}")
    # run_artifacts checks the model family against train_config.algo.
    # Keep the concrete class name, including DemoSAC for SAC-family weights.
    algo = resolve_algo(config["train_config"]["algo"]).__name__
    versions = _versions()
    keys = tuple(dict.fromkeys((*resolved.selection_keys, *required_metrics)))
    seen: set[tuple[str, int | None]] = set()
    for index, (row, artifact) in enumerate(zip(rows, artifacts, strict=True), start=1):
        label = f"{path}:{index} ({artifact.kind} at step {artifact.step})"
        key = (artifact.kind, artifact.step)
        if key in seen:
            raise ValueError(f"{label}: duplicate candidate")
        seen.add(key)
        expected = _score_identity(
            root, artifact, resolved, algo=algo, device=device, versions=versions,
            seeds=seeds, confirmed="confirm" in run_blocks,
        )
        for field, value in expected.items():
            # Strict JSON types matter for flags and step/seed counts.
            if field not in row or json.dumps(row[field], sort_keys=True) != json.dumps(
                value, sort_keys=True
            ):
                raise ValueError(f"{label}: stale or missing {field}")
        _check_score_metrics(row, keys, confirmed="confirm" in run_blocks, label=label)
    return rows
