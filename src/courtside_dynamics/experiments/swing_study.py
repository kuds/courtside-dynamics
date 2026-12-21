"""Shared verified PPO snapshot and rollout workers for swing studies."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from functools import lru_cache, partial
from multiprocessing import get_context
from pathlib import Path

from courtside_dynamics.envs.paddle_tennis import PaddleTennisEnv
from courtside_dynamics.experiments import (
    paddle_selection,
    pilot_training,
    records,
    selection_probe,
)
from courtside_dynamics.experiments.swing_replay import Policy, Row
from courtside_dynamics.training.algos import CheckpointPolicy
from courtside_dynamics.training.paddle_diagnosis import evaluation_kwargs

Procedure = Callable[[PaddleTennisEnv, Policy, int, str], Row]
EVIDENCE = Path("docs/paddle_selection_evidence")
JOB = "straight-2"
STEP = 983_040


def checkpoint_identity() -> Row:
    """Use the scheduled snapshot selected by the Phase 5D returns rule."""
    report = records.read_json_object(EVIDENCE / "report.json")
    name = f"{JOB}-{STEP}.json"
    path = EVIDENCE / "fresh" / name
    if report["jobs"][JOB]["selected"]["returns"] != STEP or report["fresh_sha256"][
        name
    ] != records.sha256_file(path):
        raise ValueError("unexpected Phase 5D selection")
    saved = records.read_json_object(path)
    return {
        "source_report_sha256": records.sha256_file(EVIDENCE / "report.json"),
        "job": JOB,
        "step": STEP,
        "run_id": saved["diagnosis"]["run_id"],
        "policy": saved["policy"],
        "normalizer": saved["normalizer"],
    }


def _checkpoint(train: Path) -> records.VerifiedCheckpoint:
    source = checkpoint_identity()
    saved = selection_probe.checkpoint(train, STEP)
    if (
        saved.run_id != source["run_id"]
        or saved.model_sha256 != source["policy"]
        or saved.normalizer_sha256 != source["normalizer"]
    ):
        raise ValueError("unexpected checkpoint or normalizer")
    return saved


def registration(study: Path, design: Row) -> Row:
    train = study / JOB / "train"
    published = paddle_selection.EVIDENCE / JOB / "train" / records.SYNC_MANIFEST_NAME
    if records.sha256_file(train / records.SYNC_MANIFEST_NAME) != records.sha256_file(
        published
    ):
        raise ValueError("training manifest differs from published run")
    paddle_selection.recount(EVIDENCE)
    saved = _checkpoint(train)
    runtime = pilot_training.ppo_registration()
    profile = runtime.pop("profile")
    if profile["versions"] != saved.config["versions"]:
        raise ValueError("use the producing evaluation software versions")
    return {
        "design": design,
        "installed_sha": profile["git_sha"],
        "versions": profile["versions"],
        **runtime,
    }


@lru_cache(maxsize=1)
def _policy(train: Path) -> CheckpointPolicy:
    return CheckpointPolicy(_checkpoint(train), PaddleTennisEnv, algo="PPO")


def _run_seed(study: Path, job: tuple[Procedure, int, str]) -> Row:
    procedure, seed, server = job
    policy = _policy(study / JOB / "train")
    with closing(PaddleTennisEnv(**evaluation_kwargs(policy.checkpoint.config))) as env:
        return procedure(env, policy, seed, server)


def measure(
    study: Path, workers: int, blocks: Sequence[tuple[Procedure, range]]
) -> list[Row]:
    """Restart alternating initial servers for each registered seed block."""
    jobs = [
        (procedure, seed, "ab"[index % 2])
        for procedure, seeds in blocks
        for index, seed in enumerate(seeds)
    ]
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=get_context("spawn")
    ) as pool:
        return list(pool.map(partial(_run_seed, study), jobs))
