"""Run the bounded PaddleTennis PPO experiment in docs/paddle_ppo_pilot.md.

Use ``python -m courtside_dynamics.experiments.paddle_pilot`` with
``freeze DIR``, ``benchmark DIR``, ``run DIR JOB`` or ``report DIR``.
Only jobs listed under ``eligible`` can launch. Each attempt has one directory
and one fresh evaluation. A failed or interrupted attempt needs review.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

from courtside_dynamics.envs.paddle_tennis import PaddleTennisEnv
from courtside_dynamics.experiments import records
from courtside_dynamics.experiments.pilot_analysis import (
    BENCHMARK,
    EPISODES,
    FRESH,
    JOBS,
    RECOMMENDATION,
    analyze,
    decide,
    forecast,
    summary,
)
from courtside_dynamics.experiments.pilot_training import (
    SCHEMA,
    PilotRecorder,
    build_job,
    registration,
    verify_training,
)
from courtside_dynamics.seed_ledger import PPO_FRESH_BLOCKS, validate_seed_range
from courtside_dynamics.training import train
from courtside_dynamics.training.algos import CheckpointPolicy
from courtside_dynamics.training.paddle_diagnosis import (
    diagnosis_record,
    evaluation_kwargs,
    run_episode,
)


def freeze(root: Path) -> None:
    """Write one preregistration before benchmarking or fitting any policy."""
    plan = registration()
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise ValueError("freeze needs a new or empty experiment directory")
    with (root / "plan.json").open("x", encoding="utf-8") as stream:
        json.dump(
            {
                "frozen_at": records.utc_now(),
                "sha256": records.canonical_sha256(plan),
                "registration": plan,
            },
            stream,
            indent=2,
            allow_nan=False,
        )


def _read_plan(root: Path) -> dict[str, Any]:
    manifest = records.read_json_object(root / "plan.json")
    plan = manifest["registration"]
    if plan["schema"] != SCHEMA or manifest["sha256"] != records.canonical_sha256(plan):
        raise ValueError("damaged or unsupported pilot plan")
    return plan


def _fresh(checkpoint: records.VerifiedCheckpoint, name: str) -> dict[str, Any]:
    """Open only the selected job's dedicated fresh evaluation block."""
    start, _ = FRESH[name]
    validate_seed_range(start, EPISODES, allow=PPO_FRESH_BLOCKS)
    policy = CheckpointPolicy(checkpoint, PaddleTennisEnv, algo="PPO")
    env = PaddleTennisEnv(**evaluation_kwargs(checkpoint.config))
    points, travels, headline = [], [], []
    try:
        for i in range(EPISODES):
            batch, distances = run_episode(
                env, policy, start + i, first_server="ab"[i % 2]
            )
            headline.append(batch[-1].episode_rally_returns_a)
            points.extend(batch)
            travels.extend(distances)
    finally:
        env.close()
    raw = diagnosis_record(
        points,
        "selected PPO on fresh feeds",
        step=checkpoint.step,
        run_id=checkpoint.run_id,
        interpoint_travels=travels,
    )
    for episode, value in zip(raw["episode_records"], headline, strict=True):
        episode["rally_returns_a"] = value
    return {
        "policy": checkpoint.model_sha256,
        "normalizer": checkpoint.normalizer_sha256,
        "diagnosis": raw,
    }


def _result(folder: Path, plan: dict[str, Any]) -> dict[str, Any]:
    name = folder.name
    if (folder / "failure.json").exists():
        return records.read_json_object(folder / "failure.json") | {"status": "FAILED"}
    # A concurrent launch can have claimed its folder just before start.json.
    if not (folder / "receipt.json").is_file():
        return {"status": "RUNNING"}
    if records.read_json_object(folder / "start.json")[
        "plan_sha256"
    ] != records.canonical_sha256(plan):
        raise ValueError("attempt started under a different plan")
    receipt = records.read_json_object(folder / "receipt.json")
    saved, training = verify_training(folder / "train", plan, name)
    if receipt["training"] != training:
        raise ValueError("training evidence changed after scoring")
    result = {**training, "status": "COMPLETE", "job_seconds": receipt["job_seconds"]}
    if name == BENCHMARK:
        result["estimated_training_and_eval_seconds_per_job"] = forecast(result)
        return result
    path = folder / "fresh.json"
    if records.sha256_file(path) != receipt["fresh_sha256"]:
        raise ValueError("fresh evidence changed after scoring")
    fresh = records.read_json_object(path)
    diagnosis = fresh["diagnosis"]
    if (
        fresh["policy"] != saved.model_sha256
        or fresh["normalizer"] != saved.normalizer_sha256
        or diagnosis["run_id"] != saved.run_id
        or diagnosis["step"] != saved.step
        or diagnosis["mode"] != "continuous"
        or diagnosis["points_per_episode"] is not None
        or diagnosis["episodes"] != EPISODES
        or diagnosis["seed_start"] != FRESH[name][0]
        or diagnosis["seed_stop"] != FRESH[name][1] + 1
        or diagnosis["metrics"]["unsafe_terminations"]
    ):
        raise ValueError("fresh report disagrees with the selected checkpoint or task")
    analysis = analyze(name, diagnosis["episode_records"])
    metrics = diagnosis["metrics"]
    for side in ("receiving", "serving"):
        split = analysis[side]
        if (
            split["points"] != metrics[f"{side}_points"]
            or split["partial_points"] != metrics[f"{side}_partial_points"]
            or any(
                split[k]["count"] != metrics[f"{k}_{side}_count"] for k in ("k1", "k2")
            )
        ):
            raise ValueError("fresh point totals disagree with the diagnosis ledger")
    result.update(
        fresh_sha256=receipt["fresh_sha256"],
        fresh_seconds=receipt["fresh_seconds"],
        analysis=analysis,
    )
    return result


def report(root: Path, plan: dict[str, Any]) -> dict[str, Any]:
    """Rebuild the recommendation from verified evidence, never a previous report."""
    results = {}
    for name in JOBS:
        folder = root / name
        if folder.exists():
            try:
                row = _result(folder, plan)
                for key in ("job_seconds", "fresh_seconds"):
                    if key in row and (not math.isfinite(row[key]) or row[key] < 0):
                        raise ValueError("invalid measured duration")
                results[name] = row
            except (
                KeyError,
                ValueError,
                OSError,
                TypeError,
                IndexError,
                OverflowError,
            ) as error:
                results[name] = {"status": "INVALID", "reason": str(error)}
    decision, eligible = decide(results)
    return {
        "plan_sha256": records.canonical_sha256(plan),
        "decision": decision,
        "eligible": eligible,
        "recommendation": RECOMMENDATION[decision],
        "jobs": results,
        "reported_job_seconds": sum(
            row.get("job_seconds", 0.0) for row in results.values()
        ),
    }


def launch(root: Path, plan: dict[str, Any], name: str) -> dict[str, Any]:
    """Authorize this single launch and never overwrite earlier evidence."""
    digest = records.canonical_sha256(plan)
    if records.canonical_sha256(registration()) != digest:
        raise ValueError("current code, host, seeds or recipe differ from plan.json")
    eligible = report(root, plan)["eligible"]
    if name not in eligible:
        raise ValueError(f"{name} is not eligible. Available jobs: {eligible}")
    folder = root / name
    folder.mkdir()
    started = time.monotonic()
    records.write_json_atomic(
        folder / "start.json", {"utc": records.utc_now(), "plan_sha256": digest}
    )
    try:
        directory = folder / "train"
        cfg = build_job(name, directory)
        cfg.extra_callbacks = (PilotRecorder(directory, digest),)
        train(cfg)
        best, training = verify_training(directory, plan, name)
        receipt: dict[str, Any] = {"training": training}
        if name != BENCHMARK:
            scoring = time.monotonic()
            fresh = _fresh(best, name)
            records.write_json_atomic(folder / "fresh.json", fresh)
            receipt["fresh_seconds"] = round(time.monotonic() - scoring, 3)
            receipt["fresh_sha256"] = records.sha256_file(folder / "fresh.json")
            analyze(name, fresh["diagnosis"]["episode_records"])
        receipt["job_seconds"] = round(time.monotonic() - started, 3)
        records.write_json_atomic(folder / "receipt.json", receipt)
        return _result(folder, plan)
    except BaseException as error:
        records.write_json_atomic(
            folder / "failure.json",
            {
                "reason": f"{type(error).__name__}: {error}",
                "job_seconds": round(time.monotonic() - started, 3),
            },
        )
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "benchmark", "run", "report"])
    parser.add_argument("root", type=Path)
    parser.add_argument("job", nargs="?", choices=JOBS[1:])
    args = parser.parse_args(argv)
    if (args.action == "run") != (args.job is not None):
        parser.error("only run requires a job name")
    if args.action == "freeze":
        freeze(args.root)
    plan = _read_plan(args.root)
    if args.action in ("run", "benchmark"):
        result = launch(args.root, plan, args.job or BENCHMARK)
    else:
        result = report(args.root, plan)
        if args.action == "report":
            records.write_json_atomic(args.root / "report.json", result)
            records.write_text_atomic(args.root / "report.md", summary(result))
    print(json.dumps(result, indent=2, allow_nan=False))
    return 2 if result.get("decision") == "REVIEW" else 0


if __name__ == "__main__":
    raise SystemExit(main())
