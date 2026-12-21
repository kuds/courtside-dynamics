"""Run the bounded PaddleTennis PPO experiment in docs/paddle_ppo_pilot.md.

Use ``python -m courtside_dynamics.experiments.paddle_pilot`` with
``freeze DIR``, ``benchmark DIR``, ``run DIR JOB`` or ``report DIR``.
For the matched study use ``freeze DIR --serve-comparison``. All subsequent
commands read the design from the frozen plan. See docs/paddle_serves.md.
Only jobs listed under ``eligible`` can launch. Each attempt has one directory
and one fresh evaluation. A failed or interrupted attempt needs review.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import time
from pathlib import Path
from typing import Any

from courtside_dynamics.envs.paddle_tennis import PaddleTennisEnv
from courtside_dynamics.experiments import (
    pilot_analysis,
    records,
    serve_analysis,
    serve_training,
)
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
    AlternateFirstServe,
    PilotRecorder,
    build_job,
    registration,
    verify_training,
)
from courtside_dynamics.seed_ledger import (
    PPO_FRESH_BLOCKS,
    SERVE_FRESH_BLOCKS,
    validate_seed_range,
)
from courtside_dynamics.training import train
from courtside_dynamics.training.algos import CheckpointPolicy
from courtside_dynamics.training.paddle_diagnosis import (
    diagnosis_record,
    evaluation_kwargs,
    run_episode,
)


def _comparison_plan() -> dict[str, Any]:
    return {
        **serve_training.registration(),
        "analysis": {
            "pairs": serve_analysis.PAIRS,
            "unit": "episode matched by seed and first server",
            "primary": "straight minus full receiving k1 on all B-served points",
            "secondary": ["contact", "crossed", "landed_in", "k2"],
            "partial_points_included": True,
            "bootstrap_seed": pilot_analysis.BOOTSTRAP_SEED,
            "bootstrap_draws": pilot_analysis.BOOTSTRAP_DRAWS,
            "interval": [0.025, 0.975],
            "scope": "descriptive per pair, no extension or automatic promotion",
        },
    }


def freeze(root: Path, *, comparison: bool = False) -> None:
    """Write one preregistration before benchmarking or fitting any policy."""
    plan = _comparison_plan() if comparison else registration()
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
    if plan["schema"] not in (SCHEMA, serve_training.SCHEMA) or manifest[
        "sha256"
    ] != records.canonical_sha256(plan):
        raise ValueError("damaged or unsupported pilot plan")
    return plan


def _check_plan(root: Path, plan: dict[str, Any], *, launching: bool) -> None:
    """Report only under matching code and rules. Launch on the original host."""
    digest = records.canonical_sha256(_read_plan(root))
    if digest != records.canonical_sha256(plan):
        raise ValueError("supplied plan disagrees with the frozen registration")
    comparison = plan["schema"] == serve_training.SCHEMA
    current = _comparison_plan() if comparison else registration()
    if not launching:
        # An archived study can be audited on a different host or a clean
        # checkout with identical package content. Preserve its provenance
        # for all run-file checks. A launch always requires an exact match.
        current = {**current, "hardware": plan["hardware"]}
        if comparison:
            for name, job in current["jobs"].items():
                job["profile"]["git_sha"] = plan["jobs"][name]["profile"]["git_sha"]
        else:
            current["profile"] = {
                **current["profile"],
                "git_sha": plan["profile"]["git_sha"],
            }
    if digest != records.canonical_sha256(current):
        raise ValueError("current code, settings or analysis differ from plan.json")


def _duration(value: Any) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError("invalid measured duration")
    return float(value)


def _attempt(root: Path, name: str) -> Path:
    # Kept outside the run directory so a renamed or lost attempt is visible.
    return root / f"{name}.attempt.json"


def _block(name: str) -> tuple[int, int]:
    if name in serve_analysis.FRESH:
        return serve_analysis.FRESH[name]
    return FRESH[name]


def _analyze(name: str, diagnosis: dict[str, Any]) -> dict[str, Any]:
    episodes = diagnosis["episode_records"]
    if name not in serve_analysis.JOBS:
        return analyze(name, episodes)
    result = serve_analysis.analyze_job(name, episodes)
    if result["first_returns"] != diagnosis["first_returns"]:
        raise ValueError("first-return summary disagrees with point records")
    return result


def _fresh(checkpoint: records.VerifiedCheckpoint, name: str) -> dict[str, Any]:
    """Open only the selected job's dedicated fresh evaluation block."""
    start, _ = _block(name)
    allowed = SERVE_FRESH_BLOCKS if name in serve_analysis.JOBS else PPO_FRESH_BLOCKS
    return fresh_evaluation(checkpoint, start, allowed=allowed)


def fresh_evaluation(
    checkpoint: records.VerifiedCheckpoint,
    start: int,
    *,
    allowed: tuple[tuple[int, int], ...],
) -> dict[str, Any]:
    """Measure the same full-variation task and record both A return counters."""
    validate_seed_range(start, EPISODES, allow=allowed)
    policy = CheckpointPolicy(checkpoint, PaddleTennisEnv, algo="PPO")
    env = PaddleTennisEnv(**evaluation_kwargs(checkpoint.config))
    points, travels, headline = [], [], []
    try:
        for i in range(EPISODES):
            batch, distances = run_episode(
                env, policy, start + i, first_server="ab"[i % 2]
            )
            headline.append(
                (
                    batch[-1].episode_rally_returns_a,
                    batch[-1].episode_valid_return_count_a,
                )
            )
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
        episode["rally_returns_a"], episode["valid_return_count_a"] = value
    return {
        "policy": checkpoint.model_sha256,
        "normalizer": checkpoint.normalizer_sha256,
        "diagnosis": raw,
    }


def _result(
    folder: Path, plan: dict[str, Any], *, verified: dict[str, Any] | None = None
) -> dict[str, Any]:
    name = folder.name
    marker = _attempt(folder.parent, name)
    if not marker.exists() and folder.is_dir() and not any(folder.iterdir()):
        # A concurrent launch may have just claimed its directory.
        return {"status": "RUNNING"}
    start = records.read_json_object(marker)
    if start["plan_sha256"] != records.canonical_sha256(plan) or start["job"] != name:
        raise ValueError("attempt started under a different plan or job")
    if not folder.is_dir():
        raise ValueError("attempt directory is missing")
    if (folder / "failure.json").exists():
        failed = records.read_json_object(folder / "failure.json")
        return {
            "status": "FAILED",
            "reason": failed["reason"],
            "job_seconds": _duration(failed["job_seconds"]),
        }
    if not (folder / "receipt.json").is_file():
        # A crashed or moved experiment cannot be mistaken for a live job.
        if start["host"] != platform.node() or os.name != "posix" or start["pid"] <= 0:
            raise ValueError("no receipt and no verifiable local worker")
        os.kill(start["pid"], 0)
        return {"status": "RUNNING"}
    if records.read_json_object(folder / "start.json") != start:
        raise ValueError("attempt markers disagree")
    receipt = records.read_json_object(folder / "receipt.json")
    total = _duration(receipt["job_seconds"])
    fresh_seconds = _duration(receipt.get("fresh_seconds", 0))
    if fresh_seconds > total:
        raise ValueError("fresh evaluation time exceeds job duration")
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
        or diagnosis["seed_start"] != _block(name)[0]
        or diagnosis["seed_stop"] != _block(name)[1] + 1
        or diagnosis["metrics"]["unsafe_terminations"]
    ):
        raise ValueError("fresh report disagrees with the selected checkpoint or task")
    analysis = _analyze(name, diagnosis)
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
    if verified is not None:
        verified[name] = diagnosis["episode_records"]
    result.update(
        fresh_sha256=receipt["fresh_sha256"],
        fresh_seconds=receipt["fresh_seconds"],
        analysis=analysis,
    )
    return result


_EVIDENCE_ERRORS = (KeyError, ValueError, OSError, TypeError, IndexError, OverflowError)


def report(
    root: Path, plan: dict[str, Any], *, launching: bool = False
) -> dict[str, Any]:
    """Rebuild the recommendation from verified evidence, never a previous report."""
    _check_plan(root, plan, launching=launching)
    comparison = plan["schema"] == serve_training.SCHEMA
    jobs = serve_analysis.JOBS if comparison else JOBS
    results: dict[str, dict[str, Any]] = {}
    verified: dict[str, Any] = {}
    unexpected = sorted(
        entry.name
        for entry in root.iterdir()
        if entry.is_dir()
        and entry.name not in jobs
        and any(
            (entry / filename).exists()
            for filename in (
                "train",
                "start.json",
                "fresh.json",
                "failure.json",
                "receipt.json",
            )
        )
    )
    for marker in root.glob("*.attempt.json"):
        if marker.name.removesuffix(".attempt.json") not in jobs:
            unexpected.append(marker.name)
    for name in jobs:
        folder = root / name
        if folder.exists() or _attempt(root, name).exists():
            try:
                results[name] = _result(folder, plan, verified=verified)
            except _EVIDENCE_ERRORS as error:
                row: dict[str, Any] = {"status": "INVALID", "reason": str(error)}
                # A lost checkpoint invalidates the score, but the total time
                # already spent can still be read from an intact receipt.
                for filename in ("failure.json", "receipt.json"):
                    try:
                        row["job_seconds"] = _duration(
                            records.read_json_object(folder / filename)["job_seconds"]
                        )
                        break
                    except _EVIDENCE_ERRORS:
                        continue
                results[name] = row
    extra = {}
    if unexpected or any(
        r["status"] not in ("COMPLETE", "RUNNING") for r in results.values()
    ):
        decision, eligible = "REVIEW", []
        recommendation = RECOMMENDATION[decision]
    elif comparison:
        eligible = [name for name in jobs if name not in results]
        if len(verified) == len(jobs):
            decision = "COMPLETE"
            recommendation = (
                "Inspect both matched pairs. This comparison cannot authorize scaling."
            )
            paired = serve_analysis.compare(verified)
            extra["pairs"] = paired["pairs"]
        else:
            decision = "COLLECT"
            recommendation = "Finish both arms of both pairs before comparing results."
    else:
        decision, eligible = decide(results)
        recommendation = RECOMMENDATION[decision]
    return {
        **extra,
        "plan_sha256": records.canonical_sha256(plan),
        "decision": decision,
        "eligible": eligible,
        "recommendation": recommendation,
        "jobs": results,
        "unexpected_attempts": unexpected,
        "missing_timing": [
            name for name, row in results.items() if "job_seconds" not in row
        ],
        "reported_job_seconds": sum(
            row.get("job_seconds", 0.0) for row in results.values()
        ),
    }


def launch(root: Path, plan: dict[str, Any], name: str) -> dict[str, Any]:
    """Authorize this single launch and never overwrite earlier evidence."""
    digest = records.canonical_sha256(plan)
    eligible = report(root, plan, launching=True)["eligible"]
    if name not in eligible:
        raise ValueError(f"{name} is not eligible. Available jobs: {eligible}")
    folder = root / name
    folder.mkdir()
    started = time.monotonic()
    start = {
        "utc": records.utc_now(),
        "plan_sha256": digest,
        "job": name,
        "host": platform.node(),
        "pid": os.getpid(),
    }
    records.write_json_atomic(_attempt(root, name), start)
    records.write_json_atomic(folder / "start.json", start)
    try:
        directory = folder / "train"
        builder = (
            serve_training.build_job
            if plan["schema"] == serve_training.SCHEMA
            else build_job
        )
        cfg = builder(name, directory)
        recorder = PilotRecorder(directory, digest)
        cfg.extra_callbacks = (recorder,)
        train(
            cfg,
            train_worker_wrapper=AlternateFirstServe,
            closing_eval_callback=recorder.closing_step,
        )
        best, training = verify_training(directory, plan, name)
        receipt: dict[str, Any] = {"training": training}
        if name != BENCHMARK:
            scoring = time.monotonic()
            fresh = _fresh(best, name)
            records.write_json_atomic(folder / "fresh.json", fresh)
            receipt["fresh_seconds"] = round(time.monotonic() - scoring, 3)
            receipt["fresh_sha256"] = records.sha256_file(folder / "fresh.json")
            _analyze(name, fresh["diagnosis"])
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


def _markdown(plan: dict[str, Any], result: dict[str, Any]) -> str:
    if plan["schema"] == SCHEMA:
        return summary(result)
    lines = pilot_analysis.job_table(result, title="PaddleTennis serve comparison")
    if "pairs" in result:
        jobs = {name: row["analysis"] for name, row in result["jobs"].items()}
        lines.extend(
            ("", serve_analysis.summary({"pairs": result["pairs"], "jobs": jobs}))
        )
    return "\n".join(lines).rstrip() + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "benchmark", "run", "report"])
    parser.add_argument("root", type=Path)
    parser.add_argument("job", nargs="?", choices=(*JOBS[1:], *serve_analysis.JOBS))
    parser.add_argument(
        "--serve-comparison",
        action="store_true",
        help="freeze the four matched jobs instead of the staged pilot",
    )
    parser.add_argument(
        "--read-only",
        action="store_true",
        help="Print the verified report without writing files",
    )
    args = parser.parse_args(argv)
    if args.serve_comparison and args.action != "freeze":
        parser.error("--serve-comparison applies only to freeze")
    if args.read_only and args.action != "report":
        parser.error("--read-only applies only to report")
    if (args.action == "run") != (args.job is not None):
        parser.error("only run requires a job name")
    if args.action == "freeze":
        freeze(args.root, comparison=args.serve_comparison)
    plan = _read_plan(args.root)
    if args.action in ("run", "benchmark"):
        result = launch(args.root, plan, args.job or BENCHMARK)
    else:
        result = report(args.root, plan)
        if args.action == "report" and not args.read_only:
            records.write_json_atomic(args.root / "report.json", result)
            records.write_text_atomic(args.root / "report.md", _markdown(plan, result))
    print(json.dumps(result, indent=2, allow_nan=False))
    return 2 if result.get("decision") == "REVIEW" else 0


if __name__ == "__main__":
    raise SystemExit(main())
