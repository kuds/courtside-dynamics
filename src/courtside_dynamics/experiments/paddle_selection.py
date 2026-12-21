"""Test checkpoint tiebreakers on archived PPO runs. See docs/paddle_selection.md."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import Future, ProcessPoolExecutor
from dataclasses import asdict
from functools import partial
from multiprocessing import get_context
from pathlib import Path

from courtside_dynamics.experiments import (
    pilot_analysis,
    pilot_training,
    records,
    selection_probe,
    serve_analysis,
    snapshots,
)
from courtside_dynamics.experiments.paddle_pilot import fresh_evaluation
from courtside_dynamics.experiments.reward_selection import verified_histories
from courtside_dynamics.experiments.selection_comparison import (
    Batch,
    Row,
    compare_rules,
    rules,
    standard_batches,
    summarize,
)
from courtside_dynamics.experiments.serve_analysis import JOBS
from courtside_dynamics.seed_ledger import SELECTION_FRESH_BLOCKS, validate_seed_range

EVIDENCE = Path("docs/paddle_serve_evidence")
FRESH = dict(zip(JOBS, SELECTION_FRESH_BLOCKS, strict=True))


def _design() -> Row:
    for block in FRESH.values():
        start, end = block
        if end - start + 1 != pilot_analysis.EPISODES:
            raise ValueError("unexpected block size")
        validate_seed_range(start, pilot_analysis.EPISODES, allow=(block,))
    return {
        "schema": "paddle-checkpoint-comparison/1",
        "serve_plan": records.sha256_file(EVIDENCE / "plan.json"),
        "serve_report": records.sha256_file(EVIDENCE / "report.json"),
        "rules": {arm: asdict(rule) for arm, rule in rules().items()},
        "fresh_inclusive": FRESH,
        "episodes": pilot_analysis.EPISODES,
        "horizon": pilot_analysis.HORIZON,
        "primary": "returns minus reward first landing rate on all B-served points",
        "bootstrap_seed": pilot_analysis.BOOTSTRAP_SEED,
        "bootstrap_draws": pilot_analysis.BOOTSTRAP_DRAWS,
    }


def _registration(study: Path) -> tuple[Row, dict[str, list[Row]]]:
    """Require the published training runs and verify all 120 snapshot pairs."""
    histories = verified_histories(study, evidence=EVIDENCE)
    plan = records.read_json_object(EVIDENCE / "plan.json")["registration"]
    jobs = records.read_json_object(EVIDENCE / "report.json")["jobs"]
    runtime = pilot_training.ppo_registration()
    standards = {}
    for name, history in histories.items():
        train = study / name / "train"
        if (
            records.sha256_file(train / records.SYNC_MANIFEST_NAME)
            != jobs[name]["manifest_sha256"]
        ):
            raise ValueError(f"unexpected archive for {name}")
        _, checked = pilot_training.verify_training(train, plan, name)
        if any(jobs[name][key] != value for key, value in checked.items()):
            raise ValueError(f"{name} differs from its original receipt")
        if runtime["profile"]["versions"] != plan["jobs"][name]["profile"]["versions"]:
            raise ValueError("use the original evaluation software versions")
        standards[name] = standard_batches(history)

    return {
        "design": _design(),
        "standards_sha256": records.canonical_sha256(standards),
        "installed_sha": runtime["profile"]["git_sha"],
        "versions": runtime["profile"]["versions"],
        **{key: value for key, value in runtime.items() if key != "profile"},
    }, standards


def freeze(root: Path, study: Path) -> str:
    registration, _ = _registration(study)
    digest = records.canonical_sha256(registration)
    root.mkdir(parents=True, exist_ok=False)
    records.write_json_atomic(
        root / "plan.json",
        {
            "frozen_at": records.utc_now(),
            "registration": registration,
            "sha256": digest,
        },
    )
    return digest


def _plan(root: Path) -> Row:
    plan = records.read_json_object(root / "plan.json")
    registration = plan["registration"]
    if records.canonical_sha256(registration) != plan[
        "sha256"
    ] or records.canonical_sha256(registration["design"]) != records.canonical_sha256(
        _design()
    ):
        raise ValueError("plan or comparison design changed")
    return plan


def _trace(name: str) -> list[Row]:
    train = EVIDENCE / name / "train"
    job = records.read_json_object(EVIDENCE / "report.json")["jobs"][name]
    if (
        records.sha256_file(train / records.SYNC_MANIFEST_NAME)
        != job["manifest_sha256"]
    ):
        raise ValueError("unrecognized original manifest")
    entries = records.sealed_entries(train, job["run_id"])
    path = train / pilot_training.TRACE
    if records.sha256_file(path) != entries[pilot_training.TRACE][1]:
        raise ValueError("unrecognized original trace")
    return records.read_json_object(path)["measurements"]


def _confirmation(train: Path, pending: dict[int, Future[Batch]], step: int) -> Batch:
    # Only the original proposals are known in advance. Collect any additional
    # candidate as soon as the alternate rule proposes it.
    if step in pending:
        return pending[step].result()
    return selection_probe.confirm(train, step)


def _fresh(study: Path, name: str, step: int) -> Row:
    saved = selection_probe.checkpoint(study / name / "train", step)
    block = FRESH[name]
    return fresh_evaluation(saved, block[0], allowed=(block,))


def _selection(rows: dict[str, list[Row]]) -> dict[str, Row]:
    jobs = records.read_json_object(EVIDENCE / "report.json")["jobs"]
    if set(rows) != set(JOBS):
        raise ValueError("incomplete comparison")
    return {
        name: summarize(rows[name], jobs[name]["selected"]["step"]) for name in JOBS
    }


def _winners(results: dict[str, Row]) -> list[tuple[str, int]]:
    return [
        (name, step)
        for name in JOBS
        for step in sorted(set(results[name]["selected"].values()))
    ]


def run(root: Path, study: Path, workers: int) -> Row:
    plan = _plan(root)
    registration, standards = _registration(study)
    if records.canonical_sha256(registration) != plan["sha256"]:
        raise ValueError("source, settings or archive changed since freeze")
    # A failed attempt leaves its evidence in place. Never overwrite a study.
    (root / "fresh").mkdir()
    traces = {name: _trace(name) for name in JOBS}
    rows = {}
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=get_context("spawn")
    ) as pool:
        pending = {
            name: {
                row["step"]: pool.submit(
                    selection_probe.confirm, study / name / "train", row["step"]
                )
                for row in trace
                if row["confirmation"] is not None
            }
            for name, trace in traces.items()
        }
        for name in JOBS:
            collect = partial(_confirmation, study / name / "train", pending[name])
            rows[name] = compare_rules(standards[name], traces[name], collect)
        results = _selection(rows)
        # Lock both decisions in every run before using a single fresh feed.
        records.write_json_atomic(
            root / "selection.json",
            {"plan_sha256": plan["sha256"], "rows": rows, "results": results},
        )
        fresh = {
            (name, step): pool.submit(_fresh, study, name, step)
            for name, step in _winners(results)
        }
        for (name, step), future in fresh.items():
            records.write_json_atomic(
                root / "fresh" / f"{name}-{step}.json", future.result()
            )

    report = _report(root)
    records.write_json_atomic(root / "report.json", report)
    return report


def _recorded(rows: list[Row], step: int) -> Batch:
    for row in rows:
        if row["step"] == step and row["confirmation"] is not None:
            return row["confirmation"]
    raise ValueError(f"missing paired confirmation at {step}")


def _diagnosis(root: Path, name: str, step: int) -> Row:
    fresh = records.read_json_object(root / "fresh" / f"{name}-{step}.json")
    diagnosis = fresh["diagnosis"]
    train = EVIDENCE / name / "train"
    run_id = records.read_json_object(EVIDENCE / "report.json")["jobs"][name]["run_id"]
    entries = records.sealed_entries(train, run_id)
    if (
        diagnosis["run_id"] != run_id
        or diagnosis["step"] != step
        or fresh["policy"] != entries[f"snapshots/{snapshots.model_file_name(step)}"][1]
        or fresh["normalizer"]
        != entries[f"snapshots/{snapshots.normalizer_file_name(step)}"][1]
    ):
        raise ValueError(f"{name} fresh data does not match selected snapshot {step}")
    return diagnosis


def _report(root: Path) -> Row:
    """Rebuild every decision and every paired difference without loading a model."""
    plan = _plan(root)
    evidence = records.read_json_object(root / "selection.json")
    rows = evidence["rows"]
    standards = {
        name: [{"step": row["step"], "standard": row["standard"]} for row in series]
        for name, series in rows.items()
    }
    if (
        evidence["plan_sha256"] != plan["sha256"]
        or records.canonical_sha256(standards)
        != plan["registration"]["standards_sha256"]
    ):
        raise ValueError("standard evaluations disagree with registration")
    for name in JOBS:
        rebuilt = compare_rules(
            standards[name], _trace(name), partial(_recorded, rows[name])
        )
        if rebuilt != rows[name]:
            raise ValueError(
                f"inconsistent decisions or unused confirmation for {name}"
            )
    results = _selection(rows)
    if results != evidence["results"]:
        raise ValueError("recorded selections do not match replay")
    paths = {f"{name}-{step}.json" for name, step in _winners(results)}
    if {p.name for p in (root / "fresh").iterdir()} != paths:
        raise ValueError("unexpected fresh measurements")
    for name, job in results.items():
        diagnoses = {
            arm: _diagnosis(root, name, step) for arm, step in job["selected"].items()
        }
        job["analysis"] = serve_analysis.compare_checkpoints(
            diagnoses["reward"]["episode_records"],
            diagnoses["returns"]["episode_records"],
            seed_start=FRESH[name][0],
        )
        for arm, diagnosis in diagnoses.items():
            pilot_analysis.check_diagnosis(diagnosis, job["analysis"][arm], FRESH[name])
    return {
        "plan_sha256": plan["sha256"],
        "selection_sha256": records.sha256_file(root / "selection.json"),
        "fresh_sha256": {
            p: records.sha256_file(root / "fresh" / p) for p in sorted(paths)
        },
        "jobs": results,
    }


def recount(root: Path) -> Row:
    report = _report(root)
    if report != records.read_json_object(root / "report.json"):
        raise ValueError("report differs from the measured evidence")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    for action in ("freeze", "run", "recount"):
        command = actions.add_parser(action)
        command.add_argument("directory", type=Path)
        if action != "recount":
            command.add_argument("--study", type=Path, required=True)
        if action == "run":
            command.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    args = parser.parse_args()
    if args.action == "freeze":
        print(freeze(args.directory, args.study))
        return
    if args.action == "run":
        report = run(args.directory, args.study, args.workers)
    else:
        report = recount(args.directory)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
