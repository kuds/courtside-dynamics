"""Audit PaddleTennis first-shot incentives. See docs/paddle_rewards.md."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from courtside_dynamics.experiments import paddle_ground2, records
from courtside_dynamics.experiments.protocols import get_protocol
from courtside_dynamics.experiments.reward_analysis import first_shots, fixed_horizon
from courtside_dynamics.experiments.reward_controls import CONTROLS
from courtside_dynamics.experiments.reward_ledger import SHAPED, TASK, A, B, check_equal
from courtside_dynamics.experiments.reward_probe import (
    ROLES,
    SEEDS,
    Row,
    continuous,
    matched_points,
    ppo_discount,
)
from courtside_dynamics.experiments.reward_selection import audit_selection
from courtside_dynamics.training.artifacts import notebook_release

_JOBS = (*ROLES.values(), *CONTROLS)


def _run(name: str) -> list[Row]:
    for server, role in ROLES.items():
        if name == role:
            return matched_points(server)
    return continuous(name)


def summarize(batches: dict[str, list[Row]], gamma: float) -> Row:
    """Require the full grid, ordering and the same initial feeds before pooling."""
    check_equal(set(batches), set(_JOBS), "audit groups")
    for name, batch in batches.items():
        check_equal(len(batch), len(SEEDS), name)
    for i, seed in enumerate(SEEDS):
        for side, role in ROLES.items():
            feed = batches[role][i]
            trials = feed["trials"]
            check_equal(set(trials), set(CONTROLS), "control set")
            launch = trials["wait"]["launch"]

            rows = [*trials.items(), ("legal_out", feed["cutoff"])]
            if side == (A, B)[i % 2]:
                for name in CONTROLS:
                    episode = batches[name][i]
                    check_equal(episode["steps"], 1500, "continuous horizon")
                    rows.append((name, episode))
            for name, row in rows:
                check_equal(
                    (row["control"], row["server"], row["seed"], row["launch"]),
                    (name, side.name, seed, launch),
                    "matched feed",
                )
    return {
        "first_shots": {k: first_shots(batches[k], gamma) for k in ROLES.values()},
        "continuous": {k: fixed_horizon(batches[k], gamma) for k in CONTROLS},
    }


def run(directory: Path, *, workers: int, study: Path | None) -> Row:
    """Collect a full run in a new directory. Never replace an earlier measurement."""
    if problem := paddle_ground2.task_problem():
        raise ValueError(problem)
    selection = audit_selection(study) if study is not None else None
    gamma = ppo_discount()
    directory.mkdir(parents=True, exist_ok=False)
    if workers == 1:
        batches = {name: _run(name) for name in _JOBS}
    else:
        with ProcessPoolExecutor(
            max_workers=workers, mp_context=get_context("spawn")
        ) as pool:
            batches = dict(zip(_JOBS, pool.map(_run, _JOBS), strict=True))
    data = directory / "controls.json"
    records.write_json_atomic(data, batches)
    report = {
        **notebook_release(),
        "protocols": {name: get_protocol(name).fingerprint for name in (TASK, SHAPED)},
        "seeds": list(SEEDS),
        "gamma": gamma,
        "controls_sha256": records.sha256_file(data),
        "selection": selection,
        **summarize(batches, gamma),
    }
    records.write_json_atomic(directory / "report.json", report)
    return report


def recount(directory: Path, study: Path | None) -> Row:
    """Verify checksums and reproduce the results without running physics."""
    report = records.read_json_object(directory / "report.json")
    data = directory / "controls.json"
    check_equal(records.sha256_file(data), report["controls_sha256"], "control digest")
    check_equal(report["seeds"], list(SEEDS), "calibration seeds")
    check_equal(report["gamma"], ppo_discount(), "PPO discount")
    check_equal(report["protocols"], paddle_ground2.FINGERPRINTS, "protocols")
    result = summarize(records.read_json_object(data), report["gamma"])
    if report["selection"] is not None:
        if study is None:
            raise ValueError("provide --serve-study to verify the selection audit")
        result["selection"] = audit_selection(study)
    elif study is not None:
        raise ValueError("the original audit did not include a serve study")
    for name, values in result.items():
        if records.canonical_sha256(values) != records.canonical_sha256(report[name]):
            raise ValueError(f"recount disagrees with {name}")
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    parser.add_argument(
        "--serve-study", type=Path, help="Phase 5B root with original evaluation CSVs"
    )
    parser.add_argument(
        "--recount", action="store_true", help="verify in memory without simulation"
    )
    args = parser.parse_args(argv)
    if args.recount:
        report = recount(args.directory, args.serve_study)
    else:
        report = run(args.directory, workers=args.workers, study=args.serve_study)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
