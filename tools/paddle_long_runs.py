"""Train the tuned PaddleTennis PPO setup for 3 million steps, six seeds.

The plan, its decision rule and the results are in docs/paddle_long_runs.md.
Every job is the *control* arm of tools/paddle_shot_comparison.py with a
longer budget and ``action_noise_floor`` 0.2. The six training seeds are
the six earlier runs of that setup.

Usage, one CPU thread per job, from a clean clone that stays untouched
until the last job has started::

    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=$PWD/src
    python tools/paddle_long_runs.py run DIR seed-1
    python tools/paddle_long_runs.py report DIR --write docs/paddle_long_evidence.json
    python tools/paddle_long_runs.py report --read docs/paddle_long_evidence.json

``run`` trains and then scores one job, and refuses uncommitted code. A
job directory is used once. ``report`` refuses jobs from different
revisions and gives no verdict until every seed is scored.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from courtside_dynamics.envs._paddle_court import scripted_ground_opponent
from courtside_dynamics.envs.paddle_tennis import PaddleTennisEnv
from courtside_dynamics.experiments import paddle_ground2, records
from courtside_dynamics.experiments.harness import run_artifacts
from courtside_dynamics.seed_ledger import LONG_RUNS
from courtside_dynamics.training import TrainConfig, train
from courtside_dynamics.training.algos import CheckpointPolicy
from courtside_dynamics.training.artifacts import _git_dirty, _git_sha

try:
    from tools import paddle_reach_comparison as reach
    from tools import paddle_shot_comparison as shot
    from tools._checkout import checkout_package_mismatch
except ModuleNotFoundError:  # invoked via python tools/paddle_long_runs.py
    import paddle_reach_comparison as reach  # type: ignore[no-redef]
    import paddle_shot_comparison as shot  # type: ignore[no-redef]
    from _checkout import checkout_package_mismatch  # type: ignore[no-redef]

SCHEMA = "paddle-long-runs/1"
#: Seeds 1-3 are the reach comparison's, 4-6 the shot comparison's.
SEEDS = {
    str(number): seed
    for number, seed in enumerate((*reach.SEEDS.values(), *shot.SEEDS.values()), start=1)
}
JOBS = tuple(f"seed-{number}" for number in SEEDS)
SCRIPTED = reach.SCRIPTED
ROLLOUT = 8 * 1_024
STEPS = 367 * ROLLOUT  # 3,006,464, the first whole rollout past 3 million
EARLIER = reach.STEPS
#: The steps whose policies are scored.
SCORED = (EARLIER, 2 * EARLIER, STEPS)
FLOOR = 0.2
#: The decision rule: receiving k=2 at STEPS, and how many seeds reach it.
BAR, ENOUGH = 0.10, 5


def config(job: str, directory: Path) -> TrainConfig:
    """The shot comparison's control run, longer and with the noise floor."""
    return dataclasses.replace(
        shot.config("control-1", directory),
        seed=SEEDS[job.removeprefix("seed-")],
        total_timesteps=STEPS,
        action_noise_floor=FLOOR,
    )


def noise(directory: Path) -> dict[str, float | None]:
    """The real action noise in force at each scored step of one run."""
    with open(directory / "metrics" / "progress.csv", newline="") as file:
        logged = [
            (int(row["time/total_timesteps"]), float(row["train/action_std"]))
            for row in csv.DictReader(file)
            if row.get("train/action_std")
        ]
    held = [step for step, std in logged if std <= FLOOR * 1.0001]
    result: dict[str, float | None] = {
        str(at): next(std for step, std in logged if step >= at) for at in SCORED[:-1]
    }
    return result | {
        str(STEPS): logged[-1][1],
        "first_at_floor": held[0] if held else None,
    }


def run(root: Path, job: str) -> None:
    """Train and score one job, writing ``DIR/JOB/score.json`` last."""
    problem = (
        checkout_package_mismatch(Path(__file__).resolve().parents[1])
        or paddle_ground2.task_problem()
    )
    if problem or _git_dirty() is not False:
        raise SystemExit(problem or "commit the code before running a job")
    folder = root / job
    folder.mkdir(parents=True)
    result: dict[str, Any] = {"schema": SCHEMA, "job": job}
    if job == SCRIPTED:
        result |= {
            "git": {"sha": _git_sha(), "dirty": False},
            "scores": {"0": reach.score(scripted_ground_opponent, LONG_RUNS)},
        }
    else:
        directory = folder / "train"
        train(config(job, directory))
        record = records.read_json_object(directory / records.RUN_RECORD_NAME)
        if record["budget"]["trained_timesteps"] != STEPS:
            raise ValueError(f"{job} stopped before {STEPS} steps")
        artifacts, problems = run_artifacts(directory, ("snapshots",))
        saved = {a.step: directory / a.model for a in artifacts}
        if problems or not set(SCORED[:-1]) <= set(saved):
            raise ValueError(f"{job} has missing or damaged snapshots: {problems}")
        # The final model is the policy that training ends with.
        policies = {step: saved[step] for step in SCORED[:-1]}
        policies[STEPS] = directory / "model" / "final_model.zip"
        result |= {
            "git": record["git"],
            "seed": record["seeds"]["requested"]["seed"],
            "noise": noise(directory),
            "scores": {
                str(step): reach.score(
                    CheckpointPolicy(
                        records.resolve_checkpoint(model), PaddleTennisEnv, algo="PPO"
                    ),
                    LONG_RUNS,
                )
                for step, model in policies.items()
            },
        }
    records.write_json_atomic(folder / "score.json", result)


def verdict(second_hits: list[float]) -> str:
    """The pre-stated rule on receiving k=2 at STEPS, one share per seed."""
    if len(second_hits) != len(SEEDS):
        return "INCOMPLETE"
    return "RELIABLE" if sum(s >= BAR for s in second_hits) >= ENOUGH else "NOT RELIABLE"


def collect(root: Path) -> dict[str, Any]:
    """Read every finished job and check they came from one clean revision."""
    jobs = {}
    for job in (SCRIPTED, *JOBS):
        path = root / job / "score.json"
        if path.is_file():
            row = records.read_json_object(path)
            if row["schema"] != SCHEMA or row["job"] != job:
                raise ValueError(f"{path} is not {job}'s score")
            jobs[job] = row
    revisions = {json.dumps(r["git"], sort_keys=True) for r in jobs.values()}
    if len(revisions) > 1 or any(json.loads(r)["dirty"] for r in revisions):
        raise ValueError(f"jobs come from mixed or uncommitted code: {revisions}")
    return {"schema": SCHEMA, "steps": STEPS, "jobs": jobs}


def report(evidence: Mapping[str, Any]) -> str:
    """The results as Markdown: one table per step, then the rule."""
    jobs = evidence["jobs"]

    def row(label: str, scored: Mapping[str, Any], real: float | None) -> str:
        pooled, by_role = shot.shares(scored), reach.rates(scored)
        return (
            f"| {label} | {by_role['receiving_k2']:.1%} | {by_role['serving_k2']:.1%} | "
            f"{pooled['landed']:.1%} | {pooled['crossed']:.1%} | {pooled['k1']:.1%} | "
            f"{pooled['returns']:.2f} | {pooled['rally_returns']:.2f} | "
            f"{'' if real is None else f'{real:.2f}'} |"
        )

    lines = []
    for step in SCORED:
        lines += [
            f"**{step:,} steps**",
            "",
            "| Seed | Second hit, receiving | Second hit, serving | First shot in "
            "| First shot crossed | A hit the ball | A's returns | Rally returns "
            "| Real noise |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for number in SEEDS:
            job = jobs.get(f"seed-{number}")
            if job:
                key = str(step)
                lines.append(row(number, job["scores"][key], job["noise"][key]))
        if SCRIPTED in jobs:
            lines.append(row("scripted player", jobs[SCRIPTED]["scores"]["0"], None))
        lines.append("")
    final = []
    for name in JOBS:
        if name in jobs:
            final.append(reach.rates(jobs[name]["scores"][str(STEPS)])["receiving_k2"])
            held = jobs[name]["noise"]["first_at_floor"]
            when = "never reached" if held is None else f"first reached at {held:,} steps"
            lines.append(f"- {name}: noise floor {when}")
    reached = sum(share >= BAR for share in final)
    lines += [
        "",
        f"**{verdict(final)}**: {reached} of {len(final)} scored seeds make a second "
        f"hit on at least {BAR:.0%} of receiving points at {STEPS:,} steps",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    commands = parser.add_subparsers(dest="command", required=True)
    launch = commands.add_parser("run", help="train and score one job")
    launch.add_argument("root", type=Path)
    launch.add_argument("job", choices=(SCRIPTED, *JOBS))
    show = commands.add_parser("report", help="print the tables")
    show.add_argument("root", type=Path, nargs="?")
    show.add_argument("--read", type=Path, help="use saved evidence instead of DIR")
    show.add_argument("--write", type=Path, help="save DIR's scores as evidence")
    args = parser.parse_args(argv)
    if args.command == "run":
        run(args.root, args.job)
        return
    if (args.root is None) == (args.read is None):
        parser.error("report needs a run directory or --read, not both")
    evidence = records.read_json_object(args.read) if args.read else collect(args.root)
    if args.write:
        args.write.write_text(
            json.dumps(evidence, separators=(",", ":"), sort_keys=True) + "\n"
        )
    print(report(evidence))


if __name__ == "__main__":
    main()
