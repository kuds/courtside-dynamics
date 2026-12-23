"""Train PaddleTennis with the forward limit for 3 million steps, two ways.

The plan, its decision rules and the results are in
docs/paddle_limit_runs.md. Every job trains one policy from scratch with the
setup of tools/paddle_long_runs.py on the task with the forward limit. The
arms differ only in PPO's learning rate: ``constant`` keeps it at 3e-4, and
``falling`` lowers it in a straight line to 0 at the last step.

Usage, one CPU thread per job, from a clean clone that stays untouched
until the last job has started::

    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=$PWD/src
    python tools/paddle_limit_runs.py run DIR constant-1
    python tools/paddle_limit_runs.py report DIR --write docs/paddle_limit_evidence.json
    python tools/paddle_limit_runs.py report --read docs/paddle_limit_evidence.json

``run`` trains and then scores one job, and refuses uncommitted code. The
job ``scripted`` only scores the scripted player. A job directory is used
once. ``report`` refuses jobs from different revisions and gives no verdict
until all 12 runs are scored.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import functools
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from courtside_dynamics.envs import PaddleTennisEnv
from courtside_dynamics.experiments import records
from courtside_dynamics.experiments.harness import run_artifacts
from courtside_dynamics.numerics import cpu_numerics_problem
from courtside_dynamics.recipes import RECIPES
from courtside_dynamics.seed_ledger import LIMIT_RUNS
from courtside_dynamics.training import TrainConfig, train
from courtside_dynamics.training.algos import CheckpointPolicy
from courtside_dynamics.training.artifacts import _git_dirty, _git_sha

try:
    from tools import paddle_control_test as control
    from tools import paddle_long_runs as long_runs
    from tools import paddle_reach_comparison as reach
    from tools._checkout import checkout_package_mismatch
except ModuleNotFoundError:  # invoked via python tools/paddle_limit_runs.py
    import paddle_control_test as control  # type: ignore[no-redef]
    import paddle_long_runs as long_runs  # type: ignore[no-redef]
    import paddle_reach_comparison as reach  # type: ignore[no-redef]
    from _checkout import checkout_package_mismatch  # type: ignore[no-redef]

SCHEMA = "paddle-limit-runs/1"
#: The runs of 2026-12-23 trained on the trial of this task, at eb0d433. The
#: task plays exactly like it, but refuses its policies.
TASK = PaddleTennisEnv
ARMS = CONSTANT, FALLING = ("constant", "falling")
#: New training seeds, the same in both arms. Their evaluation streams start
#: 1,000,000 higher.
SEEDS = {str(n): 15_011_000 + 1_000 * n for n in range(1, 7)}
JOBS = tuple(f"{arm}-{number}" for number in SEEDS for arm in ARMS)
SCRIPTED = "scripted"
STEPS, SCORED = long_runs.STEPS, long_runs.SCORED
#: The first rule, for each arm alone: receiving k=2 at STEPS, and how many
#: seeds must reach it. It is the rule of the long runs.
BAR, ENOUGH = long_runs.BAR, long_runs.ENOUGH
#: The second rule: in how many of the six pairs an arm needs more rally
#: returns to be the better one.
PAIRS = 5


def config(job: str, directory: Path) -> TrainConfig:
    """The long runs' setup on the task with the limit, with this arm's rate."""
    # Not at the top: torch must load after the package, or its CPU results
    # are not the pinned ones.
    from stable_baselines3.common.utils import LinearSchedule

    arm, number = job.split("-")
    recipe = RECIPES["PaddleTennis"]
    base = long_runs.config("seed-1", directory)
    model = dict(base.model_kwargs)
    if arm == FALLING:
        model["learning_rate"] = LinearSchedule(model["learning_rate"], 0.0, 1.0)
    return dataclasses.replace(
        base,
        seed=SEEDS[number],
        model_kwargs=model,
        env_fn=functools.partial(
            TASK, **{**recipe.env_kwargs, "reach_mode": "approach"}
        ),
        eval_env_fn=functools.partial(
            TASK, **{**recipe.env_kwargs, **recipe.eval_env_overrides}
        ),
    )


def score(model: Path) -> dict[str, Any]:
    policy = control.Watched(
        CheckpointPolicy(records.resolve_checkpoint(model), TASK, algo="PPO")
    )
    return reach.score(policy, LIMIT_RUNS, more=policy.read, env_class=TASK)


def updates(directory: Path) -> dict[str, list[float]]:
    """How far PPO's updates moved the policy, over each third of the run."""
    with open(directory / "metrics" / "progress.csv", newline="") as file:
        rows = [row for row in csv.DictReader(file) if row.get("train/approx_kl")]
    return {
        name: [
            round(float(np.mean([float(row[f"train/{name}"]) for row in part])), 4)
            for part in np.array_split(np.array(rows, dtype=object), 3)
        ]
        for name in ("approx_kl", "clip_fraction")
    }


def run(root: Path, job: str) -> None:
    """Train and score one job, writing ``DIR/JOB/score.json`` last."""
    problem = (
        checkout_package_mismatch(Path(__file__).resolve().parents[1])
        # Lost if anything loads torch before the package.
        or cpu_numerics_problem()
    )
    if problem or _git_dirty() is not False:
        raise SystemExit(problem or "commit the code before running a job")
    folder = root / job
    folder.mkdir(parents=True)
    result: dict[str, Any] = {"schema": SCHEMA, "job": job}
    if job == SCRIPTED:
        result |= {
            "git": {"sha": _git_sha(), "dirty": False},
            "scores": {
                "0": reach.score(TASK.scripted_player, LIMIT_RUNS, env_class=TASK)
            },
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
            "noise": long_runs.noise(directory),
            "updates": updates(directory),
            "scores": {str(step): score(model) for step, model in policies.items()},
        }
    records.write_json_atomic(folder / "score.json", result)


def collect(root: Path) -> dict[str, Any]:
    """Read every finished job and check they came from one clean revision."""
    jobs = {}
    for job in (SCRIPTED, *JOBS):
        path = root / job / "score.json"
        if path.is_file():
            row = records.read_json_object(path)
            if row["schema"] != SCHEMA or row["job"] != job:
                raise ValueError(f"{path} is not {job}'s score")
            row["scores"] = {s: control.pool(v) for s, v in row["scores"].items()}
            jobs[job] = {key: row[key] for key in row if key not in ("schema", "job")}
    if len({(j["git"]["sha"], j["git"]["dirty"]) for j in jobs.values()}) > 1:
        raise ValueError("the jobs are from mixed revisions")
    return {"schema": SCHEMA, "steps": STEPS, "jobs": jobs}


def reliable(shares: Sequence[float]) -> str:
    """The first rule, for one arm's receiving k=2 at STEPS."""
    if len(shares) < len(SEEDS):
        return "INCOMPLETE"
    passed = sum(share >= BAR for share in shares) >= ENOUGH
    return "RELIABLE" if passed else "NOT RELIABLE"


def better(rallies: Mapping[str, Sequence[float]]) -> str:
    """The second rule: which arm rallies more, seed by seed."""
    if any(len(rallies[arm]) < len(SEEDS) for arm in ARMS):
        return "INCOMPLETE"
    pairs = list(zip(rallies[CONSTANT], rallies[FALLING], strict=True))
    if sum(falling > constant for constant, falling in pairs) >= PAIRS:
        return "FALLING"
    if sum(constant > falling for constant, falling in pairs) >= PAIRS:
        return "CONSTANT"
    return "NO CLEAR DIFFERENCE"


def report(evidence: Mapping[str, Any]) -> str:
    """The results as Markdown: two tables per arm, then the rules."""
    jobs = evidence["jobs"]

    def final(label: str, scored: Mapping[str, Any]) -> str:
        rates = reach.rates(scored)
        return (
            f"| {label} | {rates['receiving_k1']:.1%} | {rates['receiving_landed']:.1%}"
            f" | {rates['receiving_k2']:.1%} | {rates['serving_k1']:.1%} | "
            f"{rates['serving_landed']:.1%} | {rates['serving_k2']:.1%} | "
            f"{rates['returns']:.2f} | {rates['rally_returns']:.2f} |"
        )

    lines = []
    shares: dict[str, list[float]] = {}
    rallies: dict[str, list[float]] = {}
    for arm in ARMS:
        runs = [(n, jobs[f"{arm}-{n}"]) for n in SEEDS if f"{arm}-{n}" in jobs]
        ends = [reach.rates(job["scores"][str(STEPS)]) for _, job in runs]
        shares[arm] = [rates["receiving_k2"] for rates in ends]
        rallies[arm] = [rates["rally_returns"] for rates in ends]
        lines += [
            f"**{arm}**",
            "",
            "| Seed | Second hit, receiving: 1M | 2M | 3M | Rally returns: 1M | 2M "
            "| 3M | Real noise: 1M | 2M | 3M | `approx_kl`, each third |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for number, job in runs:
            rates = [reach.rates(job["scores"][str(step)]) for step in SCORED]
            cells = [f"{r['receiving_k2']:.1%}" for r in rates]
            cells += [f"{r['rally_returns']:.2f}" for r in rates]
            cells += [f"{job['noise'][str(step)]:.2f}" for step in SCORED]
            cells.append(" / ".join(f"{x:.2f}" for x in job["updates"]["approx_kl"]))
            lines.append(f"| {number} | {' | '.join(cells)} |")
        lines += [
            "",
            "| Seed, at 3M | A hit the ball, receiving | First shot in | Second hit "
            "| A hit the ball, serving | First shot in | Second hit | A's returns "
            "| Rally returns |",
            "|---|---|---|---|---|---|---|---|---|",
            *(final(number, job["scores"][str(STEPS)]) for number, job in runs),
        ]
        if SCRIPTED in jobs:
            lines.append(final("scripted player", jobs[SCRIPTED]["scores"]["0"]))
        lines.append("")
    lines += [
        "| Learning rate | Seeds with 10% second hits or more | Verdict "
        "| Average rally returns |",
        "|---|---|---|---|",
    ]
    for arm in ARMS:
        mean = f"{np.mean(rallies[arm]):.2f}" if rallies[arm] else "–"
        lines.append(
            f"| {arm} | {sum(s >= BAR for s in shares[arm])} of {len(shares[arm])} | "
            f"**{reliable(shares[arm])}** | {mean} |"
        )
    lines += ["", f"More rally returns, by the pair rule: **{better(rallies)}**"]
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
