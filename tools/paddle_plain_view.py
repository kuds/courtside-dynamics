"""Train PaddleTennis PPO without the values that label a serve or a return.

The plan, its decision rule and the results are in docs/paddle_plain_view.md.
Every job repeats a ``constant`` run of tools/paddle_limit_runs.py, with the
same seed and setup, on ``PlainViewEnv``. It stops at 1,966,080 steps. The
other arm is not trained again: the ``constant`` runs saved a policy at the
same step, and their scores are in docs/paddle_limit_evidence.json.

Usage, one CPU thread per job, from a clean clone that stays untouched
until the last job has started::

    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=$PWD/src
    python tools/paddle_plain_view.py run DIR plain-1
    python tools/paddle_plain_view.py report DIR --write docs/paddle_plain_evidence.json
    python tools/paddle_plain_view.py report --read docs/paddle_plain_evidence.json

``run`` trains and then scores one job, and refuses uncommitted code. A job
directory is used once. ``report`` refuses jobs from different revisions and
gives no verdict until all six runs are scored.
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

from courtside_dynamics.envs._paddle_plain_view import PlainViewEnv
from courtside_dynamics.experiments import records
from courtside_dynamics.experiments.harness import run_artifacts
from courtside_dynamics.numerics import cpu_numerics_problem
from courtside_dynamics.seed_ledger import LIMIT_RUNS
from courtside_dynamics.training import TrainConfig, train
from courtside_dynamics.training.algos import CheckpointPolicy
from courtside_dynamics.training.artifacts import _git_dirty
from courtside_dynamics.training.paddle_diagnosis import EpisodeTrace

try:
    from tools import paddle_control_test as control
    from tools import paddle_limit_runs as limit
    from tools import paddle_reach_comparison as reach
    from tools._checkout import checkout_package_mismatch
except ModuleNotFoundError:  # invoked via python tools/paddle_plain_view.py
    import paddle_control_test as control  # type: ignore[no-redef]
    import paddle_limit_runs as limit  # type: ignore[no-redef]
    import paddle_reach_comparison as reach  # type: ignore[no-redef]
    from _checkout import checkout_package_mismatch  # type: ignore[no-redef]

SCHEMA = "paddle-plain-view/1"
ARMS = FLAGS, PLAIN = ("flags", "plain")
JOBS = tuple(f"{PLAIN}-{number}" for number in limit.SEEDS)
#: The saved policies that are scored. The verdict uses the last.
SCORED = HALFWAY, STEPS = limit.SCORED[:2]
PAIRS = limit.PAIRS
EVIDENCE = Path(__file__).resolve().parents[1] / "docs" / "paddle_limit_evidence.json"


def config(job: str, directory: Path) -> TrainConfig:
    """The ``constant`` run with this seed, on the plain view and shorter."""
    base = limit.config(job.replace(PLAIN, limit.CONSTANT), directory)

    def plain(env_fn: Any) -> functools.partial[PlainViewEnv]:
        return functools.partial(PlainViewEnv, *env_fn.args, **env_fn.keywords)

    return dataclasses.replace(
        base,
        total_timesteps=STEPS,
        env_fn=plain(base.env_fn),
        eval_env_fn=plain(base.eval_env_fn),
    )


def score(model: Path) -> dict[str, Any]:
    """The same 100 episodes that the ``constant`` policies played.

    The commands that ``Watched`` reads from the trace are left out, because
    the trace has the full observation and this policy never saw it.
    """
    policy = control.Watched(
        CheckpointPolicy(records.resolve_checkpoint(model), PlainViewEnv, algo="PPO")
    )

    def more(points: list[EpisodeTrace]) -> dict[str, Any]:
        return {k: v for k, v in policy.read(points).items() if k != "commands"}

    return reach.score(policy, LIMIT_RUNS, more=more, env_class=PlainViewEnv)


def returned_landed(scored: Mapping[str, Any]) -> float:
    """Shots per episode that land in from a ball the opponent returned.

    They are all landed shots but the first ones against a serve. Whole
    numbers are subtracted, so that rounding never breaks a tie.
    """
    episodes = scored["episodes"]
    each = scored.get("pooled", len(episodes)) / len(episodes)
    landed = sum(round(e["returns"] * each) - e["receiving"][3] for e in episodes)
    return landed / (each * len(episodes))


def noise(directory: Path) -> dict[str, float]:
    """The real action noise in force when each scored policy was saved."""
    with open(directory / "metrics" / "progress.csv", newline="") as file:
        logged = [
            (int(row["time/total_timesteps"]), float(row["train/action_std"]))
            for row in csv.DictReader(file)
            if row.get("train/action_std")
        ]
    return {str(at): next(std for step, std in logged if step >= at) for at in SCORED}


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
    directory = folder / "train"
    train(config(job, directory))
    record = records.read_json_object(directory / records.RUN_RECORD_NAME)
    if record["budget"]["trained_timesteps"] != STEPS:
        raise ValueError(f"{job} stopped before {STEPS} steps")
    artifacts, problems = run_artifacts(directory, ("snapshots",))
    saved = {a.step: directory / a.model for a in artifacts}
    if problems or not set(SCORED) <= set(saved):
        raise ValueError(f"{job} has missing or damaged snapshots: {problems}")
    result = {
        "schema": SCHEMA,
        "job": job,
        "git": record["git"],
        "seed": record["seeds"]["requested"]["seed"],
        "noise": noise(directory),
        "scores": {str(step): score(saved[step]) for step in SCORED},
    }
    records.write_json_atomic(folder / "score.json", result)


def collect(root: Path) -> dict[str, Any]:
    """Read every finished job and check they came from one clean revision."""
    jobs = {}
    for job in JOBS:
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


def better(landed: Mapping[str, Sequence[float]]) -> str:
    """The rule: which view lands more returned balls, seed by seed.

    A tie counts for neither.
    """
    if any(len(landed[arm]) < len(limit.SEEDS) for arm in ARMS):
        return "INCOMPLETE"
    pairs = list(zip(landed[FLAGS], landed[PLAIN], strict=True))
    if sum(plain > flags for flags, plain in pairs) >= PAIRS:
        return "PLAIN"
    if sum(flags > plain for flags, plain in pairs) >= PAIRS:
        return "FLAGS"
    return "NO CLEAR DIFFERENCE"


def report(evidence: Mapping[str, Any], flags: Mapping[str, Any]) -> str:
    """Both arms as Markdown, then the rule. ``flags`` is the other study's evidence."""
    jobs = {
        **{f"{PLAIN}-{n}": evidence["jobs"].get(f"{PLAIN}-{n}") for n in limit.SEEDS},
        **{
            f"{FLAGS}-{n}": flags["jobs"].get(f"{limit.CONSTANT}-{n}")
            for n in limit.SEEDS
        },
    }
    lines = []
    ends: dict[str, list[dict[str, float]]] = {}
    for arm in ARMS:
        runs = [(n, jobs[f"{arm}-{n}"]) for n in limit.SEEDS if jobs[f"{arm}-{n}"]]
        ends[arm] = []
        lines += [
            f"**{arm}**",
            "",
            "| Seed | Returned balls landed per episode: 1M | 2M | Rally returns: 1M "
            "| 2M | First shot in, against a serve: 1M | 2M | First shot in, after "
            "its own serve: 1M | 2M | Second hit, receiving: 1M | 2M | Real noise: "
            "1M | 2M |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for number, job in runs:
            scores = [job["scores"][str(step)] for step in SCORED]
            rates = [reach.rates(s) | {"landed": returned_landed(s)} for s in scores]
            ends[arm].append(rates[-1])
            cells = [f"{r[k]:.2f}" for k in ("landed", "rally_returns") for r in rates]
            cells += [
                f"{r[k]:.1%}"
                for k in ("receiving_landed", "serving_landed", "receiving_k2")
                for r in rates
            ]
            cells += [f"{job['noise'][str(step)]:.2f}" for step in SCORED]
            lines.append(f"| {number} | {' | '.join(cells)} |")
        lines.append("")
    lines += [
        "| Average at 2M | Returned balls landed per episode | Rally returns | First "
        "shot in, against a serve | First shot in, after its own serve | Second hit, "
        "receiving |",
        "|---|---|---|---|---|---|",
    ]
    for arm in ARMS:
        if ends[arm]:
            mean = {k: float(np.mean([r[k] for r in ends[arm]])) for k in ends[arm][0]}
            lines.append(
                f"| {arm} | {mean['landed']:.2f} | {mean['rally_returns']:.2f} | "
                f"{mean['receiving_landed']:.1%} | {mean['serving_landed']:.1%} | "
                f"{mean['receiving_k2']:.1%} |"
            )
    landed = {arm: [r["landed"] for r in ends[arm]] for arm in ARMS}
    lines += ["", f"More returned balls landed, by the pair rule: **{better(landed)}**"]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    commands = parser.add_subparsers(dest="command", required=True)
    launch = commands.add_parser("run", help="train and score one job")
    launch.add_argument("root", type=Path)
    launch.add_argument("job", choices=JOBS)
    show = commands.add_parser("report", help="print the tables")
    show.add_argument("root", type=Path, nargs="?")
    show.add_argument("--read", type=Path, help="use saved evidence instead of DIR")
    show.add_argument("--write", type=Path, help="save DIR's scores as evidence")
    show.add_argument(
        "--flags", type=Path, default=EVIDENCE, help="the evidence with the other arm"
    )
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
    print(report(evidence, records.read_json_object(args.flags)))


if __name__ == "__main__":
    main()
