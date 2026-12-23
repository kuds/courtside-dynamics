"""Train PaddleTennis PPO without the values that label a serve or a return.

The plan, its decision rule and the results are in docs/paddle_plain_view.md.
Every job repeats a ``constant`` run of tools/paddle_limit_runs.py, with the
same seed, setup and budget, on ``PlainViewEnv``. The other arm is not
trained again: the scores of the ``constant`` runs are in
docs/paddle_limit_evidence.json. The verdict compares the policies at
1,966,080 steps.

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
import dataclasses
import functools
import json
from collections.abc import Callable, Mapping, Sequence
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
    from tools import paddle_long_runs as long_runs
    from tools import paddle_reach_comparison as reach
    from tools._checkout import checkout_package_mismatch
except ModuleNotFoundError:  # invoked via python tools/paddle_plain_view.py
    import paddle_control_test as control  # type: ignore[no-redef]
    import paddle_limit_runs as limit  # type: ignore[no-redef]
    import paddle_long_runs as long_runs  # type: ignore[no-redef]
    import paddle_reach_comparison as reach  # type: ignore[no-redef]
    from _checkout import checkout_package_mismatch  # type: ignore[no-redef]

SCHEMA = "paddle-plain-view/1"
ARMS = FLAGS, PLAIN = ("flags", "plain")
JOBS = tuple(f"{PLAIN}-{number}" for number in limit.SEEDS)
STEPS, SCORED = limit.STEPS, limit.SCORED
#: The scored policy that the rule compares.
VERDICT = SCORED[1]
PAIRS = limit.PAIRS
EVIDENCE = Path(__file__).resolve().parents[1] / "docs" / "paddle_limit_evidence.json"


def config(job: str, directory: Path) -> TrainConfig:
    """The ``constant`` run with this seed, on the plain view."""
    base = limit.config(job.replace(PLAIN, limit.CONSTANT), directory)

    def plain(env_fn: Any) -> functools.partial[PlainViewEnv]:
        return functools.partial(PlainViewEnv, *env_fn.args, **env_fn.keywords)

    return dataclasses.replace(
        base,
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


def run(
    root: Path,
    job: str,
    schema: str = SCHEMA,
    config: Callable[[str, Path], TrainConfig] = config,
    score: Callable[[Path], dict[str, Any]] = score,
) -> None:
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
    if problems or not set(SCORED[:-1]) <= set(saved):
        raise ValueError(f"{job} has missing or damaged snapshots: {problems}")
    # As in the other arm, the last policy is the one that training ends with.
    policies = {step: saved[step] for step in SCORED[:-1]}
    policies[STEPS] = directory / "model" / "final_model.zip"
    result = {
        "schema": schema,
        "job": job,
        "git": record["git"],
        "seed": record["seeds"]["requested"]["seed"],
        "noise": long_runs.noise(directory),
        "updates": limit.updates(directory),
        "scores": {str(step): score(model) for step, model in policies.items()},
    }
    records.write_json_atomic(folder / "score.json", result)


def collect(
    root: Path, names: Sequence[str] = JOBS, schema: str = SCHEMA
) -> dict[str, Any]:
    """Read every finished job and check they came from one clean revision."""
    jobs = {}
    for job in names:
        path = root / job / "score.json"
        if path.is_file():
            row = records.read_json_object(path)
            if row["schema"] != schema or row["job"] != job:
                raise ValueError(f"{path} is not {job}'s score")
            row["scores"] = {s: control.pool(v) for s, v in row["scores"].items()}
            jobs[job] = {key: row[key] for key in row if key not in ("schema", "job")}
    if len({(j["git"]["sha"], j["git"]["dirty"]) for j in jobs.values()}) > 1:
        raise ValueError("the jobs are from mixed revisions")
    return {"schema": schema, "steps": STEPS, "jobs": jobs}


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
    ends: dict[tuple[str, int], list[dict[str, float]]] = {}
    millions = {step: f"{step / 1e6:.0f}M" for step in SCORED}
    each = " | ".join(millions.values())
    for arm in ARMS:
        runs = [(n, jobs[f"{arm}-{n}"]) for n in limit.SEEDS if jobs[f"{arm}-{n}"]]
        ends |= {(arm, step): [] for step in SCORED}
        lines += [
            f"**{arm}**",
            "",
            f"| Seed | Returned balls landed per episode: {each} | Rally returns: "
            f"{each} | First shot in, against a serve: {each} | First shot in, after "
            f"its own serve: {each} |",
            "|---" * (1 + 4 * len(SCORED)) + "|",
        ]
        for number, job in runs:
            scores = [job["scores"][str(step)] for step in SCORED]
            rates = [reach.rates(s) | {"landed": returned_landed(s)} for s in scores]
            for step, rate in zip(SCORED, rates, strict=True):
                ends[arm, step].append(rate)
            cells = [f"{r[k]:.2f}" for k in ("landed", "rally_returns") for r in rates]
            cells += [
                f"{r[k]:.1%}"
                for k in ("receiving_landed", "serving_landed")
                for r in rates
            ]
            lines.append(f"| {number} | {' | '.join(cells)} |")
        lines.append("")
    lines += [
        "| Average | Returned balls landed per episode | Rally returns | First shot "
        "in, against a serve | First shot in, after its own serve | Second hit, "
        "receiving |",
        "|---|---|---|---|---|---|",
    ]
    for step in SCORED:
        for arm in ARMS:
            if rows := ends[arm, step]:
                mean = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
                lines.append(
                    f"| {arm}, {millions[step]} | {mean['landed']:.2f} | "
                    f"{mean['rally_returns']:.2f} | {mean['receiving_landed']:.1%} | "
                    f"{mean['serving_landed']:.1%} | {mean['receiving_k2']:.1%} |"
                )
    landed = {arm: [r["landed"] for r in ends[arm, VERDICT]] for arm in ARMS}
    lines += [
        "",
        f"More returned balls landed at 2M, by the rule: **{better(landed)}**",
    ]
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
