"""Compare PaddleTennis's crossing pay and quieter PPO noise, two by two.

The plan, its decision rule and the results are in
docs/paddle_shot_reward.md. Every job trains PPO from scratch with the
approach reach reward and the tuned settings of
docs/paddle_reach_reward.md. The four arms switch two things on or off:
``crossing_shaping``, and a lower starting noise with a floor under it.
Jobs with the same training seed start from the same network weights.

Usage, one CPU thread per job, from a clean clone that stays untouched
until the last job has started::

    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=$PWD/src
    python tools/paddle_shot_comparison.py run DIR crossing-1
    python tools/paddle_shot_comparison.py report DIR --write docs/paddle_shot_evidence.json
    python tools/paddle_shot_comparison.py report --read docs/paddle_shot_evidence.json

``run`` trains and then scores one job, and refuses uncommitted code. A
job directory is used once. ``report`` refuses jobs from different
revisions and marks the comparison incomplete until every job is scored.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from courtside_dynamics.envs._paddle_court import scripted_ground_opponent
from courtside_dynamics.envs.paddle_tennis import PaddleTennisEnv
from courtside_dynamics.experiments import paddle_ground2, records
from courtside_dynamics.experiments.harness import run_artifacts
from courtside_dynamics.recipes import make_env_fn
from courtside_dynamics.seed_ledger import SHOT_COMPARISON
from courtside_dynamics.training import TrainConfig, train
from courtside_dynamics.training.algos import CheckpointPolicy
from courtside_dynamics.training.artifacts import _git_dirty, _git_sha

try:
    from tools import paddle_reach_comparison as reach
    from tools._checkout import checkout_package_mismatch
except ModuleNotFoundError:  # invoked via python tools/paddle_shot_comparison.py
    import paddle_reach_comparison as reach  # type: ignore[no-redef]
    from _checkout import checkout_package_mismatch  # type: ignore[no-redef]

SCHEMA = "paddle-shot-comparison/1"
#: Training seeds. Their evaluation streams start 1,000,000 higher.
SEEDS = {"1": 15_004_000, "2": 15_005_000, "3": 15_006_000}
HALF, STEPS = reach.HALF, reach.STEPS
CROSSING = 0.5
QUIET_LOG_STD_INIT = -3.0
FLOOR = 0.2
#: Arm -> (crossing pay on, quiet noise on).
ARMS = {
    "control": (False, False),
    "crossing": (True, False),
    "quiet": (False, True),
    "both": (True, True),
}
JOBS = tuple(f"{arm}-{pair}" for pair in SEEDS for arm in ARMS)
SCRIPTED = reach.SCRIPTED
#: The decision rule for the primary measure: the share of all points on
#: which A's first shot lands in, at STEPS.
MINIMUM_GAIN = 0.10


def config(job: str, directory: Path) -> TrainConfig:
    """The reach comparison's tuned approach job, with this arm's changes."""
    arm, pair = job.split("-")
    crossing, quiet = ARMS[arm]
    base = reach.config("tuned-approach-1", directory)
    model = dict(base.model_kwargs)
    if quiet:
        model["policy_kwargs"] = {
            **model["policy_kwargs"],
            "log_std_init": QUIET_LOG_STD_INIT,
        }
    env: dict[str, Any] = {"reach_mode": "approach"}
    if crossing:
        env |= {"crossing_shaping": CROSSING}
    return dataclasses.replace(
        base,
        seed=SEEDS[pair],
        env_fn=make_env_fn("PaddleTennis", env_overrides=env),
        model_kwargs=model,
        # 0 only logs the real noise, so the loud arms report it too.
        action_noise_floor=FLOOR if quiet else 0.0,
    )


def noise(directory: Path) -> dict[str, float | None]:
    """The real action noise in force halfway and at the end of one run."""
    with open(directory / "metrics" / "progress.csv", newline="") as file:
        logged = [
            (int(row["time/total_timesteps"]), float(row["train/action_std"]))
            for row in csv.DictReader(file)
            if row.get("train/action_std")
        ]
    held = [step for step, std in logged if std <= FLOOR * 1.0001]
    return {
        str(HALF): next(std for step, std in logged if step >= HALF),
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
            "scores": {"0": reach.score(scripted_ground_opponent, SHOT_COMPARISON)},
        }
    else:
        directory = folder / "train"
        train(config(job, directory))
        record = records.read_json_object(directory / records.RUN_RECORD_NAME)
        if record["budget"]["trained_timesteps"] != STEPS:
            raise ValueError(f"{job} stopped before {STEPS} steps")
        artifacts, problems = run_artifacts(directory, ("snapshots",))
        if problems or [a.step for a in artifacts] != [HALF, STEPS]:
            raise ValueError(f"{job} has missing or damaged snapshots: {problems}")
        # As in the reach comparison: the final model, not the last snapshot.
        policies = {
            HALF: directory / artifacts[0].model,
            STEPS: directory / "model" / "final_model.zip",
        }
        result |= {
            "git": record["git"],
            "seed": record["seeds"]["requested"]["seed"],
            "noise": noise(directory),
            "scores": {
                str(step): reach.score(
                    CheckpointPolicy(
                        records.resolve_checkpoint(model), PaddleTennisEnv, algo="PPO"
                    ),
                    SHOT_COMPARISON,
                )
                for step, model in policies.items()
            },
        }
    records.write_json_atomic(folder / "score.json", result)


def shares(scored: Mapping[str, Any]) -> dict[str, float]:
    """One scored policy's shares of points: both roles pooled, then in by role."""
    episodes = scored["episodes"]
    total = np.sum([e[role] for e in episodes for role in reach.ROLES], axis=0)
    result = {
        name: float(count / total[0])
        for name, count in zip(reach.COUNTS[1:], total[1:], strict=True)
    }
    by_role = reach.rates(scored)
    for role in reach.ROLES:
        result[f"{role}_landed"] = by_role[f"{role}_landed"]
    for key in ("returns", "rally_returns"):
        result[key] = float(np.mean([e[key] for e in episodes]))
    return result


def difference(control: Mapping[str, Any], arm: Mapping[str, Any]) -> dict[str, Any]:
    """First shots in, arm minus control, on the same evaluation episodes.

    The interval resamples episodes. It covers evaluation noise for this
    one pair of policies, not the variation between training seeds.
    """
    landed = reach.COUNTS.index("landed")
    counts = np.array(
        [
            [[sum(e[role][k] for role in reach.ROLES) for k in (0, landed)] for e in s]
            for s in (arm["episodes"], control["episodes"])
        ]
    )
    draws = np.random.default_rng(reach.DRAW_SEED).integers(
        counts.shape[1], size=(reach.DRAWS, counts.shape[1])
    )
    total = counts.sum(axis=1)
    sampled = counts[:, draws].sum(axis=2)
    share = sampled[..., 1] / sampled[..., 0]
    return {
        "gain": float(total[0, 1] / total[0, 0] - total[1, 1] / total[1, 0]),
        "ci95": np.quantile(share[0] - share[1], [0.025, 0.975]).tolist(),
    }


def verdict(gains: list[float]) -> str:
    """The pre-stated rule: every seed gains, and the mean gain is large."""
    if len(gains) != len(SEEDS):
        return "INCOMPLETE"
    if min(gains) > 0 and float(np.mean(gains)) >= MINIMUM_GAIN:
        return "SUPPORTED"
    return "NOT SUPPORTED"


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
        r = shares(scored)
        return (
            f"| {label} | {r['k1']:.1%} | {r['crossed']:.1%} | {r['landed']:.1%} | "
            f"{r['receiving_landed']:.1%} | {r['serving_landed']:.1%} | "
            f"{r['returns']:.2f} | {r['rally_returns']:.2f} | "
            f"{'' if real is None else f'{real:.2f}'} |"
        )

    lines = []
    for step in (HALF, STEPS):
        lines += [
            f"**{step:,} steps**",
            "",
            "| Arm, seed | A hit the ball | First shot crossed | First shot in "
            "| In, receiving | In, serving | A's returns | Rally returns "
            "| Real noise |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for arm in ARMS:
            for pair in SEEDS:
                job = jobs.get(f"{arm}-{pair}")
                if job:
                    key = str(step)
                    lines.append(
                        row(f"{arm} {pair}", job["scores"][key], job["noise"][key])
                    )
        if SCRIPTED in jobs:
            lines.append(row("scripted player", jobs[SCRIPTED]["scores"]["0"], None))
        lines.append("")
    for name, saved in jobs.items():
        if name != SCRIPTED and ARMS[name.split("-")[0]][1]:
            held = saved["noise"]["first_at_floor"]
            when = "never reached" if held is None else f"first reached at {held:,} steps"
            lines.append(f"- {name}: noise floor {when}")
    lines.append("")
    for arm in list(ARMS)[1:]:
        gains = []
        for pair in SEEDS:
            pairs = [jobs.get(f"{name}-{pair}") for name in ("control", arm)]
            if pairs[0] and pairs[1]:
                d = difference(*(j["scores"][str(STEPS)] for j in pairs if j))
                gains.append(d["gain"])
                low, high = d["ci95"]
                lines.append(
                    f"- {arm}, seed {pair}: {d['gain']:+.1%} first shots in "
                    f"[{low:+.1%}, {high:+.1%}]"
                )
        mean = f", mean gain {np.mean(gains):+.1%}" if gains else ""
        lines += [f"- **{arm}: {verdict(gains)}**{mean}", ""]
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
