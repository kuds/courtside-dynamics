"""Test PPO's command-limit cost on the two PaddleTennis seeds that got stuck.

The plan, its decision rule and the results are in
docs/paddle_bound_cost.md. Every job continues seed 3 or seed 4 of
tools/paddle_long_runs.py from its policy at 983,040 steps, with the same
setup. The arms differ only in ``action_bound_cost``. Jobs with the same
source and training seed start from the same policy and the same random
numbers.

Usage, one CPU thread per job, from a clean clone that stays untouched
until the last job has started. ``LONG`` is the directory with the long
runs' jobs::

    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=$PWD/src
    python tools/paddle_bound_cost.py run DIR s3-w0.1-1 --long LONG
    python tools/paddle_bound_cost.py report DIR --write docs/paddle_bound_evidence.json
    python tools/paddle_bound_cost.py report --read docs/paddle_bound_evidence.json

``run`` trains and then scores one job, and refuses uncommitted code. The
job ``s3-start`` only scores the policy that seed 3 continues from. A job
directory is used once. ``report`` refuses jobs from different revisions
or different starting policies, and gives no verdict until all 24 runs are
scored.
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

from courtside_dynamics.callbacks import ActionBoundCostCallback
from courtside_dynamics.envs.paddle_tennis import PaddleTennisEnv
from courtside_dynamics.experiments import paddle_ground2, records
from courtside_dynamics.experiments.harness import run_artifacts
from courtside_dynamics.numerics import cpu_numerics_problem
from courtside_dynamics.seed_ledger import BOUND_COST
from courtside_dynamics.training import TrainConfig, WarmStartConfig, train
from courtside_dynamics.training.algos import CheckpointPolicy
from courtside_dynamics.training.artifacts import _git_dirty, _git_sha
from courtside_dynamics.training.paddle_diagnosis import EpisodeTrace

try:
    from tools import paddle_long_runs as long_runs
    from tools import paddle_reach_comparison as reach
    from tools import paddle_shot_comparison as shot
    from tools._checkout import checkout_package_mismatch
except ModuleNotFoundError:  # invoked via python tools/paddle_bound_cost.py
    import paddle_long_runs as long_runs  # type: ignore[no-redef]
    import paddle_reach_comparison as reach  # type: ignore[no-redef]
    import paddle_shot_comparison as shot  # type: ignore[no-redef]
    from _checkout import checkout_package_mismatch  # type: ignore[no-redef]

SCHEMA = "paddle-bound-cost/1"
#: The stuck seeds of the long runs, and the step they continue from.
SOURCES = ("3", "4")
START = long_runs.EARLIER
HALF, STEPS = reach.HALF, reach.STEPS
#: The arms. 0 only logs how far the commands go.
WEIGHTS = ("0", "0.01", "0.03", "0.1")
#: The weight rises over the first 16 updates.
RAMP = 16 * long_runs.ROLLOUT
#: Training seeds. Their evaluation streams start 1,000,000 higher.
SEEDS = {"1": 15_007_000, "2": 15_008_000, "3": 15_009_000}
STARTS = tuple(f"s{source}-start" for source in SOURCES)
JOBS = tuple(f"s{s}-w{w}-{pair}" for pair in SEEDS for s in SOURCES for w in WEIGHTS)
#: The scored policies: two saved just before an update, and the final one.
POLICIES = ("half", "before", "final")
#: Forward paddle speeds at the hit, in m/s, that divide the hits into
#: no swing, slow, medium and hard swings.
SPEEDS = (0.5, 2.0, 8.0)
#: The decision rule: a run is unstuck at BAR receiving first shots in. A
#: weight needs ENOUGH such runs from each source, and MORE than without it.
BAR, ENOUGH, MORE = 0.20, 2, 3


def config(job: str, directory: Path, long: Path) -> TrainConfig:
    """The long runs' setup, continued with this arm's cost."""
    source, weight, pair = job.split("-")
    name = f"seed-{source.removeprefix('s')}"
    return dataclasses.replace(
        long_runs.config(name, directory),
        seed=SEEDS[pair],
        total_timesteps=STEPS,
        action_bound_cost=float(weight.removeprefix("w")),
        action_bound_ramp_steps=RAMP,
        warm_start=WarmStartConfig(long / name / "train", snapshot_step=START),
    )


class Watched:
    """A policy that counts how often its own commands pass the limits."""

    def __init__(self, policy: CheckpointPolicy) -> None:
        self._network: Any = policy._model.policy
        self._normalizer = policy._normalizer
        self._outside = np.zeros(3, dtype=int)

    def raw(self, observation: np.ndarray) -> np.ndarray:
        """The commands before SB3 clips them to the limits."""
        batch = observation[None, :].astype(np.float64)
        if self._normalizer is not None:
            batch = self._normalizer.normalize_obs(batch)
        states, _ = self._network.obs_to_tensor(batch)
        mean = self._network.get_distribution(states).distribution.mean
        return mean.detach().numpy()[0]

    def __call__(self, observation: np.ndarray) -> np.ndarray:
        raw = self.raw(observation)
        self._outside += np.abs(raw) > ActionBoundCostCallback.SOFT_LIMIT
        return np.clip(raw, -1.0, 1.0).astype(np.float64)

    def read(self, points: list[EpisodeTrace]) -> dict[str, Any]:
        """One finished episode, as extra data for ``reach.score``.

        ``speeds`` counts A's first hits of the points it receives by
        forward paddle speed, as [hits, landed in]. ``commands`` are the
        forward commands at these hits. ``outside`` is the number of steps
        on which each command was beyond the cost's limit.
        """
        speeds = [[0, 0] for _ in range(len(SPEEDS) + 1)]
        commands = []
        for point in points:
            if point.serve_side_is_policy or not point.policy_hits:
                continue
            assert point.first_return is not None
            assert point.first_hit_observation is not None
            speed = point.first_return["paddle_forward_m_s"]
            row = speeds[int(np.searchsorted(SPEEDS, speed, side="right"))]
            row[0] += 1
            row[1] += bool(point.first_return["landed_in"])
            commands.append(round(float(self.raw(point.first_hit_observation)[0]), 2))
        outside, self._outside = self._outside.tolist(), np.zeros(3, dtype=int)
        return {
            "speeds": speeds,
            "commands": commands,
            "outside": outside,
            "steps": points[-1].episode_step,
        }


def score(model: Path) -> dict[str, Any]:
    policy = Watched(
        CheckpointPolicy(records.resolve_checkpoint(model), PaddleTennisEnv, algo="PPO")
    )
    return reach.score(policy, BOUND_COST, more=policy.read)


def logged(directory: Path) -> dict[str, float]:
    """The largest early update, and the real noise and the cost at the end."""
    with open(directory / "metrics" / "progress.csv", newline="") as file:
        rows = [row for row in csv.DictReader(file) if row.get("train/approx_kl")]
    return {
        "early_kl": max(
            float(row["train/approx_kl"]) for row in rows[: RAMP // long_runs.ROLLOUT]
        ),
        "noise": float(rows[-1]["train/action_std"]),
        "cost": float(rows[-1]["train/action_bound_cost"]),
    }


def run(root: Path, job: str, long: Path) -> None:
    """Train and score one job, writing ``DIR/JOB/score.json`` last."""
    problem = (
        checkout_package_mismatch(Path(__file__).resolve().parents[1])
        or paddle_ground2.task_problem()
        # As in the long runs. Lost if anything loads torch before the package.
        or cpu_numerics_problem()
    )
    if problem or _git_dirty() is not False:
        raise SystemExit(problem or "commit the code before running a job")
    folder = root / job
    folder.mkdir(parents=True)
    result: dict[str, Any] = {"schema": SCHEMA, "job": job}
    if job in STARTS:
        saved = long / f"seed-{job[1]}" / "train" / "snapshots"
        model = saved / f"snapshot_{START}_steps.zip"
        checkpoint = records.resolve_checkpoint(model)
        result |= {
            "git": {"sha": _git_sha(), "dirty": False},
            "source": [checkpoint.model_sha256, checkpoint.normalizer_sha256],
            "scores": {"start": score(model)},
        }
    else:
        directory = folder / "train"
        train(config(job, directory, long))
        record = records.read_json_object(directory / records.RUN_RECORD_NAME)
        if record["budget"]["trained_timesteps"] != STEPS:
            raise ValueError(f"{job} stopped before {STEPS} steps")
        artifacts, problems = run_artifacts(directory, ("snapshots",))
        if problems or [a.step for a in artifacts] != [HALF, STEPS]:
            raise ValueError(f"{job} has missing or damaged snapshots: {problems}")
        models = [directory / a.model for a in artifacts]
        models.append(directory / "model" / "final_model.zip")
        started = records.read_json_object(directory / "config.json")["initialization"]
        result |= {
            "git": record["git"],
            "seed": record["seeds"]["requested"]["seed"],
            "source": [
                entry["sha256"]
                for name, entry in started["source_artifacts"].items()
                if name != "config.json"
            ],
            **logged(directory),
            "scores": {
                name: score(model) for name, model in zip(POLICIES, models, strict=True)
            },
        }
    records.write_json_atomic(folder / "score.json", result)


def pool(scored: Mapping[str, Any]) -> dict[str, Any]:
    """Merge a policy's episodes into one row that gives the same shares."""
    episodes = scored["episodes"]
    row: dict[str, Any] = {
        key: np.sum([e[key] for e in episodes], axis=0).tolist()
        for key in (*reach.ROLES, "speeds", "outside", "steps")
    }
    for key in ("returns", "rally_returns"):
        row[key] = float(np.mean([e[key] for e in episodes]))
    commands = [command for e in episodes for command in e["commands"]]
    row["command"] = float(np.median(commands)) if commands else None
    return {**scored, "episodes": [row], "pooled": len(episodes)}


def collect(root: Path) -> dict[str, Any]:
    """Read every finished job. One clean revision, one policy per source."""
    jobs = {}
    for job in (*STARTS, *JOBS):
        path = root / job / "score.json"
        if path.is_file():
            row = records.read_json_object(path)
            if row["schema"] != SCHEMA or row["job"] != job:
                raise ValueError(f"{path} is not {job}'s score")
            row["scores"] = {name: pool(s) for name, s in row["scores"].items()}
            jobs[job] = row
    revisions = {json.dumps(r["git"], sort_keys=True) for r in jobs.values()}
    if len(revisions) > 1 or any(json.loads(r)["dirty"] for r in revisions):
        raise ValueError(f"jobs come from mixed or uncommitted code: {revisions}")
    for source in SOURCES:
        if len({tuple(r["source"]) for j, r in jobs.items() if j[1] == source}) > 1:
            raise ValueError(f"seed {source}'s jobs start from different policies")
    return {"schema": SCHEMA, "steps": STEPS, "jobs": jobs}


def verdict(landed: Mapping[str, Mapping[str, list[float]]]) -> str:
    """The pre-stated rule on receiving first shots in, by weight and source.

    Names the smallest weight that works.
    """
    if any(len(landed[w][s]) != len(SEEDS) for w in WEIGHTS for s in SOURCES):
        return "INCOMPLETE"
    unstuck = {w: [sum(x >= BAR for x in landed[w][s]) for s in SOURCES] for w in WEIGHTS}
    for weight in WEIGHTS[1:]:
        more = sum(unstuck[weight]) - sum(unstuck["0"])
        if min(unstuck[weight]) >= ENOUGH and more >= MORE:
            return f"WORKS AT {weight}"
    return "DOES NOT WORK"


def report(evidence: Mapping[str, Any]) -> str:
    """The results as Markdown: two tables per source, then the rule."""
    jobs = evidence["jobs"]

    def landed_in(job: Mapping[str, Any], policy: str) -> float:
        return reach.rates(job["scores"][policy])["receiving_landed"]

    def outcome(label: str, job: Mapping[str, Any]) -> str:
        last = job["scores"].get("final") or job["scores"]["start"]
        shares, rates = shot.shares(last), reach.rates(last)
        early = [
            f"{landed_in(job, name):.1%}" if name in job["scores"] else ""
            for name in POLICIES[:-1]
        ]
        split = "before" in job["scores"] and (
            (landed_in(job, "before") >= BAR) != (landed_in(job, "final") >= BAR)
        )
        return (
            f"| {label} | {early[0]} | {early[1]} | {rates['receiving_landed']:.1%}"
            f"{' (borderline)' if split else ''} | {rates['receiving_k1']:.1%} | "
            f"{rates['receiving_k2']:.1%} | {rates['serving_landed']:.1%} | "
            f"{shares['k1']:.1%} | {rates['rally_returns']:.2f} |"
        )

    def commands(label: str, job: Mapping[str, Any]) -> str:
        (row,) = (job["scores"].get("final") or job["scores"]["start"])["episodes"]
        hits = " | ".join(f"{landed} of {n}" for n, landed in row["speeds"])
        past = " / ".join(f"{count / row['steps']:.0%}" for count in row["outside"])
        middle = "" if row["command"] is None else f"{row['command']:.2f}"
        ends = [
            format(job[key], spec) if key in job else ""
            for key, spec in (("cost", ".2f"), ("noise", ".2f"), ("early_kl", ".2g"))
        ]
        return f"| {label} | {hits} | {middle} | {past} | {' | '.join(ends)} |"

    tables = (
        (
            outcome,
            "| Weight, training seed | First shot in, receiving: halfway | One update "
            "before the end | **Final policy** | A hit the ball, receiving | Second "
            "hit, receiving | First shot in, serving | A hit the ball, all points "
            "| Rally returns |",
        ),
        (
            commands,
            "| Weight, training seed | In, of hits below 0.5 m/s | 0.5-2 m/s | 2-8 m/s "
            "| 8 m/s or more | Forward command, median | Past the limits: forward / side / "
            "height | Cost at the end | Real noise | Largest early KL |",
        ),
    )
    lines = []
    for source in SOURCES:
        labelled = [("start", f"s{source}-start")] + [
            (f"{w}, {pair}", f"s{source}-w{w}-{pair}") for w in WEIGHTS for pair in SEEDS
        ]
        for row, header in tables:
            title = f"**Seed {source}, {row.__name__}**"
            lines += [title, "", header, "|---" * (header.count("|") - 1) + "|"]
            lines += [row(label, jobs[job]) for label, job in labelled if job in jobs]
            lines.append("")
    landed: dict[str, dict[str, list[float]]] = {
        weight: {
            source: [
                landed_in(jobs[job], "final")
                for job in (f"s{source}-w{weight}-{pair}" for pair in SEEDS)
                if job in jobs
            ]
            for source in SOURCES
        }
        for weight in WEIGHTS
    }
    lines += [f"| Weight | {' | '.join(f'Seed {s}' for s in SOURCES)} |", "|---|---|---|"]
    for weight, by_source in landed.items():
        counts = [
            f"{sum(x >= BAR for x in shares)} of {len(shares)}"
            for shares in by_source.values()
        ]
        lines.append(f"| {weight} | {' | '.join(counts)} |")
    lines += ["", f"**{verdict(landed)}** (runs at {BAR:.0%} or more)"]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    commands = parser.add_subparsers(dest="command", required=True)
    launch = commands.add_parser("run", help="train and score one job")
    launch.add_argument("root", type=Path)
    launch.add_argument("job", choices=(*STARTS, *JOBS))
    launch.add_argument("--long", type=Path, required=True, help="the long runs' jobs")
    show = commands.add_parser("report", help="print the tables")
    show.add_argument("root", type=Path, nargs="?")
    show.add_argument("--read", type=Path, help="use saved evidence instead of DIR")
    show.add_argument("--write", type=Path, help="save DIR's scores as evidence")
    args = parser.parse_args(argv)
    if args.command == "run":
        run(args.root, args.job, args.long)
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
