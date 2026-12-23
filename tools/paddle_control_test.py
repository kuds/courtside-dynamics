"""Test three forward controls for the next PaddleTennis version with PPO.

The plan, its decision rule and the results are in
docs/paddle_control_test.md. Every job trained one policy from scratch with
the setup of tools/paddle_long_runs.py. The arms were trial environments
that differ only in what the forward command does, for both players. The
limit won and is part of PaddleTennis now. The trials were removed, so
``run`` refuses and names the commit that has them.

Usage::

    python tools/paddle_control_test.py report --read docs/paddle_control_evidence.json
    python tools/paddle_control_test.py report DIR

``report DIR`` reads the scores of jobs that were run at that commit. It
refuses jobs from different revisions and gives no verdict until all 24
runs are scored.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from courtside_dynamics.experiments import records
from courtside_dynamics.training.algos import CheckpointPolicy
from courtside_dynamics.training.paddle_diagnosis import EpisodeTrace

try:
    from tools import paddle_bound_cost as bound_cost
    from tools import paddle_long_runs as long_runs
    from tools import paddle_reach_comparison as reach
    from tools.paddle_task_marks import must_hit
except ModuleNotFoundError:  # invoked via python tools/paddle_control_test.py
    import paddle_bound_cost as bound_cost  # type: ignore[no-redef]
    import paddle_long_runs as long_runs  # type: ignore[no-redef]
    import paddle_reach_comparison as reach  # type: ignore[no-redef]
    from paddle_task_marks import must_hit  # type: ignore[no-redef]

SCHEMA = "paddle-control-test/1"
#: The last commit with the three trial environments.
COMMIT = "3adaa85"
#: The control of paddle-tennis-ground/2 comes first. The new ones had to
#: beat it.
ARMS = TODAY, LIMIT, SPEED = ("position", "limit", "speed")
#: Training seeds: the six of the long runs and two new ones. Their
#: evaluation streams start 1,000,000 higher.
SEEDS = {**long_runs.SEEDS, "7": 15_010_000, "8": 15_011_000}
JOBS = tuple(f"{arm}-{number}" for number in SEEDS for arm in ARMS)
SCRIPTED = tuple(f"{arm}-scripted" for arm in ARMS)
STEPS = reach.STEPS
#: The scored policies: two saved just before an update, and the final one.
POLICIES = ("half", "before", "final")
#: Below this forward speed, in m/s, the paddle did not swing.
SWING = 0.5
#: A run that swings at fewer received balls than this never swings.
RARELY = 0.10
#: The decision rule: a run has learned at BAR receiving first shots in. A
#: new control needs MORE learned runs than the old one. If both have them,
#: the speed command also needs LEAD more than the limit.
BAR, MORE, LEAD = 0.20, 3, 2


class Watched(bound_cost.Watched):
    """A policy that also logs what it does with every ball it must return."""

    def __init__(self, policy: CheckpointPolicy) -> None:
        super().__init__(policy)
        self._balls: list[list[float]] = []
        self._playing = False

    def __call__(self, observation: np.ndarray) -> np.ndarray:
        playing = must_hit(observation)
        if playing:
            if not self._playing:
                self._balls.append([-np.inf, 0.0, 0.0])
            ball = self._balls[-1]
            ball[0] = max(ball[0], float(observation[12]))
            ball[1] += float(self.raw(observation)[0])
            ball[2] += 1
        self._playing = playing
        return super().__call__(observation)

    def read(self, points: list[EpisodeTrace]) -> dict[str, Any]:
        """One finished episode, as extra data for ``reach.score``.

        ``balls`` has the top forward paddle speed and the mean forward
        command from each bounce on A's side to A's hit or the next bounce.
        ``shots`` has the paddle speed and the landing depth of A's first
        hit of each point it receives.
        """
        balls = [[round(top, 2), round(sent / n, 2)] for top, sent, n in self._balls]
        self._balls, self._playing = [], False
        shots = [
            [
                round(p.first_return["paddle_forward_m_s"], 2),
                p.first_return["landing_x_m"],
            ]
            for p in points
            if not p.serve_side_is_policy and p.policy_hits and p.first_return
        ]
        return {**super().read(points), "balls": balls, "shots": shots}


def spread(values: list[float]) -> list[float] | None:
    """The 10%, 50% and 90% points."""
    if not values:
        return None
    return [round(float(q), 2) for q in np.quantile(values, [0.1, 0.5, 0.9])]


def pool(scored: Mapping[str, Any]) -> dict[str, Any]:
    """Merge a policy's episodes into one row that gives the same shares."""
    episodes = scored["episodes"]
    row: dict[str, Any] = {
        role: np.sum([e[role] for e in episodes], axis=0).tolist()
        for role in reach.ROLES
    }
    for key in ("returns", "rally_returns"):
        row[key] = float(np.mean([e[key] for e in episodes]))
    if "balls" in episodes[0]:
        balls = [ball for e in episodes for ball in e["balls"]]
        shots = [each for e in episodes for each in e["shots"]]
        row |= {
            "balls": len(balls),
            "swings": sum(top >= SWING for top, _ in balls),
            "top_speed": spread([top for top, _ in balls]),
            "command": spread([command for _, command in balls]),
            "hit_speed": spread([speed for speed, _ in shots]),
            "depth": spread([depth for _, depth in shots if depth is not None]),
        }
    return {**scored, "episodes": [row], "pooled": len(episodes)}


def collect(root: Path) -> dict[str, Any]:
    """Read every finished job and check they came from one clean revision."""
    jobs = {}
    for job in (*SCRIPTED, *JOBS):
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
    return {"schema": SCHEMA, "steps": STEPS, "jobs": jobs}


def verdict(landed: Mapping[str, list[float]]) -> str:
    """The pre-stated rule on receiving first shots in: the control to ship."""
    if any(len(landed[arm]) != len(SEEDS) for arm in ARMS):
        return "INCOMPLETE"
    learned = {arm: sum(share >= BAR for share in landed[arm]) for arm in ARMS}
    limit, speed = (learned[arm] - learned[TODAY] >= MORE for arm in (LIMIT, SPEED))
    if limit and speed:
        return SPEED if learned[SPEED] - learned[LIMIT] >= LEAD else LIMIT
    return LIMIT if limit else SPEED if speed else TODAY


def report(evidence: Mapping[str, Any]) -> str:
    """The results as Markdown: two tables per arm, then the rule."""
    jobs = evidence["jobs"]

    def landed_in(job: Mapping[str, Any], policy: str) -> float:
        return reach.rates(job["scores"][policy])["receiving_landed"]

    def outcome(label: str, job: Mapping[str, Any]) -> str:
        scores = job["scores"]
        rates = reach.rates(scores.get("final") or scores["scripted"])
        early = [
            f"{landed_in(job, n):.1%}" if n in scores else "" for n in POLICIES[:-1]
        ]
        split = "before" in scores and (
            (landed_in(job, "before") >= BAR) != (landed_in(job, "final") >= BAR)
        )
        return (
            f"| {label} | {early[0]} | {early[1]} | {rates['receiving_landed']:.1%}"
            f"{' (borderline)' if split else ''} | {rates['receiving_k1']:.1%} | "
            f"{rates['receiving_k2']:.1%} | {rates['serving_landed']:.1%} | "
            f"{rates['serving_k2']:.1%} | {rates['rally_returns']:.2f} |"
        )

    def swing(label: str, job: Mapping[str, Any]) -> str:
        (row,) = job["scores"]["final"]["episodes"]
        cells = [
            "–"
            if row[key] is None
            else " / ".join(f"{value:.1f}" for value in row[key])
            for key in ("top_speed", "command", "hit_speed", "depth")
        ]
        return (
            f"| {label} | {row['swings'] / max(1, row['balls']):.0%} | "
            f"{' | '.join(cells)} | {job['noise']:.2f} |"
        )

    lines = []
    landed: dict[str, list[float]] = {}
    for arm in ARMS:
        runs = [(n, jobs[f"{arm}-{n}"]) for n in SEEDS if f"{arm}-{n}" in jobs]
        landed[arm] = [landed_in(job, "final") for _, job in runs]
        lines += [
            f"**{arm}**",
            "",
            "| Seed | First shot in, receiving: halfway | One update before the end "
            "| **Final policy** | A hit the ball, receiving | Second hit, receiving "
            "| First shot in, serving | Second hit, serving | Rally returns |",
            "|---|---|---|---|---|---|---|---|---|",
            *(outcome(number, job) for number, job in runs),
        ]
        if f"{arm}-scripted" in jobs:
            lines.append(outcome("scripted player", jobs[f"{arm}-scripted"]))
        lines += [
            "",
            "| Seed | Balls it swings at | Top forward speed | Forward command "
            "| Paddle speed at the hit | Landing depth | Real noise |",
            "|---|---|---|---|---|---|---|",
            *(swing(number, job) for number, job in runs),
            "",
        ]
    lines += [
        "Three numbers in a cell are the 10%, 50% and 90% points. The forward "
        "command is the mean over each ball, before clipping to -1 and 1. The "
        "landing depth counts every first shot when receiving that landed past "
        "the net, in or out.",
        "",
        f"| Control | Runs that learned ({BAR:.0%} or more) | Runs that never swing |",
        "|---|---|---|",
    ]
    for arm in ARMS:
        rows = [
            jobs[job]["scores"]["final"]["episodes"][0]
            for job in (f"{arm}-{number}" for number in SEEDS)
            if job in jobs
        ]
        never = sum(row["swings"] < RARELY * row["balls"] for row in rows)
        lines.append(
            f"| {arm} | {sum(share >= BAR for share in landed[arm])} of {len(rows)} | "
            f"{never} of {len(rows)} |"
        )
    lines += ["", f"Control to ship: **{verdict(landed)}**"]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    commands = parser.add_subparsers(dest="command", required=True)
    launch = commands.add_parser("run", help="refused: the trials were removed")
    launch.add_argument("root", type=Path)
    launch.add_argument("job", choices=(*SCRIPTED, *JOBS))
    show = commands.add_parser("report", help="print the tables")
    show.add_argument("root", type=Path, nargs="?")
    show.add_argument("--read", type=Path, help="use saved evidence instead of DIR")
    show.add_argument("--write", type=Path, help="save DIR's scores as evidence")
    args = parser.parse_args(argv)
    if args.command == "run":
        raise SystemExit(
            "the trial controls of this test were removed when the limit became "
            f"part of PaddleTennis. To run it, check out commit {COMMIT}"
        )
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
