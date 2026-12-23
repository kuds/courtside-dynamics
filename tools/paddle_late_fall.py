"""Train PaddleTennis PPO with a learning rate that falls after 1 million steps.

The plan, its decision rule and the results are in docs/paddle_late_fall.md.
Every job repeats a finished run with a constant learning rate, with the same
seed, view and budget. The rate stays the same for the first 983,040 steps
and then falls in a straight line to 0. The other arm is not trained again.
``flags`` jobs repeat the ``constant`` runs of tools/paddle_limit_runs.py and
``plain`` jobs those of tools/paddle_plain_view.py.

Usage, one CPU thread per job, from a clean clone that stays untouched
until the last job has started::

    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=$PWD/src
    python tools/paddle_late_fall.py run DIR flags-1
    python tools/paddle_late_fall.py report DIR --write docs/paddle_late_evidence.json
    python tools/paddle_late_fall.py report --read docs/paddle_late_evidence.json

``run`` trains and then scores one job, and refuses uncommitted code. A job
directory is used once. ``report`` refuses jobs from different revisions and
gives no verdict until all six runs of one view are scored. It needs the
other arm's evidence in docs/, or in the file given with ``--twins``.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from courtside_dynamics.experiments import records
from courtside_dynamics.training import TrainConfig
from courtside_dynamics.training.schedules import HoldThenFall

try:
    from tools import paddle_limit_runs as limit
    from tools import paddle_plain_view as plain
    from tools import paddle_reach_comparison as reach
except ModuleNotFoundError:  # invoked via python tools/paddle_late_fall.py
    import paddle_limit_runs as limit  # type: ignore[no-redef]
    import paddle_plain_view as plain  # type: ignore[no-redef]
    import paddle_reach_comparison as reach  # type: ignore[no-redef]

SCHEMA = "paddle-late-fall/1"
ARMS = CONSTANT, LATE = ("constant", "late")
VIEWS = plain.ARMS
JOBS = tuple(f"{view}-{number}" for view in VIEWS for number in limit.SEEDS)
STEPS, SCORED = limit.STEPS, limit.SCORED
#: The rate is constant up to this step's update, and falls after it.
HOLD = SCORED[0]
PAIRS = limit.PAIRS
DOCS = Path(__file__).resolve().parents[1] / "docs"
#: The runs with a constant rate, and what their jobs are called.
TWINS = {
    plain.FLAGS: (DOCS / "paddle_limit_evidence.json", limit.CONSTANT),
    plain.PLAIN: (DOCS / "paddle_plain_evidence.json", plain.PLAIN),
}


def config(job: str, directory: Path) -> TrainConfig:
    """The twin's run, with the rate that falls late."""
    view, number = job.split("-")
    twin = f"{TWINS[view][1]}-{number}"
    base = (limit if view == plain.FLAGS else plain).config(twin, directory)
    model = dict(base.model_kwargs)
    model["learning_rate"] = HoldThenFall(model["learning_rate"], HOLD / STEPS)
    return dataclasses.replace(base, model_kwargs=model)


def run(root: Path, job: str) -> None:
    view = job.split("-")[0]
    score = limit.score if view == plain.FLAGS else plain.score
    plain.run(root, job, schema=SCHEMA, config=config, score=score)


def better(landed: Mapping[str, Sequence[float]]) -> str:
    """The rule: which arm lands more shots, seed by seed. A tie counts for neither."""
    if any(len(landed[arm]) < len(limit.SEEDS) for arm in ARMS):
        return "INCOMPLETE"
    pairs = list(zip(landed[CONSTANT], landed[LATE], strict=True))
    if sum(late > constant for constant, late in pairs) >= PAIRS:
        return "LATE"
    if sum(constant > late for constant, late in pairs) >= PAIRS:
        return "CONSTANT"
    return "NO CLEAR DIFFERENCE"


def gains(start: Sequence[float], end: Sequence[float]) -> str:
    """The second rule: whether an arm lands more at the end than at 1M."""
    if len(end) < len(limit.SEEDS):
        return "INCOMPLETE"
    more = sum(b > a for a, b in zip(start, end, strict=True))
    return f"{'YES' if more >= PAIRS else 'NO'} ({more} of {len(end)} seeds)"


def same_start(job: Mapping[str, Any], twin: Mapping[str, Any]) -> bool:
    """Whether both arms had the same policy when the rates parted."""
    keys = ("returns", "rally_returns", *reach.ROLES)
    ours, theirs = (
        [
            [episode[key] for key in keys]
            for episode in each["scores"][str(HOLD)]["episodes"]
        ]
        for each in (job, twin)
    )
    return ours == theirs


def report(evidence: Mapping[str, Any], twins: Mapping[str, Any], view: str) -> str:
    """Both arms of one view as Markdown, then the rule."""
    named = {CONSTANT: (twins, TWINS[view][1]), LATE: (evidence, view)}
    millions = {step: f"{step / 1e6:.0f}M" for step in SCORED}
    each = " | ".join(millions.values())
    lines = []
    ends: dict[tuple[str, int], list[dict[str, float]]] = {
        (arm, step): [] for arm in ARMS for step in SCORED
    }
    for arm, (source, name) in named.items():
        lines += [
            f"**{arm}**",
            "",
            f"| Seed | Shots landed per episode: {each} | From returned balls: {each} "
            f"| Rally returns: {each} | Second hit, receiving: {each} | Real noise: "
            f"{each} | `approx_kl`, each third |",
            "|---" * (2 + 5 * len(SCORED)) + "|",
        ]
        for number in limit.SEEDS:
            job = source["jobs"].get(f"{name}-{number}")
            if not job:
                continue
            scores = [job["scores"][str(step)] for step in SCORED]
            rates = [
                reach.rates(s) | {"returned": plain.returned_landed(s)} for s in scores
            ]
            for step, rate in zip(SCORED, rates, strict=True):
                ends[arm, step].append(rate)
            cells = [
                f"{rate[key]:.2f}"
                for key in ("returns", "returned", "rally_returns")
                for rate in rates
            ]
            cells += [f"{rate['receiving_k2']:.1%}" for rate in rates]
            cells += [f"{job['noise'][str(step)]:.2f}" for step in SCORED]
            cells.append(" / ".join(f"{x:.2f}" for x in job["updates"]["approx_kl"]))
            lines.append(f"| {number} | {' | '.join(cells)} |")
        lines.append("")
    lines += [
        "| Average | Shots landed per episode | From returned balls | Rally returns "
        "| Second hit, receiving |",
        "|---|---|---|---|---|",
    ]
    for step in SCORED:
        for arm in ARMS:
            if rows := ends[arm, step]:
                mean = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
                lines.append(
                    f"| {arm}, {millions[step]} | {mean['returns']:.2f} | "
                    f"{mean['returned']:.2f} | {mean['rally_returns']:.2f} | "
                    f"{mean['receiving_k2']:.1%} |"
                )
    apart = [
        number
        for number in limit.SEEDS
        if (ours := evidence["jobs"].get(f"{view}-{number}"))
        and (theirs := twins["jobs"].get(f"{TWINS[view][1]}-{number}"))
        and not same_start(ours, theirs)
    ]
    landed = {arm: [r["returns"] for r in ends[arm, STEPS]] for arm in ARMS}
    none = f"NONE, seeds {', '.join(apart)} differ at 1M"
    verdict = none if apart else better(landed)
    lines += ["", f"More shots landed at 3M, by the rule: **{verdict}**"]
    for arm in ARMS:
        start = [r["returns"] for r in ends[arm, HOLD]]
        gain = none if apart else gains(start, landed[arm])
        lines += ["", f"{arm} gains after 1M, by the rule: **{gain}**"]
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
    show.add_argument("--twins", type=Path, help="the evidence with the other arm")
    args = parser.parse_args(argv)
    if args.command == "run":
        run(args.root, args.job)
        return
    if (args.root is None) == (args.read is None):
        parser.error("report needs a run directory or --read, not both")
    evidence = (
        records.read_json_object(args.read)
        if args.read
        else plain.collect(args.root, JOBS, SCHEMA)
    )
    views = {job.split("-")[0] for job in evidence["jobs"]}
    if len(views) != 1:
        parser.error(f"expected the runs of one view, found {sorted(views)}")
    view = views.pop()
    twins = records.read_json_object(args.twins or TWINS[view][0])
    if args.write:
        args.write.write_text(
            json.dumps(evidence, separators=(",", ":"), sort_keys=True) + "\n"
        )
    print(report(evidence, twins, view))


if __name__ == "__main__":
    main()
