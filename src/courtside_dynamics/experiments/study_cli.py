"""Common registration and command line for archived checkpoint studies."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from courtside_dynamics.experiments import records


def write_plan(root: Path, registration: dict[str, Any]) -> str:
    """Start a new study, without overwriting data from an earlier attempt."""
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


def read_plan(root: Path, design: dict[str, Any]) -> dict[str, Any]:
    """Require an intact plan and the exact registered experiment design."""
    plan = records.read_json_object(root / "plan.json")
    registration = plan["registration"]
    digest = records.canonical_sha256(registration)
    same_design = records.canonical_sha256(
        registration["design"]
    ) == records.canonical_sha256(design)
    if digest != plan["sha256"] or not same_design:
        raise ValueError("plan or comparison design changed")
    return plan


def command(
    description: str | None,
    freeze: Callable[[Path, Path], str],
    run: Callable[[Path, Path, int], dict[str, Any]],
    recount: Callable[[Path], dict[str, Any]],
) -> None:
    parser = argparse.ArgumentParser(description=description)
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
