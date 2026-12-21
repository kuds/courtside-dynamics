"""Re-score runs' saved policies under an evaluation protocol (CLI).

``python -m courtside_dynamics.experiments.rescore --protocol <id>
<run_dir>... [--which best,snapshots,checkpoints] [--steps N,...]
[--out DIR]`` runs
``experiments.harness.rescore``: every best model, evaluation snapshot
and periodic checkpoint of each run (the August runs' legacy
``checkpoints/`` layout included) is scored under the protocol on CPU,
and the rows go to ``<run_dir>/scores/<protocol>.jsonl`` (or one
combined ``<DIR>/scores/<protocol>.jsonl``). ``--protocol inloop``
re-derives each run's own in-loop evaluation from its ``config.json``:
a paired run's snapshot rows must equal its ``eval_info.csv``, an
unpaired run's only at the first evaluation (the summary says so), and
a performance-gated run is refused (no protocol is its staged
evaluation).

Each run's summary lists the scored artifacts with the protocol's
selection keys, and, when the snapshots were scored, any snapshot the
run failed to save (a gap in the series) and the offline ``select()``
pick next to the run's in-loop best (``best_model_meta.json``). Exit
status 0 on success and 2 if any run was refused. Each run is checked
independently. With ``--out``, all successful runs are published together
in one atomic write. A standard-only report omits any pick that needs
confirmation. Gaps, filtered steps or unverified bindings allow a
preview only.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from courtside_dynamics.experiments.harness import (
    ARTIFACT_KINDS,
    BLOCKS,
    RESCORE_ERRORS,
    SCORES_DIR_NAME,
    _write_rows,
    preview_reasons,
    rescore,
    snapshot_gaps,
    validated_scores,
)
from courtside_dynamics.experiments.protocols import (
    INLOOP,
    get_protocol,
    protocol_for_run,
    registered_protocols,
)
from courtside_dynamics.experiments.select import select


def _csv(value: str, allowed: Sequence[str], name: str) -> tuple[str, ...]:
    items = tuple(item.strip() for item in value.split(",") if item.strip())
    unknown = [item for item in items if item not in allowed]
    if unknown or not items:
        raise argparse.ArgumentTypeError(
            f"{name} takes a comma-separated subset of {', '.join(allowed)}"
        )
    return items


def _steps(value: str) -> tuple[int, ...]:
    try:
        steps = tuple(int(item) for item in value.split(",") if item.strip())
    except ValueError:
        steps = ()
    if not steps or any(step < 0 for step in steps):
        raise argparse.ArgumentTypeError(
            "--steps takes comma-separated nonnegative env steps"
        )
    return steps


def _in_loop_best(run_dir: Path) -> int | None:
    from courtside_dynamics.experiments.records import resolve_best_checkpoint

    try:
        return resolve_best_checkpoint(run_dir).step
    except (OSError, ValueError):
        # A snapshots-only rescore may have no trustworthy best for comparison.
        return None


def _summarize(
    rows: Sequence[Mapping[str, Any]], run_dir: Path, *, filtered: bool
) -> None:
    if not rows:
        return
    first = rows[0]
    print(
        f"{first['run_id']}: {len(rows)} artifact(s) under {first['protocol']} "
        f"({first['protocol_fingerprint'][:12]}), seeds from "
        f"{first['seed_start']} ({first['seed_source']})"
    )
    if str(first["protocol"]).startswith(f"{INLOOP}:"):
        protocol = protocol_for_run(run_dir)
        if not protocol.paired:
            print(
                "  note: the run evaluated unpaired, so only its first "
                "evaluation's row reproduces eval_info.csv (the in-loop stream "
                "continues across evaluations; the confirmation block has no "
                "in-loop counterpart)"
            )
    else:
        protocol = get_protocol(str(first["protocol"]))
    keys = protocol.selection_keys
    for row in rows:
        values = ", ".join(
            f"{key}={row['metrics'][key]:.4g}" for key in keys if key in row["metrics"]
        )
        note = " (unverified legacy pair)" if row.get("bindings_verified") is False else ""
        print(f"  {row['artifact']:<10} step {row['step']!s:>10}  {values}{note}")
    snapshots = [row for row in rows if row["artifact"] == "snapshot"]
    gaps = snapshot_gaps(run_dir) if snapshots else []
    for gap in gaps:
        print(f"  note: {gap}")
    if keys and snapshots:
        if protocol.confirm and first["confirm_metrics"] is None:
            print("  No selection without the confirmation block.")
            return
        chosen = select(snapshots, protocol)
        reasons = preview_reasons(
            rows, sample="filtered steps" if filtered else None, gaps=gaps
        )
        if reasons:
            print(f"  Preview only ({', '.join(reasons)}): step {chosen.step}")
            return
        in_loop = _in_loop_best(run_dir)
        print(
            f"  select() over the snapshots: step {chosen.step}"
            + (f"; in-loop best_model: step {in_loop}" if in_loop is not None else "")
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m courtside_dynamics.experiments.rescore",
        description=__doc__.split("\n")[0],
    )
    parser.add_argument(
        "--protocol",
        required=True,
        help=f"a registered protocol ({', '.join(registered_protocols())}) or "
        f"'{INLOOP}' (each run's own in-loop evaluation)",
    )
    parser.add_argument("run_dirs", nargs="+", type=Path, help="run directories")
    parser.add_argument(
        "--which",
        type=lambda value: _csv(value, ARTIFACT_KINDS, "--which"),
        default=ARTIFACT_KINDS,
        help="artifact kinds to score (default: all)",
    )
    parser.add_argument(
        "--blocks",
        type=lambda value: _csv(value, BLOCKS, "--blocks"),
        default=None,
        help="evaluation blocks (default: both when the protocol confirms)",
    )
    parser.add_argument(
        "--steps",
        type=_steps,
        default=None,
        help="score only the snapshots and checkpoints at these env steps "
        "(comma-separated; the best model is scored as well)",
    )
    parser.add_argument("--out", type=Path, help="write one combined file here")
    parser.add_argument("--seed-start", type=int, help="override the seed block")
    parser.add_argument(
        "--n-envs",
        type=int,
        default=1,
        help="parallel evaluation workers for paired protocols (default: 1)",
    )
    parser.add_argument(
        "--allow-legacy", action="store_true",
        help="permit historical artifacts without producer bindings, never invalid modern saves",
    )
    args = parser.parse_args(argv)
    refused = False
    combined: list[dict[str, Any]] = []
    destination: Path | None = None
    seen: set[str] = set()
    for run_dir in args.run_dirs:
        try:
            # Stage a combined output away from its destination so a later
            # refusal or a second invocation cannot truncate a good series.
            with (TemporaryDirectory() if args.out else nullcontext()) as stage:
                [path] = rescore(
                    [run_dir], args.protocol, which=args.which, out_dir=stage,
                    blocks=args.blocks, seed_start=args.seed_start, steps=args.steps,
                    allow_legacy=args.allow_legacy, n_envs=args.n_envs,
                )
                rows = validated_scores(
                    path, run_dir, args.protocol, which=args.which, steps=args.steps,
                    blocks=args.blocks, seed_start=args.seed_start, allow_legacy=args.allow_legacy,
                )
            run_id = rows[0]["run_id"]
            if args.out and run_id in seen:
                raise ValueError(f"duplicate run_id {run_id!r} in combined output")
            _summarize(rows, run_dir, filtered=args.steps is not None)
            if args.out:
                seen.add(run_id)
                combined.extend(rows)
                destination = args.out / SCORES_DIR_NAME / path.name
            else:
                print(f"wrote {path}")
        except RESCORE_ERRORS as error:
            refused = True
            print(f"rescore: {run_dir}: {error}", file=sys.stderr)
    if destination is not None:
        try:
            print(f"wrote {_write_rows(destination, combined)}")
        except OSError as error:
            print(f"rescore: {error}", file=sys.stderr)
            return 2
    return 2 if refused else 0


if __name__ == "__main__":
    sys.exit(main())
