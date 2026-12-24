"""Seal the run directory of a killed run, so its snapshots can be scored.

Usage::

    python -m courtside_dynamics.experiments.seal <run_dir>
    python -m courtside_dynamics.experiments.seal --dead <run_dir>

A run that is killed from outside (SIGKILL, out of memory, a power cut)
never reaches the code that closes it. Its record still says
``"running"`` and it has no ``sync_manifest.json``, so every checkpoint
reader refuses its files. This command writes the two files that the
closing code would have written: ``run_record.json`` with status
``"crashed"``, then the manifest. It changes and deletes nothing else.

It refuses a run that ended by itself, and one that already has a
manifest. A call that was stopped between its two files can be repeated.
A copy of a sealed run can look the same, so the record holds a digest
of the files (``sealed_files_sha256``), and a folder whose files no
longer match it is refused. It also refuses a run that may still be
alive:

- **A process on this machine has a file of the run open for writing.**
  A training run keeps its logs open from start to end. This is only
  visible on Linux, and only for processes this user may inspect.
  Nothing overrides it: stop that process first.
- **A file of the run changed in the last 15 minutes.** The longest
  silence between two log rows in 102 PaddleTennis PPO runs was 91
  seconds. ``--dead`` skips this check. Use it when you know that the
  process is gone, on every machine that could write to the directory.

A process that dies while it writes a snapshot leaves a temporary file,
or a file that ``snapshots/index.json`` does not name. The first kind is
left out of the manifest. The second is listed in the run record as
damage. No reader accepts either of them.

It needs the ``train`` extra, because it looks files up with the
trainer's own code.

Exit status: 0 sealed; 1 refused or not finished. A refused run is
unchanged. One that was not finished (a full disk, for example) can be
sealed with the same command again, and the message says so.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from courtside_dynamics.experiments.records import (
    CRASHED,
    RUN_RECORD_NAME,
    RUNNING,
    SYNC_MANIFEST_NAME,
    _checkpoint_record,
    build_run_record,
    canonical_sha256,
    is_temporary_path,
    read_json_object,
    record_warnings,
    run_files,
    sha256_file,
    utc_now,
    write_run_record,
    write_sync_manifest,
)
from courtside_dynamics.experiments.snapshots import (
    SNAPSHOTS_DIR_NAME,
    read_snapshot_index,
    snapshot_summary,
    snapshot_unbound,
)

#: A run whose newest file is younger than this may still be alive.
QUIET_SECONDS = 15 * 60

#: How the ``stop_reason`` of every run sealed here starts.
STOP_REASON = "crashed: the process died without closing the run"


def writers(run_dir: Path) -> list[int]:
    """The processes here that have a file of ``run_dir`` open for writing.

    Read from ``/proc``; empty where there is none (macOS, Windows). A
    process that only reads, such as TensorBoard, does not count.
    """
    prefix = f"{run_dir.resolve()}{os.sep}"
    found = set()
    for process in Path("/proc").glob("[0-9]*"):
        try:
            descriptors = os.listdir(process / "fd")
        except OSError:  # it ended meanwhile, or belongs to another user
            continue
        for name in descriptors:
            try:
                if not os.readlink(process / "fd" / name).startswith(prefix):
                    continue
                info = (process / "fdinfo" / name).read_text()
            except OSError:  # this one was closed meanwhile; look at the rest
                continue
            flags = re.search(r"^flags:\s*([0-7]+)", info, re.MULTILINE)
            if flags and int(flags[1], 8) & (os.O_WRONLY | os.O_RDWR):
                found.add(int(process.name))
    return sorted(found)


def _files_sha256(root: Path) -> str:
    """One digest of all files but the record and temporary ones."""
    return canonical_sha256(
        {
            name: sha256_file(root / name)
            for name in run_files(root)
            if name != RUN_RECORD_NAME and not is_temporary_path(name)
        }
    )


def _closing_record(
    root: Path, config: dict[str, Any], record: dict[str, Any], finished_at: str
) -> dict[str, Any]:
    """The record ``train()`` would have written, as far as the files tell.

    The number of steps trained and the run time died with the process,
    so both stay ``None``.
    """
    from courtside_dynamics.training.artifacts import (
        locate_artifact,
        present_artifacts,
    )

    meta: dict[str, Any] | None = None
    unbound: str | None = None
    meta_path = locate_artifact(root, "best_model_meta")
    if meta_path is not None:
        try:
            meta = read_json_object(meta_path, label="best_model_meta.json")
        except ValueError as error:
            unbound = str(error)
    elif any(
        locate_artifact(root, name) for name in ("best_model", "best_vec_normalize")
    ):
        unbound = "best-model files without best_model_meta.json (a first save cut short)"
    snapshots = snapshot_summary(root)
    if snapshots is not None and "problem" not in snapshots:
        directory = root / SNAPSHOTS_DIR_NAME
        torn = [
            problem
            for entry in read_snapshot_index(directory).entries
            if (problem := snapshot_unbound(directory, entry))
        ]
        if torn:
            snapshots["problem"] = "; ".join(torn)
    return build_run_record(
        config,
        run_id=record["run_id"],
        created_at=record["created_at"],
        status=CRASHED,
        finished_at=finished_at,
        stop_reason=f"{STOP_REASON} (sealed {utc_now()} by experiments.seal)",
        git_dirty=record["git"]["dirty"],
        best_model_meta=meta,
        best_model_dir=None if meta_path is None else os.path.dirname(meta_path),
        preflight_warnings=record["preflight_warnings"],
        artifacts=present_artifacts(root),
        sync=record["sync"],
        progress=record["progress"],
        snapshots=snapshots,
        best_unbound=unbound,
    )


def seal_killed_run(
    run_dir: str | os.PathLike[str], *, dead: bool = False
) -> tuple[dict[str, Any], list[str]]:
    """Mark a killed run as crashed and write its manifest.

    Returns the record and the half-written files the manifest leaves
    out. ``finished_at`` is the time of the last write to the run, the
    last sign of life there is. ``ValueError`` when the run is refused,
    before anything is written. ``dead`` skips the check of file times.
    """
    root = Path(run_dir).expanduser().resolve()
    config = read_json_object(root / "config.json")
    record = _checkpoint_record(root, config)
    if record is None:
        raise ValueError(f"{root} has no {RUN_RECORD_NAME}: it predates run records")
    if (root / SYNC_MANIFEST_NAME).exists():
        raise ValueError(
            f"{root} already has a {SYNC_MANIFEST_NAME}. Check it with python -m "
            f"courtside_dynamics.experiments.verify"
        )
    sealed_before = str(record["stop_reason"]).startswith(STOP_REASON)
    if record["status"] != RUNNING and not sealed_before:
        raise ValueError(
            f"{root} is not a killed run: its record says {record['status']!r}. "
            f"If this is an unfinished copy, copy it again from the original"
        )
    pids = writers(root)
    if pids:
        raise ValueError(
            f"{root} is still being written by process {', '.join(map(str, pids))}. "
            f"Stop it first"
        )
    if sealed_before:
        # An earlier call was stopped between its two files, or this is a
        # copy that lacks the manifest. Only unchanged files may get one.
        if record.get("sealed_files_sha256") != _files_sha256(root):
            raise ValueError(
                f"{root} was sealed before, and its files have changed since. If "
                f"this is an unfinished copy, copy it again from the original"
            )
    else:
        last_write, newest = max(
            ((root / name).stat().st_mtime, name) for name in run_files(root)
        )
        now = time.time()
        if now < last_write and not dead:
            raise ValueError(
                f"{root / newest} is dated in the future, so the run's last write "
                f"is unknown. Pass --dead if you know that its process is gone"
            )
        if now - last_write < QUIET_SECONDS and not dead:
            raise ValueError(
                f"{root} changed {now - last_write:.0f} seconds ago, so the run may "
                f"still be alive. Wait until it has been quiet for "
                f"{QUIET_SECONDS // 60} minutes, or pass --dead if you know that its "
                f"process is gone"
            )
        finished_at = datetime.fromtimestamp(min(last_write, now), UTC).isoformat(
            timespec="seconds"
        )
        record = _closing_record(root, config, record, finished_at)
        record["sealed_files_sha256"] = _files_sha256(root)
        write_run_record(root, record)
    half_written = [name for name in run_files(root) if is_temporary_path(name)]
    try:
        write_sync_manifest(root, run_id=record["run_id"], leave_out=half_written)
    except OSError as error:
        raise OSError(
            f"{error}. The run is marked as crashed, but its {SYNC_MANIFEST_NAME} "
            f"is still missing. Solve this, then run the same command again"
        ) from error
    return record, half_written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m courtside_dynamics.experiments.seal",
        description=__doc__.split("\n")[0],
    )
    parser.add_argument("run_dir", type=Path, help="the killed run's directory")
    parser.add_argument(
        "--dead",
        action="store_true",
        help="the process is gone: seal even if the files changed a moment ago",
    )
    args = parser.parse_args(argv)
    try:
        from courtside_dynamics.training.algos import checkpoint_zip_problem

        record, half_written = seal_killed_run(args.run_dir, dead=args.dead)
    except (OSError, ValueError) as error:
        print(f"seal: {error}", file=sys.stderr)
        return 1
    except ImportError as error:
        print(
            f"seal: {error}. Sealing needs the train extra: pip install -e '.[train]'",
            file=sys.stderr,
        )
        return 1
    steps = (record["snapshots"] or {}).get("timesteps") or []
    print(
        f"{args.run_dir}: sealed as {record['status']}, last write "
        f"{record['finished_at']}, {len(steps)} snapshot(s)"
        + (f" up to step {max(steps):,}" if steps else "")
    )
    for warning in record_warnings(record):
        print(f"  WARNING: {warning}")
    for path in sorted(args.run_dir.expanduser().glob("checkpoints/*.zip")):
        problem = checkpoint_zip_problem(path, label=f"checkpoints/{path.name}")
        if problem:
            print(
                f"  WARNING: {problem}. rescore refuses the run unless you pass "
                f"--which best,snapshots"
            )
    if half_written:
        print(
            "  half-written, not in the manifest (verify fails until you delete "
            "them): " + ", ".join(half_written)
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
