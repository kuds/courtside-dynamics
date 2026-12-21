"""Read only the sealed evidence needed to replay a campaign decision."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
from pathlib import Path
from typing import Any

from courtside_dynamics.experiments import records
from courtside_dynamics.experiments.campaign import campaign_decisions

_PROBE = re.compile(r"diagnosis_probe_([0-9]+)\.json")


def campaign_report(run_dir: str | Path, *, run_id: str | None) -> dict[str, Any]:
    """Return a replayable decision without loading a policy or running episodes.

    The run ID comes from the verified checkpoint or the booked stage.
    Missing or damaged files must not turn a partial history into a pass.
    Read each file once and check the exact bytes used for the decision.
    """
    report, _ = _replay(Path(run_dir), run_id)
    return report


def plot_campaign_history(run_dir: str | Path, *, booked: dict[str, Any]):
    """Plot only the sealed series that produced the booked decision."""
    from courtside_dynamics.training.paddle_diagnosis import plot_diagnosis

    report, probes = _replay(Path(run_dir), booked.get("run_id"))
    if report != booked:
        raise ValueError("Campaign evidence changed after scoring")
    if not probes or (report["issues"] and report["registered_issues"]):
        raise ValueError("No consistent scheduled probe series to plot")
    return plot_diagnosis(probes)


def _replay(
    root: Path, run_id: str | None
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    from courtside_dynamics.training.artifacts import RUN_LAYOUT

    problems: list[str] = []
    digests: dict[str, str] = {}
    probes: list[dict[str, Any]] = []
    evaluations: list[dict[str, str]] = []
    record: dict[str, Any] = {}

    def read_verified(path: Path) -> bytes:
        name = path.relative_to(root).as_posix()
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if entries.get(name) != (len(data), digest):
            raise ValueError(f"{name} does not match the run manifest")
        digests[name] = digest
        return data

    def read_object(path: Path) -> dict[str, Any]:
        obj = json.loads(read_verified(path))
        if not isinstance(obj, dict):
            raise ValueError(f"{path.name} must hold a JSON object")
        return obj

    try:
        if not run_id:
            raise ValueError("campaign history needs a verified run ID")
        entries = records.sealed_entries(root, run_id)
        record = read_object(root / records.RUN_RECORD_NAME)
        if record.get("run_id") != run_id:
            raise ValueError("campaign evidence belongs to another run")
        folder = root / RUN_LAYOUT["diagnosis_dir"]
        paths = {
            path for path in folder.glob("diagnosis_probe_*.json")
            if _PROBE.fullmatch(path.name)
        }
        # Include a missing sealed probe even if the directory listing lost it.
        paths.update(
            root / name for name in entries
            if (root / name).parent == folder and _PROBE.fullmatch(Path(name).name)
        )
        for path in sorted(paths):
            try:
                probe = read_object(path)
                step = probe.get("step")
                if type(step) is not int or path.name != f"diagnosis_probe_{step}.json":
                    raise ValueError(f"{path.name} disagrees with its recorded step")
                reason = (
                    record.get("stop_reason")
                    if isinstance(record.get("budget"), dict)
                    and probe["step"] == record["budget"].get("trained_timesteps")
                    else None
                )
                if "stop_reason" not in probe or probe["stop_reason"] != reason:
                    raise ValueError(f"{path.name} has inconsistent stop evidence")
                probes.append(probe)
            except (ValueError, OSError) as exc:
                problems.append(f"{path.name} — {exc}")
        probes.sort(key=lambda probe: probe["step"])
        # The registered 3M decision needs the full evaluation series for M.
        # LS1 is determined from diagnosis and the run outcome alone.
        if RUN_LAYOUT["eval_info_csv"] in entries:
            raw = read_verified(root / RUN_LAYOUT["eval_info_csv"])
            evaluations = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
    except (ValueError, OSError, csv.Error) as exc:
        problems.append(str(exc))

    report = campaign_decisions(probes, run_record=record, evaluations=evaluations)
    if problems:
        report["verdict"] = report["registered_verdict"] = "REVIEW"
        report["issues"].extend(problems)
        report["registered_issues"].extend(problems)
    report["evidence_sha256"] = digests
    return report, probes
