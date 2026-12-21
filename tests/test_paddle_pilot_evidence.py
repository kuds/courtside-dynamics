"""Recount the frozen pilot without loading any models or drawing new episodes."""

import hashlib
import json
from pathlib import Path

from courtside_dynamics.experiments.pilot_analysis import analyze, decide
from courtside_dynamics.experiments.records import canonical_sha256

EVIDENCE = Path(__file__).resolve().parents[1] / "docs" / "paddle_pilot_evidence"


def _read(path, digest=None):
    data = path.read_bytes()
    if digest is not None:
        assert hashlib.sha256(data).hexdigest() == digest
    return json.loads(data)


def test_registered_pilot_decision_from_archived_points():
    plan = _read(EVIDENCE / "plan.json")
    report = _read(EVIDENCE / "report.json")
    assert canonical_sha256(plan["registration"]) == plan["sha256"] == report["plan_sha256"]
    assert set(report["jobs"]) == {"benchmark", "pilot-1", "pilot-2"}
    for name, job in report["jobs"].items():
        root = EVIDENCE / name
        assert job["status"] == "COMPLETE"
        manifest = _read(root / "sync_manifest.json", job["manifest_sha256"])
        files = {entry["path"]: entry["sha256"] for entry in manifest["files"]}
        run = _read(root / "run_record.json", files["run_record.json"])
        trace = _read(root / "pilot_selection.json", files["reports/pilot_selection.json"])
        assert run["run_id"] == job["run_id"] == manifest["run_id"]
        assert trace["plan_sha256"] == plan["sha256"] == job["plan_sha256"]
        assert len(trace["measurements"]) == job["evaluations"]
        assert job["selected"] in trace["measurements"]
        assert run["selection"]["timestep"] == job["selected"]["step"]
        assert files["model/best_model.zip"] == job["model_sha256"]
        assert files["model/best_vec_normalize.pkl"] == job["normalizer_sha256"]
        if name == "benchmark":
            assert "analysis" not in job
            continue
        fresh = _read(root / "fresh.json", job["fresh_sha256"])
        assert fresh["policy"] == job["model_sha256"]
        assert fresh["normalizer"] == job["normalizer_sha256"]
        assert fresh["diagnosis"]["run_id"] == job["run_id"]
        assert fresh["diagnosis"]["step"] == job["selected"]["step"]
        recount = analyze(name, fresh["diagnosis"]["episode_records"])
        assert recount == job["analysis"]
    assert decide(report["jobs"]) == (report["decision"], report["eligible"]) == ("STOP", [])
