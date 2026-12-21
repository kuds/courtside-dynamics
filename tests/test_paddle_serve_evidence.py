"""Recount the two matched pairs directly from their frozen evaluation evidence."""

from pathlib import Path

from courtside_dynamics.experiments import records, serve_analysis
from courtside_dynamics.experiments.paddle_pilot import _markdown

EVIDENCE = Path(__file__).resolve().parents[1] / "docs" / "paddle_serve_evidence"


def _load(path, digest):
    assert records.sha256_file(path) == digest
    return records.read_json_object(path)


def test_serve_comparison_recounts_the_published_pairs():
    manifest = records.read_json_object(EVIDENCE / "plan.json")
    plan = manifest["registration"]
    report = records.read_json_object(EVIDENCE / "report.json")
    assert records.canonical_sha256(plan) == manifest["sha256"] == report["plan_sha256"]
    assert report["decision"] == "COMPLETE" and report["eligible"] == []
    assert set(report["jobs"]) == set(plan["jobs"]) == set(serve_analysis.JOBS)
    episodes = {}
    for name, job in report["jobs"].items():
        assert job["status"] == "COMPLETE"
        assert job["training_seed"] == plan["jobs"][name]["seeds"]["trainer"]
        assert job["training_steps"] == plan["jobs"][name]["steps"]
        root = EVIDENCE / name
        train = root / "train"
        files = _load(train / "sync_manifest.json", job["manifest_sha256"])
        hashes = {item["path"]: item["sha256"] for item in files["files"]}
        run = _load(train / "run_record.json", hashes["run_record.json"])
        trace_path = "reports/pilot_selection.json"
        trace = _load(train / trace_path, hashes[trace_path])
        assert trace["plan_sha256"] == job["plan_sha256"] == manifest["sha256"]
        assert job["selected"] in trace["measurements"]
        assert len(trace["measurements"]) == job["evaluations"]
        fresh = _load(root / "fresh.json", job["fresh_sha256"])
        assert fresh["policy"] == job["model_sha256"] == hashes["model/best_model.zip"]
        assert (
            fresh["normalizer"]
            == job["normalizer_sha256"]
            == hashes["model/best_vec_normalize.pkl"]
        )
        diagnosis = fresh["diagnosis"]
        assert (
            diagnosis["step"] == run["selection"]["timestep"] == job["selected"]["step"]
        )
        assert diagnosis["run_id"] == run["run_id"] == files["run_id"] == job["run_id"]
        assert diagnosis["first_returns"] == job["analysis"]["first_returns"]
        episodes[name] = diagnosis["episode_records"]
    assert serve_analysis.compare(episodes) == {
        "jobs": {name: job["analysis"] for name, job in report["jobs"].items()},
        "pairs": report["pairs"],
    }
    assert _markdown(plan, report) == (EVIDENCE / "report.md").read_text()
