"""The matched study uses the same trainer and verification path as the pilot."""

from __future__ import annotations

import copy
from dataclasses import asdict, replace

import pytest

from courtside_dynamics.envs._paddle_court import PaddleCourtServe
from courtside_dynamics.experiments import (
    paddle_pilot as cli,
)
from courtside_dynamics.experiments import (
    pilot_analysis,
    pilot_training,
    records,
    serve_analysis,
    serve_training,
)
from courtside_dynamics.recipes import make_env_fn, make_eval_env_fn
from tests._helpers import reopen_paddle_ground2


def test_frozen_comparison_rejects_drift_and_pilot_jobs(tmp_path, monkeypatch):
    reopen_paddle_ground2(monkeypatch)
    cli.freeze(tmp_path, comparison=True)
    plan = cli._read_plan(tmp_path)
    report = cli.report(tmp_path, plan)
    assert report["eligible"] == list(serve_analysis.JOBS)
    assert report["decision"] == "COLLECT"
    for name in ("benchmark", "pilot-1"):
        with pytest.raises(ValueError, match="not eligible"):
            cli.launch(tmp_path, plan, name)
    reader = serve_training.registration()
    reader["hardware"]["logical_cpus"] = 999
    for job in reader["jobs"].values():
        job["profile"]["git_sha"] = "other host"
    monkeypatch.setattr(serve_training, "registration", lambda: copy.deepcopy(reader))
    assert cli.report(tmp_path, plan) == report
    with pytest.raises(ValueError, match="differ from plan"):
        cli.launch(tmp_path, plan, "full-1")
    reader["jobs"]["straight-2"]["profile"]["env"]["constructor_kwargs"][
        "serve_config"
    ]["lateral_noise_degrees"] = 2.0
    with pytest.raises(ValueError, match="differ from plan"):
        cli.report(tmp_path, plan)


def test_two_small_pairs_real_training_and_recount(tmp_path, monkeypatch):
    """Separate toy seeds keep all production pairs and holdouts untouched."""
    template = pilot_training.build_job("benchmark", tmp_path)
    for module in (pilot_analysis, pilot_training, cli):
        monkeypatch.setattr(module, "EPISODES", 2)
    for module in (pilot_analysis, pilot_training):
        monkeypatch.setattr(module, "HORIZON", 16)
    monkeypatch.setattr(pilot_training, "EVAL_FREQ", 128)
    root = tmp_path / "study"
    plan = {"schema": serve_training.SCHEMA, "hardware": {}, "jobs": {}}

    def toy(name, directory):
        arm, pair = name.split("-")
        cfg = replace(
            template,
            log_dir=str(directory),
            seed=44_000_000 + int(pair) * 1_000,
            total_timesteps=256,
        )
        cfg.n_eval_episodes = 2
        cfg.eval_freq = 128
        cfg.model_kwargs = {
            **cfg.model_kwargs,
            "n_steps": 8,
            "n_epochs": 2,
            "batch_size": 64,
            "device": "cpu",
        }
        cfg.env_fn = make_env_fn(
            "PaddleTennis",
            env_overrides={
                "episode_len": 16,
                "serve_config": PaddleCourtServe(
                    lateral_noise_degrees=serve_training.NOISE_DEGREES[arm]
                ),
            },
        )
        cfg.eval_env_fn = make_eval_env_fn(
            "PaddleTennis", env_overrides={"episode_len": 16}
        )
        return cfg

    for name in serve_analysis.JOBS:
        start = 45_500_000 + int(name[-1]) * 100
        monkeypatch.setitem(serve_analysis.FRESH, name, (start, start + 1))
        cfg = toy(name, tmp_path)
        plan["jobs"][name] = {
            "steps": 256,
            "seeds": asdict(pilot_training.resolve_seed_plan(cfg)),
            "fresh_inclusive": serve_analysis.FRESH[name],
            "profile": pilot_training.job_profile(cfg),
        }
        plan["protocol_fingerprint"] = pilot_training.from_train_config(
            cfg, id="pilot"
        ).fingerprint
    monkeypatch.setattr(serve_training, "build_job", toy)
    monkeypatch.setattr(serve_training, "registration", lambda: copy.deepcopy(plan))
    assert cli.main(["freeze", str(root), "--serve-comparison"]) == 0
    for i, name in enumerate(serve_analysis.JOBS):
        row = cli.launch(root, cli._read_plan(root), name)
        assert row["status"] == "COMPLETE"
        assert row["analysis"]["first_returns"]["receiving"]["points"] == 1
        if i == 1:
            half = cli.report(root, cli._read_plan(root))
            assert half["decision"] == "COLLECT" and "pairs" not in half
            assert half["eligible"] == ["full-2", "straight-2"]
    assert cli.main(["report", str(root)]) == 0
    report = records.read_json_object(root / "report.json")
    assert report["decision"] == "COMPLETE" and report["eligible"] == []
    assert set(report["pairs"]) == {"1", "2"}
    assert "Paired differences" in (root / "report.md").read_text()
    with pytest.raises(ValueError, match="not eligible"):
        cli.launch(root, cli._read_plan(root), "straight-1")

    # A summary cannot silently diverge from the point stream, even if
    # someone rebuilds the file checksum.
    folder = root / "straight-2"
    path = folder / "fresh.json"
    data = records.read_json_object(path)
    data["diagnosis"]["first_returns"]["receiving"]["legal_hit"] += 1
    records.write_json_atomic(path, data)
    receipt = records.read_json_object(folder / "receipt.json")
    receipt["fresh_sha256"] = records.sha256_file(path)
    records.write_json_atomic(folder / "receipt.json", receipt)
    assert cli.main(["report", str(root), "--read-only"]) == 2
    assert records.read_json_object(root / "report.json") == report
    damaged = cli.report(root, cli._read_plan(root))
    assert damaged["decision"] == "REVIEW" and damaged["eligible"] == []
    assert "pairs" not in damaged
    assert "first-return summary" in damaged["jobs"]["straight-2"]["reason"]
