"""The bounded PPO experiment. No test draws held-out or campaign episodes."""

from __future__ import annotations

import copy
import dataclasses
from pathlib import Path

import numpy as np
import pytest

from courtside_dynamics import numerics
from courtside_dynamics.experiments import paddle_ground2, records
from courtside_dynamics.experiments import paddle_pilot as cli
from courtside_dynamics.experiments import pilot_analysis as pa
from courtside_dynamics.experiments import pilot_training as pt
from courtside_dynamics.recipes import make_env_fn, make_eval_env_fn
from courtside_dynamics.seed_ledger import ReservedSeedError, validate_seed_range
from tests._helpers import reopen_paddle_ground2


def test_registration_pins_protocol_and_all_allocations(monkeypatch):
    reopen_paddle_ground2(monkeypatch)
    # Reject historical observations even if the tensor has the same size.
    profile = pt._profile

    def invalid_profile(config):
        result = profile(config)
        result["env"]["observation_id"] = "paddle-world-spin/1"
        return result

    with monkeypatch.context() as patch:
        patch.setattr(pt, "_profile", invalid_profile)
        with pytest.raises(ValueError, match="corrected"):
            pt.registration()
    with monkeypatch.context() as patch:
        patch.setattr(numerics, "cpu_numerics_problem", lambda: "unpinned")
        with pytest.raises(ValueError, match="pinned CPU"):
            pt.registration()
    plan = pt.registration()
    assert plan["profile"]["env"]["task_id"] == paddle_ground2.TASK_ID
    assert plan["profile"]["env"]["observation_id"] == "paddle-world-spin/2"
    assert plan["analysis"]["training_first_serve_order"] == ["A", "B"]
    assert plan["analysis"]["pilot_receiving_k1"] == 0.5
    assert plan["analysis"]["replication_receiving_k2"] == 0.1
    assert records.canonical_sha256(plan) == records.canonical_sha256(pt.registration())
    used = set()
    for index, name in enumerate(pa.JOBS):
        job = plan["jobs"][name]
        assert job["steps"] == (32768 if index == 0 else 983040)
        cfg = pt.build_job(name, Path("."))
        assert (cfg.n_envs, cfg.eval_n_envs, cfg.vec_env) == (8, 1, "dummy")
        assert cfg.seed == 8_000_000 + index * 1000
        for _, first, count in pt.resolve_seed_plan(cfg).allocations():
            validate_seed_range(first, count)
            block = range(first, first + count)
            assert used.isdisjoint(block)
            used.update(block)
        if index:
            first, last = job["fresh_inclusive"]
            assert last - first == 29
            with pytest.raises(ReservedSeedError):
                validate_seed_range(first, 1)
            assert used.isdisjoint(range(first, last + 1))
            used.update(range(first, last + 1))
    for protected in (4100, 5200):
        with monkeypatch.context() as patch:
            patch.setitem(pt.FRESH, "pilot-1", (protected, protected + 29))
            with pytest.raises(ReservedSeedError):
                pt.registration()


def _episodes():
    # Each episode has two points for each side. The two receiving points
    # within an episode have perfectly correlated hit outcomes.
    for i in range(pa.EPISODES):
        hits = 2 if i < 3 else int(i < 15)
        points = []
        for j in range(4):
            side = "AB"[(i + j) % 2]
            points.append(
                {
                    "server": side,
                    "legal_hits_a": hits if side == "B" else 1,
                    "end_step": (j + 1) * 375,
                    "partial": j == 3,
                    "ender": "cap" if j == 3 else "second_bounce",
                    "termination": "none" if j == 3 else "second_bounce",
                }
            )
        yield {
            "seed": pa.FRESH["pilot-1"][0] + i,
            "steps": 1500,
            "stop_reason": "timeout",
            "points": points,
            "rally_returns_a": 2 if hits == 2 else 0,
        }


def test_analysis_resamples_episodes_and_counts_partial_points():
    episodes = list(_episodes())
    report = pa.analyze("pilot-1", episodes)
    assert report["episode_rally_returns_a_ep_mean"] == 0.2
    assert report["success_rate"] == 0.1
    assert report["serving"]["partial_points"] == 15
    assert report["serving"]["k1"]["count"] == 60
    split = report["receiving"]
    assert (split["points"], split["partial_points"]) == (60, 15)
    assert split["k1"]["count"] == 30
    assert split["k2"]["count"] == 6
    assert split["k1"]["rate"] == 0.5
    assert split["k2"]["rate"] == 0.1
    draws = np.random.default_rng(732).integers(30, size=(10000, 30))
    expected = np.quantile((draws < 15).mean(axis=1), [0.025, 0.975])
    assert split["k1"]["ci95"] == pytest.approx(expected)
    # Dropping two of the first episode's points changes its weight.
    del episodes[0]["points"][:2]
    episodes[0]["rally_returns_a"] = 1
    assert pa.analyze("pilot-1", episodes)["receiving"]["k1"]["rate"] == 29 / 59


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("seed", 73000),
        ("steps", 1499),
        ("rally_returns_a", 3),
        ("stop_reason", "unsafe_physics"),
    ],
)
def test_analysis_rejects_bad_episodes(field, value):
    episodes = list(_episodes())
    episodes[0][field] = value
    with pytest.raises(ValueError):
        pa.analyze("pilot-1", episodes)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("server", "B"),
        ("termination", "nonfinite_state"),
        ("partial", True),
        ("legal_hits_a", -1),
    ],
)
def test_analysis_rejects_bad_points(field, value):
    episodes = list(_episodes())
    episodes[0]["points"][0][field] = value
    with pytest.raises(ValueError):
        pa.analyze("pilot-1", episodes)


def _completed(k1, k2=0):
    return {
        "status": "COMPLETE",
        "analysis": {
            "receiving": {
                "points": 100,
                "k1": {"count": k1},
                "k2": {"count": k2},
            }
        },
    }


def test_schedule_allows_independent_jobs_and_only_one_extension():
    assert pa.decide({}) == ("BENCHMARK", ["benchmark"])
    rows = {"benchmark": {"status": "COMPLETE"}}
    assert pa.decide(rows) == ("PILOT", ["pilot-1", "pilot-2"])
    rows["pilot-1"] = {"status": "RUNNING"}
    assert pa.decide(rows) == ("PILOT", ["pilot-2"])
    rows.update({"pilot-1": _completed(49), "pilot-2": _completed(15)})
    assert pa.decide(rows) == ("STOP", [])
    rows["pilot-2"] = _completed(50)
    assert pa.decide(rows) == ("EXTEND", ["pilot-3"])
    rows["pilot-3"] = {"status": "RUNNING"}
    assert pa.decide(rows) == ("EXTEND", [])
    rows["pilot-3"] = _completed(49)
    assert pa.decide(rows) == ("STOP", [])
    rows["pilot-3"] = _completed(50)
    assert pa.decide(rows) == ("REPLICATE", list(pa.REPLICATION))
    rows["pilot-1"] = _completed(50)
    assert pa.decide(rows) == ("REVIEW", [])  # unauthorized third seed
    del rows["pilot-3"]
    assert pa.decide(rows) == ("REPLICATE", list(pa.REPLICATION))
    rows.update({name: _completed(50, 10) for name in pa.REPLICATION})
    assert pa.decide(rows) == ("REPLICATED", [])
    rows[pa.REPLICATION[-1]] = _completed(50, 9)
    assert pa.decide(rows) == ("INVESTIGATE", [])
    rows["pilot-2"] = {"status": "FAILED"}
    assert pa.decide(rows) == ("REVIEW", [])
    rows["pilot-2"] = _completed(0)
    rows["pilot-2"]["analysis"]["receiving"]["points"] = 0
    with pytest.raises(ValueError, match="denominator"):
        pa.decide(rows)


def test_replay_requires_paired_confirmation_only_on_improvement():
    rule = pt.SelectionRule(pt.KEYS, (1 / 60, 1 / 60, 0.25), confirm=True)

    def batch(score):
        return dict(
            zip((*pt.KEYS, *pt.SAFETY), (score, 0, 0, 1500, 0, 0, 0.5), strict=True)
        )

    rows = [
        {"step": 1, "standard": batch(1), "confirmation": batch(2)},
        {"step": 2, "standard": batch(2), "confirmation": batch(1)},
        {"step": 3, "standard": batch(1), "confirmation": None},
    ]
    assert pt._replay(rows, rule).step == 1
    rows[0]["confirmation"][pt.FIRST_SERVE] = 1
    with pytest.raises(ValueError, match="unsafe or incomplete"):
        pt._replay(rows, rule)
    rows[0]["confirmation"][pt.FIRST_SERVE] = 0.5
    rows[1]["confirmation"] = batch(3)
    assert pt._replay(rows, rule).step == 2
    rows[2]["confirmation"] = batch(10)
    with pytest.raises(ValueError, match="cadence"):
        pt._replay(rows, rule)
    rows[1]["confirmation"] = None
    with pytest.raises(ValueError, match="missing paired"):
        pt._replay(rows, rule)
    rows[0]["standard"]["rew_unsafe_ep_sum_mean"] = -1
    with pytest.raises(ValueError, match="unsafe"):
        pt._replay(rows, rule)


def test_small_real_ppo_jobs_and_evidence_replay(tmp_path, monkeypatch):
    """Exercise real PPO, save/load, fresh scoring and damage detection cheaply."""
    template = pt.build_job("benchmark", tmp_path)
    for module in (pa, pt, cli):
        monkeypatch.setattr(module, "EPISODES", 2)
    monkeypatch.setattr(pt, "EVAL_FREQ", 128)
    monkeypatch.setattr(pt, "HORIZON", 16)
    monkeypatch.setattr(pa, "HORIZON", 16)
    monkeypatch.setitem(pa.FRESH, "pilot-1", (42_000_000, 42_000_001))

    def toy(name, directory):
        cfg = dataclasses.replace(
            template, log_dir=str(directory), n_eval_episodes=2, eval_freq=128
        )
        cfg.seed = 43_000_000 if name == "benchmark" else 43_001_000
        cfg.total_timesteps = 256
        cfg.model_kwargs = {
            **template.model_kwargs,
            "n_steps": 8,
            "n_epochs": 2,
            "batch_size": 64,
            "device": "cpu",
        }
        cfg.env_fn = make_env_fn("PaddleTennis", env_overrides={"episode_len": 16})
        cfg.eval_env_fn = make_eval_env_fn(
            "PaddleTennis", env_overrides={"episode_len": 16}
        )
        return cfg

    cfg = toy("benchmark", tmp_path)
    profile = pt._profile(records.read_json_object(pt.write_run_config(cfg, tmp_path)))
    plan = {
        "schema": pt.SCHEMA,
        "hardware": {},
        "jobs": {
            name: {
                "steps": 256,
                "seeds": dataclasses.asdict(pt.resolve_seed_plan(toy(name, tmp_path))),
            }
            for name in ("benchmark", "pilot-1")
        },
        "protocol_fingerprint": pt.from_train_config(cfg, id="pilot").fingerprint,
        "profile": profile,
    }
    monkeypatch.setattr(cli, "build_job", toy)
    monkeypatch.setattr(cli, "registration", lambda: plan)
    root = tmp_path / "study"
    assert cli.main(["freeze", str(root)]) == 0
    with pytest.raises(ValueError, match="empty"):
        cli.freeze(root)
    with pytest.raises(ValueError, match="eligible"):
        cli.launch(root, plan, "pilot-1")
    assert cli.main(["benchmark", str(root)]) == 0
    assert cli.main(["run", str(root), "pilot-1"]) == 0
    with pytest.raises(ValueError, match="eligible"):
        cli.launch(root, plan, "pilot-1")
    assert cli.main(["report", str(root)]) == 0
    report = records.read_json_object(root / "report.json")
    assert report["eligible"] == ["pilot-2"]
    summary = (root / "report.md").read_text()
    assert "pilot-1 | receiving" in summary and "pilot-1 | serving" in summary
    estimate = report["jobs"]["benchmark"][
        "estimated_training_and_eval_seconds_per_job"
    ]
    assert estimate["every_confirmation"] > estimate["one_confirmation"] > 0
    result = report["jobs"]["pilot-1"]
    assert result["evaluations"] == 2
    assert result["closing_episodes"] == 2
    assert result["confirmations"] >= 1
    assert result["selected"]["optimizer_steps"] < result["final"]["optimizer_steps"]
    assert result["seconds"]["periodic_eval_seconds"] > 0
    assert result["seconds"]["closing_eval_seconds"] > 0
    assert result["analysis"]["episodes"] == 2
    assert result["analysis"]["receiving"]["points"] >= 1
    assert result["analysis"]["serving"]["points"] >= 1
    assert result["fresh_seconds"] > 0
    assert report["reported_job_seconds"] > result["job_seconds"]
    cost = report["reported_job_seconds"]
    (root / "pilot-1/fresh.json").write_text("{}")
    # Even with a freshly generated file manifest, the verifier must reject
    # an unsafe episode that made it to the last closing step.
    benchmark = root / "benchmark/train"
    evidence = records.read_json_object(benchmark / pt.TRACE)
    assert evidence["training_first_serves"] == ["a" * 8, "b" * 8]
    assert [ep["length"] for ep in evidence["closing_episodes"]] == [16, 16]
    evidence["closing_episodes"][-1]["term_nonfinite"] = 1.0
    records.write_json_atomic(benchmark / pt.TRACE, evidence)
    records.write_sync_manifest(benchmark, run_id=report["jobs"]["benchmark"]["run_id"])
    assert cli.main(["report", str(root)]) == 2
    report = records.read_json_object(root / "report.json")
    assert report["decision"] == "REVIEW"
    assert report["eligible"] == []
    assert report["jobs"]["benchmark"]["status"] == "INVALID"
    assert "closing evaluation" in report["jobs"]["benchmark"]["reason"]
    assert report["jobs"]["pilot-1"]["status"] == "INVALID"
    assert report["reported_job_seconds"] == cost
    assert report["missing_timing"] == []
    (root / "plan.json").write_text('{"registration":{"schema":"invalid"}}')
    with pytest.raises(ValueError, match="damaged"):
        cli.main(["report", str(root)])


def test_failed_attempt_blocks_subsequent_jobs_and_preserves_cost(
    tmp_path, monkeypatch
):
    plan = {"schema": pt.SCHEMA, "hardware": {}, "profile": {"git_sha": None}}

    def fail(_, **hooks):
        raise RuntimeError("unsafe training point")

    monkeypatch.setattr(cli, "registration", lambda: plan)
    monkeypatch.setattr(cli, "train", fail)
    cli.freeze(tmp_path)
    with pytest.raises(RuntimeError, match="unsafe"):
        cli.launch(tmp_path, plan, "benchmark")
    report = cli.report(tmp_path, plan)
    assert report["decision"] == "REVIEW"
    assert report["eligible"] == []
    assert report["jobs"]["benchmark"]["status"] == "FAILED"
    assert report["reported_job_seconds"] >= 0
    with pytest.raises(ValueError, match="eligible"):
        cli.launch(tmp_path, plan, "benchmark")

    (tmp_path / "benchmark").rename(tmp_path / "renamed")
    moved = cli.report(tmp_path, plan)
    assert moved["decision"] == "REVIEW"
    assert moved["eligible"] == []
    assert moved["unexpected_attempts"] == ["renamed"]
    assert moved["missing_timing"] == ["benchmark"]


def test_report_checks_original_source_analysis_and_schedule_before_deciding(
    tmp_path, monkeypatch
):
    reopen_paddle_ground2(monkeypatch)
    cli.freeze(tmp_path)
    plan = cli._read_plan(tmp_path)
    with monkeypatch.context() as patch:
        patch.setattr(pa, "PILOT_BAR", 0.1)
        with pytest.raises(ValueError, match="differ from plan"):
            cli.report(tmp_path, plan)
    for path in (
        ("source_sha256",),
        ("analysis", "replication_receiving_k2"),
        ("selection_rule_version",),
        ("protocol_fingerprint",),
        ("jobs", "pilot-1", "seeds", "trainer"),
        ("jobs", "pilot-2", "steps"),
        ("jobs", "replication-1", "fresh_inclusive"),
    ):
        modified = copy.deepcopy(plan)
        value = modified
        for key in path[:-1]:
            value = value[key]
        value[path[-1]] = "changed"
        with monkeypatch.context() as patch:
            patch.setattr(cli, "registration", lambda candidate=modified: candidate)
            with pytest.raises(ValueError, match="differ from plan"):
                cli.report(tmp_path, plan)
    # Reporting from a clean copy of the same package is portable. Launching
    # a job against a different revision or host is not.
    reader = copy.deepcopy(plan)
    reader["hardware"]["logical_cpus"] = 12345
    reader["profile"]["git_sha"] = "different commit, identical content"
    with monkeypatch.context() as patch:
        patch.setattr(cli, "registration", lambda: reader)
        assert cli.main(["report", str(tmp_path), "--read-only"]) == 0
        assert [p.name for p in tmp_path.iterdir()] == ["plan.json"]
        with pytest.raises(ValueError, match="differ from plan"):
            cli.launch(tmp_path, plan, "benchmark")
    # Changing the stored plan and recalculating its own digest cannot alter
    # the supported launch or decision rules.
    altered = copy.deepcopy(plan)
    altered["analysis"]["bootstrap_seed"] = 42
    records.write_json_atomic(
        tmp_path / "plan.json",
        {"registration": altered, "sha256": records.canonical_sha256(altered)},
    )
    with pytest.raises(ValueError, match="disagrees with the frozen"):
        cli.report(tmp_path, plan)
    with pytest.raises(ValueError, match="differ from plan"):
        cli.main(["report", str(tmp_path)])


def test_training_first_serve_alternates_independently_of_point_relaunches():
    env = pt.AlternateFirstServe(
        make_env_fn("PaddleTennis", env_overrides={"episode_len": 680})()
    )
    try:
        _, initial = env.reset(seed=43_098_714)
        assert initial["serve_side"] == "a"
        for _ in range(680):
            _, _, terminated, truncated, info = env.step(np.zeros(3))
        assert truncated and not terminated
        assert info["points_played"] == 3
        assert info["initial_serve_side_is_policy"] == 1
        assert env.unwrapped._next_serving_side.label == "a"
        assert env.reset()[1]["serve_side"] == "b"
        assert env.reset()[1]["serve_side"] == "a"
        assert env.reset(seed=43_098_715)[1]["serve_side"] == "a"
    finally:
        env.close()


@pytest.mark.parametrize(("length", "unsafe"), [(1499, False), (1500, True)])
def test_closing_callback_persists_and_rejects_short_or_unsafe_endings(
    tmp_path, length, unsafe
):
    recorder = pt.PilotRecorder(tmp_path, "test")
    state = {
        "done": True,
        "i": 0,
        "current_lengths": [length],
        "info": {
            "term_nonfinite": unsafe,
            "term_timeout": True,
            "TimeLimit.truncated": True,
            "rew_unsafe": -2.0 if unsafe else 0.0,
        },
    }
    with pytest.raises(ValueError, match="closing evaluation"):
        recorder.closing_step(state, {})
    evidence = records.read_json_object(tmp_path / pt.TRACE)["closing_episodes"]
    assert evidence[0]["length"] == length
    assert evidence[0]["term_nonfinite"] == float(unsafe)
