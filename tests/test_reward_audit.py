"""Synthetic discount checks and real one-point, relaunch and truncation probes."""

import json
from pathlib import Path

import pytest

from courtside_dynamics.experiments import paddle_ground2, records
from courtside_dynamics.experiments import paddle_rewards as cli
from courtside_dynamics.experiments.reward_analysis import first_shots, payments
from courtside_dynamics.experiments.reward_ledger import A, B
from courtside_dynamics.experiments.reward_probe import (
    continuous,
    matched_points,
    ppo_discount,
)
from courtside_dynamics.seed_ledger import ReservedSeedError
from tests._helpers import reopen_paddle_ground2


@pytest.fixture(autouse=True)
def _reopened(monkeypatch):
    reopen_paddle_ground2(monkeypatch)


@pytest.mark.parametrize("server", [A, B])
def test_one_feed_separates_hit_landing_and_deferred_fault(server):
    feeds = matched_points(server, range(1000, 1001))
    gamma = ppo_discount()
    assert gamma == 0.99
    result = first_shots(feeds, gamma)
    assert result["matched_seeds"] == [1000]
    rows = result["matched"]
    hard, soft = rows["legal_out"], rows["return_in"]
    assert rows["wait"]["task"] == hard["task"] == (-1 if server == B else 0)
    assert rows["early_volley"]["task"] == -1
    assert rows["early_volley"]["rew_shaping"] == 0
    assert hard["credit_a"] == 0 and soft["credit_a"] == 1
    assert hard["rew_shaping"] == -hard["rew_shaping_clawback"] == 0.25
    assert hard["training"] > rows["wait"]["training"]
    assert hard["discounted_task"] > rows["wait"]["discounted_task"]
    assert soft["training"] > hard["training"]
    assert soft["discounted_training"] > hard["discounted_training"]

    point = feeds[0]["trials"]["legal_out"]
    (hit,) = (event for event in point["events"] if "speed_m_s" in event)
    expected = 0.25 * (gamma ** (hit["step"] - 1) - gamma ** (point["steps"] - 1))
    assert hard["discounted_contact_net"] == pytest.approx(expected)
    assert payments(point, 1.0)["discounted_contact_net"] == 0
    cutoff = feeds[0]["cutoff"]
    assert cutoff["steps"] == feeds[0]["trials"]["wait"]["steps"]
    assert cutoff["motion_sha256"] == point["prefix_sha256"]
    assert cutoff["points"][0]["end"] == "partial"
    assert result["cutoff"]["deferred_faults"] == 1
    assert result["cutoff"]["mean"]["contact_net"] == 0
    assert result["cutoff"]["mean"]["training_delta"] == pytest.approx(1)
    cutoff["motion_sha256"] = "different"
    with pytest.raises(ValueError, match="matched prefix"):
        first_shots(feeds, gamma)


def test_early_contact_does_not_count_as_a_legal_hit_or_a_return():
    record = {
        "steps": 10,
        "events": [{"step": 10, "contact": True, "terms": {"rew_fault": -1}}],
        "points": [{"end": "VOLLEY_RETURN", "a": 0, "b": 0, "hits": 0}],
        "task": -1,
        "training": -1,
    }
    result = payments(record, 0.5)
    assert result["discounted_training"] == -(0.5**9)
    assert result["credit_a"] == 0
    record["events"][0]["step"] = 11
    with pytest.raises(ValueError, match="ordering"):
        payments(record, 0.5)


def test_ledger_rejects_protected_or_nonconsecutive_seeds():
    with pytest.raises(ReservedSeedError):
        matched_points(A, range(4099, 4101))
    with pytest.raises(ValueError, match="consecutive"):
        continuous("wait", range(1000, 4101, 3100))


def test_small_cli_runs_and_recounts_fresh_and_continuous_points(
    tmp_path: Path, monkeypatch, capsys
):
    seeds = range(1000, 1001)
    monkeypatch.setattr(cli, "SEEDS", seeds)
    monkeypatch.setattr(cli, "matched_points", lambda side: matched_points(side, seeds))
    monkeypatch.setattr(cli, "continuous", lambda name: continuous(name, seeds))
    output = tmp_path / "controls"
    cli.main([str(output)])
    report = json.loads(capsys.readouterr().out)
    wait = report["continuous"]["wait"]
    assert wait["means"]["steps"] == 1500
    assert wait["means"]["task"] == pytest.approx(wait["means"]["training"])
    totals = wait["totals_by_role"]
    assert all(side["points"] > 0 for side in totals.values())
    assert sum(side["partial"] for side in totals.values()) == 1
    assert sum(side["task"] for side in totals.values()) == wait["means"]["task"]
    cli.main([str(output), "--recount"])
    assert report == json.loads(capsys.readouterr().out)
    # The recount plays nothing, so it needs no permission.
    with monkeypatch.context() as patch:
        patch.setattr(paddle_ground2, "TASK_ID", "paddle-tennis-ground/2")
        with pytest.raises(ValueError, match=paddle_ground2.TAG):
            cli.main([str(tmp_path / "again")])
        cli.main([str(output), "--recount"])
    assert report == json.loads(capsys.readouterr().out)
    with pytest.raises(FileExistsError):
        cli.main([str(output)])
    raw = records.read_json_object(output / "controls.json")
    raw["serving"][0]["trials"]["wait"]["launch"][1] += 0.1
    with pytest.raises(ValueError, match="matched feed"):
        cli.summarize(raw, 0.99)
    records.write_json_atomic(output / "controls.json", raw)
    with pytest.raises(ValueError, match="control digest"):
        cli.main([str(output), "--recount"])


def test_discount_uses_resolved_model_and_normalization_settings(monkeypatch, tmp_path):
    from courtside_dynamics.experiments import serve_training

    cfg = serve_training.build_job("full-1", tmp_path)
    monkeypatch.setattr(serve_training, "build_job", lambda *_: cfg)
    cfg.model_kwargs["gamma"] = 0.97
    assert ppo_discount() == 0.97
    cfg.normalize_reward = None
    with pytest.raises(ValueError, match="normalization off"):
        ppo_discount()
