"""Freeze and verify the receiving-only design without running reserved seeds."""

import pytest

from courtside_dynamics.experiments import paddle_receiving as study
from courtside_dynamics.experiments import swing_study
from courtside_dynamics.seed_ledger import validate_seed_range


def test_registered_checkpoint_and_reserved_feeds():
    plan = study.design()
    assert (plan["job"], plan["step"]) == ("straight-2", 983_040)
    assert plan["travel_fraction"] == 0.25
    assert plan["pairs"] == 240
    assert plan["fresh_inclusive"] == [63_000_000, 63_000_239]
    for seed in plan["fresh_inclusive"]:
        with pytest.raises(ValueError, match="receiving"):
            validate_seed_range(seed, 1)


def test_first_attempt_preserved_even_if_rollout_fails(monkeypatch, tmp_path):
    def register(path, design):
        return {"design": design, "installed_sha": path.name}

    def fail(path, workers, blocks):
        assert blocks == [
            (study.swing_replay.receiving_pair, range(63_000_000, 63_000_240))
        ]
        raise RuntimeError("simulation interrupted")

    monkeypatch.setattr(swing_study, "registration", register)
    monkeypatch.setattr(swing_study, "measure", fail)
    root = tmp_path / "comparison"
    study.freeze(root, tmp_path)
    with pytest.raises(FileExistsError):
        study.freeze(root, tmp_path)
    with pytest.raises(ValueError, match="changed after registration"):
        study.run(root, tmp_path / "other", 1)
    assert not (root / "pairs.jsonl").exists()
    with pytest.raises(RuntimeError, match="interrupted"):
        study.run(root, tmp_path, 1)
    with pytest.raises(FileExistsError):
        study.run(root, tmp_path, 1)
    assert not (root / "report.json").exists()
