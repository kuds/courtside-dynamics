"""Recount Phase 5E from the observed points without inference or physics."""

import json
import sys
from pathlib import Path
from shutil import copytree

import pytest

from courtside_dynamics.experiments import paddle_swing as study
from courtside_dynamics.experiments import records

EVIDENCE = Path(__file__).resolve().parents[1] / "docs/paddle_swing_evidence"


def test_reproduce_published_swing_report(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["paddle_swing", "recount", str(EVIDENCE)])
    study.main()
    report = json.loads(capsys.readouterr().out)
    paired = report["isolated"]
    for section in ("isolated", "continuous"):
        data = report[section]
        assert set(data["arms"]) == set(study.ARMS)
        for gain, changes in data["differences"].items():
            for role in ("receiving", "serving"):
                original = data["arms"]["100"][role]
                scaled = data["arms"][gain][role]
                for metric, estimate in changes[role].items():
                    assert estimate["difference"] == (
                        scaled[metric]["count"] / scaled["points"]
                        - original[metric]["count"] / original["points"]
                    )
                if section == "isolated":
                    assert original["points"] == scaled["points"]
                    transitions = paired["matched"][gain][role]
                    assert (
                        transitions["retained"] + transitions["lost"]
                        == original["k1"]["count"]
                    )
                    assert (
                        transitions["retained"] + transitions["gained"]
                        == scaled["k1"]["count"]
                    )
                    long = transitions["original_long"]
                    assert sum(long["outcomes"].values()) == long["count"]


def test_bad_replay_index_or_duration_is_rejected():
    data = records.read_json_object(EVIDENCE / "trials.json")
    ep = next(e for e in data["isolated"] if e["branches"])
    branch = ep["branches"][0]
    ep["branches"].append(branch)
    with pytest.raises(ValueError, match="index"):
        study._expand(ep)
    ep["branches"].pop()
    branch["variants"]["50"]["changed_steps"] = 0
    with pytest.raises(ValueError, match="duration"):
        study._expand(ep)
    del branch["variants"]["50"]
    with pytest.raises(ValueError, match="treatment set"):
        study._expand(ep)


@pytest.mark.parametrize("file", ["trials", "plan", "report"])
def test_reject_altered_evidence(tmp_path, file):
    root = copytree(EVIDENCE, tmp_path / "study")
    path = root / f"{file}.json"
    data = records.read_json_object(path)
    if file == "trials":
        data["continuous"][0]["50"]["points"].pop()
    elif file == "plan":
        data["registration"]["design"]["travel_fractions"]["50"] = 1
    else:
        data["isolated"]["arms"]["50"]["receiving"]["landed_in"]["count"] += 1
    records.write_json_atomic(path, data)
    with pytest.raises(ValueError, match="changed|disagrees"):
        study.recount(root)


def test_registration_checks_identity_before_inference(tmp_path, monkeypatch):
    with pytest.raises(FileNotFoundError):
        study.freeze(tmp_path / "new", tmp_path / "missing")
    assert not (tmp_path / "new").exists()
    monkeypatch.setattr(study, "_registration", lambda _: {"design": study.design()})
    target = tmp_path / "new"
    study.freeze(target, tmp_path)
    with pytest.raises(FileExistsError):
        study.freeze(target, tmp_path)
    (target / "trials.json").write_text("prior attempt")
    with pytest.raises(FileExistsError):
        study.run(target, tmp_path, 1)
    assert (target / "trials.json").read_text() == "prior attempt"
