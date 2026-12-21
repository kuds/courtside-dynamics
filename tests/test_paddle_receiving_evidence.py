"""Replay the published receiving-only comparison from its point records."""

import json
import sys
from pathlib import Path
from shutil import copytree

import pytest

from courtside_dynamics.experiments import paddle_receiving as study
from courtside_dynamics.experiments import records

EVIDENCE = Path(__file__).resolve().parents[1] / "docs/paddle_receiving_evidence"


def test_reproduce_published_receiving_report(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["paddle_receiving", "recount", str(EVIDENCE)])
    study.main()
    report = json.loads(capsys.readouterr().out)
    assert report["opening_serve_pairs"] == 120
    assert report["plan_sha256"] == (
        "189d2fb324ec6680c3464438764558fb00020bd721d890b9479f5d0fff2c9024"
    )
    assert report["pairs_sha256"] == (
        "4fa6136c3ba9d8b3cf9a85db1c8be19d81c25de7b62cadd9b0d35349db8f1684"
    )
    for role, metrics in report["differences"].items():
        before = report["arms"]["original"][role]
        after = report["arms"]["receiving"][role]
        assert before["changed_steps"] == 0
        assert (after["changed_steps"] > 0) == (role == "receiving")
        for name, effect in metrics.items():
            assert effect["valid_draws"] == 10_000
            assert effect["difference"] == (
                after[name]["count"] / after["points"]
                - before[name]["count"] / before["points"]
            )


@pytest.mark.parametrize(
    ("file", "message"),
    [
        ("plan.json", "plan or comparison"),
        ("pairs.jsonl", "pairs changed"),
        ("report.json", "report disagrees"),
    ],
)
def test_reject_altered_evidence(tmp_path, file, message):
    root = copytree(EVIDENCE, tmp_path / "study")
    path = root / file
    if file == "pairs.jsonl":
        with path.open("a", encoding="utf-8") as stream:
            stream.write("{}\n")
    else:
        data = records.read_json_object(path)
        if file == "plan.json":
            data["registration"]["design"]["travel_fraction"] = 1
        else:
            data["differences"]["receiving"]["landed_in"]["ci95"] = [0, 0]
        records.write_json_atomic(path, data)
    with pytest.raises(ValueError, match=message):
        study.recount(root)


def test_exploratory_first_receiving_opportunity():
    """Only the first B serve in each pair shares the same approach by design."""
    transitions = []
    for line in (EVIDENCE / "pairs.jsonl").read_text(encoding="utf-8").splitlines():
        pair = json.loads(line)
        before, after = (
            next(p for p in pair[name]["points"] if p["server"] == "B")
            for name in ("original", "receiving")
        )
        a, b = before["first_return"], after["first_return"]
        assert not before["partial"] and not after["partial"]
        assert a["bounce_gap_xy_m"] == b["bounce_gap_xy_m"]
        if a["landed_in"]:
            assert after["double_hit_a"] and not b["landed_in"]
        if b["landed_in"]:
            assert not a["legal_hit"] or a["landing_x_m"] > 6.5
        transitions.append((a["outcome"], b["outcome"]))
    assert len(transitions) == 240
    assert transitions.count(("in", "terminal")) == 7
    assert transitions.count(("out", "in")) == 12
    assert transitions.count(("no_hit", "in")) == 9
