"""The runs with the forward limit differ as planned, and their rules hold."""

from __future__ import annotations

import dataclasses
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from courtside_dynamics.seed_ledger import (
    LIMIT_RUNS,
    ReservedSeedError,
    validate_seed_range,
)
from courtside_dynamics.training.artifacts import write_run_config
from courtside_dynamics.training.train import resolve_seed_plan
from tools import paddle_control_test as control
from tools import paddle_limit_runs as study
from tools import paddle_long_runs as long_runs


def _recorded(directory, cfg):
    write_run_config(cfg, str(directory))
    return json.loads((directory / "config.json").read_text())


def test_the_constant_arm_is_the_long_runs_on_this_task(tmp_path):
    recorded = []
    for name, cfg in (
        ("now", study.config("constant-1", tmp_path)),
        (
            "long",
            dataclasses.replace(long_runs.config("seed-1", tmp_path), seed=15_012_000),
        ),
    ):
        payload = _recorded(tmp_path / name, cfg)
        payload.pop("timestamp_utc")
        recorded.append(json.dumps(payload, sort_keys=True))
    assert recorded[0] == recorded[1]


def test_the_falling_arm_lowers_the_learning_rate_and_nothing_else(tmp_path):
    constant, falling = (study.config(f"{arm}-3", tmp_path / arm) for arm in study.ARMS)
    rate = falling.model_kwargs["learning_rate"]
    assert [rate(left) for left in (1.0, 0.5, 0.0)] == [3e-4, 1.5e-4, 0.0]
    assert constant.model_kwargs["learning_rate"] == 3e-4
    assert {**falling.model_kwargs, "learning_rate": 3e-4} == constant.model_kwargs
    assert falling.seed == constant.seed == 15_014_000
    # The run record names the schedule.
    recorded = _recorded(tmp_path / "falling", falling)
    assert "LinearSchedule(start=0.0003, end=0.0" in json.dumps(recorded)


def test_the_evaluation_seeds_are_reserved_and_separate(tmp_path):
    first, last = LIMIT_RUNS
    with pytest.raises(ReservedSeedError):
        validate_seed_range(first, 1)
    assert not set(study.SEEDS.values()) & set(control.SEEDS.values())
    used = set(range(first, last + 1))
    for number in study.SEEDS:
        plan = resolve_seed_plan(study.config(f"constant-{number}", tmp_path))
        for _label, start, count in plan.allocations():
            seeds = set(range(start, start + count))
            assert not used & seeds
            used |= seeds


@pytest.mark.parametrize(
    ("shares", "expected"),
    [
        ([0.9] * 5, "INCOMPLETE"),
        ([0.10] * 5 + [0.0], "RELIABLE"),
        ([0.9] * 4 + [0.09, 0.09], "NOT RELIABLE"),
    ],
)
def test_first_rule(shares, expected):
    assert study.reliable(shares) == expected


@pytest.mark.parametrize(
    ("constant", "falling", "expected"),
    [
        ([1, 1, 1, 1, 1, 1], [2, 2, 2, 2, 2, 0], "FALLING"),
        ([2, 2, 2, 2, 2, 0], [1, 1, 1, 1, 1, 1], "CONSTANT"),
        # A tie counts for neither.
        ([0, 0, 1, 1, 1, 1], [0, 0, 2, 2, 2, 2], "NO CLEAR DIFFERENCE"),
        ([1, 1, 1, 1, 1, 1], [2, 2, 2, 2, 0, 0], "NO CLEAR DIFFERENCE"),
        ([1, 1, 1, 1, 1, 1], [2, 2, 2, 2, 2], "INCOMPLETE"),
    ],
)
def test_second_rule(constant, falling, expected):
    assert study.better({"constant": constant, "falling": falling}) == expected


def _job(job, second, rallies, sha="a"):
    row = {
        "returns": 1,
        "rally_returns": rallies,
        "receiving": [20, 20, 10, 5, second],
        "serving": [20, 20, 10, 5, 0],
    }
    steps = [str(step) for step in study.SCORED]
    return {
        "schema": study.SCHEMA,
        "job": job,
        "git": {"sha": sha, "dirty": False},
        "noise": {**dict.fromkeys(steps, 0.25), "first_at_floor": 8192},
        "updates": {"approx_kl": [0.05, 0.1, 0.2], "clip_fraction": [0.4, 0.5, 0.6]},
        "scores": {s: {"seed_start": LIMIT_RUNS[0], "episodes": [row]} for s in steps},
    }


def _save(root, *rows):
    for row in rows:
        (root / row["job"]).mkdir()
        (root / row["job"] / "score.json").write_text(json.dumps(row))


def test_report_applies_both_rules(tmp_path):
    *first, last = study.JOBS
    rallies = {"constant": 1, "falling": 2}
    _save(tmp_path, *(_job(job, 2, rallies[job.split("-")[0]]) for job in first))
    assert "**INCOMPLETE**" in study.report(study.collect(tmp_path))
    _save(tmp_path, _job(last, 1, 0))
    text = study.report(json.loads(json.dumps(study.collect(tmp_path))))
    assert "| constant | 6 of 6 | **RELIABLE** | 1.00 |" in text
    assert "| falling | 5 of 6 | **RELIABLE** | 1.67 |" in text
    assert "More rally returns, by the pair rule: **FALLING**" in text
    assert text.count("| 0.05 / 0.10 / 0.20 |") == len(study.JOBS)


def test_jobs_from_two_revisions_are_refused(tmp_path):
    _save(tmp_path, _job("constant-1", 1, 0), _job("falling-1", 1, 0, sha="b"))
    with pytest.raises(ValueError, match="mixed"):
        study.collect(tmp_path)


def test_updates_are_averaged_over_each_third(tmp_path):
    (tmp_path / "metrics").mkdir()
    (tmp_path / "metrics" / "progress.csv").write_text(
        "train/approx_kl,train/clip_fraction\n,\n"
        + "".join(f"{k},{k * 2}\n" for k in (1, 3, 4, 6, 5, 9))
    )
    assert study.updates(tmp_path) == {
        "approx_kl": [2.0, 5.0, 7.0],
        "clip_fraction": [4.0, 10.0, 14.0],
    }


def test_the_tool_keeps_the_pinned_cpu_numerics():
    """A tool that loads torch before the package would lose them."""
    check = (
        "import tools.paddle_limit_runs\n"
        "from courtside_dynamics.numerics import cpu_numerics_problem\n"
        "raise SystemExit(cpu_numerics_problem())"
    )
    env = {key: value for key, value in os.environ.items() if key != "MKL_CBWR"}
    root = Path(__file__).resolve().parents[1]
    done = subprocess.run(
        [sys.executable, "-c", check], cwd=root, env=env, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr


def test_run_refuses_uncommitted_code_before_training(tmp_path, monkeypatch):
    monkeypatch.setattr(study, "_git_dirty", lambda: True)
    with pytest.raises(SystemExit, match="commit the code"):
        study.run(tmp_path, "constant-1")
    assert list(tmp_path.iterdir()) == []


def test_the_setup_is_the_long_runs():
    assert study.STEPS == long_runs.STEPS == 3_006_464
    assert (study.BAR, study.ENOUGH, study.PAIRS) == (0.10, 5, 5)
    assert Path(study.__file__).with_name("paddle_long_runs.py").is_file()


def test_the_published_results_match_their_evidence(capsys):
    docs = Path(__file__).resolve().parents[1] / "docs"
    study.main(["report", "--read", str(docs / "paddle_limit_evidence.json")])
    printed = capsys.readouterr().out
    assert "INCOMPLETE" not in printed
    page = (docs / "paddle_limit_runs.md").read_text(encoding="utf-8")
    rows = [line for line in printed.splitlines() if line.startswith("| ")]
    # Two tables per arm, the second with the scripted player, then the rules.
    assert len(rows) == 2 * (1 + 6 + 1 + 7) + 3
    assert [row for row in rows if row not in page] == []
    # The page gives the verdict in its own words around the same line.
    assert printed.splitlines()[-1] in page
