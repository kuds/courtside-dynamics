"""The late fall changes only the learning rate, only after 1M, and its rule holds."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pytest

from courtside_dynamics.envs import PaddleTennisEnv
from courtside_dynamics.envs._paddle_plain_view import PlainViewEnv
from courtside_dynamics.training.schedules import HoldThenFall
from tools import paddle_late_fall as study
from tools import paddle_limit_runs as limit
from tools import paddle_plain_view as plain


def _rate(schedule, step):
    # As SB3 computes the share that is left, before each update.
    return schedule(1.0 - float(step) / float(study.STEPS))


@pytest.mark.parametrize(
    ("view", "env"), [("flags", PaddleTennisEnv), ("plain", PlainViewEnv)]
)
def test_only_the_learning_rate_differs_from_the_twin(tmp_path, view, env):
    late = study.config(f"{view}-3", tmp_path)
    twin = {
        "flags": lambda: limit.config("constant-3", tmp_path),
        "plain": lambda: plain.config("plain-3", tmp_path),
    }[view]()
    assert late.env_fn.func is late.eval_env_fn.func is env
    for name in ("env_fn", "eval_env_fn"):
        ours, theirs = getattr(late, name), getattr(twin, name)
        assert (ours.func, ours.args, ours.keywords) == (
            theirs.func,
            theirs.args,
            theirs.keywords,
        )
    assert late.model_kwargs.pop("learning_rate").rate == 3e-4
    assert twin.model_kwargs.pop("learning_rate") == 3e-4
    skip = {"env_fn", "eval_env_fn"}
    assert {k: v for k, v in vars(late).items() if k not in skip} == {
        k: v for k, v in vars(twin).items() if k not in skip
    }


def test_the_rate_is_the_twins_until_one_million_steps(tmp_path):
    schedule = study.config("flags-1", tmp_path).model_kwargs["learning_rate"]
    rollout = 8 * 1_024
    held = [_rate(schedule, step) for step in range(rollout, study.HOLD + 1, rollout)]
    assert len(held) == 120
    # Not nearly: the runs must be the same up to there.
    assert set(held) == {3e-4}
    falling = [
        _rate(schedule, step) for step in range(study.HOLD, study.STEPS + 1, rollout)
    ]
    assert (np.diff(falling) < 0).all()
    middle = (study.HOLD + study.STEPS) / 2
    assert _rate(schedule, middle) == pytest.approx(1.5e-4)
    assert falling[-1] == 0.0


def test_the_schedule_can_be_saved_and_says_what_it_is():
    schedule = pickle.loads(pickle.dumps(HoldThenFall(3e-4, 0.25)))
    assert repr(schedule) == "HoldThenFall(rate=0.0003, hold=0.25)"
    for hold in (-0.1, 1.0, float("nan")):
        with pytest.raises(ValueError, match="hold"):
            HoldThenFall(3e-4, hold)


@pytest.mark.parametrize(
    ("constant", "late", "expected"),
    [
        ([1, 1, 1, 1, 1, 1], [2, 2, 2, 2, 2, 0], "LATE"),
        ([2, 2, 2, 2, 2, 0], [1, 1, 1, 1, 1, 1], "CONSTANT"),
        # A tie counts for neither.
        ([0, 0, 1, 1, 1, 1], [0, 0, 2, 2, 2, 2], "NO CLEAR DIFFERENCE"),
        ([1, 1, 1, 1, 1, 1], [2, 2, 2, 2, 2], "INCOMPLETE"),
    ],
)
def test_the_rule(constant, late, expected):
    assert study.better({"constant": constant, "late": late}) == expected


@pytest.mark.parametrize(
    ("start", "end", "expected"),
    [
        ([1, 1, 1, 1, 1, 1], [2, 2, 2, 2, 2, 0], "YES (5 of 6 seeds)"),
        # A tie is no gain.
        ([1, 1, 1, 1, 1, 0], [2, 2, 2, 2, 1, 0], "NO (4 of 6 seeds)"),
        ([1, 1, 1, 1, 1], [2, 2, 2, 2, 2], "INCOMPLETE"),
    ],
)
def test_the_rule_for_one_arm(start, end, expected):
    assert study.gains(start, end) == expected


def _job(job, landed, schema="twin"):
    """Policies that land 9 shots per episode, except the last one."""
    steps = [str(step) for step in study.SCORED]
    row = {
        "rally_returns": 0,
        "receiving": [20, 20, 10, 1, 2],
        "serving": [20, 20, 10, 4, 0],
    }
    scores = {s: {"seed_start": 1, "episodes": [row | {"returns": 9}]} for s in steps}
    scores[steps[-1]] = {"seed_start": 1, "episodes": [row | {"returns": landed}]}
    return {
        "schema": schema,
        "job": job,
        "git": {"sha": "a", "dirty": False},
        "noise": {**dict.fromkeys(steps, 0.25), "first_at_floor": None},
        "updates": {"approx_kl": [0.05, 0.1, 0.2], "clip_fraction": [0.4] * 3},
        "scores": scores,
    }


@pytest.mark.parametrize(("view", "name"), [("flags", "constant"), ("plain", "plain")])
def test_the_report_compares_the_final_policies(tmp_path, capsys, view, name):
    twins = {"jobs": {f"{name}-{n}": _job(f"{name}-{n}", 2) for n in limit.SEEDS}}
    (tmp_path / "twins.json").write_text(json.dumps(twins))
    root = tmp_path / "jobs"
    for number in limit.SEEDS:
        row = _job(f"{view}-{number}", 1 if number == "6" else 5, study.SCHEMA)
        (root / row["job"]).mkdir(parents=True)
        (root / row["job"] / "score.json").write_text(json.dumps(row))
    arguments = ["report", str(root), "--twins", str(tmp_path / "twins.json")]
    study.main([*arguments, "--write", str(tmp_path / "evidence.json")])
    text = capsys.readouterr().out
    assert "| constant, 3M | 2.00 | 1.00 | 0.00 | 10.0% |" in text
    assert "| late, 1M | 9.00 | 8.00 | 0.00 | 10.0% |" in text
    assert "| late, 3M | 4.33 | 3.33 | 0.00 | 10.0% |" in text
    assert "More shots landed at 3M, by the rule: **LATE**" in text
    # Every policy lands 9 at 1M, more than at the end.
    assert "constant gains after 1M, by the rule: **NO (0 of 6 seeds)**" in text
    assert "late gains after 1M, by the rule: **NO (0 of 6 seeds)**" in text
    arguments[1:2] = ["--read", str(tmp_path / "evidence.json")]
    study.main(arguments)
    assert capsys.readouterr().out == text


def test_there_is_no_verdict_if_the_arms_part_too_early():
    twins, late = (
        {"jobs": {f"{name}-{n}": _job(f"{name}-{n}", landed) for n in limit.SEEDS}}
        for name, landed in (("constant", 2), ("flags", 5))
    )
    assert "**LATE**" in study.report(late, twins, "flags")
    late["jobs"]["flags-4"]["scores"][str(study.HOLD)]["episodes"][0]["serving"][3] += 1
    text = study.report(late, twins, "flags")
    assert text.count("**NONE, seeds 4 differ at 1M**") == 3


def test_the_runs_of_two_views_are_not_mixed(tmp_path):
    for job in ("flags-1", "plain-1"):
        (tmp_path / job).mkdir()
        (tmp_path / job / "score.json").write_text(
            json.dumps(_job(job, 1, study.SCHEMA))
        )
    with pytest.raises(SystemExit):
        study.main(["report", str(tmp_path)])


def test_the_published_results_match_their_evidence(capsys):
    docs = Path(__file__).resolve().parents[1] / "docs"
    study.main(["report", "--read", str(docs / "paddle_late_evidence.json")])
    printed = capsys.readouterr().out
    assert "INCOMPLETE" not in printed
    page = (docs / "paddle_late_fall.md").read_text(encoding="utf-8")
    # Six runs per arm, both arms at three steps, and the three verdicts.
    rows = [line for line in printed.splitlines() if line.startswith("| ")]
    assert len(rows) == 2 * (1 + 6) + 1 + 6
    verdicts = [line for line in printed.splitlines() if "by the rule" in line]
    assert len(verdicts) == 3
    assert [line for line in rows + verdicts if line not in page] == []
