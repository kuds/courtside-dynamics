"""The long runs repeat the earlier setup, and their stated rule is applied."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from courtside_dynamics.seed_ledger import (
    LONG_RUNS,
    ReservedSeedError,
    validate_seed_range,
)
from courtside_dynamics.training.artifacts import write_run_config
from courtside_dynamics.training.train import resolve_seed_plan
from tests._helpers import reopen_paddle_ground2
from tools import paddle_long_runs as study
from tools import paddle_reach_comparison as reach
from tools import paddle_shot_comparison as shot


def _job(job: str, second: int, sha: str = "a") -> dict:
    """Every point hit and ``second`` of 20 receiving points hit twice."""
    row = {
        "returns": 1,
        "rally_returns": 0,
        "receiving": [20, 20, 10, 5, second],
        "serving": [20, 20, 10, 5, 0],
    }
    steps = [str(step) for step in study.SCORED]
    return {
        "schema": study.SCHEMA,
        "job": job,
        "git": {"sha": sha, "dirty": False},
        "noise": {**dict.fromkeys(steps, 0.25), "first_at_floor": 8192},
        "scores": {s: {"seed_start": LONG_RUNS[0], "episodes": [row]} for s in steps},
    }


def _save(root, *rows):
    for row in rows:
        (root / row["job"]).mkdir()
        (root / row["job"] / "score.json").write_text(json.dumps(row))


@pytest.mark.parametrize(
    ("job", "earlier"),
    [
        ("seed-1", lambda d: reach.config("tuned-approach-1", d)),
        ("seed-3", lambda d: reach.config("tuned-approach-3", d)),
        ("seed-4", lambda d: shot.config("control-1", d)),
        ("seed-6", lambda d: shot.config("control-3", d)),
    ],
)
def test_only_the_budget_and_the_floor_differ_from_the_earlier_run(
    tmp_path, job, earlier
):
    recorded = []
    for name, cfg in (
        ("long", study.config(job, tmp_path / "long")),
        ("earlier", earlier(tmp_path / "earlier")),
    ):
        (tmp_path / name).mkdir()
        write_run_config(cfg, str(tmp_path / name))
        payload = json.loads((tmp_path / name / "config.json").read_text())
        payload.pop("timestamp_utc")
        # Follows from the budget: how many evaluations fit in it.
        payload.pop("resolved_training", None)
        payload["train_config"].pop("log_dir")
        changed = [
            payload["train_config"].pop(key)
            for key in ("total_timesteps", "action_noise_floor")
        ]
        recorded.append((changed, json.dumps(payload, sort_keys=True)))
    (long, rest), (before, rest_before) = recorded
    assert long == [3_006_464, 0.2]
    assert before[0] == study.EARLIER and before[1] in (None, 0.0)
    assert rest == rest_before


def test_the_evaluation_seeds_are_reserved_and_separate(tmp_path):
    first, last = LONG_RUNS
    with pytest.raises(ReservedSeedError):
        validate_seed_range(first, 1)
    used = set(range(first, last + 1))
    for job in study.JOBS:
        for _label, start, count in resolve_seed_plan(
            study.config(job, tmp_path)
        ).allocations():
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
def test_verdict(shares, expected):
    assert study.verdict(shares) == expected


def test_noise_reads_each_scored_step(tmp_path):
    (tmp_path / "metrics").mkdir()
    first, second, last = study.SCORED
    (tmp_path / "metrics" / "progress.csv").write_text(
        "time/total_timesteps,train/action_std\n"
        f"8192,\n{first},0.9\n{first},\n{second},0.2\n{last},0.21\n{last},0.2\n"
    )
    assert study.noise(tmp_path) == {
        str(first): 0.9,
        str(second): 0.2,
        str(last): 0.2,
        "first_at_floor": second,
    }


def test_report_counts_the_seeds_that_reach_the_bar(tmp_path):
    _save(tmp_path, *(_job(name, 2) for name in study.JOBS[:5]))
    partial = study.report(study.collect(tmp_path))
    assert "**INCOMPLETE**: 5 of 5 scored seeds" in partial
    _save(tmp_path, _job("seed-6", 1))
    text = study.report(study.collect(tmp_path))
    assert "**RELIABLE**: 5 of 6 scored seeds" in text
    row = "| 1 | 10.0% | 0.0% | 25.0% | 50.0% | 100.0% | 1.00 | 0.00 | 0.25 |"
    assert text.count(row) == len(study.SCORED)
    assert "- seed-6: noise floor first reached at 8,192 steps" in text


def test_collect_refuses_mixed_revisions(tmp_path):
    _save(tmp_path, _job("seed-1", 1), _job("seed-2", 1, sha="b"))
    with pytest.raises(ValueError, match="mixed or uncommitted"):
        study.collect(tmp_path)


def test_run_refuses_uncommitted_code_before_training(tmp_path, monkeypatch):
    reopen_paddle_ground2(monkeypatch)
    monkeypatch.setattr(study, "_git_dirty", lambda: True)
    with pytest.raises(SystemExit, match="commit the code"):
        study.run(tmp_path, "seed-1")
    assert not list(tmp_path.iterdir())


def test_the_known_scores_in_the_plan_match_the_earlier_evidence():
    docs = Path(__file__).resolve().parents[1] / "docs"
    page = (docs / "paddle_long_runs.md").read_text(encoding="utf-8")
    earlier = [
        json.loads((docs / name).read_text())["jobs"][job]["scores"][str(study.EARLIER)]
        for name, arm in (
            ("paddle_reach_evidence.json", "tuned-approach"),
            ("paddle_shot_evidence.json", "control"),
        )
        for job in (f"{arm}-{pair}" for pair in "123")
    ]
    for number, scored in enumerate(earlier, start=1):
        role = reach.rates(scored)
        assert (
            f"| {number} | {role['receiving_k2']:.1%} | {role['serving_k2']:.1%} | "
            f"{shot.shares(scored)['landed']:.1%} |"
        ) in page


def test_the_published_results_match_their_evidence(capsys):
    docs = Path(__file__).resolve().parents[1] / "docs"
    evidence = docs / "paddle_long_evidence.json"
    study.main(["report", "--read", str(evidence)])
    printed = capsys.readouterr().out
    page = (docs / "paddle_long_runs.md").read_text(encoding="utf-8")
    final = printed.split(f"**{study.STEPS:,} steps**")[1]
    rows = [line for line in final.splitlines() if line.startswith("| ")]
    assert len(rows) == 1 + len(study.JOBS) + 1
    assert all(row in page for row in rows)

    jobs = json.loads(evidence.read_text())["jobs"]
    assert set(jobs) == {study.SCRIPTED, *study.JOBS}
    steps = [str(step) for step in study.SCORED]
    second = [
        [reach.rates(jobs[job]["scores"][step])["receiving_k2"] for step in steps]
        for job in study.JOBS
    ]
    for number, shares in enumerate(second, start=1):
        assert f"| {number} | {' | '.join(f'{s:.1%}' for s in shares)} |" in page
    by_step = list(zip(*second, strict=True))
    means = " | ".join(f"{sum(shares) / len(shares):.1%}" for shares in by_step)
    assert f"| Mean | {means} |" in page
    counts = [sum(s >= study.BAR for s in shares) for shares in by_step]
    assert f"| **Seeds at 10% or more** | {' | '.join(map(str, counts))} |" in page
    assert study.verdict(list(by_step[-1])) == "NOT RELIABLE"
    for step in (steps[0], steps[-1]):
        rallies = [
            reach.rates(jobs[job]["scores"][step])["rally_returns"]
            for job in study.JOBS
        ]
        assert f"{sum(rallies) / len(rallies):.2f}" == "0.05"
    words = " ".join(page.split())  # the prose may wrap anywhere
    assert "Rally returns averaged 0.05 per episode both times" in words
    reached = [jobs[job]["noise"]["first_at_floor"] for job in study.JOBS]
    assert f"between {min(reached):,} and {max(reached):,} steps" in words
