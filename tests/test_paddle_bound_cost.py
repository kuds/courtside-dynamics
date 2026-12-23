"""The command-limit test's arms differ only in the cost, and its rule holds."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from courtside_dynamics.envs._paddle_court import scripted_ground_opponent
from courtside_dynamics.envs.paddle_tennis import PaddleTennisEnv
from courtside_dynamics.seed_ledger import (
    BOUND_COST,
    ReservedSeedError,
    validate_seed_range,
)
from courtside_dynamics.training.algos import CheckpointPolicy
from courtside_dynamics.training.artifacts import write_run_config
from courtside_dynamics.training.paddle_diagnosis import run_episode
from courtside_dynamics.training.train import resolve_seed_plan
from tests._helpers import reopen_paddle_ground2
from tools import paddle_bound_cost as study
from tools import paddle_long_runs as long_runs

#: Hits by forward paddle speed: none below 0.5 m/s, all 10 of them at 2-8 m/s.
SPEEDS = [[0, 0], [0, 0], [10, 4], [0, 0]]


def _scored(landed: int) -> dict:
    """20 points each way, ``landed`` first shots in of 10 hit when receiving."""
    row = {
        "returns": 1,
        "rally_returns": 0,
        "receiving": [10, 5, landed, landed, 1],
        "serving": [10, 5, 2, 1, 0],
        "speeds": SPEEDS,
        "commands": [-3.0, -1.0, -2.0, -2.0, -2.0],
        "outside": [750, 150, 0],
        "steps": 1500,
    }
    return {"seed_start": BOUND_COST[0], "episodes": [row, row]}


def _job(job: str, landed: int, sha: str = "a", source: str = "x") -> dict:
    result = {
        "schema": study.SCHEMA,
        "job": job,
        "git": {"sha": sha, "dirty": False},
        "source": [f"{source}{job[1]}", "n"],
    }
    if job in study.STARTS:
        return result | {"scores": {"start": _scored(landed)}}
    scores = {name: _scored(landed) for name in study.POLICIES}
    scores["half"] = _scored(0)
    return result | {"noise": 0.2, "cost": 1.5, "early_kl": 4.61, "scores": scores}


def _save(root, *rows):
    for row in rows:
        (root / row["job"]).mkdir()
        (root / row["job"] / "score.json").write_text(json.dumps(row))


def _recorded(tmp_path, cfg) -> dict:
    folder = Path(cfg.log_dir)
    folder.mkdir()
    write_run_config(cfg, str(folder))
    payload = json.loads((folder / "config.json").read_text())
    payload.pop("timestamp_utc")
    payload["train_config"].pop("log_dir")
    return payload


def test_a_job_is_the_long_run_continued_with_the_cost(tmp_path):
    assert len(set(study.JOBS)) == 24
    long = _recorded(tmp_path, long_runs.config("seed-4", tmp_path / "long"))
    runs = [
        _recorded(
            tmp_path, study.config(f"s4-w{weight}-2", tmp_path / weight, tmp_path)
        )
        for weight in study.WEIGHTS
    ]
    costs = [run["train_config"].pop("action_bound_cost") for run in runs]
    assert costs == [float(weight) for weight in study.WEIGHTS]
    assert costs[0] == 0.0 and costs == sorted(costs)
    first = json.dumps(runs[0], sort_keys=True)
    assert all(json.dumps(run, sort_keys=True) == first for run in runs)

    before, after = long["train_config"], runs[0]["train_config"]
    assert after["warm_start"]["source_run_dir"] == str(tmp_path / "seed-4" / "train")
    assert after["warm_start"]["snapshot_step"] == 983_040
    changed = {key for key in after if after[key] != before.get(key)}
    assert changed == {
        "warm_start",
        "seed",
        "total_timesteps",
        "action_bound_ramp_steps",
    }
    assert after["action_bound_ramp_steps"] == 131_072
    assert after["seed"] == study.SEEDS["2"]


def test_the_evaluation_seeds_are_reserved_and_separate(tmp_path):
    first, last = BOUND_COST
    with pytest.raises(ReservedSeedError):
        validate_seed_range(first, 1)
    used = set(range(first, last + 1))
    for pair in study.SEEDS:
        cfg = study.config(f"s3-w0-{pair}", tmp_path, tmp_path)
        for _label, start, count in resolve_seed_plan(cfg).allocations():
            seeds = set(range(start, start + count))
            assert not used & seeds
            used |= seeds


def _policy(bias=0.0):
    """An untrained policy with statistics, as ``CheckpointPolicy`` holds it."""
    env = VecNormalize(DummyVecEnv([PaddleTennisEnv]), norm_reward=False)
    env.obs_rms.mean = env.obs_rms.mean + 0.5
    env.training = False
    model = PPO("MlpPolicy", env, n_steps=8, batch_size=8, device="cpu", seed=1)
    with torch.no_grad():
        model.policy.action_net.bias[0] = bias
    policy = CheckpointPolicy.__new__(CheckpointPolicy)
    policy._model, policy._normalizer = model, env
    return policy


def test_a_watched_policy_plays_exactly_as_the_checkpoint_does():
    policy = _policy(bias=-1.1)
    watched = study.Watched(policy)
    states = np.random.default_rng(0).normal(size=(200, 48))
    raw = np.array([watched.raw(state) for state in states])
    for state in states:
        np.testing.assert_array_equal(watched(state), policy(state))
    past = (np.abs(raw) > 1.1).sum(axis=0).tolist()
    assert 0 < past[0] < 200
    assert watched._outside.tolist() == past


def test_an_episode_row_reads_each_received_first_hit(monkeypatch):
    """The scripted player stands in, with its full commands doubled."""
    watched, seen = study.Watched(_policy()), []

    def raw(observation):
        action = np.asarray(scripted_ground_opponent(observation))
        return np.where(np.abs(action) >= 1.0, 2.0 * action, action)

    def play(observation):
        seen.append(observation.copy())
        return watched(observation)

    monkeypatch.setattr(watched, "raw", raw)
    env = PaddleTennisEnv(points_per_episode=None)
    try:
        points, _ = run_episode(env, play, 70_800_000, first_server="b")
    finally:
        env.close()
    received = [p for p in points if not p.serve_side_is_policy and p.policy_hits]
    assert received
    row = watched.read(points)
    assert row["steps"] == len(seen) == 1500
    assert row["outside"][0] > 0
    assert row["outside"] == (np.abs([raw(o) for o in seen]) > 1.1).sum(axis=0).tolist()
    assert watched._outside.tolist() == [0, 0, 0]  # the next episode starts afresh
    for point in received:  # exactly what the policy saw at that step
        assert sum(np.array_equal(point.first_hit_observation, o) for o in seen) == 1
    assert row["commands"] == [
        round(float(raw(p.first_hit_observation)[0]), 2) for p in received
    ]
    edges = [(-np.inf, 0.5), (0.5, 2.0), (2.0, 8.0), (8.0, np.inf)]
    shots = [p.first_return for p in received]
    inside = [
        [s["landed_in"] for s in shots if low <= s["paddle_forward_m_s"] < high]
        for low, high in edges
    ]
    assert row["speeds"] == [[len(group), sum(group)] for group in inside]


def test_pooling_keeps_every_share():
    first, second = _scored(3), _scored(1)
    second["episodes"][0]["returns"] = 5
    scored = {"seed_start": 1, "episodes": first["episodes"] + second["episodes"]}
    pooled = study.pool(scored)
    assert pooled["pooled"] == 4 and len(pooled["episodes"]) == 1
    assert study.reach.rates(pooled) == study.reach.rates(scored)
    assert study.shot.shares(pooled) == study.shot.shares(scored)
    assert pooled["episodes"][0]["command"] == -2.0
    assert pooled["episodes"][0]["speeds"][2] == [40, 16]


def test_logged_reads_the_ramp_and_the_end(tmp_path):
    (tmp_path / "metrics").mkdir()
    rows = ["train/approx_kl,train/action_std,train/action_bound_cost", ",,"]
    rows += [f"{kl},0.9,9" for kl in (1.0, *[0.5] * 14, 3.0)] + ["50,0.2,1.5", ",,"]
    (tmp_path / "metrics" / "progress.csv").write_text("\n".join(rows) + "\n")
    assert study.logged(tmp_path) == {"early_kl": 3.0, "noise": 0.2, "cost": 1.5}


@pytest.mark.parametrize(
    ("arms", "expected"),
    [
        # Unstuck runs of seeds 3 and 4 per weight, without the cost first.
        ([(0, 1), (0, 3), (2, 2), (3, 3)], "WORKS AT 0.03"),
        ([(0, 0), (2, 2), (0, 0), (0, 0)], "WORKS AT 0.01"),
        ([(0, 2), (2, 2), (1, 3), (2, 2)], "DOES NOT WORK"),
        ([(0, 0), (0, 3), (1, 3), (1, 3)], "DOES NOT WORK"),
    ],
)
def test_verdict(arms, expected):
    landed = {
        weight: {
            source: [0.20] * reached + [0.19] * (3 - reached)
            for source, reached in zip(study.SOURCES, pair, strict=True)
        }
        for weight, pair in zip(study.WEIGHTS, arms, strict=True)
    }
    assert study.verdict(landed) == expected
    landed["0"]["3"].pop()
    assert study.verdict(landed) == "INCOMPLETE"


def test_report_counts_the_runs_that_reach_the_bar(tmp_path):
    rows = [_job(j, 4 if "-w0.03-" in j else 1) for j in study.JOBS]
    rows[0]["scores"]["before"] = _scored(2)
    _save(tmp_path, *(_job(job, 0) for job in study.STARTS), *rows[:-1])
    assert "**INCOMPLETE**" in study.report(study.collect(tmp_path))
    _save(tmp_path, rows[-1])
    evidence = json.loads(json.dumps(study.collect(tmp_path)))
    text = study.report(evidence)
    assert "**WORKS AT 0.03** (runs at 20% or more)" in text
    assert "| 0.03 | 3 of 3 | 3 of 3 |\n| 0.1 | 0 of 3 | 0 of 3 |" in text
    assert (
        "| start |  |  | 0.0% | 50.0% | 10.0% | 10.0% | 50.0% | 0.00 |\n"
        "| 0, 1 | 0.0% | 20.0% | 10.0% (borderline) | 50.0% | 10.0% | 10.0% "
        "| 50.0% | 0.00 |"
    ) in text
    hits = "0 of 0 | 0 of 0 | 8 of 20 | 0 of 0 | -2.00 | 50% / 10% / 0%"
    assert f"| start | {hits} |  |  |  |" in text
    assert f"| 0.03, 1 | {hits} | 1.50 | 0.20 | 4.6 |" in text


def test_collect_refuses_mixed_revisions_and_mixed_starting_policies(tmp_path):
    _save(tmp_path, _job("s3-start", 1), _job("s3-w0-1", 1, source="other"))
    with pytest.raises(ValueError, match="start from different policies"):
        study.collect(tmp_path)
    _save(tmp_path, _job("s4-start", 1, sha="b"))
    with pytest.raises(ValueError, match="mixed or uncommitted"):
        study.collect(tmp_path)


def test_the_tool_keeps_the_pinned_cpu_numerics():
    """A tool that loads torch before the package would lose them."""
    check = (
        "import tools.paddle_bound_cost\n"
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
    reopen_paddle_ground2(monkeypatch)
    monkeypatch.setattr(study, "_git_dirty", lambda: True)
    with pytest.raises(SystemExit, match="commit the code"):
        study.run(tmp_path, "s3-start", tmp_path)
    assert not list(tmp_path.iterdir())


def test_the_known_scores_in_the_plan_match_the_long_runs():
    docs = Path(__file__).resolve().parents[1] / "docs"
    page = (docs / "paddle_bound_cost.md").read_text(encoding="utf-8")
    jobs = json.loads((docs / "paddle_long_evidence.json").read_text())["jobs"]
    for number in "123456":
        shares = [
            study.reach.rates(jobs[f"seed-{number}"]["scores"][str(step)])
            for step in (study.START, study.START + study.STEPS)
        ]
        label = f"**{number}**" if number in study.SOURCES else number
        early, later = (f"{row['receiving_landed']:.1%}" for row in shares)
        assert f"| {label} | {early} | {later} |" in page


def test_the_published_results_match_their_evidence(capsys):
    docs = Path(__file__).resolve().parents[1] / "docs"
    evidence = docs / "paddle_bound_evidence.json"
    study.main(["report", "--read", str(evidence)])
    printed = capsys.readouterr().out
    page = (docs / "paddle_bound_cost.md").read_text(encoding="utf-8")
    assert "**DOES NOT WORK**" in printed
    jobs = json.loads(evidence.read_text())["jobs"]
    assert set(jobs) == {*study.STARTS, *study.JOBS}
    # The per-run tables, without the last one, which the page words itself.
    rows = [line for line in printed.splitlines() if line.startswith("| ")]
    rows = rows[: -1 - len(study.WEIGHTS)]
    assert len(rows) == 4 * (1 + 1 + len(study.WEIGHTS) * len(study.SEEDS))
    assert [row for row in rows if row not in page] == []

    for weight in study.WEIGHTS:
        cells = []
        for source in study.SOURCES:
            shares = [
                study.reach.rates(
                    jobs[f"s{source}-w{weight}-{pair}"]["scores"]["final"]
                )["receiving_landed"]
                for pair in study.SEEDS
            ]
            passed = sum(share >= study.BAR for share in shares)
            cells.append((f"{passed} of 3", ", ".join(f"{s:.1%}" for s in shares)))
        finals = [
            jobs[job]["scores"]["final"]["episodes"][0]
            for job in study.JOBS
            if job.split("-")[1] == f"w{weight}"
        ]
        assert len(finals) == 6
        speeds = np.sum([row["speeds"] for row in finals], axis=0)
        hits = " | ".join(f"{landed} of {n}" for n, landed in speeds)
        assert f"| {weight} | {hits} |" in page
        row = " | ".join(cell for column in zip(*cells, strict=True) for cell in column)
        assert f"| {weight} | {row} |" in page.replace("**3 of 3**", "3 of 3")

    # Each seed's tables stand under its own heading.
    for source, other in ("3", "#### Seed 4"), ("4", "### Noticed"):
        part = page.split(f"#### Seed {source}\n")[1].split(other)[0]
        titled = printed.split(f"**Seed {source}, outcome**")[1].split("**Seed 4, o")[0]
        assert all(
            row in part
            for row in titled.split("| Weight | Seed")[0].splitlines()
            if row.startswith("| ")
        )
