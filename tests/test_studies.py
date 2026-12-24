"""The study kit, and every study in studies/ against its published page."""

from __future__ import annotations

import dataclasses
import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from courtside_dynamics.seed_ledger import LIMIT_RUNS
from courtside_dynamics.training.train import resolve_seed_plan
from studies import _kit as kit

STUDIES = [
    importlib.import_module(f"studies.{path.stem}")
    for path in sorted((kit.ROOT / "studies").glob("[!_]*.py"))
]


@pytest.fixture(params=STUDIES, ids=lambda module: module.STUDY.name)
def module(request):
    return request.param


def test_the_named_setup_is_still_the_same():
    """If this fails, the next study would start from something else.

    Raise the number in ``SETUP`` and ``SETUP_NAME``, and record why. A new
    option that is off changes the digest too. Then only the digest changes.
    """
    assert kit.setup_digest() == kit.SETUP_SHA256
    assert f"# {kit.SETUP_NAME} --" in kit.SETUP.read_text().splitlines()[0]


def test_the_page_shows_what_the_evidence_gives(module):
    study = module.STUDY
    assert module.__name__ == f"studies.{study.name}"
    assert study.page.is_file()
    if not study.evidence.exists():
        return  # planned or running
    evidence = json.loads(study.evidence.read_text())
    lines = module.report(kit.Results(study, evidence))
    text = study.page.read_text(encoding="utf-8")
    assert "INCOMPLETE" not in "\n".join(lines)
    shown = [line for line in lines if line.startswith("| ") or ": **" in line]
    assert shown and [line for line in shown if line not in text] == []


def test_scoring_and_training_never_share_a_seed(module):
    study = module.STUDY
    first, last = study.score_seeds
    used = set(range(first, last + 1))
    for number, seed in study.seeds.items():
        plan = resolve_seed_plan(kit.baseline(Path("train"), seed, study.scored[-1]))
        for _label, start, count in plan.allocations():
            seeds = set(range(start, start + count))
            assert not used & seeds, number
            used |= seeds


@pytest.fixture
def study(tmp_path, monkeypatch):
    monkeypatch.setattr("torch.get_num_threads", lambda: 1)
    return kit.Study(
        name="example",
        page=tmp_path / "example.md",
        evidence=tmp_path / "example.json",
        schema="example/1",
        arms={"a": kit.Arm(), "b": kit.Arm()},
        seeds={"1": 1, "2": 2},
        score_seeds=LIMIT_RUNS,
        scored=(8_192,),
    )


def _save(root, study, returns=lambda job: 1, sha=lambda job: "x", **changes):
    for job in study.jobs:
        row = {"returns": returns(job), "rally_returns": 0}
        row |= {role: [20, 20, 10, 5, 2] for role in kit.ROLES}
        score = {
            "schema": study.schema,
            "job": job,
            "git": {"sha": sha(job), "dirty": False},
            "scores": {"8192": {"seed_start": 1, "episodes": [row]}},
        }
        (root / job).mkdir(parents=True)
        (root / job / "score.json").write_text(json.dumps(score | changes))


@pytest.mark.parametrize(
    ("bad", "message"),
    [
        ({"sha": str}, "mixed or uncommitted"),
        ({"git": {"sha": "x", "dirty": True}}, "mixed or uncommitted"),
        ({"schema": "other/1"}, "is not"),
    ],
)
def test_mixed_uncommitted_or_foreign_jobs_are_refused(tmp_path, study, bad, message):
    _save(tmp_path / "runs", study, **bad)
    with pytest.raises(ValueError, match=message):
        kit.collect(study, tmp_path / "runs")


def test_run_refuses_before_it_writes_anything(tmp_path, monkeypatch, study):
    def refusal(dirty=False, new=b"", setup=kit.SETUP_SHA256, threads=1, **changes):
        monkeypatch.setattr(kit, "_git_dirty", lambda: dirty)
        monkeypatch.setattr(kit.subprocess, "check_output", lambda command: new)
        monkeypatch.setattr(kit, "setup_digest", lambda: setup)
        monkeypatch.setattr("torch.get_num_threads", lambda: threads)
        with pytest.raises(SystemExit) as error:
            kit.run(dataclasses.replace(study, **changes), tmp_path / "runs", "a-1")
        return str(error.value)

    command = f"python -m studies.example run {tmp_path / 'runs'} a-1"
    assert "OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 " in refusal(threads=2)
    assert refusal(threads=2).endswith(command)
    assert "commit the code" in refusal(dirty=True)
    assert "commit the code" in refusal(new=b"studies/example.py\n")
    assert "Raise its number" in refusal(setup="0")
    assert "seed ledger" in refusal(score_seeds=(0, 9))
    study.evidence.write_text("{}")
    assert "is published" in refusal()
    study.evidence.unlink()
    for scored in ((10_000,), (8_192, 983_040), (983_040, 491_520)):
        assert "no policy is saved" in refusal(scored=scored)
    longer = kit.Arm(lambda base: dataclasses.replace(base, total_timesteps=16_384))
    assert "no policy is saved" in refusal(arms={"a": longer})
    assert list(tmp_path.iterdir()) == []


def test_a_score_names_its_setup_protocol_and_threads(tmp_path, monkeypatch, study):
    monkeypatch.setattr(kit, "problem", lambda study: None)
    monkeypatch.setattr(kit, "score", lambda policy, seeds: {"episodes": []})
    kit.run(study, tmp_path, kit.SCRIPTED)
    saved = json.loads((tmp_path / kit.SCRIPTED / "score.json").read_text())
    assert (saved["setup"], saved["protocol"]) == (kit.SETUP_NAME, kit.PROTOCOL)
    assert saved["threads"] == 1
    with pytest.raises(SystemExit, match="already scored"):
        kit.run(study, tmp_path, kit.SCRIPTED)


def test_an_unfinished_job_is_not_scored(tmp_path, monkeypatch, study):
    monkeypatch.setattr(kit, "problem", lambda study: None)
    monkeypatch.setattr(kit, "train", lambda config: pytest.fail("trained again"))
    train = tmp_path / "a-1" / "train"
    train.mkdir(parents=True)
    for record in ({"status": "failed"}, {"status": "completed", "git": {"sha": "y"}}):
        (train / "run_record.json").write_text(json.dumps(record))
        with pytest.raises(SystemExit, match="Delete it"):
            kit.run(study, tmp_path, "a-1")


@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [
        ([1, 1, 1], [2, 2, 0], "B"),
        ([2, 2, 0], [1, 1, 1], "A"),
        # A tie counts for neither.
        ([0, 0, 1], [0, 0, 2], "NO CLEAR DIFFERENCE"),
        ([1, 1, 1], [2, 2], "INCOMPLETE"),
    ],
)
def test_the_pair_rule(first, second, expected):
    values = {"a": first, "b": second}
    seeds = dict.fromkeys("123")
    results = SimpleNamespace(
        study=SimpleNamespace(arms=values, seeds=seeds),
        complete=lambda: all(len(v) == len(seeds) for v in values.values()),
        values=lambda arm, key, step: values[arm],
    )
    assert kit.pair_rule(results, "returns", 8_192, 2) == expected


def _observation(bounces, command, speed, to_play=True):
    observation = np.zeros(48)
    observation[[33, 30, 29]] = bounces, 1.0, to_play
    observation[12] = speed
    observation[0] = command
    return observation


def test_what_a_policy_does_with_each_ball_it_must_play(monkeypatch):
    monkeypatch.setattr(
        kit.Watched, "command", lambda self, seen: np.array([seen[0], 0.0, 0.0])
    )
    policy = kit.Watched(
        SimpleNamespace(_model=SimpleNamespace(policy=None), _normalizer=None)
    )
    played = [
        policy(step)[0]
        for step in (
            _observation(0, -3.0, 9.0),  # before the bounce
            _observation(1, 0.5, 0.1),
            _observation(1, 1.5, 2.0),
            _observation(1, 1.0, 5.0, to_play=False),  # already hit
            _observation(1, -2.0, -0.4),  # the next ball, left alone
        )
    ]
    assert played == [-1.0, 0.5, 1.0, 1.0, -1.0]
    assert policy.balls() == [[2.0, 1.0], [-0.4, -2.0]]
    assert policy.balls() == []


def test_a_policy_keeps_its_balls_and_shots_in_the_evidence():
    row = {"returns": 1, "rally_returns": 0, "receiving": [2] * 5, "serving": [2] * 5}
    balls = {"balls": [[4.0, 1.5], [0.4, -2.0]], "shots": [[3.0, 5.0], [1.0, None]]}
    missed = {"balls": [[0.5, 0.0]], "shots": []}
    scored = {"seed_start": 1, "episodes": [row | balls, row | missed]}
    assert kit.pool(scored)["episodes"][0] == {
        "returns": 1.0,
        "rally_returns": 0.0,
        "receiving": [4] * 5,
        "serving": [4] * 5,
        "balls": 3,
        "swings": 2,
        "top_speed": [0.42, 0.5, 3.3],
        "command": [-1.6, 0.0, 1.2],
        "hit_speed": [1.2, 2.0, 2.8],
        "depth": [5.0, 5.0, 5.0],
    }
    scored = {"seed_start": 1, "episodes": [row | missed]}
    assert kit.pool(scored)["episodes"][0]["hit_speed"] is None
    # The scripted player's rows have neither.
    assert "balls" not in kit.pool({"episodes": [row]})["episodes"][0]


def test_returned_balls_are_counted_in_whole_shots():
    """1.17 returns a game over 100 games, 117 of them against serves, is none."""
    row = {"rally_returns": 0, "receiving": [300, 200, 150, 117, 0], "serving": [1] * 5}
    for returns, landed in ((1.17, 0.0), (1.18, 0.01)):
        scored = {"episodes": [row | {"returns": returns}], "pooled": 100}
        assert kit.rates(scored)["returned"] == landed
