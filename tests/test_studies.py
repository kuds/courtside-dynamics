"""The study kit, and every study in studies/ against its published page."""

from __future__ import annotations

import dataclasses
import functools
import importlib
import json
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from courtside_dynamics.envs import PaddleTennisEnv
from courtside_dynamics.experiments import records
from courtside_dynamics.seed_ledger import LIMIT_RUNS
from courtside_dynamics.training.algos import CheckpointPolicy
from courtside_dynamics.training.train import resolve_seed_plan
from studies import _kit as kit
from studies import limit_runs

STUDIES = [
    importlib.import_module(f"studies.{path.stem}")
    for path in sorted((kit.ROOT / "studies").glob("[!_]*.py"))
]


@pytest.fixture(params=STUDIES, ids=lambda module: module.STUDY.name)
def module(request):
    return request.param


def test_the_named_setup_is_still_the_same():
    """If this fails, the next study would start from something else.

    Raise the number in ``SETUP`` and ``SETUP_NAME``, and record why. The
    digest also changes when an option that is off arrives or leaves. Then
    only the digest changes.
    """
    assert kit.setup_digest() == kit.SETUP_SHA256
    assert f"# {kit.SETUP_NAME} --" in kit.SETUP.read_text().splitlines()[0]


def _evidence(study, jobs=None):
    """What ``collect`` returns, with invented scores for ``jobs``.

    In the first pair no policy ever plays a ball, which happens.
    """
    start, last = study.score_seeds
    found = {}
    for job in study.jobs if jobs is None else jobs:
        number = job.rpartition("-")[2]
        hits = 0 if number == next(iter(study.seeds)) else 1
        row = {role: [4, *[hits] * 4] for role in kit.ROLES}
        row |= {"returns": 2 * hits, "rally_returns": hits}
        if job != kit.SCRIPTED:
            row |= {"balls": [[4.0, 1.5]] * hits, "shots": [[3.0, 5.0]] * hits}
        episodes = [row] * (last - start + 1)
        score = kit.pool({"seed_start": start, "episodes": episodes})
        if job == kit.SCRIPTED:
            found[job] = {"scores": {"0": score}}
            continue
        steps = [str(step) for step in study.scored]
        found[job] = {
            "seed": study.seeds[number],
            "noise": dict.fromkeys(steps, 1.0) | {"first_at_floor": None},
            "updates": {"approx_kl": [0.1] * 3, "clip_fraction": [0.1] * 3},
            "wall_clock": {"total_seconds": 3600.0},
            "scores": dict.fromkeys(steps, score),
        }
    return {"schema": study.schema, "steps": study.scored[-1], "jobs": found}


def test_the_report_runs_before_there_are_real_scores(module):
    """Its rule may not change after the results, so it must work before them."""
    study = module.STUDY
    for done in range(len(study.jobs) + 1):
        evidence = _evidence(study, study.jobs[:done])
        text = "\n".join(module.report(kit.Results(study, evidence)))
        assert ("INCOMPLETE" in text) == (done < len(study.jobs))


def test_the_page_shows_what_the_evidence_gives(module):
    study = module.STUDY
    assert module.__name__ == f"studies.{study.name}"
    assert study.page.is_file()
    if not study.evidence.exists():
        return  # planned or running
    evidence = json.loads(study.evidence.read_text())
    report = "\n".join(module.report(kit.Results(study, evidence))).strip()
    assert "INCOMPLETE" not in report
    page = f"\n{study.page.read_text(encoding='utf-8')}\n\n"
    # The page may have text before a heading of the report, but not below it.
    for block in re.split(r"\n+(?=\*\*|#)", report):
        assert f"\n\n{block}\n\n" in page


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


def test_every_job_gets_its_own_arm_and_seed(study):
    fewer = kit.Arm(lambda base: dataclasses.replace(base, n_envs=4))
    study = dataclasses.replace(study, arms={"a": kit.Arm(), "a-2": fewer})
    configs = {job: study.config(job, Path("train")) for job in study.jobs}
    assert {job: (config.seed, config.n_envs) for job, config in configs.items()} == {
        "a-1": (1, 8),
        "a-2-1": (1, 4),
        "a-2": (2, 8),
        "a-2-2": (2, 4),
    }
    # Else "a-2-1" is also arm "a" with number "2-1".
    with pytest.raises(ValueError, match="hyphen"):
        dataclasses.replace(study, seeds={"2-1": 1})


def _save(root, study, sha=lambda job: "x", **changes):
    start, last = study.score_seeds
    for job in study.jobs:
        row = {"returns": 1, "rally_returns": 0}
        row |= {role: [20, 20, 10, 5, 2] for role in kit.ROLES}
        played = {"seed_start": start, "episodes": [row] * (last - start + 1)}
        score = {
            "schema": study.schema,
            "job": job,
            "seed": study.seeds[job[-1]],
            "git": {"sha": sha(job), "dirty": False},
            "scores": {"8192": played},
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


def test_evidence_is_saved_once_and_only_when_complete(
    tmp_path, monkeypatch, capsys, study
):
    def report(*arguments, table=lambda results: f"complete: {results.complete()}"):
        monkeypatch.setattr("sys.argv", ["", "report", *map(str, arguments)])
        try:
            kit.main(study, lambda results: [table(results)])
        except SystemExit:
            return capsys.readouterr().err
        return capsys.readouterr().out

    runs = tmp_path / "runs"
    _save(runs, study)
    last = (runs / "b-2" / "score.json").rename(tmp_path / "last")
    assert report(runs) == "complete: False\n"
    assert "not scored yet" in report(runs, "--write")
    last.rename(runs / "b-2" / "score.json")
    with pytest.raises(ZeroDivisionError):
        report(runs, "--write", table=lambda results: 1 / 0)
    assert not study.evidence.exists()
    assert report(runs, "--write") == report() == "complete: True\n"
    saved = study.evidence.read_bytes()
    assert json.loads(saved) == kit.collect(study, runs)
    assert "never replaced" in report(runs, "--write")
    assert study.evidence.read_bytes() == saved


@pytest.mark.parametrize(
    "damage",
    [
        lambda jobs: jobs.pop("a-2"),
        lambda jobs: jobs["a-2"].update(seed=3),
        lambda jobs: jobs["a-2"]["scores"].pop("8192"),
        lambda jobs: jobs["a-2"]["scores"]["8192"].update(seed_start=1),
        lambda jobs: jobs["a-2"]["scores"]["8192"].update(pooled=99),
        # The first December studies saved every episode.
        lambda jobs: jobs["a-2"]["scores"]["8192"].pop("pooled"),
    ],
)
def test_a_reused_run_must_be_the_other_half_of_a_pair(tmp_path, study, damage):
    published = json.loads(json.dumps(_evidence(study)))
    file = tmp_path / "published.json"
    arms = {"b": kit.Arm(source=(file, "a")), "new": kit.Arm()}
    study = dataclasses.replace(study, arms=arms)
    assert study.jobs == ("new-1", "new-2")
    own = _evidence(study)
    file.write_text(json.dumps(published))
    results = kit.Results(study, own)
    assert results.complete()
    assert results.runs["b"] == {n: published["jobs"][f"a-{n}"] for n in "12"}
    damage(published["jobs"])
    file.write_text(json.dumps(published))
    with pytest.raises(ValueError, match="published.json has no a-2 with"):
        kit.Results(study, own)
    file.write_text(json.dumps(published | {"steps": 16_384}))
    with pytest.raises(ValueError, match="published.json has no runs of 8192 steps"):
        kit.Results(study, own)


def test_run_refuses_before_it_writes_anything(tmp_path, monkeypatch, study):
    def refusal(dirty=False, new="", setup=kit.SETUP_SHA256, threads=1, **changes):
        def git(command):
            return new if new.partition("/")[0] in command else ""

        monkeypatch.setattr(kit, "train", lambda config: pytest.fail("trained"))
        monkeypatch.setattr(kit, "_git_dirty", lambda: dirty)
        monkeypatch.setattr(kit.subprocess, "check_output", git)
        monkeypatch.setattr(kit, "setup_digest", lambda: setup)
        monkeypatch.setattr("torch.get_num_threads", lambda: threads)
        with pytest.raises(SystemExit) as error:
            kit.run(dataclasses.replace(study, **changes), tmp_path / "runs", "a-1")
        return str(error.value)

    command = f"python -m studies.example run {tmp_path / 'runs'} a-1"
    assert "OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 " in refusal(threads=2)
    assert refusal(threads=2).endswith(command)
    assert "commit the code" in refusal(dirty=True)
    for new in ("src/new.py", "studies/example.py", "tools/new.py"):
        assert "commit the code" in refusal(new=new)
    assert "Raise its number" in refusal(setup="0")
    assert "seed ledger" in refusal(score_seeds=(0, 9))
    study.evidence.write_text("{}")
    assert f"is published. {study.page} says how" in refusal()
    study.evidence.unlink()
    # Its runs are longer, and have other training seeds.
    old = kit.Arm(source=(kit.DOCS / "paddle_limit_evidence.json", "constant"))
    assert "evidence.json has no runs of" in refusal(arms={"a": kit.Arm(), "old": old})
    for scored in ((10_000,), (8_192, 983_040), (983_040, 491_520)):
        assert "no policy is saved" in refusal(scored=scored)
    longer = kit.Arm(lambda base: dataclasses.replace(base, total_timesteps=16_384))
    assert "no policy is saved" in refusal(arms={"a": longer})
    falling = {"learning_rate": lambda left: 3e-4 * left}
    unnamed = kit.Arm(
        lambda base: dataclasses.replace(
            base, model_kwargs={**base.model_kwargs, **falling}
        )
    )
    assert "without a name" in refusal(arms={"a": unnamed})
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
        with pytest.raises(SystemExit, match="still running, .* delete it"):
            kit.run(study, tmp_path, "a-1")


class TrialEnv(PaddleTennisEnv):
    """An arm can also change the environment, as docs/paddle_plain_view.md did."""


def test_a_job_from_training_to_its_score(tmp_path, monkeypatch, study):
    """The real path, with 2 environments and 384 steps instead of 983,040."""
    baseline = kit.baseline

    def tiny(directory, seed, steps):
        base = baseline(directory, seed)
        return dataclasses.replace(
            base,
            total_timesteps=steps,
            n_envs=2,
            eval_freq=128,
            n_eval_episodes=1,
            eval_env_fn=functools.partial(base.eval_env_fn, episode_len=50),
            model_kwargs={**base.model_kwargs, "n_steps": 64, "batch_size": 64},
        )

    def slow(base):
        return dataclasses.replace(
            base,
            model_kwargs={**base.model_kwargs, "learning_rate": 1e-4},
            # train() sorts them, which must not look like another study's run.
            normalize_obs_excluded_indices=(*base.normalize_obs_excluded_indices, 5),
        )

    def trial(base):
        env = functools.partial(TrialEnv, **base.env_fn.keywords)
        evaluation = functools.partial(TrialEnv, **base.eval_env_fn.keywords)
        return dataclasses.replace(slow(base), env_fn=env, eval_env_fn=evaluation)

    trainer = importlib.import_module("courtside_dynamics.training.train")
    monkeypatch.setattr(trainer, "_git_dirty", lambda: False)
    monkeypatch.setattr(kit, "problem", lambda study: None)
    monkeypatch.setattr(kit, "validate_seed_range", lambda *args, **allow: None)
    monkeypatch.setattr(kit, "baseline", tiny)
    study = dataclasses.replace(
        study,
        arms={"a": kit.Arm(), "a-2": kit.Arm(trial)},
        scored=(128, 384),
        score_seeds=(70_000_000, 70_000_000),
    )
    job, runs = "a-2-1", tmp_path / "runs"
    folder = runs / job
    kit.run(study, runs, job)
    saved = json.loads((folder / "score.json").read_text())
    config = json.loads((folder / "train" / "config.json").read_text())
    assert saved["seed"] == config["seed_plan"]["trainer"] == 1
    assert config["train_config"]["model_kwargs"]["learning_rate"] == 1e-4
    snapshot = folder / "train" / "snapshots" / "snapshot_128_steps.zip"
    final = folder / "train" / "model" / "final_model.zip"
    assert saved["policies"] == {
        "128": records.sha256_file(snapshot),
        "384": records.sha256_file(final),
    }
    # What was scored is the final policy, which sees normalised observations.
    policy = CheckpointPolicy(records.resolve_checkpoint(final), TrialEnv, algo="PPO")
    assert saved["scores"]["384"] == kit.score(policy, study.score_seeds)
    for seen in np.random.default_rng(0).normal(size=(5, 48)):
        np.testing.assert_array_equal(kit.Watched(policy)(seen), policy(seen))

    # Scoring was killed. Only the study that trained this folder may go on.
    (folder / "score.json").unlink()
    monkeypatch.setattr(kit, "train", lambda config: pytest.fail("trained again"))
    monkeypatch.setattr(kit, "score", lambda policy, seeds, env: {"played": env.__name__})
    for other in (
        {"seeds": {"1": 3}},
        {"arms": {"a-2": kit.Arm()}},
        {"arms": {"a-2": kit.Arm(slow)}},
    ):
        with pytest.raises(SystemExit, match="other settings"):
            kit.run(dataclasses.replace(study, **other), runs, job)
    monkeypatch.chdir(tmp_path)
    kit.run(study, Path("runs"), job)
    again = json.loads((folder / "score.json").read_text())
    scores = dict.fromkeys(("128", "384"), {"played": "TrialEnv"})
    assert again == saved | {"scores": scores}

    (folder / "score.json").unlink()
    snapshot.write_bytes(snapshot.read_bytes()[:-1])
    with pytest.raises(ValueError, match="missing or damaged snapshots"):
        kit.run(study, runs, job)
    path = folder / "train" / records.RUN_RECORD_NAME
    record = json.loads(path.read_text())
    record["budget"]["trained_timesteps"] = 256
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="stopped before 384 steps"):
        kit.run(study, runs, job)
    assert not (folder / "score.json").exists()


def test_the_first_server_alternates_and_roles_are_not_swapped(monkeypatch):
    """The scripted player's first two episodes in docs/paddle_limit_runs.md."""
    monkeypatch.setattr(kit, "validate_seed_range", lambda *args, **allow: None)
    first = LIMIT_RUNS[0]
    assert kit.score(PaddleTennisEnv.scripted_player, (first, first + 1)) == {
        "seed_start": first,
        "episodes": [
            {"returns": 6, "rally_returns": 5, "receiving": [0] * 5, "serving": [1] * 5},
            {"returns": 6, "rally_returns": 5, "receiving": [1] * 5, "serving": [0] * 5},
        ],
    }


def test_each_count_has_its_own_meaning(monkeypatch):
    """Invented points, because the scripted player wins almost all of its own."""

    def point(serving, hits, crossed=False, landed=False, depth=None):
        shot = {"crossed": crossed, "landed_in": landed}
        shot |= {"paddle_forward_m_s": 3.0 + hits, "landing_x_m": depth}
        return SimpleNamespace(
            serve_side_is_policy=serving,
            policy_hits=hits,
            first_return=shot if hits else None,
            episode_end="timeout",
            episode_valid_return_count_a=9,
            episode_rally_returns_a=4,
        )

    points = [
        point(False, 0),
        point(False, 1),
        point(False, 1, True, depth=9.0),
        point(False, 1, True, True, depth=5.0),
        point(False, 2, True, True, depth=6.0),
        point(True, 0),
        point(True, 1, True, depth=8.0),
    ]
    monkeypatch.setattr(kit, "validate_seed_range", lambda *args, **allow: None)
    monkeypatch.setattr(kit, "run_episode", lambda *args, **server: (points, None))
    monkeypatch.setattr(kit, "CheckpointPolicy", SimpleNamespace)
    policy = SimpleNamespace(_model=SimpleNamespace(policy=None), _normalizer=None)
    assert kit.score(policy, (1, 1))["episodes"] == [
        {
            "returns": 9,
            "rally_returns": 4,
            "receiving": [5, 4, 3, 2, 1],
            "serving": [2, 1, 1, 0, 0],
            "balls": [],
            "shots": [[4.0, None], [4.0, 9.0], [4.0, 5.0], [5.0, 6.0]],
        }
    ]


def test_the_log_gives_the_real_noise_and_each_thirds_updates(tmp_path):
    (tmp_path / "metrics").mkdir()
    (tmp_path / "metrics" / "progress.csv").write_text(
        "time/total_timesteps,train/action_std,train/std,"
        "train/approx_kl,train/clip_fraction\n"
        "100,,,,\n200,0.9,9,0.1,0.2\n300,0.5,9,0.3,0.4\n400,0.2,9,0.5,0.6\n"
        "500,0.2,9,0.7,0.8\n"
    )
    config = SimpleNamespace(log_dir=tmp_path, action_noise_floor=0.2)
    assert kit.logged(config, (250, 300, 500)) == {
        "noise": {"250": 0.5, "300": 0.5, "500": 0.2, "first_at_floor": 400},
        "updates": {"approx_kl": [0.2, 0.5, 0.7], "clip_fraction": [0.3, 0.6, 0.8]},
    }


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


def test_the_falling_arm_lowers_the_learning_rate_and_nothing_else(tmp_path):
    study = limit_runs.STUDY
    constant, falling = (study.config(f"{arm}-3", tmp_path) for arm in study.arms)
    rate = falling.model_kwargs["learning_rate"]
    assert [rate(left) for left in (1.0, 0.5, 0.0)] == [3e-4, 1.5e-4, 0.0]
    recorded = [kit.settings(config)["train_config"] for config in (constant, falling)]
    rates = [config["model_kwargs"].pop("learning_rate") for config in recorded]
    assert rates[0] == 3e-4
    # The run record names the schedule.
    assert "LinearSchedule(start=0.0003, end=0.0" in json.dumps(rates[1])
    assert recorded[0] == recorded[1]


@pytest.mark.parametrize(
    ("shares", "expected"),
    [
        ([0.9] * 5, "INCOMPLETE"),
        ([0.10] * 5 + [0.0], "RELIABLE"),
        ([0.9] * 4 + [0.09, 0.09], "NOT RELIABLE"),
    ],
)
def test_the_bar_of_the_limit_runs(shares, expected):
    assert limit_runs.reliable(shares) == expected
