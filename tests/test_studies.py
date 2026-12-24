"""The study kit, and every study in studies/ against its published page."""

from __future__ import annotations

import dataclasses
import functools
import importlib
import json
import re
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

from courtside_dynamics.envs import PaddleTennisEnv
from courtside_dynamics.experiments import records
from courtside_dynamics.seed_ledger import LIMIT_RUNS
from courtside_dynamics.training import WarmStartConfig
from courtside_dynamics.training.algos import CheckpointPolicy
from courtside_dynamics.training.train import resolve_seed_plan
from studies import _copy, limit_runs
from studies import _kit as kit
from tests._helpers import shrink_studies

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
        name, _, number = job.rpartition("-")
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
        arm, steps = study.arms[name], [str(step) for step in study.steps(name)]
        names = ("approx_kl", "clip_fraction", "explained_variance", "reward")
        found[job] = {
            "seed": study.seed(job),
            "wall_clock": {"total_seconds": 3600.0},
            "scores": dict.fromkeys(steps, score),
        }
        if arm.make:
            forms = {form: {"sha256": f"{job} {form}"} for form in arm.forms}
            found[job]["forms"] = forms
            continue
        found[job] |= {
            "noise": dict.fromkeys(steps, 1.0) | {"first_at_floor": None},
            "updates": dict.fromkeys(names, [0.1] * 3),
        }
        if begin := study.config(job, Path("train")).warm_start:
            source, form = Path(begin.source_run_dir).parts
            found[job]["start"] = f"{source}-{number} {form}"
    return {"schema": study.schema, "steps": study.scored[-1], "jobs": found}


def test_the_report_runs_before_there_are_real_scores(module):
    """Its rule may not change after the results, so it must work before them."""
    study = module.STUDY
    complete = _evidence(study)
    for done in range(len(study.jobs) + 1):
        jobs = {job: complete["jobs"][job] for job in study.jobs[:done]}
        text = "\n".join(module.report(kit.Results(study, complete | {"jobs": jobs})))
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
    # The arms of a pair share their seeds.
    jobs = {study.seed(job): job for job in study.jobs if job != kit.SCRIPTED}
    for job in jobs.values():
        plan = resolve_seed_plan(study.config(job, Path("train")))
        for _label, start, count in plan.allocations():
            seeds = set(range(start, start + count))
            assert not used & seeds, job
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
    assert "nothing is published yet" in report()
    assert f"there is no folder {runs}" in report(runs)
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
    shrink_studies(monkeypatch)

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

    study = dataclasses.replace(
        study,
        arms={"a": kit.Arm(), "a-2": kit.Arm(trial)},
        scored=(128, 256, 384),
        score_seeds=(70_000_000, 70_000_000),
    )
    job, runs = "a-2-1", tmp_path / "runs"
    folder = runs / job
    kit.run(study, runs, job)
    saved = json.loads((folder / "score.json").read_text())
    config = json.loads((folder / "train" / "config.json").read_text())
    assert saved["seed"] == config["seed_plan"]["trainer"] == 1
    assert config["train_config"]["model_kwargs"]["learning_rate"] == 1e-4
    early, snapshot = (
        folder / "train" / "snapshots" / f"snapshot_{step}_steps.zip" for step in (128, 256)
    )
    final = folder / "train" / "model" / "final_model.zip"
    assert saved["policies"] == {
        "128": records.sha256_file(early),
        "256": records.sha256_file(snapshot),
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
    scores = dict.fromkeys(("128", "256", "384"), {"played": "TrialEnv"})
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


def _from_copy(base):
    start = WarmStartConfig("copy/plain", reset_log_std=True)
    return dataclasses.replace(_copy.plain(base), warm_start=start)


COPYING = kit.Arm(
    _copy.copying,
    make=_copy.make,
    forms={"held": kit.same, "plain": _copy.plain},
    shift=10,
)


def test_an_arm_starts_only_from_the_copy_that_was_scored(tmp_path, monkeypatch, study):
    shrink_studies(monkeypatch)
    study = dataclasses.replace(
        study,
        arms={"copy": COPYING, "a": kit.Arm(_from_copy)},
        scored=(128,),
        score_seeds=(70_000_000, 70_000_000),
    )
    runs = tmp_path / "runs"
    with pytest.raises(SystemExit, match="Run copy-1 first"):
        kit.run(study, runs, "a-1")
    assert not runs.exists()

    kit.run(study, runs, "copy-1")
    score, plain = runs / "copy-1" / "score.json", runs / "copy-1" / "plain"
    copied = json.loads(score.read_text())
    assert copied["seed"] == 11
    assert list(copied["scores"]) == list(copied["policies"]) == ["0"]
    pins = {
        name: records.sha256_file(plain / folder / name)
        for folder, name in (
            ("snapshots", "snapshot_128_steps.zip"),
            ("snapshots", "snapshot_vecnormalize_128_steps.pkl"),
            ("", "config.json"),
        )
    }
    assert copied["forms"]["plain"] == {"step": 128, "sha256": pins}

    # Scoring was killed. The same copy is scored again.
    score.unlink()
    failing = dataclasses.replace(COPYING, make=lambda forms: pytest.fail("made again"))
    kit.run(dataclasses.replace(study, arms={"copy": failing}), runs, "copy-1")
    assert json.loads(score.read_text()) == copied
    # Copying was killed, or another study made this folder.
    score.unlink()
    plain.rename(tmp_path / "plain")
    with pytest.raises(SystemExit, match="unfinished .* delete it"):
        kit.run(study, runs, "copy-1")
    (tmp_path / "plain").rename(plain)
    with pytest.raises(SystemExit, match="other settings"):
        kit.run(dataclasses.replace(study, seeds={"1": 2}), runs, "copy-1")
    for change in ({"schema": "other/1"}, {"git": {"sha": "y", "dirty": False}}):
        score.write_text(json.dumps(copied | change))
        # "Run copy-1 first" would only say that it is already scored.
        with pytest.raises(SystemExit, match="another study or commit, .* that commit out"):
            kit.run(study, runs, "a-1")
    score.write_text(json.dumps(copied))

    # A damaged or an altered copy, even with a manifest that fits it.
    for name in pins:
        (path,) = plain.rglob(name)
        whole = path.read_bytes()
        manifest = plain / records.SYNC_MANIFEST_NAME
        sealed = manifest.read_bytes()
        path.write_bytes(whole + b" ")
        with pytest.raises(ValueError, match="sha256"):
            kit.run(study, runs, "a-1")
        run_id = json.loads((plain / records.RUN_RECORD_NAME).read_text())["run_id"]
        records.write_sync_manifest(plain, run_id=run_id)
        with pytest.raises(ValueError, match="sha256"):
            kit.run(study, runs, "a-1")
        path.write_bytes(whole)
        manifest.write_bytes(sealed)
    assert not (runs / "a-1").exists()

    kit.run(study, runs, "a-1")
    saved = json.loads((runs / "a-1" / "score.json").read_text())
    assert saved["start"] == pins
    config = json.loads((runs / "a-1" / "train" / "config.json").read_text())
    begun = config["initialization"]
    assert Path(begun["source_run_dir"]) == plain
    assert {n: a["sha256"] for n, a in begun["source_artifacts"].items()} == pins

    # Scoring was killed, and DIR got another name.
    (runs / "a-1" / "score.json").unlink()
    runs = runs.rename(tmp_path / "moved")
    monkeypatch.setattr(kit, "train", lambda config: pytest.fail("trained again"))
    kit.run(study, runs, "a-1")
    assert json.loads((runs / "a-1" / "score.json").read_text()) == saved

    # The copy was made again after the run had started from it.
    kit.Results(study, kit.collect(study, runs))
    copied["forms"]["plain"]["sha256"]["config.json"] = "0" * 64
    (runs / "copy-1" / "score.json").write_text(json.dumps(copied))
    with pytest.raises(ValueError, match="a-1 did not start from a scored policy"):
        kit.Results(study, kit.collect(study, runs))


def test_every_arm_takes_the_copy_of_its_own_pair(tmp_path, study):
    study = dataclasses.replace(study, arms={"copy": COPYING, "a": kit.Arm(_from_copy)})
    here = {"sha": "x", "dirty": False}
    for number in study.seeds:
        forms = {"plain": {"step": 128, "sha256": {"config.json": number * 64}}}
        made = {"schema": study.schema, "job": f"copy-{number}", "git": here, "forms": forms}
        folder = tmp_path / f"copy-{number}"
        folder.mkdir()
        (folder / "score.json").write_text(json.dumps(made))
    for number in study.seeds:
        job = f"a-{number}"
        config = kit.started(study, tmp_path, job, study.config(job, tmp_path), here)
        assert config.warm_start.source_run_dir == tmp_path / f"copy-{number}" / "plain"
        pins = config.warm_start.expected_artifact_sha256
        assert pins == {"config.json": number * 64}


def test_a_copy_learns_the_scripted_player(tmp_path, monkeypatch):
    """Small, but large enough that a wrong target or raw inputs fail."""
    shrink_studies(monkeypatch)
    monkeypatch.setattr(_copy, "STEPS", 400)
    monkeypatch.setattr(_copy, "PASSES", 30)
    config = _copy.copying(kit.baseline(tmp_path / "copy", 97_540_000, 128))
    _copy.make({"copy": config})
    steps = config.total_timesteps
    path = tmp_path / "copy" / "snapshots" / f"snapshot_{steps}_steps.zip"
    copy = CheckpointPolicy(records.resolve_checkpoint(path), PaddleTennisEnv, algo="PPO")
    errors = []
    with config.env_fn() as env:
        seen, _ = env.reset(seed=97_550_000)
        for _ in range(300):
            wanted = np.clip(env.scripted_player(seen), -1.0, 1.0)
            errors.append(np.abs(copy(seen) - wanted).mean())
            seen, *_ = env.step(wanted)
    assert np.mean(errors) < 0.15


def test_the_same_seed_gives_the_same_copy_in_both_forms(tmp_path, monkeypatch):
    shrink_studies(monkeypatch)

    def make(name, seed):
        base = _copy.copying(kit.baseline(tmp_path / name, seed, 128))
        forms = {
            form: dataclasses.replace(change(base), log_dir=str(tmp_path / name / form))
            for form, change in COPYING.forms.items()
        }
        _copy.make(forms)
        found = {}
        for form in forms:
            folder = tmp_path / name / form
            assert records.verify_run_dir(folder, strict=True).complete
            config = json.loads((folder / "config.json").read_text())
            record = json.loads((folder / records.RUN_RECORD_NAME).read_text())
            assert "imitation" in record["stop_reason"]
            assert "without PPO" in config["made"]["by"]
            assert record["budget"]["n_updates"] == 0
            path = folder / "snapshots" / "snapshot_128_steps.zip"
            policy = CheckpointPolicy(
                records.resolve_checkpoint(path), PaddleTennisEnv, algo="PPO"
            )
            found[form] = policy, config["made"]["weights_sha256"]
        return found

    first, again, other = make("first", 1), make("again", 1), make("other", 2)
    for form in first:
        assert first[form][1] == again[form][1] != other[form][1]
    held, plain = (first[form][0] for form in ("held", "plain"))
    for seen in np.random.default_rng(0).normal(size=(5, 48)):
        assert np.array_equal(held(seen), plain(seen))
    weights = [policy._model.policy.state_dict() for policy in (held, plain)]
    assert [tuple(w.pop("log_std").shape) for w in weights] == [(256, 3), (3,)]
    for name, value in weights[0].items():
        assert value.equal(weights[1][name]), name

    # Imitation trains the actor only. PPO starts with its own new value network.
    base = kit.baseline(tmp_path / "new", 1, 128)
    env = make_vec_env(base.env_fn, n_envs=base.n_envs)
    new = PPO(base.policy, env, seed=base.seed, **base.model_kwargs).policy.state_dict()
    env.close()
    unchanged = {name for name, value in weights[0].items() if value.equal(new[name])}
    assert unchanged == {name for name in weights[0] if "value" in name}

    # The network takes over part of the play, which changes what it learns from.
    monkeypatch.setattr(_copy, "SHARE", 1.0)
    assert make("watching", 1)["held"][1] != first["held"][1]


def test_an_average_over_checkpoints_is_exact(study):
    def scored(shots, landed, points):
        row = {"rally_returns": shots / 50, "receiving": [points, 9, 9, landed, 0]}
        return {"episodes": [row], "pooled": 50}

    results = object.__new__(kit.Results)
    results.runs = {"a": {"7": {"scores": {"1": scored(7, 1, 10), "2": scored(8, 5, 11)}}}}
    assert results.average("a", "rally_returns", (1, 2)) == {"7": Fraction(15, 100)}
    assert results.average("a", "rally_returns", (2,)) == {"7": Fraction(8, 50)}
    assert results.average("a", "receiving_landed", (1, 2)) == {"7": Fraction(6, 21)}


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
        "time/total_timesteps,train/action_std,train/std,train/approx_kl,"
        "train/clip_fraction,train/explained_variance,rollout/ep_rew_mean\n"
        "100,,,,,,\n200,0.9,9,0.1,0.2,0.6,1\n"
        # An evaluation splits a rollout's row in two.
        "300,0.5,9,0.3,0.4,0.7,\n300,,,,,,2\n400,0.2,9,0.5,0.6,0.8,3\n"
        "500,0.20001,9,0.7,0.8,0.9,4\n"
    )
    config = SimpleNamespace(log_dir=tmp_path, action_noise_floor=0.2)
    assert kit.logged(config, (250, 300, 500)) == {
        "noise": {"250": 0.5, "300": 0.5, "500": 0.20001, "first_at_floor": 400},
        "updates": {
            "approx_kl": [0.2, 0.5, 0.7],
            "clip_fraction": [0.3, 0.6, 0.8],
            "explained_variance": [0.65, 0.8, 0.9],
            "reward": [1.5, 3.0, 4.0],
        },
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
