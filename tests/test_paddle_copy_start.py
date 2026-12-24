"""The study of PPO from a copy: its arms, its rule, and one small whole run."""

from __future__ import annotations

import dataclasses
import json
import pickle
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from studies import _kit as kit
from studies import copy_start as study
from tests._helpers import shrink_studies
from tests.test_studies import _evidence


def _changes(first, second):
    """The settings that differ between the pair-1 runs of two arms."""

    def flat(arm):
        config = kit.baseline(Path("train"), study.STUDY.seeds["1"], kit.FIRST)
        if arm != "base":
            config = study.STUDY.config(f"{arm}-1", Path("train"))
        found = kit.settings(config)["train_config"]
        model = found.pop("model_kwargs")
        return found | model | (found["warm_start"] or {})

    one, two = flat(first), flat(second)
    names = {k for k in one | two if one.get(k) != two.get(k)}
    return {k: (one.get(k), two.get(k)) for k in names - {"warm_start"}}


def test_each_arm_changes_one_thing():
    start = ("source_run_dir", "reset_log_std", "freeze_normalizer")
    held, fresh = _changes("base", "held"), _changes("held", "fresh")
    assert held.pop("eval_freq") == (491_520, 122_880)
    assert held["source_run_dir"] == (None, "copy/held")
    assert held["reset_log_std"] == (None, True)
    # The two forms of the copy are the same policy.
    assert fresh == {
        "use_sde": (True, False),
        "source_run_dir": ("copy/held", "copy/plain"),
    }
    assert _changes("fresh", "frozen") == {"freeze_normalizer": (False, True)}
    scratch = _changes("scratch", "fresh")
    assert {k: scratch[k] for k in start} == {
        "source_run_dir": (None, "copy/plain"),
        "reset_log_std": (None, True),
        "freeze_normalizer": (None, False),
    }
    options = {field.name for field in dataclasses.fields(study.WarmStartConfig)}
    assert set(scratch) <= options and set(held) <= options


def test_the_grid_and_the_seeds():
    assert study.SCORED == tuple(122_880 * n for n in range(1, 9))
    assert study.SCORED[-study.LAST :] == (614_400, 737_280, 860_160, 983_040)
    seeds = {job: study.STUDY.seed(job) for job in study.STUDY.jobs[1:]}
    for n in range(1, 9):
        assert seeds.pop(f"copy-{n}") == 15_040_000 + 1_000 * n
        for arm in (*study.STARTED, "scratch"):
            assert seeds.pop(f"{arm}-{n}") == 15_030_000 + 1_000 * n
    assert not seeds


FOUR, HALF_BELOW, LESS = Fraction(4), Fraction(7, 2), Fraction(7, 2) - Fraction(1, 200)
FLOOR, LOW = Fraction(5, 2), Fraction(5, 2) - Fraction(1, 50)


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        # Exactly 0.5 below still counts as kept, and one bad pair is allowed.
        ({"fresh": [HALF_BELOW] * 7 + [0]}, {"fresh": "KEEPS", "adopt": "FRESH"}),
        # One rally return less in 200 episodes does not.
        (
            {"fresh": [HALF_BELOW] * 6 + [LESS] * 2},
            {"fresh": "DOES NOT KEEP", "adopt": "NOTHING"},
        ),
        ({"fresh": [5] * 6 + [0] * 2}, {"fresh": "DOES NOT KEEP", "adopt": "NOTHING"}),
        ({"frozen": [HALF_BELOW] * 7 + [0]}, {"frozen": "KEEPS", "adopt": "FROZEN"}),
        # Both keep. Frozen must be above fresh in seven pairs. A tie is not above.
        ({"fresh": [4] * 8, "frozen": [5] * 7 + [4]}, {"adopt": "FROZEN"}),
        ({"fresh": [4] * 8, "frozen": [5] * 6 + [4] * 2}, {"adopt": "FRESH"}),
        ({"fresh": [4] * 8, "frozen": [4] * 8}, {"adopt": "FRESH"}),
        # Fresh keeps and frozen does not, though it is above fresh.
        (
            {"fresh": [HALF_BELOW] * 7 + [0], "frozen": [HALF_BELOW] * 6 + [1] * 2},
            {"fresh": "KEEPS", "frozen": "DOES NOT KEEP", "adopt": "FRESH"},
        ),
        # The parent is judged too, but it is not a change to adopt.
        ({"held": [4] * 8}, {"held": "KEEPS", "adopt": "NOTHING"}),
        ({"fresh": [5] * 7 + [4]}, {"fresh improves": "IMPROVES"}),
        ({"fresh": [5] * 6 + [4] * 2}, {"fresh improves": "not shown"}),
        # A copy that hardly rallies has no skill to keep. It is the one bad pair.
        (
            {"copy": [HALF_BELOW] * 7 + [LOW], "fresh": [3] * 8},
            {"fresh": "KEEPS", "adopt": "FRESH"},
        ),
        (
            {"copy": [LOW] * 7 + [FOUR]},
            {"held": "DOES NOT KEEP", "fresh": "DOES NOT KEEP", "adopt": "NOTHING"},
        ),
        ({"copy": [FLOOR] * 8, "fresh": [2] * 8}, {"fresh": "KEEPS"}),
        ({"copy": [FLOOR] * 6 + [LOW] * 2, "fresh": [4] * 8}, {"fresh": "DOES NOT KEEP"}),
        # Frozen is adopted because fresh just misses. That is no comparison.
        (
            {"fresh": [5] * 6 + [3] * 2, "frozen": [HALF_BELOW] * 7 + [1]},
            {"adopt": "FROZEN", "scaling": "NOT SHOWN TO HELP", "noise": "HELPS"},
        ),
        # Nothing keeps the skill, but the noise switch saves most of it.
        (
            {"fresh": [4] * 6 + [3] * 2, "frozen": [4] * 6 + [3] * 2},
            {"adopt": "NOTHING", "scaling": "NOT SHOWN TO HELP", "noise": "HELPS"},
        ),
        ({"held": [1] * 8, "fresh": [2] * 6 + [1] * 2}, {"noise": "NOT SHOWN TO HELP"}),
        ({"frozen": [1] * 7 + [0]}, {"scaling": "HELPS", "adopt": "NOTHING"}),
        ({"fresh": [1] * 7 + [0]}, {"copy": "HELPS"}),
        ({"fresh": [1] * 6 + [0] * 2}, {"copy": "NOT SHOWN TO HELP"}),
        ({"fresh": [1] * 8, "scratch": [2] * 8}, {"copy": "NOT SHOWN TO HELP"}),
    ],
)
def test_the_rule(changes, expected):
    measures = {"copy": [FOUR] * 8} | dict.fromkeys(
        ("held", "fresh", "frozen", "scratch"), [Fraction(0)] * 8
    )
    found = study.decide(measures | changes)
    assert {key: found[key] for key in expected} == expected


@pytest.mark.parametrize("missing", ["scripted", "copy-8", "scratch-3", "fresh-8"])
def test_one_missing_job_means_no_verdict(missing):
    jobs = [job for job in study.STUDY.jobs if job != missing]
    if missing == "copy-8":  # no run can have started from it
        jobs = [job for job in jobs if job[-2:] != "-8"]
    results = kit.Results(study.STUDY, _evidence(study.STUDY, jobs))
    text = "\n".join(study.report(results))
    assert text.count("INCOMPLETE") == 10
    for verdict in ("KEEP", "FRESH", "FROZEN", "NOTHING", "HELP", "IMPROVES"):
        assert verdict not in text


def test_a_measure_is_the_average_of_the_last_four_checkpoints():
    evidence = _evidence(study.STUDY)
    for step, rallies in zip(study.SCORED, (9, 9, 9, 9, 1, 2, 3, 5), strict=True):
        scored = evidence["jobs"]["fresh-2"]["scores"]
        row = scored[str(step)]["episodes"][0] | {"rally_returns": rallies}
        scored[str(step)] = scored[str(step)] | {"episodes": [row]}
    evidence["jobs"]["fresh-2"]["updates"]["reward"] = [1.0, 3.0, 2.0]
    text = "\n".join(study.report(kit.Results(study.STUDY, evidence)))
    # The pair's copy makes 1, and all other runs equal theirs.
    assert "| 2 | 1.00 | 1.00 | 2.75 | 1.00 | 1.00 |" in text
    row = " | ".join(f"{x:.2f}" for x in (9, 9, 9, 9, 1, 2, 3, 5, 1))
    assert f"| 2 | {row} |" in text
    # 1.75 more in one of eight pairs. Its training reward rose too.
    assert "| fresh | 0 of 8 | **DOES NOT KEEP** | 1 of 8 | not shown | +0.22 | 1 of 8 |" in text
    assert "| held | 0 of 8 | **DOES NOT KEEP** | 0 of 8 | not shown | +0.00 | 0 of 8 |" in text
    for compared, above, change in (
        ("`fresh` over `held`", 1, "+0.22"),
        ("`frozen` over `fresh`", 0, "-0.22"),
        ("`fresh` over `scratch`", 1, "+0.22"),
    ):
        assert f"| {compared} | {above} of 8 | **NOT SHOWN TO HELP** | {change} |" in text


def test_a_whole_pair_from_the_copy_to_the_report(tmp_path, monkeypatch):
    """Every kind of job, with tiny sizes and scratch seeds."""
    shrink_studies(monkeypatch)
    monkeypatch.setattr(study, "EVERY", 128)
    small = dataclasses.replace(
        study.STUDY,
        seeds={"1": 97_510_000},
        score_seeds=(97_530_000, 97_530_001),
        scored=(128, 256),
        evidence=tmp_path / "evidence.json",
    )
    for job in small.jobs:
        kit.run(small, tmp_path, job)
    scores = {
        job: json.loads((tmp_path / job / "score.json").read_text()) for job in small.jobs
    }
    copy = scores["copy-1"]
    assert copy["seed"] == 97_520_000 and scores["fresh-1"]["seed"] == 97_510_000
    assert [scores[f"{arm}-1"].get("start") for arm in small.arms] == [
        None,
        copy["forms"]["held"]["sha256"],
        copy["forms"]["plain"]["sha256"],
        copy["forms"]["plain"]["sha256"],
        None,
    ]

    def scaling(path):
        with open(path, "rb") as file:
            return pickle.load(file).obs_rms

    began = scaling(tmp_path / "copy-1/plain/snapshots/snapshot_vecnormalize_128_steps.pkl")
    for arm, moved in (("fresh", True), ("frozen", False)):
        ended = scaling(tmp_path / f"{arm}-1/train/model/vec_normalize.pkl")
        assert (ended.count != began.count) == moved
        assert np.array_equal(ended.mean, began.mean) != moved

    text = "\n".join(study.report(kit.Results(small, kit.collect(small, tmp_path))))
    assert "INCOMPLETE" not in text
