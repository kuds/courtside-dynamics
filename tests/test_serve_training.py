"""Training assignment and recorded serve configuration for paired PPO runs."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from courtside_dynamics.envs._paddle_court import PaddleCourtServe
from courtside_dynamics.envs.paddle_tennis import PaddleTennisEnv
from courtside_dynamics.envs.tennis_rules import CourtSide
from courtside_dynamics.experiments import pilot_training, records, serve_training
from courtside_dynamics.experiments.protocols import from_run_config
from courtside_dynamics.recipes import make_env_fn, make_eval_env_fn
from courtside_dynamics.seed_ledger import ReservedSeedError, validate_seed_range
from courtside_dynamics.training.paddle_diagnosis import evaluation_kwargs
from tests._helpers import reopen_paddle_ground2


@pytest.fixture(autouse=True)
def _reopened(monkeypatch):
    reopen_paddle_ground2(monkeypatch)


def test_matched_assignments_have_one_training_difference():
    plan = serve_training.registration()
    assert records.canonical_sha256(plan) == records.canonical_sha256(
        serve_training.registration()
    )
    assert plan["training_lateral_noise_degrees"] == {"full": 4.0, "straight": 0.0}
    assert tuple(plan["jobs"]) == ("full-1", "straight-1", "full-2", "straight-2")
    _, assigned = pilot_training.pilot_allocations()
    for i, pair in enumerate(serve_training.PAIRS, start=1):
        full, straight = (deepcopy(plan["jobs"][name]) for name in pair)
        assert full["steps"] == 983040
        assert full["seeds"]["trainer"] == 12_000_000 + i * 1000
        assert full["fresh_inclusive"] == (
            61_000_000 + (i - 1) * 100,
            61_000_029 + (i - 1) * 100,
        )
        first, last = full["fresh_inclusive"]
        for edge in (first, last):
            with pytest.raises(ReservedSeedError):
                validate_seed_range(edge, 1)
        for job, degrees in ((full, 4.0), (straight, 0.0)):
            profile = job["profile"]
            assert (
                profile["env"]["constructor_kwargs"]["serve_config"].pop(
                    "lateral_noise_degrees"
                )
                == degrees
            )
            assert (
                profile["evaluation_env"]["constructor_kwargs"]["serve_config"] is None
            )
            assert profile["comparability_key"]["eval_protocol"] == {
                "id": "paddle-npoint@v4",
                "fingerprint": plan["protocol_fingerprint"],
                "device": "cpu",
            }
        assert full == straight
        cfg = serve_training.build_job(pair[0], Path("."))
        for _, first, width in pilot_training.resolve_seed_plan(cfg).allocations():
            seeds = range(first, first + width)
            assert assigned.isdisjoint(seeds)
            assigned.update(seeds)


@pytest.mark.parametrize("degrees, name", [(4.0, "full-1"), (0.0, "straight-2")])
def test_config_roundtrip_keeps_default_evaluation_and_custom_training(
    tmp_path, name, degrees
):
    cfg = serve_training.build_job(name, tmp_path)
    config = records.read_json_object(pilot_training.write_run_config(cfg, tmp_path))
    kwargs = config["env"]["constructor_kwargs"]
    assert kwargs["serve_config"]["lateral_noise_degrees"] == degrees
    with (
        cfg.env_fn() as original,
        PaddleTennisEnv(**kwargs) as restored,
        cfg.eval_env_fn() as scoring,
        PaddleTennisEnv(**evaluation_kwargs(config)) as fresh,
    ):
        assert restored.serve_config == original.serve_config
        assert restored.serve_config.lateral_noise_degrees == degrees
        assert scoring.serve_config == fresh.serve_config == PaddleCourtServe()
        assert (
            from_run_config(config, id="test").fingerprint
            == config["comparability_key"]["eval_protocol"]["fingerprint"]
        )
        for side in ("a", "b"):
            options = {"serve_side": side}
            np.testing.assert_array_equal(
                original.reset(seed=12700, options=options)[0],
                restored.reset(seed=12700, options=options)[0],
            )
            np.testing.assert_array_equal(
                scoring.reset(seed=12700, options=options)[0],
                fresh.reset(seed=12700, options=options)[0],
            )


def test_paired_draws_consume_the_same_noise_and_only_change_horizontal_angle():
    full = PaddleCourtServe()
    straight = PaddleCourtServe(lateral_noise_degrees=0.0)
    rng_full, rng_straight = (np.random.default_rng(12700) for _ in range(2))
    for side in (CourtSide.A, CourtSide.B) * 12:
        pos_full, vel_full = full.draw(side, rng_full)
        pos_straight, vel_straight = straight.draw(side, rng_straight)
        np.testing.assert_array_equal(pos_full, pos_straight)
        assert vel_full[1] != 0 and vel_straight[1] == 0
        assert vel_full[2] == vel_straight[2]
        assert np.linalg.norm(vel_full) == pytest.approx(np.linalg.norm(vel_straight))
    assert rng_full.bit_generator.state == rng_straight.bit_generator.state


def test_reject_prior_pilot_selection_seeds_and_unmatched_pairs(monkeypatch):
    for bad_pair in ((9_001_000, 12_002_000), (12_001_000, 12_001_000)):
        monkeypatch.setattr(serve_training, "PAIR_SEEDS", bad_pair)
        with pytest.raises(ValueError, match="overlapping"):
            serve_training.registration()


@pytest.mark.parametrize("override", ["evaluation", "training"])
def test_reject_leaked_or_extra_intervention(monkeypatch, override):
    build = serve_training.build_job

    def drift(name, directory):
        cfg = build(name, directory)
        if name == "straight-1":
            if override == "evaluation":
                cfg.eval_env_fn = make_eval_env_fn(
                    "PaddleTennis",
                    env_overrides={
                        "serve_config": PaddleCourtServe(lateral_noise_degrees=0)
                    },
                )
            else:
                cfg.env_fn = make_env_fn(
                    "PaddleTennis",
                    env_overrides={
                        "serve_config": PaddleCourtServe(
                            lateral_noise_degrees=0.0, speed_noise=0.5
                        )
                    },
                )
        return cfg

    monkeypatch.setattr(serve_training, "build_job", drift)
    with pytest.raises(ValueError, match="outside training lateral"):
        serve_training.registration()


def test_mapping_must_obey_the_same_serve_contract():
    with pytest.raises(ValueError, match="angle noise"):
        PaddleTennisEnv(serve_config={"lateral_noise_degrees": -1})
