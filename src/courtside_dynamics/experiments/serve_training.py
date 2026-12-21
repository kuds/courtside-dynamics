"""Matched PPO jobs that vary only the training serve's lateral angle noise."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from typing import Any

from courtside_dynamics.envs._paddle_court import PaddleCourtServe
from courtside_dynamics.experiments import pilot_training, records
from courtside_dynamics.experiments.pilot_analysis import BUDGET, EPISODES
from courtside_dynamics.experiments.serve_analysis import FRESH, JOBS, PAIRS
from courtside_dynamics.recipes import make_env_fn
from courtside_dynamics.seed_ledger import SERVE_FRESH_BLOCKS, validate_seed_range
from courtside_dynamics.training.train import TrainConfig, resolve_seed_plan

SCHEMA = "paddle-serve-comparison/1"
PAIR_SEEDS = (12_001_000, 12_002_000)
NOISE_DEGREES = {"full": 4.0, "straight": 0.0}


def build_job(name: str, directory: Path) -> TrainConfig:
    """Only the training factory receives the experimental feed settings."""
    if name not in JOBS:
        raise ValueError(f"unknown serve comparison job {name!r}")
    arm, pair = name.split("-")
    cfg = pilot_training.ppo_job(
        directory, seed=PAIR_SEEDS[int(pair) - 1], steps=BUDGET
    )
    cfg.env_fn = make_env_fn(
        "PaddleTennis",
        env_overrides={
            "serve_config": PaddleCourtServe(lateral_noise_degrees=NOISE_DEGREES[arm])
        },
    )
    return cfg


def registration() -> dict[str, Any]:
    """Require a single training factor, common evaluation and matched seeds."""
    common = pilot_training.ppo_registration()
    reference = common.pop("profile")
    serve = PaddleCourtServe()
    if (
        serve.lateral_degrees != 0.0
        or serve.lateral_noise_degrees != NOISE_DEGREES["full"]
        or reference["env"]["constructor_kwargs"]["serve_config"] is not None
        or reference["evaluation_env"]["constructor_kwargs"]["serve_config"] is not None
    ):
        raise ValueError("comparison requires the default full-variation serve")

    # The pilot also consumed seed ranges offset from each training seed.
    # Reuse within a pair is intentional. No other overlaps are allowed.
    _, assigned = pilot_training.pilot_allocations()
    jobs = {}
    for pair, seed, block in zip(PAIRS, PAIR_SEEDS, SERVE_FRESH_BLOCKS, strict=True):
        low, high = block
        validate_seed_range(low, EPISODES, allow=(block,))
        fresh = range(low, high + 1)
        if len(fresh) != EPISODES or not assigned.isdisjoint(fresh):
            raise ValueError(f"invalid fresh block for {pair}")
        assigned.update(fresh)

        matched = None
        for name in pair:
            cfg = build_job(name, Path("."))
            seeds = resolve_seed_plan(cfg)
            if (
                seeds.trainer != seed
                or FRESH[name] != block
                or cfg.total_timesteps != BUDGET
            ):
                raise ValueError(f"incorrect job allocation for {name}")
            if matched is None:
                matched = seeds
                for label, first, count in seeds.allocations():
                    allocation = range(first, first + count)
                    if not assigned.isdisjoint(allocation):
                        raise ValueError(f"overlapping {name} {label} seeds")
                    assigned.update(allocation)
            elif seeds != matched:
                raise ValueError(f"unmatched training or evaluation seeds for {pair}")

            # Compare the real config writer's output, including the complete
            # evaluation environment and the registered protocol fingerprint.
            expected = deepcopy(reference)
            feed = asdict(serve)
            feed["lateral_noise_degrees"] = NOISE_DEGREES[name.split("-")[0]]
            expected["env"]["constructor_kwargs"]["serve_config"] = feed
            profile = pilot_training.job_profile(cfg)
            if records.canonical_sha256(profile) != records.canonical_sha256(expected):
                raise ValueError(f"{name} differs outside training lateral angle noise")
            jobs[name] = {
                "steps": cfg.total_timesteps,
                "seeds": asdict(seeds),
                "fresh_inclusive": block,
                "profile": profile,
            }

    return {
        "schema": SCHEMA,
        **common,
        "jobs": jobs,
        "training_lateral_noise_degrees": dict(NOISE_DEGREES),
        "training_first_serve_order": list(pilot_training.SERVERS.upper()),
        "evaluation_first_serve_order": ["A", "B"],
    }
