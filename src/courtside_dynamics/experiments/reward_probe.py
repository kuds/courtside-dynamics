"""Measure v4 task and training payments on matched PaddleTennis trajectories."""

from __future__ import annotations

import hashlib
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import numpy as np

from courtside_dynamics.envs.paddle_tennis import PaddleTennisEnv
from courtside_dynamics.envs.tennis_rules import (
    CourtSide,
    RallyEventKind,
    RallyTransition,
)
from courtside_dynamics.experiments.protocols import get_protocol
from courtside_dynamics.experiments.reward_controls import CONTROLS, control
from courtside_dynamics.experiments.reward_ledger import (
    SHAPED,
    TASK,
    A,
    B,
    audit_episode,
    check_close,
    check_equal,
)
from courtside_dynamics.seed_ledger import validate_seed_range

SEEDS = range(1000, 1030)
ROLES = {B: "receiving", A: "serving"}
Row = dict[str, Any]


def ppo_discount() -> float:
    """Resolve the actual CPU PPO discount, including SB3's constructor default."""
    from courtside_dynamics.experiments.serve_training import build_job
    from courtside_dynamics.training.train import (
        _algo_setting,
        resolved_training_settings,
    )

    cfg = build_job("full-1", Path("."))
    if resolved_training_settings(cfg)["normalize_reward_resolved"]:
        raise ValueError("raw reward audit requires reward normalization off")
    return float(_algo_setting(cfg, "gamma"))


class _Trace:
    """Record sparse payments and physical paths independently of the clock."""

    def __init__(self, prefix: int | None) -> None:
        self.events: list[Row] = []
        self.motion = hashlib.sha256()
        self.prefix = prefix
        self.prefix_digest: str | None = None

    def __call__(
        self,
        step: int,
        before: np.ndarray,
        after: np.ndarray,
        transition: RallyTransition,
        terms: dict[str, float],
    ) -> None:
        # Physical state (ball, both paddles) excludes remaining horizon.
        self.motion.update(after[:24].tobytes())
        if step == self.prefix:
            self.prefix_digest = self.motion.hexdigest()
        touched = any(
            e.kind is RallyEventKind.BALL_RACKET_A for e in transition.processed_events
        )
        if not any(terms.values()) and not touched:
            return
        event: Row = {
            "step": step,
            "server": transition.after.serving_side.name,
            "terms": {key: value for key, value in terms.items() if value},
        }
        if touched:
            event["contact"] = True
        if A in transition.valid_racket_hits:
            event["speed_m_s"] = float(before[12])
        if transition.confirmed_returns:
            event["confirmed"] = [s.name for s in transition.confirmed_returns]
        self.events.append(event)


def _pair(
    envs: tuple[PaddleTennisEnv, PaddleTennisEnv],
    seed: int,
    server: CourtSide,
    name: str,
    *,
    prefix: int | None = None,
) -> Row:
    """Rerun each controller with shaping on. Reject even a one-step divergence."""
    traces = [_Trace(prefix), _Trace(prefix)]
    task, shaped = [
        audit_episode(env, control(name, env), seed, server, observe=trace)
        for env, trace in zip(envs, traces, strict=True)
    ]
    tag = f"{name} {server.name} seed {seed}"
    for key in ("launch", "points", "hits", "a", "b", "k2plus", "faults", "partial"):
        check_equal(shaped[key], task[key], f"{tag} {key}")
    check_equal(envs[0].step_number, envs[1].step_number, f"{tag} length")
    check_equal(traces[0].motion.digest(), traces[1].motion.digest(), f"{tag} motion")
    if any(p["hits"] > 1 for p in task["points"]):
        raise ValueError("control failed to isolate the first shot")
    check_close(task["reward"], shaped["rew_return"] + shaped["rew_fault"], tag)
    return {
        "control": name,
        "seed": seed,
        "server": server.name,
        "launch": task["launch"],
        "motion_sha256": traces[1].motion.hexdigest(),
        "prefix_sha256": traces[1].prefix_digest,
        "steps": envs[1].step_number,
        "points": task["points"],
        "task": task["reward"],
        "training": shaped["reward"],
        "events": traces[1].events,
    }


def _envs(
    stack: ExitStack, *, single: bool, cap: int | None = None
) -> tuple[PaddleTennisEnv, PaddleTennisEnv]:
    def make(name: str) -> PaddleTennisEnv:
        protocol = get_protocol(name)
        overrides = {}
        if single:
            overrides["points_per_episode"] = 1
        if cap is not None:
            overrides["episode_len"] = cap
        probe = protocol.derive("first-shot", env_overrides=overrides)
        return stack.enter_context(probe.make_env())

    return make(TASK), make(SHAPED)


def matched_points(server: CourtSide, seeds: range = SEEDS) -> list[Row]:
    """Compare the four intended actions and an identical prefix of the hard shot.

    For each feed, give the hard shot only as long as the waiting point
    lasted. A shorter clock can cut off the shot before its fault. Require
    the same physical history, including the final step before truncation.
    """
    check_equal(seeds.step, 1, "consecutive calibration seeds")
    validate_seed_range(seeds.start, len(seeds))
    results = []
    with ExitStack() as stack:
        envs = _envs(stack, single=True)
        for seed in seeds:
            trials: dict[str, Row] = {}
            for name in CONTROLS:
                trials[name] = _pair(
                    envs,
                    seed,
                    server,
                    name,
                    prefix=trials["wait"]["steps"] if name == "legal_out" else None,
                )
            clock = trials["wait"]["steps"]
            with ExitStack() as short:
                cutoff = _pair(
                    _envs(short, single=True, cap=clock), seed, server, "legal_out"
                )
            hard = trials["legal_out"]
            check_equal(cutoff["steps"], min(clock, hard["steps"]), "clock length")
            check_equal(
                cutoff["motion_sha256"],
                hard["prefix_sha256"] or hard["motion_sha256"],
                "clock changed pre-timeout physics",
            )
            for row in (*trials.values(), cutoff):
                check_equal(row["launch"], trials["wait"]["launch"], "opening feed")
            results.append({"trials": trials, "cutoff": cutoff})
    return results


def continuous(name: str, seeds: range = SEEDS) -> list[Row]:
    """Retain relaunches, partial points and the full registered horizon."""
    check_equal(seeds.step, 1, "consecutive calibration seeds")
    validate_seed_range(seeds.start, len(seeds))
    with ExitStack() as stack:
        envs = _envs(stack, single=False)
        return [_pair(envs, seed, (A, B)[i % 2], name) for i, seed in enumerate(seeds)]
