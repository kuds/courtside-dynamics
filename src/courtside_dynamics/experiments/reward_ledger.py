"""Independent step checks shared by the v4 control suite and reward audit.

These controls assume the registered ground rules, unit return credit
and fault cost, disabled hold shaping and no unsafe transitions.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable
from typing import Any

import numpy as np

from courtside_dynamics.digests import PADDLE_TENNIS_REWARD_INFO_KEYS
from courtside_dynamics.envs.paddle_tennis import _TERM_GROUPS, PaddleTennisEnv
from courtside_dynamics.envs.tennis_rules import (
    CourtSide,
    RallyEventKind,
    RallyTransition,
)

TASK = "paddle-npoint@v4"
SHAPED = "paddle-shaped@v4"
A, B = CourtSide.A, CourtSide.B
ENDINGS = {
    name.replace("term_", "point_end_"): reasons
    for name, reasons in _TERM_GROUPS
    if name != "term_nonfinite"
}
Episode = dict[str, Any]


def check_equal(actual: Any, expected: Any, context: str) -> None:
    if actual != expected:
        raise ValueError(f"{context} expected {expected!r}, got {actual!r}")


def check_close(
    actual: float, expected: float, context: str, tolerance: float = 1e-10
) -> None:
    if not math.isclose(actual, expected, rel_tol=1e-10, abs_tol=tolerance):
        raise ValueError(f"{context} expected {expected!r}, got {actual!r}")


def _reach(env: PaddleTennisEnv, transition: RallyTransition, obs: np.ndarray) -> float:
    if A not in transition.first_bounces:
        return 0.0
    bounce = next(
        event
        for event in transition.processed_events
        if event.kind == RallyEventKind.BALL_COURT_A
    )
    if bounce.position is None:
        raise ValueError("Missing court contact position")
    distance = math.dist(bounce.position[:2], obs[9:11])
    return env.reach_shaping * max(0, 1 - distance / env.reach_shaping_radius)


def audit_episode(
    env: PaddleTennisEnv,
    policy: Callable,
    seed: int,
    initial: CourtSide,
    *,
    observe: Callable[
        [int, np.ndarray, np.ndarray, RallyTransition, dict[str, float]], None
    ]
    | None = None,
) -> Episode:
    """Count hits and confirmations afresh, retaining the final unfinished point."""
    obs, info = env.reset(seed=seed, options={"serve_side": initial.name.lower()})
    check_equal(info["serve_side_is_policy"], initial == A, "reset server")
    launch = obs[:6].tolist()
    server = initial
    points = []
    hits = a = b = k2plus = faults = 0
    point_hits = point_a = point_b = 0
    reward = pending_reach = 0.0
    terms: Counter[str] = Counter()
    endings = dict.fromkeys(ENDINGS, 0)

    for step in range(1, env.episode_len + 1):
        before = obs
        obs, r, terminated, truncated, info = env.step(policy(obs))
        t = env._last_transition
        label = f"seed {seed} step {step}"
        if (
            t is None
            or not env.observation_space.contains(obs)
            or not np.isfinite(obs).all()
        ):
            raise ValueError(f"{label} missing transition or invalid observation")
        check_equal(t.after.serving_side, server, label)
        check_equal(info["serve_side_is_policy"], server == A, label)
        check_equal(info["initial_serve_side_is_policy"], initial == A, label)

        new_hits = t.valid_racket_hits.count(A)
        new_a = t.confirmed_returns.count(A)
        new_b = t.confirmed_returns.count(B)
        hits += new_hits
        a += new_a
        b += new_b
        point_hits += new_hits
        k2plus += new_a - int(point_a == 0 and new_a > 0)
        point_a += new_a
        point_b += new_b
        check_equal(
            (
                t.after.legal_hit_count_a,
                t.after.valid_return_count_a,
                t.after.valid_return_count_b,
            ),
            (point_hits, point_a, point_b),
            label,
        )

        # Contact credit vests on confirmation. Reach credit vests at the
        # next legal A hit, even if the shot subsequently fails to land.
        reach = _reach(env, t, obs)
        pending_reach += reach
        if new_hits:
            pending_reach = 0.0
        boundary = t.terminated_now or truncated
        expected = {
            "rew_return": new_a + new_b,
            "rew_fault": -int(t.terminated_now),
            "rew_unsafe": 0.0,
            "rew_shaping": new_hits * env.contact_shaping,
            "rew_shaping_clawback": -(point_hits - point_a) * env.contact_shaping
            if boundary
            else 0.0,
            "rew_reach": reach,
            "rew_reach_clawback": -pending_reach if boundary else 0.0,
            "rew_hold": 0.0,
            "rew_hold_clawback": 0.0,
        }
        parts = {key: info[key] for key in PADDLE_TENNIS_REWARD_INFO_KEYS}
        for key, value in expected.items():
            check_close(parts[key], value, f"{label} {key}")
        check_close(sum(parts.values()), r, f"{label} reward")
        if observe is not None:
            observe(step, before, obs, t, parts)
        terms.update(parts)
        reward += r

        if boundary:
            points.append(
                dict(
                    server=server.name,
                    hits=point_hits,
                    a=point_a,
                    b=point_b,
                    end=t.after.termination_reason.name
                    if t.terminated_now
                    else "partial",
                )
            )
            if t.terminated_now:
                faults += 1
                for key, reasons in ENDINGS.items():
                    endings[key] += int(t.after.termination_reason in reasons)
            server = server.opponent
            pending_reach = 0.0
            point_hits = point_a = point_b = 0

        for key, count in {
            "episode_legal_hit_count_a": hits,
            "episode_valid_return_count_a": a,
            "episode_rally_returns_a": k2plus,
            "points_played": faults,
            **endings,
        }.items():
            check_equal(info[key], count, f"{label} {key}")
        check_equal(sum(endings.values()), faults, label)
        if terminated or truncated:
            break

    if env.points_per_episode is None:
        check_equal(
            (terminated, truncated, step), (False, True, env.episode_len), label
        )
    else:
        check_equal(len(points), 1, f"{label} single feed")
        check_equal((terminated, truncated), (faults == 1, faults == 0), label)
        if truncated:
            check_equal(step, env.episode_len, label)
    check_equal(info["term_timeout"], truncated, label)
    check_close(
        terms["rew_shaping"] + terms["rew_shaping_clawback"],
        env.contact_shaping * a,
        label,
    )
    return dict(
        seed=seed,
        launch=launch,
        points=points,
        partial=len(points) - faults,
        a=a,
        b=b,
        first=a - k2plus,
        hits=hits,
        k2plus=k2plus,
        faults=faults,
        reward=reward,
        success=int(k2plus > 0),
        last_served_by_policy=int(info["serve_side_is_policy"]),
        **terms,
        **endings,
    )
