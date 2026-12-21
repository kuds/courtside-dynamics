"""Audit PaddleTennis v4 using six deterministic episodes per control.

Run with ``python tools/paddle_control_check.py [--reference legacy.jsonl]``.
The optional reference is the JSONL output of the review's check_metrics.py
on the original revision. Each output line is an independently checked result.
Compare the six-episode results only on seeds 1000 through 1005. The
scripted players ignore spin and the random player uses its own generator,
so the spin correction should preserve all six reference trajectories.
The final two rows isolate controlled B serves. Weak and full swings stay
on the centerline. Weak commands half the usual distance to the forward
target. The separate half-follow-through row halves only the 10 cm offset
past the ball, which can improve placement even with a shorter swing.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from collections.abc import Callable
from functools import partial
from pathlib import Path
from statistics import fmean
from typing import Any

import numpy as np

from courtside_dynamics.digests import PADDLE_TENNIS_REWARD_INFO_KEYS, scripted_policy
from courtside_dynamics.envs._paddle_court import (
    GROUND_SWING,
    OBS_BALL_SIDE_INDEX,
    OBS_BOUNCE_COUNT_INDEX,
    ground_lead_charge_local_action,
)
from courtside_dynamics.envs.paddle_tennis import _TERM_GROUPS, PaddleTennisEnv
from courtside_dynamics.envs.tennis_rules import (
    CourtSide,
    RallyEventKind,
    RallyTransition,
)
from courtside_dynamics.experiments.probe import score_scripted
from courtside_dynamics.experiments.protocols import get_protocol

SEEDS = range(1000, 1006)
TASK = "paddle-npoint@v4"
SHAPED = "paddle-shaped@v4"
A, B = CourtSide.A, CourtSide.B
ENDINGS = {
    name.replace("term_", "point_end_"): reasons
    for name, reasons in _TERM_GROUPS
    if name != "term_nonfinite"
}
Episode = dict[str, Any]


def _check(actual: Any, expected: Any, context: str) -> None:
    if actual != expected:
        raise ValueError(f"{context} expected {expected!r}, got {actual!r}")


def _close(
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


def _episode(
    env: PaddleTennisEnv, policy: Callable, seed: int, initial: CourtSide
) -> Episode:
    """Count hits and confirmations afresh, retaining the final unfinished point."""
    obs, info = env.reset(seed=seed, options={"serve_side": initial.name.lower()})
    _check(info["serve_side_is_policy"], initial == A, "reset server")
    launch = obs[:6].tolist()
    server = initial
    points = []
    hits = a = b = k2plus = faults = 0
    point_hits = point_a = point_b = 0
    reward = pending_reach = 0.0
    terms: Counter[str] = Counter()
    endings = dict.fromkeys(ENDINGS, 0)

    for step in range(1, env.episode_len + 1):
        obs, r, terminated, truncated, info = env.step(policy(obs))
        t = env._last_transition
        label = f"seed {seed} step {step}"
        if (
            t is None
            or not env.observation_space.contains(obs)
            or not np.isfinite(obs).all()
        ):
            raise ValueError(f"{label} missing transition or invalid observation")
        _check(t.after.serving_side, server, label)
        _check(info["serve_side_is_policy"], server == A, label)
        _check(info["initial_serve_side_is_policy"], initial == A, label)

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
        _check(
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
            _close(parts[key], value, f"{label} {key}")
        _close(sum(parts.values()), r, f"{label} reward")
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
            _check(info[key], count, f"{label} {key}")
        _check(sum(endings.values()), faults, label)
        if terminated or truncated:
            break

    if env.points_per_episode is None:
        _check((terminated, truncated, step), (False, True, 1500), label)
    else:
        _check(len(points), 1, f"{label} single feed")
        _check((terminated, truncated), (faults == 1, faults == 0), label)
        if truncated:
            _check(step, env.episode_len, label)
    _check(info["term_timeout"], truncated, label)
    _close(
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


def _expected(episodes: list[Episode]) -> dict[str, float]:
    def avg(key: str) -> float:
        return fmean(ep[key] for ep in episodes)

    return {
        "episode_legal_hit_count_a_ep_mean": avg("hits"),
        "episode_valid_return_count_a_ep_mean": avg("a"),
        "episode_rally_returns_a_ep_mean": avg("k2plus"),
        "success_rate": avg("success"),
        "points_played_ep_mean": avg("faults"),
        "episode_reward_mean": avg("reward"),
        "serve_side_is_policy_ep_mean": avg("last_served_by_policy"),
        "initial_serve_side_is_policy_ep_mean": 0.5,
        "term_timeout_ep_mean": 1.0,
        **{f"{key}_ep_mean": avg(key) for key in ENDINGS},
        **{f"{key}_ep_sum_mean": avg(key) for key in PADDLE_TENNIS_REWARD_INFO_KEYS},
    }


def _compare_reference(result: dict[str, Any], legacy: dict[str, Any]) -> None:
    _check(legacy["seeds"], [SEEDS.start, SEEDS.stop - 1], "legacy seeds")
    fields = {
        "a",
        "b",
        "first",
        "hits",
        "k2plus",
        "faults",
        "reward",
        "success",
        "last_served_by_policy",
        *PADDLE_TENNIS_REWARD_INFO_KEYS,
    }
    for old, new in zip(legacy["episodes"], result["episodes"], strict=True):
        _check(set(old), fields, "legacy episode fields")
        for key, value in old.items():
            _close(new[key], value, f"legacy seed {new['seed']} {key}")
    for key, value in legacy["checked"].items():
        _close(result["checked"][key], value, f"legacy {key}")
    # v4 exposes the first server separately from the last point's server.
    for count in ("metrics", "nonreward_metrics"):
        _check(result[count], legacy[count] + 1, count)
    result["matched_reference"] = legacy["version"]


def check_controls(reference: Path | None) -> None:
    legacy = {}
    if reference is not None:
        for line in reference.read_text().splitlines():
            row = json.loads(line)
            legacy_key = (row["witness"], row["version"])
            if legacy_key in legacy:
                raise ValueError(f"Duplicate legacy control {legacy_key}")
            legacy[legacy_key] = row
    for witness in ("oracle", "zero", "camper", "random"):
        baseline = None
        for name in (TASK, SHAPED) if witness in ("oracle", "camper") else (TASK,):
            protocol = get_protocol(name).derive("control", n_episodes=len(SEEDS))
            with protocol.make_env() as env:
                policy = scripted_policy(witness, env, SEEDS.start)
                episodes = [
                    _episode(env, policy, seed, (A, B)[i % 2])
                    for i, seed in enumerate(SEEDS)
                ]
            expected = _expected(episodes)
            actual = score_scripted(witness, protocol, seed_start=SEEDS.start)
            for key, value in expected.items():
                _close(actual[key], value, f"{witness} {name} {key}", tolerance=1e-6)
            nonreward = {
                k: v
                for k, v in actual.items()
                if not k.startswith(("rew_", "episode_reward"))
            }
            if baseline is not None:
                _check(nonreward, baseline, f"{witness} shaping enabled")
            baseline = nonreward
            _check(
                sum(ep["k2plus"] for ep in episodes),
                24 if witness == "oracle" else 0,
                witness,
            )
            if witness == "oracle":
                _check(sum(ep["success"] for ep in episodes), 6, "scripted successes")
                if name == TASK:
                    _close(
                        sum(ep["reward"] for ep in episodes), 66, "scripted task reward"
                    )
            if witness == "camper":
                for ep in episodes:
                    _close(ep["reward"], ep["b"] - ep["faults"], "parked net reward")
                if name == SHAPED and sum(ep["rew_reach"] for ep in episodes) <= 0:
                    raise ValueError("Parked control did not exercise reach clawback")
            result = dict(
                witness=witness,
                base_protocol=name,
                seeds=[SEEDS.start, SEEDS.stop - 1],
                fingerprint=protocol.fingerprint,
                episodes=episodes,
                checked=expected,
                metrics=len(actual),
                nonreward_metrics=len(nonreward),
            )
            if reference is not None:
                _compare_reference(
                    result, legacy[witness, "v3" if name == TASK else "v2"]
                )
            print(json.dumps(result, allow_nan=False), flush=True)


def _centerline(obs: np.ndarray, *, stroke: str) -> np.ndarray:
    """Remove lateral placement while varying the forward target on each strike.

    Halving the paddle-to-target distance and halving only the 10 cm
    follow-through are different interventions. Keep the latter as a
    sensitivity check, separate from the actual half-stroke control.
    """
    if stroke == "weak":
        # The ground controller sets target_x = ball_x + swing.
        swing = 0.5 * (float(obs[9] - obs[0]) + GROUND_SWING)
    elif stroke == "half_follow_through":
        swing = 0.5 * GROUND_SWING
    elif stroke == "full":
        swing = GROUND_SWING
    else:
        raise ValueError(f"Unknown stroke {stroke!r}")
    action = ground_lead_charge_local_action(
        obs[:3],
        obs[3:6],
        obs[9:12],
        bounce_count=float(obs[OBS_BOUNCE_COUNT_INDEX]),
        ball_on_own_side=float(obs[OBS_BALL_SIDE_INDEX]),
        swing=swing,
    )
    action[1] = 0.0
    return action


def check_feeds() -> None:
    """Pair the same opening B serves across controllers, one point at a time."""
    baseline = {}
    launches = None
    for name in (TASK, SHAPED):
        protocol = get_protocol(name).derive(
            "feed", env_overrides={"points_per_episode": 1}
        )
        results: dict[str, dict[str, Any]] = {}
        with protocol.make_env() as env:
            policies: dict[str, Callable] = {
                "parked": scripted_policy("camper", env, SEEDS.start),
                "weak": partial(_centerline, stroke="weak"),
                "full": partial(_centerline, stroke="full"),
                "scripted": scripted_policy("oracle", env, SEEDS.start),
                "half_follow_through": partial(
                    _centerline, stroke="half_follow_through"
                ),
            }
            for witness, policy in policies.items():
                episodes = [_episode(env, policy, seed, B) for seed in SEEDS]
                feeds = [ep["launch"] for ep in episodes]
                if launches is None:
                    launches = feeds
                _check(feeds, launches, f"{witness} opening feeds")
                points = [ep["points"] for ep in episodes]
                if name == TASK:
                    baseline[witness] = points
                else:
                    _check(points, baseline[witness], witness)
                results[witness] = dict(
                    mean_reward=fmean(ep["reward"] for ep in episodes),
                    rewards=[ep["reward"] for ep in episodes],
                    hits=sum(ep["hits"] for ep in episodes),
                    confirmed=sum(ep["a"] for ep in episodes),
                )

        print(
            json.dumps(
                dict(feeds=name, seeds=list(SEEDS), results=results), allow_nan=False
            ),
            flush=True,
        )
        parked, weak, full, scripted = (
            results[key]["mean_reward"]
            for key in ("parked", "weak", "full", "scripted")
        )
        _check(results["parked"]["hits"], 0, "parked hits")
        if not results["weak"]["hits"] or results["weak"]["confirmed"]:
            raise ValueError(
                "Weak control must make legal hits without landing a return"
            )
        # Hits alone keep the training reach credit. Task scoring pays
        # only confirmed returns, so weak and parked both lose one point.
        _close(parked, -1.0, "parked")
        if name == TASK:
            _close(weak, parked, "unconfirmed task credit")
        if not weak < full < scripted or (name == SHAPED and not parked < weak):
            raise ValueError(f"Unexpected controlled feed ordering under {name}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, help="legacy check_metrics.py JSONL")
    args = parser.parse_args()
    check_controls(args.reference)
    check_feeds()


if __name__ == "__main__":
    main()
