"""Compare first swings with the same approach, and in uninterrupted play."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from courtside_dynamics.envs.paddle_tennis import PaddleTennisEnv
from courtside_dynamics.envs.tennis_rules import CourtSide
from courtside_dynamics.experiments.swing_control import scale_forward
from courtside_dynamics.training.paddle_diagnosis import (
    EpisodeTrace,
    point_record,
    run_episode,
)

Policy = Callable[[np.ndarray], np.ndarray]
Row = dict[str, Any]
GAINS = {"75": 0.75, "50": 0.5, "25": 0.25}


def _point(trace: EpisodeTrace, previous: EpisodeTrace | None) -> Row:
    """Cross-check the event-based landing against separate episode counters."""
    point = point_record(trace)
    first = trace.episode_valid_return_count_a - trace.episode_rally_returns_a
    if previous is not None:
        first -= (
            previous.episode_valid_return_count_a - previous.episode_rally_returns_a
        )
    if (
        point["termination"] in ("unsafe_physics", "nonfinite_state")
        or trace.episode_end not in (None, "timeout")
        or first != point["first_return"]["landed_in"]
    ):
        raise ValueError(f"unsafe or inconsistent point at step {trace.episode_step}")
    return point


def _walk(
    env: PaddleTennisEnv,
    policy: Policy,
    seed: int,
    server: str,
    gain: float,
    *,
    tape: list[tuple[np.ndarray, np.ndarray]] | None = None,
) -> Row:
    changes = 0

    def act(obs: np.ndarray) -> np.ndarray:
        nonlocal changes
        action = policy(obs)
        if tape is not None:
            tape.append((obs.copy(), action.copy()))
        scaled = scale_forward(obs, action, env._paddles[CourtSide.A], gain)
        if scaled[0] != action[0]:
            changes += 1
        return scaled

    traces, _ = run_episode(env, act, seed, first_server=server)
    points = [_point(t, traces[i - 1] if i else None) for i, t in enumerate(traces)]
    last = traces[-1]
    return {
        "seed": seed,
        "steps": last.episode_step,
        "stop_reason": last.episode_end,
        "rally_returns_a": last.episode_rally_returns_a,
        "valid_return_count_a": last.episode_valid_return_count_a,
        "points": points,
        "changed_steps": changes,
    }


def _branch(
    env: PaddleTennisEnv,
    policy: Policy,
    seed: int,
    server: str,
    tape: list[tuple[np.ndarray, np.ndarray]],
    index: int,
    start: int,
    gain: float,
) -> Row:
    """Restore the original history by replaying actions, including relaunches."""
    changed = 0

    def act(obs: np.ndarray) -> np.ndarray:
        nonlocal changed
        step = env.step_number
        if step <= start:
            recorded, action = tape[step]
            if not np.array_equal(obs, recorded):
                raise ValueError(f"approach diverged before intervention at {step}")
            if step < start:
                return action
        else:
            # Recompute the policy from the new state after every intervention.
            action = policy(obs)
        scaled = scale_forward(obs, action, env._paddles[CourtSide.A], gain)
        if scaled[0] != action[0]:
            changed += 1
        elif step == start:
            raise ValueError("expected a shorter forward target")
        return scaled

    traces, _ = run_episode(env, act, seed, first_server=server, point_limit=index + 1)
    if len(traces) != index + 1 or not changed:
        raise ValueError("target point missing from replay")
    result = _point(traces[-1], traces[-2] if index else None)
    return {"changed_steps": changed, "point": result}


def isolated(env: PaddleTennisEnv, policy: Policy, seed: int, server: str) -> Row:
    """Replay each affected point independently of earlier interventions.

    Find the first forward request in each original point's playable
    window. If no action would change, the whole deterministic trajectory
    is shared. The episode clock is never reset at a point boundary.
    """
    tape: list[tuple[np.ndarray, np.ndarray]] = []
    original = _walk(env, policy, seed, server, 1.0, tape=tape)
    paddle = env._paddles[CourtSide.A]
    begin = 0
    branches = []
    for index, point in enumerate(original["points"]):
        end = point["end_step"]
        for step in range(begin, end):
            obs, action = tape[step]
            if scale_forward(obs, action, paddle, 0.5)[0] == action[0]:
                continue
            branches.append(
                {
                    "point_index": index,
                    "first_change_step": step + 1,
                    "variants": {
                        name: _branch(
                            env, policy, seed, server, tape, index, step, gain
                        )
                        for name, gain in GAINS.items()
                    },
                }
            )
            break
        begin = end
    return {"original": original, "branches": branches}


def continuous(env: PaddleTennisEnv, policy: Policy, seed: int, server: str) -> Row:
    """Apply the policy on every point without restoring baseline history."""
    return {
        name: _walk(env, policy, seed, server, gain)
        for name, gain in {"100": 1.0, **GAINS}.items()
    }
