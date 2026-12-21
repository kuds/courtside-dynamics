"""Compare first swings with the same approach, and in uninterrupted play."""

from __future__ import annotations

from collections import Counter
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
RECEIVING_GAIN = 0.25
GAINS = {"75": 0.75, "50": 0.5, "25": 0.25}


def _point(
    trace: EpisodeTrace,
    previous: EpisodeTrace | None,
    *,
    changed_steps: int | None = None,
) -> Row:
    """Cross-check the event-based landing against separate episode counters."""
    point = point_record(trace)
    returns = trace.episode_valid_return_count_a
    later = trace.episode_rally_returns_a
    if previous is not None:
        returns -= previous.episode_valid_return_count_a
        later -= previous.episode_rally_returns_a
    if (
        point["termination"] in ("unsafe_physics", "nonfinite_state")
        or trace.episode_end not in (None, "timeout")
        or returns - later != point["first_return"]["landed_in"]
    ):
        raise ValueError(f"unsafe or inconsistent point at step {trace.episode_step}")
    if changed_steps is not None:
        if changed_steps and trace.serve_side_is_policy:
            raise ValueError("receiving treatment changed an A-served point")
        # DOUBLE_HIT is a recontact by the last valid hitter. The rejected
        # touch itself earns no entry in the shot ledger.
        double = trace.termination == "double_hit"
        if double and not trace.shots:
            raise ValueError("double hit without a credited shot")
        point.update(
            changed_steps=changed_steps,
            returns_a=returns,
            double_hit_a=double and trace.shots[-1].hitter is CourtSide.A,
        )
    return point


def _walk(
    env: PaddleTennisEnv,
    policy: Policy,
    seed: int,
    server: str,
    gain: float,
    *,
    tape: list[tuple[np.ndarray, np.ndarray]] | None = None,
    reference: list[tuple[np.ndarray, np.ndarray]] | None = None,
    receiving_only: bool = False,
) -> Row:
    changes: Counter[int] = Counter()

    def act(obs: np.ndarray) -> np.ndarray:
        action = policy(obs)
        if reference is not None and not changes:
            expected_obs, expected_action = reference[env.step_number]
            if not np.array_equal(obs, expected_obs) or not np.array_equal(
                action, expected_action
            ):
                raise ValueError(f"paired approach diverged at step {env.step_number}")
        if tape is not None:
            tape.append((obs.copy(), action.copy()))
        scaled = scale_forward(
            obs,
            action,
            env._paddles[CourtSide.A],
            gain,
            receiving_only=receiving_only,
        )
        if scaled[0] != action[0]:
            changes[env._points_played] += 1
        return scaled

    traces, _ = run_episode(env, act, seed, first_server=server)
    points = [
        _point(
            t,
            traces[i - 1] if i else None,
            changed_steps=changes[i] if receiving_only else None,
        )
        for i, t in enumerate(traces)
    ]
    last = traces[-1]
    return {
        "seed": seed,
        "steps": last.episode_step,
        "stop_reason": last.episode_end,
        "rally_returns_a": last.episode_rally_returns_a,
        "valid_return_count_a": last.episode_valid_return_count_a,
        "points": points,
        "changed_steps": changes.total(),
    }


def receiving_pair(env: PaddleTennisEnv, policy: Policy, seed: int, server: str) -> Row:
    """Match the initial feed and policy calls through the first changed target."""
    tape: list[tuple[np.ndarray, np.ndarray]] = []
    original = _walk(env, policy, seed, server, 1.0, tape=tape, receiving_only=True)
    receiving = _walk(
        env, policy, seed, server, RECEIVING_GAIN, reference=tape, receiving_only=True
    )
    return {"original": original, "receiving": receiving}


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
