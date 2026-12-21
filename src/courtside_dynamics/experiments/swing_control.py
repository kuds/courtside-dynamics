"""Diagnostic reduction of A's first forward swing in the ground game."""

from __future__ import annotations

import numpy as np

from courtside_dynamics.envs._base import invert_piecewise_target
from courtside_dynamics.envs._paddle import PaddleInterface
from courtside_dynamics.envs.paddle_tennis import PADDLE_TENNIS_OBSERVATION_NAMES

_index = PADDLE_TENNIS_OBSERVATION_NAMES.index
_X = _index("own_paddle_position_x")
_WAITING = _index("rally_phase_awaiting_return")
_EXPECTED = _index("expected_returner_is_own")
_OWN_SIDE = _index("ball_side_is_own")
_BOUNCES = _index("bounce_count")
_RETURNS = _index("rally_count")
_SERVING = _index("own_is_serving")


def eligible(obs: np.ndarray) -> bool:
    """Whether raw side-A observations show a playable first shot after a bounce.

    On B's serve there are no confirmed returns yet. On A's serve the
    bounce confirms B's first shot. Hitting the ball ends this window
    immediately, even while A's shot is still awaiting confirmation.
    """
    return bool(
        obs[_WAITING] == 1
        and obs[_EXPECTED] == 1
        and obs[_OWN_SIDE] == 1
        and obs[_BOUNCES] == 1
        and obs[_RETURNS] == obs[_SERVING]
    )


def scale_forward(
    obs: np.ndarray,
    action: np.ndarray,
    paddle: PaddleInterface,
    gain: float,
    *,
    receiving_only: bool = False,
) -> np.ndarray:
    """Keep a fraction of the requested forward travel at each eligible step.

    Zero normalized action targets home. A negative action can still move
    A forward from deeper in the court. Measure forward travel from the
    observed paddle position in slide coordinates, then invert the shorter
    world target using the same pivot. The current point's server can
    change on every relaunch within an episode.
    """
    if not 0 <= gain <= 1:
        raise ValueError("forward travel gain must be between zero and one")
    if gain == 1 or (receiving_only and obs[_SERVING] != 0) or not eligible(obs):
        return action

    current = float(obs[_X])
    travel = float(paddle.targets(action)[0]) - paddle.qpos_x_for_world(current)
    if travel <= 0:
        return action

    # The paddle can briefly overshoot a commanded limit. Respect the fence
    # and invert against the original mapping, whose spans are unchanged.
    low, high = paddle.x_target_range
    target = max(paddle.reachable_world_range[0], current + gain * travel)
    adjusted = action.astype(np.float64, copy=True)
    adjusted[0] = invert_piecewise_target(target, low, paddle.home_x, high)
    return adjusted
