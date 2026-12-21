"""Fixed first-shot controls for comparing PaddleTennis ground rewards.

Names describe the intended intervention. Always count actual outcomes from
the rules trace, including the feeds that never reach the policy.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from courtside_dynamics.envs._paddle_court import (
    scripted_ground_opponent,
    scripted_hard_slam_witness,
    scripted_lead_charge_opponent,
)
from courtside_dynamics.envs.paddle_tennis import (
    PADDLE_TENNIS_OBSERVATION_NAMES,
    PaddleTennisEnv,
)

CONTROLS = ("wait", "early_volley", "legal_out", "return_in")
_SERVING = PADDLE_TENNIS_OBSERVATION_NAMES.index("own_is_serving")
_RETURNS = PADDLE_TENNIS_OBSERVATION_NAMES.index("rally_count")


def _wait(_obs: np.ndarray) -> np.ndarray:
    # Park low and off the centerline. A nearby bounce can still pay a
    # reach advance, so this also checks its refund on a missed ball.
    return np.array([-0.7, 0.8, -1.0])


def control(name: str, env: PaddleTennisEnv) -> Callable[[np.ndarray], np.ndarray]:
    """Return a stateless side-A policy, usable before reset and across points.

    The two ground strokes share their entire pre-bounce approach. Only
    their forward swing targets differ (0.4 m hard vs 0.1 m soft).
    """
    if env.volley_rule != "fault":
        raise ValueError("reward controls require the ground game's volley fault")
    if name == "wait":
        return _wait
    if name == "early_volley":
        return scripted_lead_charge_opponent
    if name == "legal_out":
        stroke = scripted_hard_slam_witness
    elif name == "return_in":
        stroke = scripted_ground_opponent
    else:
        raise ValueError(f"unknown reward control {name!r}")

    def first_shot(obs: np.ndarray) -> np.ndarray:
        # A lands the first confirmed return on a B serve, the second on
        # an A serve. Stay clear of the next incoming ball once it does.
        # The rally count resets with the next feed, including relaunches.
        if obs[_RETURNS] > obs[_SERVING]:
            return np.array([0.9, 1.0, -1.0])
        return stroke(obs)

    return first_shot
