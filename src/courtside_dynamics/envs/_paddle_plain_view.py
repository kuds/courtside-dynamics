"""PaddleTennis seen without the flags that tell a serve from a return.

A trial for the runs planned in docs/paddle_plain_view.md. The game, its
rules and the scripted opponent are those of ``PaddleTennisEnv``. Only the
policy's observation differs: ten of its 48 values are always 0. What is
left says whose ball it is, on which side it is and whether it has bounced,
which is all that the scripted player uses besides the physics.

The observation has its own id, so a policy trained on one view never loads
under the other.
"""

from __future__ import annotations

import numpy as np

from courtside_dynamics.envs.paddle_tennis import (
    PADDLE_TENNIS_OBSERVATION_NAMES,
    PaddleTennisEnv,
)

#: They differ between a ball that the opponent serves and one that it
#: returns, or only say what led up to the ball.
HIDDEN = (
    "rally_phase_initial_feed",
    "rally_phase_awaiting_return",
    "rally_phase_return_in_flight",
    "rally_phase_terminal",
    "own_is_serving",
    "feed_crossed_net",
    "pending_return_crossed_net",
    "rally_count",
    "contact_latched_opponent_racket",
    "contact_release_progress_opponent_racket",
)
_HIDDEN = [PADDLE_TENNIS_OBSERVATION_NAMES.index(name) for name in HIDDEN]


class PlainViewEnv(PaddleTennisEnv):
    """The same game, with every ball to the policy labelled alike."""

    observation_id = "paddle-world-spin/2-plain"

    def _get_obs(self) -> np.ndarray:
        observation = super()._get_obs()
        observation[_HIDDEN] = 0.0
        return observation
