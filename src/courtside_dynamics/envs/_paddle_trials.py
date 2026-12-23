"""PaddleTennis with the next version's ball and court, and three forward controls.

These environments exist for the control test planned in
docs/design_paddle_tennis_ground3.md. The control that wins moves into
``PaddleTennisEnv`` and this module is removed. Each control has its own
task id, so a policy trained under one never loads under another.

Two things differ from today's task in all three. The ball bounces evenly:
its contact is softer and the physics step is 0.5 ms, while events are
still read every 2 ms. And both paddles can move back to 7.5 m from the
net instead of 6.4 m.
"""

from __future__ import annotations

from typing import Any

import mujoco
import numpy as np

from courtside_dynamics.envs._base import invert_piecewise_target
from courtside_dynamics.envs._paddle_court import (
    OBS_BALL_SIDE_INDEX,
    OBS_BOUNCE_COUNT_INDEX,
    PADDLE_HOME_X,
    PADDLE_LOCAL_X_RANGE,
    ground_lead_charge_local_action,
)
from courtside_dynamics.envs.paddle_tennis import (
    PADDLE_TENNIS_OBSERVATION_NAMES,
    PaddleTennisEnv,
)
from courtside_dynamics.envs.tennis_rules import CourtSide

#: Side-local x range of both paddles.
TRIAL_X_RANGE = (-7.5, PADDLE_LOCAL_X_RANGE[1])
#: A paddle that chases a target this many seconds ahead of itself settles
#: at the matching speed: (kv 18 + damping 8) / kp 300, plus half a control
#: step, because the target only moves once per step.
LEAD_S = (18 + 8) / 300 + 0.005
#: The forward limit's top speed, and the speed command's at 1 and -1.
FORWARD_LIMIT = 4.75
FULL_SPEED = 5.0
#: The scripted player's stroke under the speed command.
STROKE_SPEED = 4.5

_OWN_X = PADDLE_TENNIS_OBSERVATION_NAMES.index("own_paddle_position_x")
_BALL_VX = PADDLE_TENNIS_OBSERVATION_NAMES.index("ball_linear_velocity_x")
_RETURNER = PADDLE_TENNIS_OBSERVATION_NAMES.index("expected_returner_is_own")


def _target_x(action_x: float) -> float:
    """The side-local position that a position command asks for."""
    low, high = TRIAL_X_RANGE
    home = -PADDLE_HOME_X
    return home + action_x * (high - home if action_x >= 0.0 else home - low)


def _action_x(target_x: float) -> float:
    """The position command for a side-local position, inside the range."""
    low, high = TRIAL_X_RANGE
    return invert_piecewise_target(target_x, low, -PADDLE_HOME_X, high)


def _must_hit(observation: np.ndarray) -> bool:
    """The ball has bounced on this side and is this player's to return."""
    return bool(
        observation[OBS_BOUNCE_COUNT_INDEX] >= 1.0
        and observation[_RETURNER] > 0.0
        and observation[OBS_BALL_SIDE_INDEX] > 0.0
        and observation[_BALL_VX] < -0.1
    )


def _position_player(observation: np.ndarray) -> np.ndarray:
    """``scripted_ground_opponent`` on the longer court."""
    return ground_lead_charge_local_action(
        observation[0:3],
        observation[3:6],
        observation[9:12],
        bounce_count=float(observation[OBS_BOUNCE_COUNT_INDEX]),
        ball_on_own_side=float(observation[OBS_BALL_SIDE_INDEX]),
        x_range=TRIAL_X_RANGE,
    )


def _limit_player(observation: np.ndarray) -> np.ndarray:
    """Full forward from the bounce to the hit."""
    action = _position_player(observation)
    if _must_hit(observation):
        action[0] = 1.0
    return action


def _speed_player(observation: np.ndarray) -> np.ndarray:
    """A steady stroke, and otherwise the speed that leads to the same target."""
    action = _position_player(observation)
    if _must_hit(observation):
        action[0] = STROKE_SPEED / FULL_SPEED
    else:
        distance = _target_x(action[0]) - float(observation[_OWN_X])
        action[0] = np.clip(distance / (FULL_SPEED * LEAD_S), -1.0, 1.0)
    return action


class PositionTrialEnv(PaddleTennisEnv):
    """The new ball and court with today's control: x commands a position."""

    task_id = "paddle-tennis-ground/3-trial-position"
    steps_per_reading = 4
    scripted_player = staticmethod(_position_player)

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**{"frame_skip": 20, **kwargs})

    def _initialize_simulation(self) -> tuple[mujoco.MjModel, mujoco.MjData]:
        model, data = super()._initialize_simulation()
        model.opt.timestep = 0.0005
        model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        ball = model.geom("ball_geom").id
        model.geom_solref[ball] = (0.0133, 0.18)
        model.geom_solimp[ball, :3] = (0.01, 0.99, 0.01)
        back = -TRIAL_X_RANGE[0] - PADDLE_HOME_X
        for player, limit, value in (("a", 0, -back), ("b", 1, back)):
            model.jnt_range[model.joint(f"player_{player}_slide_x").id, limit] = value
            actuator = model.actuator(f"player_{player}_target_x").id
            model.actuator_ctrlrange[actuator, limit] = value
        return model, data

    def _forward_command(self, action_x: float, paddle_x: float) -> float:
        """Turn one player's x action into a position command."""
        del paddle_x
        return action_x

    def _apply_side_action(self, side: CourtSide, local_action: np.ndarray) -> None:
        action = np.array(local_action, dtype=np.float64)
        world_x = self._paddles[side].world_x(self.data)
        paddle_x = world_x if side is CourtSide.A else -world_x
        action[0] = self._forward_command(float(action[0]), paddle_x)
        super()._apply_side_action(side, action)


class LimitTrialEnv(PositionTrialEnv):
    """x commands a position, but the paddle moves forward at 4.75 m/s at most."""

    task_id = "paddle-tennis-ground/3-trial-limit"
    scripted_player = staticmethod(_limit_player)

    def _forward_command(self, action_x: float, paddle_x: float) -> float:
        farthest = paddle_x + FORWARD_LIMIT * LEAD_S
        return _action_x(min(_target_x(action_x), farthest))


class SpeedTrialEnv(PositionTrialEnv):
    """x commands a speed: 0 stops the paddle, 1 and -1 move it at 5 m/s."""

    task_id = "paddle-tennis-ground/3-trial-speed"
    scripted_player = staticmethod(_speed_player)

    def _forward_command(self, action_x: float, paddle_x: float) -> float:
        return _action_x(paddle_x + action_x * FULL_SPEED * LEAD_S)


#: The arms of the control test.
TRIAL_ENVS: dict[str, type[PaddleTennisEnv]] = {
    "position": PositionTrialEnv,
    "limit": LimitTrialEnv,
    "speed": SpeedTrialEnv,
}
