"""Shared PaddleTennis court geometry, controls and probe scene.

The probe and environment use the same paddle construction, 24-channel
physical observation and side-local action mapping. The environment adds
rally state, contact history and reward bookkeeping.

Frame convention (the P4 contract): the **side-local frame is side A's
world frame**. Side B sees the world through the exact 180-degree court
rotation — positions/velocities/angular velocities mirrored via
:func:`~courtside_dynamics.envs._serve.mirror_for_side`, actions
mirrored on their x/y components before reaching side B's world-frame
paddle interface. One policy can therefore play either side.

Control contract: an action sets the position the paddle goes to. For
both players the paddle moves forward at no more than
:data:`FORWARD_LIMIT`, however far ahead the target is. Physics runs at
0.5 ms, and contact events are read every 2 ms.
"""
from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from courtside_dynamics.assets import asset_path
from courtside_dynamics.envs import _linalg
from courtside_dynamics.envs._base import ball_world_spin, invert_piecewise_target
from courtside_dynamics.envs._paddle import PaddleInterface
from courtside_dynamics.envs._serve import (
    mirror_for_side,
    validate_feed_geometry,
)
from courtside_dynamics.envs._tennis_events import (
    SubstepTennisEventSampler,
    TennisSceneContactIndex,
)
from courtside_dynamics.envs._tennis_physics import CourtGeometry
from courtside_dynamics.envs.tennis_rules import (
    CourtSide,
    RallyStateMachine,
)

#: Probe-frozen court (docs/paddle_tennis_probes_20260802.md §5).
PADDLE_COURT = CourtGeometry(half_length=6.5, half_width=4.115)
NET_HEIGHT = 0.914

#: Probe-frozen paddle placement: bases at x = -/+1.7, damping 8,
#: world-space x workspaces bounded to each half (see paddle_court.xml).
PADDLE_HOME_X = 1.7  # magnitude; side A at -1.7, side B mirrored
SERVE_CLEARANCE = 0.45
SERVE_REDRAWS = 10

#: Physics steps (0.5 ms, see paddle_court.xml) in one 10 ms control step,
#: and between two readings of the contact events.
FRAME_SKIP = 20
STEPS_PER_READING = 4

#: Side-local paddle constants (paddle_court.xml): the x mapping span, and
#: the z slide's local range around base height 1.2.
PADDLE_LOCAL_X_RANGE = (-7.5, -0.1)
PADDLE_LOCAL_Y_SPAN = 3.0
PADDLE_LOCAL_Z = (1.2, -0.9, 2.0)  # base height, low, high

#: The fastest a paddle moves toward the net, in m/s. At this speed the
#: fixed face lands nearly every serve. Without the limit, holding forward
#: swings at 12 m/s and lands none (docs/design_paddle_tennis_ground3.md).
FORWARD_LIMIT = 4.75
#: A paddle that chases a target this many seconds ahead of itself settles
#: at the matching speed: (kv 18 + damping 8) / kp 300, plus half a control
#: step, because the target only moves once per step.
LEAD_S = (18 + 8) / 300 + 0.005

#: Candidate side-relative observation layout, to be frozen by the env
#: definition after the probes (design doc §3 extends the wall-ball
#: template with the opponent paddle's state). All vectors are in the
#: side-local frame; every entry is a plain physical quantity — the
#: rally/reward bookkeeping tail is an env-definition question, not a
#: probe question.
PADDLE_COURT_OBSERVATION_NAMES = (
    *(f"ball_position_{axis}" for axis in "xyz"),
    *(f"ball_linear_velocity_{axis}" for axis in "xyz"),
    *(f"ball_court_spin_{axis}" for axis in "xyz"),
    *(f"own_paddle_position_{axis}" for axis in "xyz"),
    *(f"own_paddle_velocity_{axis}" for axis in "xyz"),
    *(f"opponent_paddle_position_{axis}" for axis in "xyz"),
    *(f"opponent_paddle_velocity_{axis}" for axis in "xyz"),
    *(f"ball_minus_own_paddle_{axis}" for axis in "xyz"),
)


def make_court_paddles(
    model: mujoco.MjModel, data: mujoco.MjData
) -> dict[CourtSide, PaddleInterface]:
    """Both sides use their full mirrored XML workspaces and damping."""
    paddles = {}
    for side in CourtSide:
        player = f"player_{side.label}"
        paddles[side] = PaddleInterface(
            model,
            data,
            home_x=-PADDLE_HOME_X if side is CourtSide.A else PADDLE_HOME_X,
            joint_names=(f"{player}_slide_x", f"{player}_slide_y", f"{player}_slide_z"),
            actuator_names=(
                f"{player}_target_x", f"{player}_target_y", f"{player}_target_z"
            ),
            head_body_name=f"{player}_head",
        )
    return paddles


def court_physical_observation(
    data: mujoco.MjData,
    paddles: dict[CourtSide, PaddleInterface],
    side: CourtSide,
    *,
    ball_position: np.ndarray,
    ball_velocity: np.ndarray,
    ball_spin: np.ndarray,
) -> np.ndarray:
    """Pack the 24 physical channels in the player's frame.

    Mirroring is in-place, so compute the relative position before
    rotating the owned copies of the world-frame readings.
    """
    own, opponent = paddles[side], paddles[side.opponent]
    head = own.position(data)
    world = (
        ball_position,
        ball_velocity,
        ball_spin,
        head,
        own.velocity(data),
        opponent.position(data),
        opponent.velocity(data),
        ball_position - head,
    )
    return np.concatenate([mirror_for_side(vector, side) for vector in world])


def limit_forward(action_x: float, paddle_x: float) -> float:
    """The x action whose target is at most one lead ahead of the paddle.

    ``paddle_x`` is side-local. A target behind the paddle, or closer than
    the lead, is unchanged, so moving back and small steps stay as they are.
    """
    low, high = PADDLE_LOCAL_X_RANGE
    home = -PADDLE_HOME_X
    target = home + action_x * (high - home if action_x >= 0.0 else home - low)
    farthest = paddle_x + FORWARD_LIMIT * LEAD_S
    return invert_piecewise_target(min(target, farthest), low, home, high)


def apply_court_action(
    data: mujoco.MjData,
    paddles: dict[CourtSide, PaddleInterface],
    side: CourtSide,
    local_action: np.ndarray,
) -> np.ndarray:
    """Write one side's local action without mutating the policy's input."""
    action = np.array(local_action, dtype=np.float64)
    world_x = paddles[side].world_x(data)
    paddle_x = world_x if side is CourtSide.A else -world_x
    action[0] = limit_forward(float(action[0]), paddle_x)
    return paddles[side].apply(data, mirror_for_side(action, side))


@dataclass(frozen=True, slots=True)
class PaddleCourtServe:
    """A side-local ballistic serve draw (probe device, per P3).

    All coordinates are side-A-local; :meth:`PaddleCourtScene.serve`
    mirrors for side B. Validated through the shared feed contract on
    the small court.
    """

    # Defaults are the P3-measured primary band (probe doc
    # paddle_tennis_probes_p3_p4_20260802.md): origin 3.25 m behind the
    # net at 9 m/s, 21 degrees. Do not drift them without a probe.
    start_distance_from_net: float = 3.25
    lateral_position: float = 0.0
    height: float = 1.3
    speed: float = 9.0
    elevation_degrees: float = 21.0
    lateral_degrees: float = 0.0
    position_noise: tuple[float, float, float] = (0.25, 0.5, 0.05)
    speed_noise: float = 1.0
    elevation_noise_degrees: float = 3.0
    lateral_noise_degrees: float = 4.0

    def __post_init__(self) -> None:
        validate_feed_geometry(
            kind="serve",
            start_distance_from_net=self.start_distance_from_net,
            lateral_position=self.lateral_position,
            height=self.height,
            position_noise=self.position_noise,
            half_length=PADDLE_COURT.half_length,
            half_width=PADDLE_COURT.half_width,
        )
        for name, value in (
            ("speed", self.speed),
            ("elevation_degrees", self.elevation_degrees),
            ("lateral_degrees", self.lateral_degrees),
            ("speed_noise", self.speed_noise),
            ("elevation_noise_degrees", self.elevation_noise_degrees),
            ("lateral_noise_degrees", self.lateral_noise_degrees),
        ):
            if not np.isfinite(value):
                raise ValueError(f"serve {name} must be finite")
        if self.speed <= 0.0 or not 0.0 <= self.speed_noise < self.speed:
            raise ValueError(
                "serve speed must remain positive across its noise"
            )
        if (
            self.elevation_noise_degrees < 0.0
            or self.lateral_noise_degrees < 0.0
        ):
            raise ValueError("serve angle noise must be non-negative")

        # Reject an impossible launch even before allocating a simulation.
        offset = self._home_offset(
            self.start_distance_from_net, self.lateral_position, self.height
        )
        farthest = np.abs(offset) + self.position_noise
        if _linalg.norm(farthest) < SERVE_CLEARANCE:
            raise ValueError("serve noise box cannot clear the home paddle")

    @staticmethod
    def _home_offset(x: float, y: float, z: float) -> np.ndarray:
        """Distances from the nearest home pose in either serving half."""
        return np.array([abs(x) - PADDLE_HOME_X, y, z - PADDLE_LOCAL_Z[0]])

    def initial_draw(
        self, serving_side: CourtSide, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        """Start clear of both home poses, including custom noisy serves."""
        for _ in range(SERVE_REDRAWS + 1):
            position, velocity = self.draw(serving_side, rng)
            delta = self._home_offset(*position)
            if _linalg.norm(delta) >= SERVE_CLEARANCE:
                return position, velocity
        raise ValueError("serve could not clear the home paddle after retries")

    def draw(
        self, serving_side: CourtSide, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        """Draw one candidate in the serving side's world frame."""
        position_noise = rng.uniform(
            low=-np.asarray(self.position_noise),
            high=np.asarray(self.position_noise),
        )
        speed = float(
            rng.uniform(
                self.speed - self.speed_noise,
                self.speed + self.speed_noise,
            )
        )
        elevation = np.radians(
            rng.uniform(
                self.elevation_degrees - self.elevation_noise_degrees,
                self.elevation_degrees + self.elevation_noise_degrees,
            )
        )
        lateral = np.radians(
            rng.uniform(
                self.lateral_degrees - self.lateral_noise_degrees,
                self.lateral_degrees + self.lateral_noise_degrees,
            )
        )
        position = (
            np.array(
                [
                    -self.start_distance_from_net,
                    self.lateral_position,
                    self.height,
                ]
            )
            + position_noise
        )
        horizontal = speed * np.cos(elevation)
        velocity = np.array(
            [
                horizontal * np.cos(lateral),
                horizontal * np.sin(lateral),
                speed * np.sin(elevation),
            ]
        )
        mirror_for_side(position, serving_side)
        mirror_for_side(velocity, serving_side)
        return position, velocity


class PaddleCourtScene:
    """The compiled paddle court plus its rules/events/paddle wiring."""

    def __init__(self) -> None:
        self.model = mujoco.MjModel.from_xml_path(
            asset_path("paddle_court.xml")
        )
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)

        self.index = TennisSceneContactIndex.from_model(
            self.model, require_robots=False
        )
        self.sampler = SubstepTennisEventSampler(
            self.model, index=self.index, court=PADDLE_COURT
        )
        self.rules = RallyStateMachine(
            serving_side=CourtSide.A, court=PADDLE_COURT
        )
        self.paddles = make_court_paddles(self.model, self.data)
        ball_joint = self.model.joint("ball_free")
        self._ball_qposadr = int(ball_joint.qposadr[0])
        self._ball_dofadr = int(ball_joint.dofadr[0])

    # -- state access ------------------------------------------------------

    def ball_position(self) -> np.ndarray:
        return self.data.qpos[
            self._ball_qposadr : self._ball_qposadr + 3
        ].copy()

    def ball_velocity(self) -> np.ndarray:
        return self.data.qvel[
            self._ball_dofadr : self._ball_dofadr + 3
        ].copy()

    def ball_angular_velocity(self) -> np.ndarray:
        return ball_world_spin(self.data, self._ball_qposadr, self._ball_dofadr)

    def paddle_position(self, side: CourtSide) -> np.ndarray:
        return self.paddles[side].position(self.data)

    def paddle_velocity(self, side: CourtSide) -> np.ndarray:
        return self.paddles[side].velocity(self.data)

    def observation(self, side: CourtSide) -> np.ndarray:
        """The 24 shared physical channels in the player's frame."""
        return court_physical_observation(
            self.data,
            self.paddles,
            CourtSide(side),
            ball_position=self.ball_position(),
            ball_velocity=self.ball_velocity(),
            ball_spin=self.ball_angular_velocity(),
        )

    def apply_action(self, side: CourtSide, local_action: np.ndarray) -> np.ndarray:
        return apply_court_action(self.data, self.paddles, CourtSide(side), local_action)

    # -- serve and stepping ------------------------------------------------

    def serve(
        self,
        serve: PaddleCourtServe,
        *,
        serving_side: CourtSide,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Place and launch the ball for a side-local ballistic serve.

        Returns the world-frame (position, velocity) actually set.
        Resets the rules machine and primes the sampler.
        """
        serving_side = CourtSide(serving_side)
        position, velocity = serve.initial_draw(serving_side, rng)

        mujoco.mj_resetData(self.model, self.data)
        qpos = self.data.qpos
        qvel = self.data.qvel
        qpos[self._ball_qposadr : self._ball_qposadr + 3] = position
        qpos[self._ball_qposadr + 3 : self._ball_qposadr + 7] = [
            1.0,
            0.0,
            0.0,
            0.0,
        ]
        qvel[self._ball_dofadr : self._ball_dofadr + 6] = 0.0
        qvel[self._ball_dofadr : self._ball_dofadr + 3] = velocity
        mujoco.mj_forward(self.model, self.data)

        self.rules = RallyStateMachine(
            serving_side=serving_side, court=PADDLE_COURT
        )
        self.sampler.reset(self.data, ball_side=serving_side)
        return position, velocity

    def step_control_frame(self, control_step: int):
        """Advance one control frame, sampling events at each reading.

        Returns the sampled :class:`TennisStepEventBatch`; callers feed
        it to ``self.rules.advance(batch.events, ...)``.
        """
        self.sampler.begin_control_step(control_step)
        for reading in range(FRAME_SKIP // STEPS_PER_READING):
            mujoco.mj_step(self.model, self.data, STEPS_PER_READING)
            self.sampler.sample_substep(self.data, control_substep=reading)
        return self.sampler.end_control_step()

#: The P1-frozen scripted controller (probe doc §3): commit gap,
#: swing-through past the ball toward the net, strike-height offset
#: below ball center. Frozen best configuration from the P0-P2 sweep.
LEAD_CHARGE_GAP = 0.8
LEAD_CHARGE_SWING = 0.4
LEAD_CHARGE_STRIKE = -0.12

_GRAVITY_MPS2 = 9.81


def lead_charge_local_action(
    ball_position: np.ndarray,
    ball_velocity: np.ndarray,
    paddle_position: np.ndarray,
    *,
    gap: float = LEAD_CHARGE_GAP,
    swing: float = LEAD_CHARGE_SWING,
    strike: float = LEAD_CHARGE_STRIKE,
    x_range: tuple[float, float] = PADDLE_LOCAL_X_RANGE,
) -> np.ndarray:
    """The frozen P1 controller, in the side-local frame.

    A world-frame port of the certification ``lead_charge`` oracle
    (training/ladder_certification.py): yield at neutral park while the
    ball is outgoing (serves launch from the controller's own half and
    pass through the home column -- a ball-tracking park would swat the
    server's own feed), pre-position by tracking y/z while the ball is
    incoming, and once it is within ``gap`` of the paddle, charge with
    a ballistic y/z lead aimed ``strike`` below the projected ball
    height, driving the target ``swing`` beyond the ball toward the
    net. Volleys were legal under the original (now superseded)
    ``volley_rule="legal"`` profile, so unlike the wall-ball oracle
    there is no bounce-count precondition -- which is why this frozen
    controller faults every point under the ground-rules default
    (probe: 100% ``volley_return``); the era's reference is
    :func:`ground_lead_charge_local_action`. Kept frozen verbatim for
    the volley-era artifacts and the P3 instruments.
    """
    home_x = -PADDLE_HOME_X
    x_low, x_high = x_range
    z_base, z_low, z_high = PADDLE_LOCAL_Z

    ball_x, ball_y, ball_z = ball_position
    vx, vy, vz = ball_velocity
    paddle_x = paddle_position[0]
    incoming = vx < -0.1

    if incoming and (ball_x - paddle_x) <= gap:
        target_x = min(ball_x + swing, x_high)
        t_hit = float(
            np.clip((ball_x - paddle_x) / max(0.5, -vx + 2.5), 0.0, 1.2)
        )
        target_y = ball_y + vy * t_hit
        target_z = (
            max(0.25, ball_z + vz * t_hit - 0.5 * _GRAVITY_MPS2 * t_hit**2)
            + strike
        )
    elif incoming:
        target_x = home_x
        target_y = ball_y
        target_z = max(0.25, ball_z)
    else:
        target_x = home_x
        target_y = 0.0
        target_z = z_base

    action_x = invert_piecewise_target(target_x, x_low, home_x, x_high)
    action_y = float(np.clip(target_y / PADDLE_LOCAL_Y_SPAN, -1.0, 1.0))
    action_z = invert_piecewise_target(
        target_z - z_base, z_low, 0.0, z_high
    )
    return np.array([action_x, action_y, action_z], dtype=np.float64)


def scripted_lead_charge_opponent(observation: np.ndarray) -> np.ndarray:
    """The frozen controller as an opponent over a side-local observation.

    Reads the ball state and own-paddle position from the candidate
    observation layout (indices pinned by
    ``PADDLE_COURT_OBSERVATION_NAMES`` and its test). This is the
    signature opponents share -- a frozen SB3 policy drops in as
    ``lambda obs: policy.predict(obs, deterministic=True)[0]`` once P5
    settles whether the wall-ball champions transfer.
    """
    return lead_charge_local_action(
        observation[0:3],   # ball position
        observation[3:6],   # ball linear velocity
        observation[9:12],  # own paddle position
    )


#: Index of the rules ``bounce_count`` in the full PaddleTennis
#: observation (24 physical values, then the rally block: 4 phase
#: one-hots and 5 flags precede it). Pinned against
#: ``PADDLE_TENNIS_OBSERVATION_NAMES`` by the env tests; this module
#: cannot import the env (the env imports this module).
OBS_BOUNCE_COUNT_INDEX = 33
#: Index of the own-relative ``ball_side_is_own`` flag, same layout.
OBS_BALL_SIDE_INDEX = 30
#: Index of the own-relative ``expected_returner_is_own`` flag, same layout.
OBS_RETURNER_INDEX = 29


#: How far behind the predicted landing point the ground oracle waits
#: out an incoming ball's pre-bounce flight, and the bounce height the
#: landing prediction solves for (the ball's radius).
GROUND_WAIT_MARGIN = 0.9
_BALL_BOUNCE_HEIGHT = 0.07


#: The ground stroke's swing-through before the forward limit: soft,
#: because a 6.5 m court must catch the return (at 0.4 every stroke was
#: long). :func:`scripted_ground_opponent` sends full forward instead.
GROUND_SWING = 0.1


def ground_lead_charge_local_action(
    ball_position: np.ndarray,
    ball_velocity: np.ndarray,
    paddle_position: np.ndarray,
    *,
    bounce_count: float,
    ball_on_own_side: float = 0.0,
    wait_margin: float = GROUND_WAIT_MARGIN,
    gap: float = LEAD_CHARGE_GAP,
    swing: float = GROUND_SWING,
    strike: float = LEAD_CHARGE_STRIKE,
    x_range: tuple[float, float] = PADDLE_LOCAL_X_RANGE,
) -> np.ndarray:
    """The ground-rules era's oracle: wait behind the bounce, then charge.

    Restores the wall-ball certification oracle's
    ``floor_bounce_count >= 1`` charge precondition that the P1 port
    deliberately dropped ("volleys are legal on this court") -- and
    fixes the two failure modes the ground-rules bring-up measured:

    - the frozen port's pre-positioning tracks the ball's y/z at the
      home column, INSIDE the incoming serve's descent path, so under
      ``require_bounce_before_return`` the passive touch is an
      instant VOLLEY_RETURN fault (under the old profile it was a
      silent volley -- the P1-era oracle's returns were largely
      volleys);
    - charging a post-bounce ball from a fixed deep park slams a
      high, fast ball flat and long (0/12 confirmed returns across
      the whole swing x strike calibration grid at swing >= 0.3; the
      misses land mean 11.0 m from the net, so the fix is the soft
      ``GROUND_SWING``, not aim);
    - the frozen post-hit recovery races back to the home column,
      chasing straight through the soft outgoing return's path
      (double_hit 9-12/16 in the swing sweep) -- so while the ball is
      outgoing on the hitter's own side (``ball_on_own_side``), the
      controller HOLDS position with the face dropped low, and only
      re-homes once the ball has crossed.

    So the controller ballistically predicts the landing point (the
    wall-ball ``run_up`` instrument), waits ``wait_margin`` behind it
    with the face LOW, and charges the frozen ``lead_charge`` logic
    only after the bounce -- meeting the ball low on the rise, where
    the fixed +10-degree face supplies the loft (the P0-P2 measured
    strike-height control channel).
    """
    incoming = float(ball_velocity[0]) < -0.1
    if not incoming and ball_on_own_side >= 0.5:
        # Own soft return still outbound: hold ground, face low --
        # never chase it toward the net.
        x_low, x_high = x_range
        z_base, z_low, z_high = PADDLE_LOCAL_Z
        action_x = invert_piecewise_target(
            float(np.clip(float(paddle_position[0]), x_low, x_high)),
            x_low,
            -PADDLE_HOME_X,
            x_high,
        )
        action_z = invert_piecewise_target(
            0.25 - z_base, z_low, 0.0, z_high
        )
        return np.array([action_x, 0.0, action_z], dtype=np.float64)
    if incoming and bounce_count < 1.0:
        x_low, x_high = x_range
        z_base, z_low, z_high = PADDLE_LOCAL_Z
        ball_x, ball_y, ball_z = (float(v) for v in ball_position[:3])
        vx, vy, vz = (float(v) for v in ball_velocity[:3])
        drop = max(0.0, ball_z - _BALL_BOUNCE_HEIGHT)
        t_land = (
            vz + float(np.sqrt(vz * vz + 2.0 * _GRAVITY_MPS2 * drop))
        ) / _GRAVITY_MPS2
        land_x = ball_x + vx * t_land
        land_y = ball_y + vy * t_land
        wait_x = land_x - wait_margin
        wait_y = land_y
        if land_x < x_low + 0.3:
            # Workspace-margin collapse: the ball lands within 0.3 m
            # of the paddle's deepest reach (or beyond it), so a
            # y-tracking low face pinned at x_low sits in the descent
            # path and self-volleys (the probe's measured 1/100
            # receiver fault, seed 5117: landing 6.32 vs reach 6.4).
            # Dodge laterally for just these; an ordinary clipped
            # wait with >= 0.3 m of margin keeps the y-track (a
            # broader dodge trigger measurably degraded deep-serve
            # returns: ge1 97% -> 82% on the probe block).
            wait_y = land_y + (0.6 if land_y <= 0.0 else -0.6)
        action_x = invert_piecewise_target(
            float(np.clip(wait_x, x_low, x_high)),
            x_low,
            -PADDLE_HOME_X,
            x_high,
        )
        action_y = float(
            np.clip(wait_y / PADDLE_LOCAL_Y_SPAN, -1.0, 1.0)
        )
        action_z = invert_piecewise_target(
            0.25 - z_base, z_low, 0.0, z_high
        )
        return np.array([action_x, action_y, action_z], dtype=np.float64)
    return lead_charge_local_action(
        ball_position,
        ball_velocity,
        paddle_position,
        gap=gap,
        swing=swing,
        strike=strike,
        x_range=x_range,
    )


def _ground_action(observation: np.ndarray) -> np.ndarray:
    """:func:`ground_lead_charge_local_action` over the full observation."""
    return ground_lead_charge_local_action(
        observation[0:3],
        observation[3:6],
        observation[9:12],
        bounce_count=float(observation[OBS_BOUNCE_COUNT_INDEX]),
        ball_on_own_side=float(observation[OBS_BALL_SIDE_INDEX]),
    )


def _must_hit(observation: np.ndarray) -> bool:
    """The ball has bounced on this side and is this player's to return."""
    return bool(
        observation[OBS_BOUNCE_COUNT_INDEX] >= 1.0
        and observation[OBS_RETURNER_INDEX] > 0.0
        and observation[OBS_BALL_SIDE_INDEX] > 0.0
        and observation[3] < -0.1  # the ball's side-local x velocity
    )


def scripted_ground_opponent(observation: np.ndarray) -> np.ndarray:
    """The standard scripted player, over the full 48-value observation.

    It waits behind the bounce like :func:`ground_lead_charge_local_action`
    and then sends full forward until it hits the ball. The forward limit
    sets the speed of the stroke. The softer stroke that this player used
    before the limit does not reach that speed, and its rallies collapse.
    """
    action = _ground_action(observation)
    if _must_hit(observation):
        action[0] = 1.0
    return action


def scripted_block_witness(observation: np.ndarray) -> np.ndarray:
    """Reaches the ball like the scripted player, but never swings.

    From the bounce on it holds its depth, so the ball bounces off a paddle
    at rest and hardly any return lands. It is the "hits, then misses"
    player of the contact-shaping probe and of the tests. A hard swing did
    that before the forward limit. Now holding forward rallies.
    """
    action = _ground_action(observation)
    if _must_hit(observation):
        low, high = PADDLE_LOCAL_X_RANGE
        action[0] = invert_piecewise_target(
            float(observation[9]), low, -PADDLE_HOME_X, high
        )
    return action


def scripted_lob_witness(observation: np.ndarray) -> np.ndarray:
    """Hits the ball out: the standard stroke, but rising into the ball.

    Forward speed alone no longer sends a ball out. Raising the paddle as
    the ball arrives does, on about four of five hits. The tests use it for
    points that end beyond the far baseline.
    """
    action = scripted_ground_opponent(observation)
    if _must_hit(observation) and observation[0] - observation[9] < 0.65:
        action[2] = 1.0
    return action


def scripted_statue_witness(_observation: np.ndarray) -> np.ndarray:
    """The do-nothing witness: zero action every step (targets the
    home column). The statue-economics reference of the n-point and
    reach-shaping probe batteries; frozen here so tools and tests
    measure the same policy."""
    return np.zeros(3)


def scripted_reach_camper_witness(_observation: np.ndarray) -> np.ndarray:
    """The reach-shaping anti-farming witness: parked at the serve
    landing depth (side-local x ≈ −4.55, action −0.491 on the
    piecewise x map) and ~1 m off the ball line (y action 0.33), so
    qualifying bounces pay proximity while the ball never reaches the
    paddle face. Calibrated at RS1 bring-up (payments in 94% of
    episodes, zero hits on the 5500 block); a serve-config change
    invalidates this constant — recalibrate, in one place, here."""
    return np.array([-0.491, 0.33, 0.0])


def net_patting_local_action(
    ball_position: np.ndarray,
    ball_velocity: np.ndarray,
    paddle_position: np.ndarray,
    *,
    net_gap: float = 0.45,
    strike_below: float = 0.15,
) -> np.ndarray:
    """Adversarial probe controller: reproduce the close-net volley loop.

    The first learned GPU run (20260803_004559) maximized cooperative
    return rate by patting the ball across the net at close range (a
    crossing every ~14 control steps, 91.6% of time in
    ``return_in_flight``). This scripted approximation exists so the
    ground-rules probe can measure volley-style net play with a
    reproducible instrument: park ``net_gap`` behind the net, track
    the ball's y, rise ``strike_below`` under the incoming ball (the
    fixed +10-degree pitch lifts each touch back over), and retract
    low while the ball is outgoing so the face never double-touches.
    It volleys every return it makes; it does NOT reproduce the
    learned loop's cadence or persistence (bring-up measured ~1.4
    crossings at a ~97-step cadence under the legal profile before a
    net or crossing fault) -- the loop's full signature remains
    documented by the GPU run itself. Not a frozen reference
    controller: an exploit-style witness.
    """
    x_low, x_high = PADDLE_LOCAL_X_RANGE
    z_base, z_low, z_high = PADDLE_LOCAL_Z

    incoming = float(ball_velocity[0]) < -0.05
    target_x = max(x_low, min(-net_gap, x_high))
    target_y = float(ball_position[1])
    target_z = (
        max(0.25, float(ball_position[2]) - strike_below)
        if incoming
        else 0.25
    )

    action_x = invert_piecewise_target(target_x, x_low, -PADDLE_HOME_X, x_high)
    action_y = float(np.clip(target_y / PADDLE_LOCAL_Y_SPAN, -1.0, 1.0))
    action_z = invert_piecewise_target(
        target_z - z_base, z_low, 0.0, z_high
    )
    return np.array([action_x, action_y, action_z], dtype=np.float64)


def scripted_net_patting_opponent(observation: np.ndarray) -> np.ndarray:
    """The exploit witness over a side-local observation."""
    return net_patting_local_action(
        observation[0:3],
        observation[3:6],
        observation[9:12],
    )
