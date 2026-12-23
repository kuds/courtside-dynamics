"""PaddleTennis: 1v1 cooperative rally on the probe-frozen paddle court.

The game is docs/design_paddle_tennis.md, its court and serve come from
the first probes (docs/paddle_tennis_probes_20260802.md and
docs/paddle_tennis_probes_p3_p4_20260802.md). The ball, the back edge and
the forward limit are version 3 (docs/design_paddle_tennis_ground3.md):

- **Court**: half-length 6.5 m, regulation 0.914 m net, singles width
  ±4.115 m (``assets/paddle_court.xml``). A paddle can go back to 7.5 m
  from the net, 1 m behind the baseline.
- **Ball**: the wall-ball ball, with a contact that keeps about 0.61 of
  its speed at every bounce.
- **Paddles**: an action sets the position a paddle goes to. For both
  players it moves forward at no more than 4.75 m/s.
- **Task**: cooperative rally against an opponent controller on side
  B. The policy plays side A through the familiar normalized 3-action
  paddle interface; every rules-confirmed legal return — by either
  side, this is *cooperative* play — pays ``+return_reward``. A fault
  ending the point pays ``-fault_penalty`` (whichever side faulted:
  the pair keeps the rally alive together, exactly the shared-outcome
  design of ``HumanoidTennisCoopEnv``'s rally target), and unsafe or
  non-finite physics pays ``-unsafe_physics_penalty``.
- **Ground rules** (the era default, ``volley_rule="fault"``):
  striking the incoming ball before it bounces on your side is a
  ``VOLLEY_RETURN`` fault — the first learned run maximized return
  rate with a close-net volley loop, and one bounce per exchange puts
  a physical floor under the rally cadence
  (docs/paddle_tennis_ground_rules_20260803.md). ``"legal"``
  reproduces the superseded volley era.
- **Serve**: the P3-measured band (origin 3.25 m behind the net,
  9 m/s, 21°, probe-standard jitter — 100% legal, mean landing
  4.55 m; the ground pair returns 97-99% of serves). One point per
  episode; the serving side alternates on every unseeded reset and
  restarts at side A on a seeded one (``options={"serve_side": ...}``
  forces it), matching the humanoid env's alternation contract. The
  episode terminates when the rules machine terminates the point and
  truncates at ``episode_len``.
- **Opponent**: side B is driven through the side-relative mirror by
  ``opponent_controller`` (default: the era's rule-matched scripted
  controller — the bounce-waiting ground oracle under
  ``volley_rule="fault"``, the frozen ``lead_charge`` port under
  ``"legal"``). A frozen policy drops in via the same
  observation-in/action-out signature once probe P5 settles champion
  transfer.

Observation (48 values, all side-A-local; probe P4 pinned the
mirroring identity of the physical block bit-for-bit):

- ``[0:24]``   physical state: ball position/velocity/spin, own and
  opponent paddle position/velocity, ball-minus-own-paddle;
- ``[24:36]``  rally state: phase one-hot, serving/returner/ball-side
  flags (own-relative), feed and pending-return crossing flags,
  bounce count, rally count, episode remaining fraction;
- ``[36:48]``  contact-latch and release-progress state for the six
  live channels (own racket, opponent racket, court, net, own
  racket–net, opponent racket–net) — the sampler's rising-edge
  suppression state, exposed so the observation stays Markov, the
  same reasoning as the humanoid env's contact tail.

Recipes normalize the continuous physical block ``[0:24]`` and leave
the bounded tail raw (the humanoid convention: freshly active flags
must not inherit near-zero variance from a transferred normalizer).
"""

from __future__ import annotations

import copy
import hashlib
import pickle
from collections.abc import Callable, Mapping
from dataclasses import asdict
from typing import Any

import mujoco
import numpy as np
from gymnasium import utils
from gymnasium.spaces import Box

from courtside_dynamics.assets import asset_path
from courtside_dynamics.envs import _linalg
from courtside_dynamics.envs._base import (
    CourtsideMujocoEnv,
    ball_world_spin,
    finite_nonnegative,
    finite_positive,
)
from courtside_dynamics.envs._paddle_court import (
    FRAME_SKIP,
    PADDLE_COURT,
    PADDLE_COURT_OBSERVATION_NAMES,
    SERVE_CLEARANCE,
    SERVE_REDRAWS,
    STEPS_PER_READING,
    PaddleCourtServe,
    apply_court_action,
    court_physical_observation,
    make_court_paddles,
    scripted_ground_opponent,
    scripted_lead_charge_opponent,
)
from courtside_dynamics.envs._tennis_events import (
    TENNIS_CONTACT_CHANNELS,
    SubstepTennisEventSampler,
    TennisSceneContactIndex,
    TennisStepEventBatch,
)
from courtside_dynamics.envs.tennis_rules import (
    CONTACT_EVENT_KINDS,
    TERMINATION_REASON_NAMES,
    CourtSide,
    RallyEvent,
    RallyEventKind,
    RallyPhase,
    RallyRules,
    RallyStateMachine,
    RallyTransition,
    TerminationReason,
)
from courtside_dynamics.task_identity import (
    UNRECORDED_ENV_DEFAULTS,
    check_task_identity,
)

#: The six sampler channels that exist on a robot-free court, as
#: indices into ``TENNIS_CONTACT_CHANNELS`` (the humanoid channels are
#: structurally zero here and are not observed).
_LIVE_CHANNEL_INDICES = tuple(
    TENNIS_CONTACT_CHANNELS.index(name)
    for name in (
        "ball_racket_a",
        "ball_racket_b",
        "ball_court",
        "ball_net",
        "racket_a_net",
        "racket_b_net",
    )
)
#: The same channels viewed from side B: own/opponent rackets swap.
_LIVE_CHANNEL_INDICES_MIRRORED = tuple(
    TENNIS_CONTACT_CHANNELS.index(name)
    for name in (
        "ball_racket_b",
        "ball_racket_a",
        "ball_court",
        "ball_net",
        "racket_b_net",
        "racket_a_net",
    )
)

_SAFETY_REASONS = {
    RallyEventKind.NONFINITE_STATE: TerminationReason.NONFINITE_STATE,
    RallyEventKind.UNSAFE_PHYSICS: TerminationReason.UNSAFE_PHYSICS,
}
_UNSAFE_REASONS = frozenset(_SAFETY_REASONS.values())
_CONTACT_KEYS = tuple(
    (kind, f"point_contact_peak_{kind.value}", f"episode_contact_peak_{kind.value}")
    for kind in RallyEventKind
    if kind in CONTACT_EVENT_KINDS
)

#: Termination-reason groups exposed as ``term_*`` info flags (the
#: wall-ball convention: exactly one is 1 on a terminal step).
_TERM_GROUPS: tuple[tuple[str, frozenset[TerminationReason]], ...] = (
    ("term_out_of_bounds", frozenset({TerminationReason.OUT_OF_BOUNDS})),
    ("term_ball_net", frozenset({TerminationReason.BALL_NET})),
    ("term_second_bounce", frozenset({TerminationReason.SECOND_BOUNCE})),
    (
        "term_failed_to_cross",
        frozenset({TerminationReason.FAILED_TO_CROSS}),
    ),
    (
        "term_illegal_hit",
        frozenset(
            {
                TerminationReason.WRONG_HITTER,
                TerminationReason.DOUBLE_HIT,
                TerminationReason.PREMATURE_HIT,
                TerminationReason.SIMULTANEOUS_RACKET_CONTACT,
                TerminationReason.REVERSE_CROSSING,
            }
        ),
    ),
    (
        "term_net_touch",
        frozenset(
            {
                TerminationReason.RACKET_A_NET,
                TerminationReason.RACKET_B_NET,
            }
        ),
    ),
    ("term_volley", frozenset({TerminationReason.VOLLEY_RETURN})),
    ("term_nonfinite", _UNSAFE_REASONS),
)

_PHYSICAL_NAMES = PADDLE_COURT_OBSERVATION_NAMES

_RALLY_NAMES = (
    *(f"rally_phase_{phase.name.lower()}" for phase in RallyPhase),
    "own_is_serving",
    "expected_returner_is_own",
    "ball_side_is_own",
    "feed_crossed_net",
    "pending_return_crossed_net",
    "bounce_count",
    "rally_count",
    "episode_remaining_fraction",
)

_CONTACT_CHANNEL_LABELS = (
    "own_racket",
    "opponent_racket",
    "court",
    "net",
    "own_racket_net",
    "opponent_racket_net",
)
_CONTACT_NAMES = tuple(
    f"contact_latched_{label}" for label in _CONTACT_CHANNEL_LABELS
) + tuple(f"contact_release_progress_{label}" for label in _CONTACT_CHANNEL_LABELS)

PADDLE_TENNIS_OBSERVATION_NAMES = _PHYSICAL_NAMES + _RALLY_NAMES + _CONTACT_NAMES

#: Slice of the observation the recipes normalize (the continuous
#: physical block); the bounded rally/contact tail stays raw.
PADDLE_TENNIS_NORMALIZED_SLICE = slice(0, len(_PHYSICAL_NAMES))

PADDLE_TENNIS_ACTION_NAMES = ("target_x", "target_y", "target_z")

OpponentController = Callable[[np.ndarray], np.ndarray]


def is_drill_approach(ball_x: float, ball_vx: float) -> bool:
    """A pre-crossing k=2 candidate heading back to the policy from side B."""
    return ball_x > 0.05 and ball_vx < -1.0


class IneligibleDrill(ValueError):
    """A recorded scenario that must not enter the training distribution."""

    def __init__(self, code: str, reason: str):
        super().__init__(reason)
        self.code = code


class PaddleTennisEnv(CourtsideMujocoEnv, utils.EzPickle):
    """Cooperative 1v1 paddle rally on the probe-frozen court."""

    task_id = "paddle-tennis-ground/3"
    observation_id = "paddle-world-spin/2"

    #: The reference player for this task's rules and paddle control. It
    #: maps a side-local observation to an action, so it can play either side.
    scripted_player: OpponentController = staticmethod(scripted_ground_opponent)

    # volley_rule is compiled into the rules machine at construction.
    live_settings = CourtsideMujocoEnv.live_settings | {
        "court_style",
        "points_per_episode",
    }

    #: Rally-rule profiles: "fault" (the ground-rules era default;
    #: striking the incoming ball pre-bounce is a VOLLEY_RETURN fault)
    #: and "legal" (the original freeze; volleys confirm returns --
    #: reproduces the first-run volley-loop era).
    _VOLLEY_RULES = ("fault", "legal")

    #: How ``reach_shaping`` pays (docs/paddle_reach_reward.md):
    #: "bounce" (the default) pays once, by the paddle's horizontal
    #: distance to the bounce, and is refunded without a legal hit;
    #: "approach" pays for closing in on the ball itself after the
    #: bounce and is never refunded.
    _REACH_MODES = ("bounce", "approach")

    #: The two D2 launch arms of docs/design_paddle_tennis_k2_drill.md
    #: (the maintainer's fork; both stay selectable until the freeze):
    #: "feed" relaunches the harvested physics as a fresh side-B feed,
    #: "full" restores the harvested rally context (rules machine +
    #: event sampler) along with the physics.
    _DRILL_CONTEXTS = ("feed", "full")

    #: The harvest artifact schema this env consumes
    #: (tools/paddle_tennis_k2_harvest.py).
    DRILL_LIBRARY_SCHEMA = "k2-drill-library-v1"

    def __init__(
        self,
        episode_len: int = 1500,
        serve_config: PaddleCourtServe | Mapping[str, Any] | None = None,
        opponent_controller: OpponentController | None = None,
        court_style: str = "diagnostic",
        volley_rule: str = "fault",
        return_reward: float = 1.0,
        fault_penalty: float = 1.0,
        unsafe_physics_penalty: float = 2.0,
        contact_shaping: float = 0.0,
        reach_shaping: float = 0.0,
        reach_shaping_radius: float = 3.0,
        reach_mode: str = "bounce",
        crossing_shaping: float = 0.0,
        crossing_shaping_radius: float = 12.0,
        hold_shaping: float = 0.0,
        hold_shaping_travel: float = 4.0,
        points_per_episode: int | None = 1,
        drill_library: str | None = None,
        drill_fraction: float = 0.0,
        drill_context: str = "feed",
        deep_contact_depth: float = 5.5,
        **kwargs: Any,
    ) -> None:
        # Persist the full custom feed as constructor data. A dataclass repr
        # in config.json would lose the ability to replay a training task.
        if isinstance(serve_config, Mapping):
            fields = dict(serve_config)
            if "position_noise" in fields:
                fields["position_noise"] = tuple(fields["position_noise"])
            serve_config = PaddleCourtServe(**fields)
        if reach_mode not in self._REACH_MODES:
            raise ValueError(
                f"reach_mode must be one of {self._REACH_MODES}, got {reach_mode!r}"
            )
        # Recorded only when they differ from the default. The default
        # build is the same environment as before these options existed,
        # so its recorded kwargs, and the paddle-npoint@v5 fingerprint
        # computed from them, must stay the same too.
        later_options = {
            "reach_mode": reach_mode,
            "crossing_shaping": crossing_shaping,
            "crossing_shaping_radius": crossing_shaping_radius,
        }
        recorded_options = {
            name: value
            for name, value in later_options.items()
            if value != UNRECORDED_ENV_DEFAULTS[name]
        }
        utils.EzPickle.__init__(
            self,
            episode_len=episode_len,
            serve_config=asdict(serve_config) if serve_config is not None else None,
            opponent_controller=opponent_controller,
            court_style=court_style,
            volley_rule=volley_rule,
            return_reward=return_reward,
            fault_penalty=fault_penalty,
            unsafe_physics_penalty=unsafe_physics_penalty,
            contact_shaping=contact_shaping,
            reach_shaping=reach_shaping,
            reach_shaping_radius=reach_shaping_radius,
            hold_shaping=hold_shaping,
            hold_shaping_travel=hold_shaping_travel,
            points_per_episode=points_per_episode,
            drill_library=drill_library,
            drill_fraction=drill_fraction,
            drill_context=drill_context,
            deep_contact_depth=deep_contact_depth,
            **recorded_options,
            **kwargs,
        )
        if volley_rule not in self._VOLLEY_RULES:
            raise ValueError(
                f"volley_rule must be one of {self._VOLLEY_RULES}, got {volley_rule!r}"
            )
        self.return_reward = finite_nonnegative("return_reward", return_reward)
        self.fault_penalty = finite_nonnegative("fault_penalty", fault_penalty)
        self.unsafe_physics_penalty = finite_nonnegative(
            "unsafe_physics_penalty", unsafe_physics_penalty
        )
        # Escrowed contact shaping (side A only; default off keeps the
        # frozen task definition — docs/design_paddle_tennis_contact_shaping.md):
        # pay at a legal policy hit, keep on that hit's confirmed
        # return, claw back on EVERY episode ending.
        self.contact_shaping = finite_nonnegative("contact_shaping", contact_shaping)
        self._pending_shaping = 0.0
        # Escrowed reach shaping (side A only; default off keeps the
        # frozen task definition — docs/design_paddle_tennis_reach_shaping.md):
        # pay at the incoming ball's live first bounce on side A,
        # proportional to the paddle's proximity; keep on the side-A
        # legal hit that takes the opportunity; claw back whatever is
        # pending at EVERY ending — point boundaries included.
        self.reach_shaping = finite_nonnegative("reach_shaping", reach_shaping)
        radius = float(reach_shaping_radius)
        if not np.isfinite(radius) or radius <= 0.0:
            raise ValueError(
                "reach_shaping_radius must be finite and positive, "
                f"got {reach_shaping_radius!r}"
            )
        self.reach_shaping_radius = radius
        self._pending_reach = 0.0
        self.reach_mode = reach_mode
        # reach_mode="approach": what the current incoming ball has paid
        # so far. None = no ball to approach (before A's live first
        # bounce, after A's legal hit, and between points).
        self._approach_paid: float | None = None
        # Pay for side A's shots that get over the net, graded by where
        # they land (side A only; default off). Paid once, at the
        # landing, and never refunded: docs/paddle_shot_reward.md.
        self.crossing_shaping = finite_nonnegative("crossing_shaping", crossing_shaping)
        self.crossing_shaping_radius = finite_positive(
            "crossing_shaping_radius", crossing_shaping_radius
        )
        # Escrowed post-swing hold (side A only; default off keeps the
        # frozen task definition —
        # docs/design_paddle_tennis_postswing_hold.md): the policy's
        # legal hit arms a travel-metered window; the opponent's
        # return strike pays by how little the paddle wandered while
        # the shot was away; the NEXT side-A legal hit — by
        # construction the k=2 hit — keeps the advance; every ending
        # path claws back whatever is pending.
        self.hold_shaping = finite_nonnegative("hold_shaping", hold_shaping)
        travel_budget = float(hold_shaping_travel)
        if not np.isfinite(travel_budget) or travel_budget <= 0.0:
            raise ValueError(
                "hold_shaping_travel must be finite and positive, "
                f"got {hold_shaping_travel!r}"
            )
        self.hold_shaping_travel = travel_budget
        self._pending_hold = 0.0
        # ``None`` = no armed window; a tuple = the last recorded
        # side-A paddle-head XY, from which the next step's path
        # increment is measured.
        self._hold_anchor_xy: tuple[float, float] | None = None
        self._hold_travel = 0.0
        # n-point continuous play (docs/design_paddle_tennis_npoint.md):
        # 1 = the frozen one-point episode (default, bit-identical);
        # None = as many points as fit the step cap; ints >= 2 exist
        # for probes. Rally faults inside a multi-point episode pay
        # their penalty and relaunch the next point with both paddles
        # where play left them.
        self.points_per_episode = points_per_episode
        self._points_played = 0
        self._crossings_base = 0
        # The step-time crossings formula's continuity offset. It
        # equals _crossings_base everywhere except during a
        # full-context drilled point, where it absorbs the restored
        # rules machine's harvested crossing count so the episode
        # counter never jumps — while _crossings_base keeps its
        # published completed_point_crossings meaning untouched.
        self._crossings_offset = 0
        self._point_serve_nudged = 0
        self._point_end_counts: dict[str, int] = {}
        # Episode-cumulative side-A instruments (info only; nothing
        # here feeds the observation or the reward). The rules
        # snapshot's legal_hit_count_a / valid_return_count_a are
        # per POINT, so under n-point play an episode's terminal step
        # reads only its last, truncation-cut point; these counters
        # span every point of the episode. ``deep_contact_depth`` is
        # the |x| contact depth at or beyond which a side-A legal
        # hit's confirmed return counts as a deep (baseline) return.
        self.deep_contact_depth = finite_positive(
            "deep_contact_depth", deep_contact_depth
        )
        self._episode_legal_hits_a = 0
        self._episode_valid_returns_a = 0
        self._episode_rally_returns_a = 0
        self._episode_deep_returns_a = 0
        self._episode_contact_depth_sum_a = 0.0
        # Side A's confirmed returns in the CURRENT point of this
        # episode, the k behind episode_rally_returns_a's k>=2 test.
        # Zeroed by every point launch (reset serve, n-point relaunch,
        # either drill arm), never read from the rules machine: a
        # full-arm drill restores a harvested machine whose
        # valid_return_count_a already counts the harvested point's
        # own side-A returns (1-6 in the tests' library), which would
        # count the policy's first return of a drilled point as a
        # conversion under arm "full" but not under arm "feed".
        self._point_returns_a = 0
        # The contact depth of the side-A legal hit whose return is
        # still unconfirmed (None = no such shot in flight): held
        # until that return confirms or the point ends, so a deep
        # return is credited to exactly the hit that produced it.
        self._pending_contact_depth_a: float | None = None
        # reset() validates ``options`` and hands the forced serve
        # side to reset_model through this slot (None = alternate).
        self._reset_serve_side: CourtSide | None = None
        # k=2 drill (docs/design_paddle_tennis_k2_drill.md §2; default
        # off keeps the frozen task definition): a policy-receiving
        # point launches, with probability ``drill_fraction``, directly
        # into a harvested real second-ball scenario instead of a
        # drawn serve. Off means OFF: no library is loaded, no RNG is
        # consumed by the launch path, and the step/reset streams are
        # bit-identical to the pre-drill env (KD0). A half-configured
        # pair is a config error, rejected loudly.
        if drill_context not in self._DRILL_CONTEXTS:
            raise ValueError(
                f"drill_context must be one of {self._DRILL_CONTEXTS}, "
                f"got {drill_context!r}"
            )
        fraction = float(drill_fraction)
        if not np.isfinite(fraction) or not 0.0 <= fraction <= 1.0:
            raise ValueError(
                f"drill_fraction must be in [0.0, 1.0], got {drill_fraction!r}"
            )
        if (drill_library is None) != (fraction == 0.0):
            raise ValueError(
                "drill_library and drill_fraction must be enabled together: "
                f"got drill_library={drill_library!r} with "
                f"drill_fraction={drill_fraction!r}"
            )
        self.drill_fraction = fraction
        self.drill_context = drill_context
        self.drill_library = drill_library
        self.drill_library_sha256: str | None = None
        self._drill_entries: list[dict[str, Any]] | None = None
        self._drill_fallback_count = 0
        self._drill_point_active = False
        self._drill_entry_index = -1
        self.serve_config = serve_config or PaddleCourtServe()
        # The default opponent plays by the active rules: the
        # bounce-waiting oracle under ground rules, the frozen
        # volley-capable P1 port under the original profile.
        self.opponent_controller: OpponentController = (
            opponent_controller
            if opponent_controller is not None
            else (
                self.scripted_player
                if volley_rule == "fault"
                else scripted_lead_charge_opponent
            )
        )
        self._rally_rules = RallyRules(
            require_bounce_before_return=(volley_rule == "fault")
        )
        self.court_style = court_style  # validated by the setter

        CourtsideMujocoEnv.__init__(
            self,
            asset_path("paddle_court.xml"),
            episode_len=episode_len,
            obs_dim=len(PADDLE_TENNIS_OBSERVATION_NAMES),
            **{"frame_skip": FRAME_SKIP, **kwargs},
        )
        # The policy commands only its own paddle; the compiled model
        # carries both sides' actuators, so the public action space is
        # NOT MuJoCo's default.
        compiled = tuple(
            self.model.actuator(index).name for index in range(self.model.nu)
        )
        expected = tuple(
            f"player_{side}_target_{axis}"
            for side in ("a", "b")
            for axis in ("x", "y", "z")
        )
        if compiled != expected:
            raise ValueError("paddle_court actuator order differs from the public API")
        self.action_space = Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)

        mujoco.mj_forward(self.model, self.data)
        self._paddles = make_court_paddles(self.model, self.data)
        self._index = TennisSceneContactIndex.from_model(
            self.model, require_robots=False
        )
        self._event_sampler = SubstepTennisEventSampler(
            self.model, index=self._index, court=PADDLE_COURT
        )
        self._rules = RallyStateMachine(
            serving_side=CourtSide.A,
            rules=self._rally_rules,
            court=PADDLE_COURT,
        )
        ball_joint = self.model.joint("ball_free")
        self._ball_qposadr = int(ball_joint.qposadr[0])
        self._ball_dofadr = int(ball_joint.dofadr[0])
        if drill_library is not None:
            self._drill_entries = self._load_drill_library(drill_library)

        # Serve sides alternate across resets (the humanoid contract).
        self._next_serving_side = CourtSide.A
        self._serving_side = CourtSide.A
        self._latest_event_batch: TennisStepEventBatch | None = None
        self._last_transition: RallyTransition | None = None
        self._crossings = 0
        self._episode_contact_peaks: dict[RallyEventKind, float] = {}
        self._last_serve_state: tuple[np.ndarray, np.ndarray] | None = None

        # Court-style visibility lists are derived from the compiled
        # model (the WallBall mechanism): court_tennis_* is the
        # presentation set; every other court_* site is diagnostic,
        # minus the preset-dependent serve markers repositioned at
        # reset.
        court_sites = tuple(
            name
            for name in (self.model.site(i).name for i in range(self.model.nsite))
            if name.startswith("court_")
        )
        self._court_preset_sites = ("court_line_serve_a", "court_line_serve_b")
        missing = [name for name in self._court_preset_sites if name not in court_sites]
        if missing:
            raise ValueError(
                f"paddle_court.xml is missing preset marker site(s) {missing}"
            )
        self._court_tennis_sites = tuple(
            name for name in court_sites if name.startswith("court_tennis_")
        )
        self._court_static_sites = tuple(
            name
            for name in court_sites
            if not name.startswith("court_tennis_")
            and name not in self._court_preset_sites
        )
        self._court_marker_alpha = {
            name: float(self.model.site(name).rgba[3]) for name in court_sites
        }
        self._refresh_court_markers()

    @property
    def volley_rule(self) -> str:
        """Read the rule the rally machine and default opponent were built for."""
        return "fault" if self._rally_rules.require_bounce_before_return else "legal"

    @property
    def points_per_episode(self) -> int | None:
        return self._points_per_episode

    @points_per_episode.setter
    def points_per_episode(self, value: int | None) -> None:
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, int) or value < 1
        ):
            raise ValueError(
                f"points_per_episode must be None or an int >= 1, got {value!r}"
            )
        self._points_per_episode = value

    # -- court style (render-only) ----------------------------------------

    _COURT_STYLES = ("diagnostic", "tennis", "none")

    @property
    def court_style(self) -> str:
        """Floor-marking presentation: diagnostic overlays (default), a
        to-size tennis mini-court, or a bare floor. Render-only; takes
        effect at the next reset when changed between episodes."""
        return self._court_style

    @court_style.setter
    def court_style(self, value: str | None) -> None:
        # TOML's "none" sentinel arrives as None; treat it as the
        # "none" style (the WallBall contract).
        if value is None:
            value = "none"
        if value not in self._COURT_STYLES:
            raise ValueError(
                f"court_style must be one of {self._COURT_STYLES}, got {value!r}"
            )
        self._court_style = value

    def _refresh_court_markers(self) -> None:
        """Apply the court style; render-only (sites cannot collide)."""
        diagnostic = self._court_style == "diagnostic"
        tennis = self._court_style == "tennis"

        def _show(name: str, visible: bool) -> None:
            site_id = int(self.model.site(name).id)
            self.model.site_rgba[site_id][3] = (
                self._court_marker_alpha[name] if visible else 0.0
            )

        for name in self._court_static_sites:
            _show(name, diagnostic)
        for name in self._court_tennis_sites:
            _show(name, tennis)
        # Preset-dependent serve markers: repositioned from the
        # resolved serve config, visible in the diagnostic style only.
        for name, sign in (
            ("court_line_serve_a", -1.0),
            ("court_line_serve_b", 1.0),
        ):
            site_id = int(self.model.site(name).id)
            self.model.site_pos[site_id][0] = (
                sign * self.serve_config.start_distance_from_net
            )
            _show(name, diagnostic)

    # -- observations (side-relative; P4-pinned mirroring) ----------------

    def _ball_position(self) -> np.ndarray:
        return self.data.qpos[self._ball_qposadr : self._ball_qposadr + 3].copy()

    def _ball_velocity(self) -> np.ndarray:
        return self.data.qvel[self._ball_dofadr : self._ball_dofadr + 3].copy()

    def _ball_angular_velocity(self) -> np.ndarray:
        return ball_world_spin(self.data, self._ball_qposadr, self._ball_dofadr)

    def _paddle_position(self, side: CourtSide) -> np.ndarray:
        return self._paddles[side].position(self.data)

    def observation_for_side(self, side: CourtSide) -> np.ndarray:
        """The full side-local observation (the policy reads side A)."""
        side = CourtSide(side)
        snapshot = self._rules.snapshot()
        physical = court_physical_observation(
            self.data,
            self._paddles,
            side,
            ball_position=self._ball_position(),
            ball_velocity=self._ball_velocity(),
            ball_spin=self._ball_angular_velocity(),
        )

        phase_one_hot = np.zeros(len(RallyPhase), dtype=np.float64)
        phase_one_hot[int(snapshot.phase)] = 1.0
        remaining = 1.0 - min(1.0, self.step_number / self.episode_len)
        rally = np.array(
            [
                *phase_one_hot,
                1.0 if snapshot.serving_side is side else 0.0,
                1.0 if snapshot.expected_returner is side else 0.0,
                1.0 if snapshot.ball_side is side else 0.0,
                1.0 if snapshot.feed_crossed_net else 0.0,
                1.0 if snapshot.pending_return_crossed_net else 0.0,
                float(snapshot.bounce_count),
                float(snapshot.rally_count),
                remaining,
            ],
            dtype=np.float64,
        )

        markov = np.asarray(self._event_sampler.markov_state(), dtype=np.float64)
        channel_count = len(TENNIS_CONTACT_CHANNELS)
        indices = (
            _LIVE_CHANNEL_INDICES
            if side is CourtSide.A
            else _LIVE_CHANNEL_INDICES_MIRRORED
        )
        contact = np.concatenate(
            (
                markov[list(indices)],
                markov[[channel_count + i for i in indices]],
            )
        )
        return np.concatenate((physical, rally, contact))

    def _get_obs(self) -> np.ndarray:
        return self.observation_for_side(CourtSide.A)

    # -- stepping ----------------------------------------------------------

    def _apply_side_action(self, side: CourtSide, local_action: np.ndarray) -> None:
        apply_court_action(self.data, self._paddles, side, local_action)

    @property
    def reading_interval_s(self) -> float:
        """Seconds between two readings, the unit of an event's ``substep``."""
        return float(self.model.opt.timestep) * STEPS_PER_READING

    def _step_mujoco_simulation(self, ctrl, n_frames) -> None:
        """Step the physics, sampling contact/crossing events at each reading.

        ``ctrl`` is ignored: both paddles' controls were written by
        :meth:`step` before ``do_simulation`` ran (the policy's side A
        action plus the opponent's side B action).
        """
        del ctrl
        self._event_sampler.begin_control_step(self.step_number)
        for control_substep in range(n_frames // STEPS_PER_READING):
            # Only the control step's entry state needs a pre-step scan:
            # every later substep starts from the exact state the
            # previous sample_substep already scanned and passed (both
            # controls are fixed for the whole control step), so a
            # second scan there could never fire and cost ~19% of
            # step time.
            pre_step = (
                self._event_sampler.safety_event_kind(self.data)
                if control_substep == 0
                else None
            )
            if pre_step is not None:
                self._event_sampler.record_safety_event(
                    pre_step, control_substep=control_substep
                )
                break
            try:
                mujoco.mj_step(self.model, self.data, STEPS_PER_READING)
            except mujoco.FatalError:
                self._event_sampler.record_safety_event(
                    RallyEventKind.UNSAFE_PHYSICS,
                    control_substep=control_substep,
                )
                break
            safety = self._event_sampler.sample_substep(
                self.data, control_substep=control_substep
            )
            if safety is not None:
                break
        self._latest_event_batch = self._event_sampler.end_control_step()

    def _step(self, a):
        action = np.asarray(a, dtype=np.float64)
        if action.shape != self.action_space.shape:
            raise ValueError(
                f"action must have shape {self.action_space.shape}, got {action.shape}"
            )
        if not bool(np.isfinite(action).all()):
            # Never step physics from a blown-up policy/wrapper: end
            # the episode on the echoed observation (the shared guard).
            return self._nonfinite_termination()
        if not self._physics_state_is_finite():
            return self._nonfinite_termination()

        # The opponent reads its side-local view BEFORE physics, like
        # the policy did (both act on the same pre-step state).
        opponent_action = np.asarray(
            self.opponent_controller(self.observation_for_side(CourtSide.B)),
            dtype=np.float64,
        )
        if opponent_action.shape != (3,):
            # A wrong shape is a wiring bug in the controller, never a
            # runtime state: fail loudly.
            raise ValueError(
                "opponent_controller must return a finite action of "
                f"shape (3,), got {opponent_action!r}"
            )
        if not bool(np.isfinite(opponent_action).all()):
            # A blown-up opponent (a frozen policy fed an extreme
            # state) is a runtime failure like a nonfinite policy
            # action: end the episode through the same unsafe guard
            # instead of crashing a vectorized rollout.
            return self._nonfinite_termination()
        self._apply_side_action(CourtSide.A, np.clip(action, -1.0, 1.0))
        self._apply_side_action(CourtSide.B, np.clip(opponent_action, -1.0, 1.0))
        # Not gymnasium's do_simulation: its ctrl-shape gate compares
        # against model.nu (both sides' actuators), but the public
        # action is one side's three targets and both controls were
        # already written above. The override ignores ctrl entirely.
        self._step_mujoco_simulation(None, self.frame_skip)
        self.step_number += 1

        batch = self._latest_event_batch
        assert batch is not None
        transition = self._rules.advance(
            batch.events, contact_peaks=batch.contact_peaks
        )
        self._last_transition = transition
        after = transition.after
        self._crossings = self._crossings_offset + max(
            0,
            int(after.net_crossing_count) - int(after.feed_crossed_net),
        )
        contact_depth_a = self._advance_policy_counters(transition)

        rew_return = self.return_reward * len(transition.confirmed_returns)
        # The reducer stops scoring a point at the first fault. A later
        # substep in that same physics batch can still invalidate play.
        # Charge the completed point once and never relaunch from a faulted
        # simulation, even when the final observation looks finite.
        point_completed = (
            transition.terminated_now and after.termination_reason not in _UNSAFE_REASONS
        )
        rew_fault = -self.fault_penalty if point_completed else 0.0
        safety_reason = next(
            (_SAFETY_REASONS[e.kind] for e in batch.events if e.kind in _SAFETY_REASONS),
            None,
        )

        # Escrowed contact shaping (side A only): commit confirms and open
        # new hits in exact hit-confirm order — if side A already had a
        # pending shot entering this step, the first confirm commits that
        # prior escrow (leaving any later same-step hit pending); otherwise
        # a same-step confirm commits the hit from this very step rather than
        # trapping it in escrow. Amounts are exact zeros when the kwarg is
        # off, so the default reward stream is bit-identical.
        n_hits_a = sum(1 for side in transition.valid_racket_hits if side is CourtSide.A)
        n_confirms_a = sum(
            1 for side in transition.confirmed_returns if side is CourtSide.A
        )
        rew_shaping = self.contact_shaping * n_hits_a
        if n_confirms_a > 0:
            if transition.before.pending_return_hitter is CourtSide.A:
                self._pending_shaping = 0.0
                unconfirmed_new = max(0, n_hits_a - (n_confirms_a - 1))
            else:
                unconfirmed_new = max(0, n_hits_a - n_confirms_a)
            self._pending_shaping += self.contact_shaping * unconfirmed_new
        elif n_hits_a > 0:
            self._pending_shaping += rew_shaping

        # Escrowed reach shaping (side A only): the incoming ball's
        # live first bounce pays by proximity; the legal hit that
        # takes the opportunity keeps the advance. When a side-A bounce
        # and a side-A legal hit share a step, compare their substeps:
        # a hit at or after the bounce takes THAT bounce immediately,
        # while under volley_rule="legal" a bounce strictly AFTER a
        # volley opens fresh escrow after the earlier hit clears any
        # prior pending advance. Exact zeros when the kwarg is off, so
        # the default reward stream stays bit-identical.
        rew_reach = 0.0
        bounce_substep: int | None = None
        if self.reach_shaping and CourtSide.A in transition.first_bounces:
            if self.reach_mode == "bounce":
                rew_reach = self._reach_payment(transition)
            for event in transition.processed_events:
                if event.kind is RallyEventKind.BALL_COURT_A:
                    bounce_substep = event.substep
                    if self.reach_mode == "approach":
                        # The live bounce comes first. A later contact in
                        # this step is A's own shot falling short.
                        break
        hit_substeps = [
            event.substep
            for event in transition.valid_racket_hit_events
            if event.kind is RallyEventKind.BALL_RACKET_A
        ]
        bounce_after_hit = (
            bounce_substep is not None
            and bool(hit_substeps)
            and bounce_substep > max(hit_substeps)
        )
        if self.reach_shaping and self.reach_mode == "approach":
            rew_reach = self._approach_payment(
                bounced=bounce_substep is not None,
                hit=bool(hit_substeps),
                bounce_after_hit=bounce_after_hit,
                live=not after.terminated,
            )
        elif bounce_after_hit:
            rew_reach = self._reach_escrow_step(
                took=bool(hit_substeps),
                payment=rew_reach,
                bounce_after_hit=True,
            )
        else:
            rew_reach = self._reach_escrow_step(
                took=bool(hit_substeps),
                payment=rew_reach,
            )

        # Escrowed post-swing hold (side A only): the policy's legal
        # hit arms a travel-metered window; the opponent's return
        # strike pays hold_shaping × max(0, 1 − travel/budget); the
        # next side-A legal hit — by construction the k=2 hit — keeps
        # the advance. Exact zeros when the kwarg is off, so the
        # default reward stream stays bit-identical
        # (docs/design_paddle_tennis_postswing_hold.md §2).
        rew_hold = 0.0
        if self.hold_shaping:
            rew_hold = self._hold_escrow_step(transition)

        rew_crossing = 0.0
        if self.crossing_shaping:
            rew_crossing = self._crossing_payment(transition)

        raw_observation = self._get_obs()
        if safety_reason is None and not bool(np.isfinite(raw_observation).all()):
            safety_reason = TerminationReason.NONFINITE_STATE
        obs = self._record_or_echo_observation(raw_observation, safety_reason is not None)
        absorbed_point = (
            point_completed and safety_reason is None and self._points_remaining()
        )
        terminated = safety_reason is not None or (after.terminated and not absorbed_point)
        truncated = bool(not terminated and self.step_number >= self.episode_len)
        rew_shaping_clawback = rew_reach_clawback = rew_hold_clawback = 0.0
        if absorbed_point or terminated or truncated:
            rew_shaping_clawback, rew_reach_clawback, rew_hold_clawback = self._settle_escrow()
        serving_side_of_step = self._serving_side
        # Like the serve side, the step's drill provenance describes
        # the step's own (just-ended or ongoing) point — captured
        # before any relaunch below can start the next one.
        drill_point_of_step = self._drill_point_active
        drill_entry_of_step = self._drill_entry_index
        if point_completed:
            # Every completed point enters the durable counters —
            # including the episode-ending fault point under a finite
            # points_per_episode (points_played is "completed points
            # only", the design's sole exclusion being the
            # truncation-cut partial).
            self._record_point_end(after.termination_reason)
            self._crossings_base = self._crossings
            self._crossings_offset = self._crossings
            self._points_played += 1
        if absorbed_point:
            # The boundary absorbs: if the cap has not been reached,
            # flip the server and relaunch per the design's protocol
            # (clear, teleport, re-prime; the flip belongs to the
            # launch so alternation stays consistent across the
            # episode boundary too).
            if not truncated:
                self._serving_side = self._next_serving_side
                self._next_serving_side = self._serving_side.opponent
                self._launch_point(mid_episode=True)
                relaunch_observation = self._get_obs()
                relaunch_nonfinite = not bool(np.isfinite(relaunch_observation).all())
                obs = self._record_or_echo_observation(
                    relaunch_observation, relaunch_nonfinite
                )
                if relaunch_nonfinite:
                    # A nonfinite relaunch is an unsafe ending like
                    # any other (vanishing rare: a fresh serve from a
                    # finite state).
                    terminated = True
                    safety_reason = TerminationReason.NONFINITE_STATE
        rew_unsafe = -self.unsafe_physics_penalty if safety_reason is not None else 0.0
        reward = (
            rew_return
            + rew_fault
            + rew_unsafe
            + rew_shaping
            + rew_shaping_clawback
            + rew_reach
            + rew_reach_clawback
            + rew_hold
            + rew_hold_clawback
            + rew_crossing
        )
        info = self._build_info(
            transition,
            rew_return=rew_return,
            rew_fault=rew_fault,
            rew_unsafe=rew_unsafe,
            rew_shaping=rew_shaping,
            rew_shaping_clawback=rew_shaping_clawback,
            rew_reach=rew_reach,
            rew_reach_clawback=rew_reach_clawback,
            rew_hold=rew_hold,
            rew_hold_clawback=rew_hold_clawback,
            truncated=truncated,
            safety_reason=safety_reason,
            absorbed_point=absorbed_point,
            serving_side=serving_side_of_step,
            drill_point=drill_point_of_step,
            drill_entry_index=drill_entry_of_step,
            contact_depth_a=contact_depth_a,
            rew_crossing=rew_crossing,
        )
        return obs, float(reward), terminated, truncated, info

    def _points_remaining(self) -> bool:
        """More points may launch in this episode after the current one."""
        if self.points_per_episode is None:
            return True
        return self._points_played + 1 < self.points_per_episode

    def _reach_payment(self, transition: RallyTransition) -> float:
        """Proximity pay at side A's live first bounce.

        ``d`` is the XY distance from the bounce (the qualifying
        BALL_COURT_A event's recorded contact position — a live first
        bounce guarantees exactly one such processed event) to the
        side-A paddle head at step end (at most one control step of
        paddle motion past the bounce substep, ≤ 0.125 m at the
        12.5 m/s ceiling, sideways or back — the documented, decidable
        convention). The
        pay ramps linearly from the full ``reach_shaping`` at d = 0 to
        zero at ``reach_shaping_radius``.
        """
        bounce_position: tuple[float, float, float] | None = None
        for event in transition.processed_events:
            if event.kind is RallyEventKind.BALL_COURT_A:
                bounce_position = event.position
                break
        assert bounce_position is not None  # first_bounces guarantees the event
        paddle = self._paddle_position(CourtSide.A)
        distance = float(
            np.hypot(
                bounce_position[0] - paddle[0],
                bounce_position[1] - paddle[1],
            )
        )
        return self.reach_shaping * max(
            0.0, 1.0 - distance / self.reach_shaping_radius
        )

    def _reach_escrow_step(
        self,
        *,
        took: bool,
        payment: float,
        bounce_after_hit: bool = False,
    ) -> float:
        """One step of the reach escrow's pending-state update.

        ``took`` = a side-A legal hit this step; ``payment`` = this
        step's qualifying-bounce pay (0.0 when none). A hit keeps any
        prior pending advance; a payment coexisting at or before the hit
        is the bounce that hit just took, so it is kept immediately —
        while a bounce strictly AFTER the hit (possible under
        ``volley_rule="legal"``) enters escrow. Returns ``payment``
        (the step's ``rew_reach``) unchanged.
        """
        if took:
            self._pending_reach = payment if bounce_after_hit else 0.0
        elif payment:
            self._pending_reach += payment
        return payment

    def _approach_payment(
        self, *, bounced: bool, hit: bool, bounce_after_hit: bool, live: bool
    ) -> float:
        """One step's pay for closing in on the ball (``reach_mode="approach"``).

        From side A's live first bounce, each step pays the increase
        over the best approach so far, where an approach is worth
        ``reach_shaping * max(0, 1 - d / reach_shaping_radius)`` and
        ``d`` is the 3D distance between the ball's and the side-A
        paddle head's centres at step end. A legal hit pays whatever is
        left of ``reach_shaping`` and closes the ball. Nothing is
        refunded, so one incoming ball pays at most ``reach_shaping``,
        and exactly that when side A hits it legally. A step that ends
        the point without a hit pays nothing. ``bounce_after_hit`` (only
        possible under ``volley_rule="legal"``) opens a new ball after
        the hit has closed the old one.
        """
        payment = 0.0
        if bounced and not bounce_after_hit:
            self._approach_paid = 0.0
        if hit and self._approach_paid is not None:
            payment = self.reach_shaping - self._approach_paid
            self._approach_paid = None
        if bounce_after_hit:
            self._approach_paid = 0.0
        if live and self._approach_paid is not None:
            distance = _linalg.norm(
                self._ball_position() - self._paddle_position(CourtSide.A)
            )
            worth = self.reach_shaping * max(
                0.0, 1.0 - distance / self.reach_shaping_radius
            )
            if worth > self._approach_paid:
                payment += worth - self._approach_paid
                self._approach_paid = worth
        return payment

    def _crossing_payment(self, transition: RallyTransition) -> float:
        """Pay for side A's shots that crossed the net, by where they land.

        A confirmed return pays ``crossing_shaping``: a shot that lands
        in or, only under ``volley_rule="legal"``, one that side B volleys
        first. A shot that crosses and lands out pays
        ``crossing_shaping * max(0, 1 - d / radius)``, with ``d`` the
        horizontal distance from the landing to the lines. Any other shot
        pays nothing.
        The rules call ``OUT_OF_BOUNDS`` only on a ball that has crossed:
        a shot landing on its own side is ``FAILED_TO_CROSS``, in or out.
        """
        payment = self.crossing_shaping * sum(
            1 for side in transition.confirmed_returns if side is CourtSide.A
        )
        after = transition.after
        if (
            transition.terminated_now
            and after.termination_reason is TerminationReason.OUT_OF_BOUNDS
            and after.pending_return_hitter is CourtSide.A
        ):
            landing = transition.processed_events[-1].position
            assert landing is not None  # court contacts carry one
            court = self._rules.court
            distance = float(
                np.hypot(
                    max(0.0, abs(landing[0]) - court.half_length),
                    max(0.0, abs(landing[1]) - court.half_width),
                )
            )
            payment += self.crossing_shaping * max(
                0.0, 1.0 - distance / self.crossing_shaping_radius
            )
        return payment

    def _hold_escrow_step(self, transition: RallyTransition) -> float:
        """One step of the post-swing-hold escrow. Returns ``rew_hold``.

        Travel accumulates from the armed window's last recorded
        side-A paddle-head XY to this step's end position. Side-A and
        side-B legal hits in ``transition.valid_racket_hit_events`` are
        processed in chronological substep order: a side-B hit converts
        an armed window into a pending hold payment and disarms it; a
        side-A hit keeps any pending hold escrow and arms a fresh window
        at ``paddle_xy`` (docs/design_paddle_tennis_postswing_hold.md §2/§2a).
        """
        paddle = self._paddle_position(CourtSide.A)
        paddle_xy = (float(paddle[0]), float(paddle[1]))
        if self._hold_anchor_xy is not None:
            self._hold_travel += float(
                np.hypot(
                    paddle_xy[0] - self._hold_anchor_xy[0],
                    paddle_xy[1] - self._hold_anchor_xy[1],
                )
            )
            self._hold_anchor_xy = paddle_xy
        payment = 0.0
        hit_events = getattr(transition, "valid_racket_hit_events", None)
        if hit_events is not None:
            hit_sides: tuple[CourtSide, ...] = tuple(
                CourtSide.A
                if event.kind is RallyEventKind.BALL_RACKET_A
                else CourtSide.B
                for event in hit_events
            )
        else:
            # Minimal test doubles may pass only ``valid_racket_hits`` without
            # substep-ordered events; when a window is already armed, a legal
            # opponent strike (B) must physically precede A's next legal hit.
            raw_hits = tuple(transition.valid_racket_hits)
            if (
                self._hold_anchor_xy is not None
                and CourtSide.B in raw_hits
                and CourtSide.A in raw_hits
            ):
                hit_sides = (CourtSide.B, CourtSide.A)
            else:
                hit_sides = raw_hits
        for side in hit_sides:
            if side is CourtSide.B:
                if self._hold_anchor_xy is not None:
                    step_payment = self.hold_shaping * max(
                        0.0, 1.0 - self._hold_travel / self.hold_shaping_travel
                    )
                    payment += step_payment
                    self._pending_hold += step_payment
                    self._hold_anchor_xy = None
                    self._hold_travel = 0.0
            elif side is CourtSide.A:
                self._pending_hold = 0.0
                self._hold_anchor_xy = paddle_xy
                self._hold_travel = 0.0
        return payment

    def _advance_policy_counters(self, transition: RallyTransition) -> float:
        """Fold one rules transition into the episode's side-A counters.

        Returns the step's ``contact_depth_a``: |x| of the contact
        position of the step's side-A legal hit (the rules' own
        processed racket event, so a fault touch never counts), 0.0
        without one. A confirmed side-A return is credited to the hit
        held in the pending register; confirms run before the step's
        new hit opens the register (the escrows' commit-before-open
        order). The only confirm that can find the register empty is
        one sharing its step with its own hit, which then takes that
        hit's depth -- every side-A legal hit after the first needs
        the opponent's legal hit in between, and that hit confirms
        the previous side-A shot, so the register never holds a
        stale shot (a full-arm drill launch restores a side-B shot in
        flight, never a side-A one).
        """
        hit_depth: float | None = None
        for event in transition.valid_racket_hit_events:
            if event.kind is not RallyEventKind.BALL_RACKET_A:
                continue
            assert event.position is not None  # sampled contacts carry one
            hit_depth = abs(float(event.position[0]))
            self._episode_legal_hits_a += 1
            self._episode_contact_depth_sum_a += hit_depth
        # The episode's own per-point count says which of this step's
        # side-A confirms is the launched point's first (k=1) and which
        # convert k>=2. It equals the rules' per-point
        # valid_return_count_a on every freshly built machine, and
        # keeps a full-arm drill's restored harvest count out of it.
        hit_open = hit_depth is not None
        for side in transition.confirmed_returns:
            if side is not CourtSide.A:
                continue
            self._episode_valid_returns_a += 1
            self._point_returns_a += 1
            if self._point_returns_a >= 2:
                self._episode_rally_returns_a += 1
            depth = self._pending_contact_depth_a
            self._pending_contact_depth_a = None
            if depth is None and hit_open:
                depth = hit_depth
                hit_open = False
            if depth is not None and depth >= self.deep_contact_depth:
                self._episode_deep_returns_a += 1
        if hit_open:
            self._pending_contact_depth_a = hit_depth
        return 0.0 if hit_depth is None else hit_depth

    def _record_point_end(self, reason: TerminationReason) -> None:
        for name, reasons in _TERM_GROUPS:
            if reason in reasons:
                key = "point_end_" + name.removeprefix("term_")
                self._point_end_counts[key] = self._point_end_counts.get(key, 0) + 1
                return

    def _settle_escrow(self) -> tuple[float, float, float]:
        """Refund all uncommitted advances once before any new point."""
        refunds = (-self._pending_shaping, -self._pending_reach, -self._pending_hold)
        self._pending_shaping = self._pending_reach = self._pending_hold = 0.0
        self._approach_paid = None
        self._hold_anchor_xy = None
        self._hold_travel = 0.0
        self._pending_contact_depth_a = None
        return refunds

    def _nonfinite_termination(self):
        """End the episode without physics on a nonfinite action/state."""
        self.step_number += 1
        # Route the failure through the rules machine exactly as the
        # sampler would have (the humanoid env's convention): the info
        # stream keeps its full ``to_info`` schema and the termination
        # reason reads ``nonfinite_state`` from every key.
        snapshot = self._rules.snapshot()
        transition = self._rules.advance(
            [
                RallyEvent(
                    kind=RallyEventKind.NONFINITE_STATE,
                    substep=max(0, snapshot.last_event_substep + 1),
                )
            ]
        )
        self._last_transition = transition
        obs = self._record_or_echo_observation(self._get_obs(), True)
        rew_unsafe = -self.unsafe_physics_penalty
        rew_shaping_clawback, rew_reach_clawback, rew_hold_clawback = self._settle_escrow()
        reward = (
            rew_unsafe
            + rew_shaping_clawback
            + rew_reach_clawback
            + rew_hold_clawback
        )
        info = self._build_info(
            transition,
            rew_return=0.0,
            rew_fault=0.0,
            rew_unsafe=rew_unsafe,
            rew_shaping=0.0,
            rew_shaping_clawback=rew_shaping_clawback,
            rew_reach=0.0,
            rew_reach_clawback=rew_reach_clawback,
            rew_hold=0.0,
            rew_hold_clawback=rew_hold_clawback,
            truncated=False,
            safety_reason=TerminationReason.NONFINITE_STATE,
        )
        return obs, float(reward), True, False, info

    def _build_info(
        self,
        transition: RallyTransition | None,
        *,
        rew_return: float,
        rew_fault: float,
        rew_unsafe: float,
        rew_shaping: float,
        rew_shaping_clawback: float,
        rew_reach: float,
        rew_reach_clawback: float,
        rew_hold: float,
        rew_hold_clawback: float,
        truncated: bool,
        safety_reason: TerminationReason | None = None,
        absorbed_point: bool = False,
        serving_side: CourtSide | None = None,
        drill_point: bool | None = None,
        drill_entry_index: int | None = None,
        contact_depth_a: float = 0.0,
        rew_crossing: float = 0.0,
    ) -> dict[str, Any]:
        # Two scopes, one per key family, so no two keys can disagree:
        #
        # - EPISODE scope: every ``term_*`` flag -- the env's grouped
        #   flags (term_volley, term_net_touch, ..., term_timeout)
        #   AND the rules snapshot's per-reason flags
        #   (term_volley_return, term_racket_a_net, ...). They fire
        #   only on the episode's final step; exactly one grouped
        #   flag fires there, its per-reason flag with it (npoint
        #   design §2: an absorbed point boundary is not an episode
        #   ending, so at a boundary every term_* flag is 0/False).
        # - POINT scope: ``termination_reason``,
        #   ``termination_reason_name``, ``rally_terminal`` and
        #   ``rally_phase`` keep the rules machine's view of the
        #   step's own point, so an absorbed boundary still names the
        #   fault that ended its point (alongside that step's
        #   point_end_* increment, the durable record).
        #
        # A later unsafe substep owns the episode ending. Preserve the
        # original point fault separately along with its durable counter.
        if transition is not None:
            info = transition.to_info()
            reason = transition.after.termination_reason
            for kind, point_key, episode_key in _CONTACT_KEYS:
                # A restored drill can carry older point peaks. Only
                # actual steps in this episode may set its high water mark.
                info[point_key] = info[episode_key]
                peak = max(
                    self._episode_contact_peaks.get(kind, 0.0),
                    transition.step_contact_peaks.get(kind, 0.0),
                )
                self._episode_contact_peaks[kind] = peak
                info[episode_key] = peak
        else:
            info = {}
            reason = TerminationReason.NONE
        point_reason = safety_reason if reason is TerminationReason.NONE else reason
        info["point_termination_reason_name"] = TERMINATION_REASON_NAMES[
            point_reason or TerminationReason.NONE
        ]
        if safety_reason is not None:
            reason = safety_reason
            info["rally_phase"] = int(RallyPhase.TERMINAL)
            info["rally_terminal"] = True
            info["termination_reason"] = int(reason)
            info["termination_reason_name"] = TERMINATION_REASON_NAMES[reason]
        elif absorbed_point:
            reason = TerminationReason.NONE
        for rules_reason in TerminationReason:
            if rules_reason is not TerminationReason.NONE:
                name = TERMINATION_REASON_NAMES[rules_reason]
                info[f"term_{name}"] = rules_reason is reason
        # On absorbed-boundary steps the server has already flipped
        # for the relaunched point; serve_side_is_policy must agree
        # with the snapshot's serve_side keys, which describe the
        # step's own (just-ended) point — so step() passes the
        # pre-flip side.
        side = serving_side if serving_side is not None else self._serving_side
        if drill_point is None:
            drill_point = self._drill_point_active
        if drill_entry_index is None:
            drill_entry_index = self._drill_entry_index
        info.update(
            {
                "crossings": self._crossings,
                "serve_side_is_policy": (1.0 if side is CourtSide.A else 0.0),
                "initial_serve_side_is_policy": float(
                    self._initial_serving_side is CourtSide.A
                ),
                # Drill provenance (design D3/D5): the step's own
                # point's drilled-ness and library entry (-1 when
                # undrilled), plus the episode's fallback counter —
                # constant 0.0/-1.0/0.0 when the drill is off.
                "drill_point": 1.0 if drill_point else 0.0,
                "drill_entry_index": float(drill_entry_index),
                "drill_fallback_count": float(self._drill_fallback_count),
                "rew_return": rew_return,
                "rew_fault": rew_fault,
                "rew_unsafe": rew_unsafe,
                "rew_shaping": rew_shaping,
                "rew_shaping_clawback": rew_shaping_clawback,
                "rew_reach": rew_reach,
                "rew_reach_clawback": rew_reach_clawback,
                "rew_hold": rew_hold,
                "rew_hold_clawback": rew_hold_clawback,
                "term_timeout": 1.0 if truncated else 0.0,
                "points_played": float(self._points_played),
                "completed_point_crossings": float(self._crossings_base),
                "point_serve_nudged": float(self._point_serve_nudged),
                # Episode-cumulative side-A instruments, carried
                # across absorbed boundaries (the per-point rules
                # counters above restart with every point).
                "episode_legal_hit_count_a": float(self._episode_legal_hits_a),
                "episode_valid_return_count_a": float(
                    self._episode_valid_returns_a
                ),
                "episode_rally_returns_a": float(self._episode_rally_returns_a),
                "contact_depth_a": float(contact_depth_a),
                # The summed contact depth of the episode's side-A
                # legal hits. Over a batch of episodes, its total
                # divided by the episode_legal_hit_count_a total is
                # the hit-weighted mean depth. The per-episode mean
                # below reads a 0.0 SENTINEL until the episode's first
                # legal hit (so a hitless episode ends on 0.0), and
                # averaging it across episodes dilutes the depth with
                # every hitless one.
                "episode_contact_depth_sum_a": float(
                    self._episode_contact_depth_sum_a
                ),
                "episode_mean_contact_depth_a": (
                    self._episode_contact_depth_sum_a / self._episode_legal_hits_a
                    if self._episode_legal_hits_a
                    else 0.0
                ),
                "episode_deep_returns_a": float(self._episode_deep_returns_a),
            }
        )
        for name, reasons in _TERM_GROUPS:
            info[name] = 1.0 if reason in reasons else 0.0
            if name != "term_nonfinite":
                key = "point_end_" + name.removeprefix("term_")
                info[key] = float(self._point_end_counts.get(key, 0))
        if self.crossing_shaping:
            # Only when it can pay: the golden digests pin the default keys.
            info["rew_crossing"] = rew_crossing
        return info

    # -- reset -------------------------------------------------------------

    #: Point-relaunch clearance (docs/design_paddle_tennis_npoint.md
    #: §2): the drawn serve origin must sit at least this far from
    #: both paddle heads, or the draw is retried; after the retries a
    #: minimal displacement of the offending paddle is the sanctioned
    #: exception to carryover (counted in ``point_serve_nudged``).
    _SERVE_CLEARANCE = SERVE_CLEARANCE
    _SERVE_REDRAWS = SERVE_REDRAWS

    def _draw_serve(self) -> tuple[np.ndarray, np.ndarray]:
        return self.serve_config.draw(self._serving_side, self.np_random)

    def _clear_launch_envelope(self, position: np.ndarray) -> bool:
        """True when both paddle heads clear the drawn serve origin."""
        for side in (CourtSide.A, CourtSide.B):
            head = self._paddle_position(side)
            if _linalg.norm(head - position) < self._SERVE_CLEARANCE:
                return False
        return True

    def _nudge_paddle_clear(self, position: np.ndarray) -> None:
        """Displace any paddle inside the launch envelope minimally out.

        The one sanctioned exception to carryover; the moved paddle's
        joint velocities are zeroed so it cannot re-enter the envelope
        in the same instant. The caller re-verifies the envelope from
        the updated kinematics.
        """
        for side, names in (
            (
                CourtSide.A,
                ("player_a_slide_x", "player_a_slide_y", "player_a_slide_z"),
            ),
            (
                CourtSide.B,
                ("player_b_slide_x", "player_b_slide_y", "player_b_slide_z"),
            ),
        ):
            head = self._paddle_position(side)
            if _linalg.norm(head - position) >= self._SERVE_CLEARANCE:
                continue
            self._nudge_slides_clear(head, position, names)

    def _nudge_slides_clear(
        self,
        head: np.ndarray,
        position: np.ndarray,
        names: tuple[str, str, str],
    ) -> None:
        """Move one paddle's head out of the launch envelope.

        Every slide target is clamped to its joint range: past a limit
        the write is not a displacement but a limit violation the
        solver snaps back -- toward the ball -- on the next substep.
        The radial push (the minimal displacement) is tried first and
        is written unchanged whenever no limit clamps it; when one does
        and the clamped head would still sit in the envelope, the
        smallest single-slide exit that clears within the ranges
        replaces it (every slide range on this court is far wider than
        the envelope's diameter, so one always exists).
        """
        offset = head - position
        distance = _linalg.norm(offset)
        joints = [self.model.joint(name) for name in names]
        addresses = [int(joint.qposadr[0]) for joint in joints]
        current = [float(self.data.qpos[address]) for address in addresses]
        limits = [(float(joint.range[0]), float(joint.range[1])) for joint in joints]
        axes = [
            np.asarray(self.data.joint(name).xaxis, dtype=np.float64)
            for name in names
        ]

        def _clamped(deltas: list[float]) -> list[float]:
            return [
                min(max(value + delta, low), high)
                for value, delta, (low, high) in zip(
                    current, deltas, limits, strict=True
                )
            ]

        def _clears(targets: list[float]) -> bool:
            moved = head.copy()
            for target, value, axis in zip(targets, current, axes, strict=True):
                moved += (target - value) * axis
            return _linalg.norm(moved - position) >= self._SERVE_CLEARANCE

        direction = (
            offset / distance if distance > 1e-9 else np.array([0.0, 0.0, 1.0])
        )
        world_delta = direction * (self._SERVE_CLEARANCE - distance + 1e-3)
        targets = _clamped([_linalg.dot(world_delta, axis) for axis in axes])
        if not _clears(targets):
            radius = self._SERVE_CLEARANCE + 1e-3
            exits: list[tuple[float, list[float]]] = []
            for index, axis in enumerate(axes):
                along = _linalg.dot(offset, axis)
                reach = float(np.sqrt(max(0.0, radius**2 - (distance**2 - along**2))))
                for sign in (1.0, -1.0):
                    deltas = [0.0, 0.0, 0.0]
                    deltas[index] = sign * reach - along
                    candidate = _clamped(deltas)
                    if _clears(candidate):
                        exits.append((abs(deltas[index]), candidate))
            if exits:
                targets = min(exits, key=lambda item: item[0])[1]
        for address, target, joint in zip(addresses, targets, joints, strict=True):
            self.data.qpos[address] = target
            self.data.qvel[int(joint.dofadr[0])] = 0.0

    def _load_drill_library(self, path: str) -> list[dict[str, Any]]:
        """Load + validate a harvest library; record its sha256.

        Fail-loud at construction (cardinal rule 1): a wrong schema, an
        empty library, a missing per-entry field, or an entry harvested
        from a non-policy-receiving point (D3: the drill substitutes
        what side B's feed is, never whose feed it is) refuses to
        build the env rather than surfacing mid-run.
        """
        with open(path, "rb") as f:
            payload = f.read()
        self.drill_library_sha256 = hashlib.sha256(payload).hexdigest()
        return self.validate_drill_library(
            pickle.loads(payload), context=self.drill_context, label=f"drill_library {path!r}"
        )

    def validate_drill_library(
        self, library: object, *, context: str, label: str = "drill_library"
    ) -> list[dict[str, Any]]:
        """Validate an entire library before the first training or replay step."""
        if not isinstance(library, dict) or library.get("schema") != self.DRILL_LIBRARY_SCHEMA:
            schema = library.get("schema") if isinstance(library, dict) else None
            raise ValueError(
                f"{label} has schema {schema!r}, expected {self.DRILL_LIBRARY_SCHEMA!r}"
            )
        check_task_identity(library, self, label=label)
        entries = library.get("entries")
        if not isinstance(entries, list) or not entries:
            raise ValueError(f"{label} contains no entries or an invalid entry list")
        for index, entry in enumerate(entries):
            try:
                self.validate_drill_entry(entry, context=context)
            except ValueError as exc:
                raise ValueError(f"{label} entry {index} {exc}") from exc
        return entries

    def validate_drill_entry(self, entry: dict[str, Any], *, context: str) -> None:
        """Check one harvested scenario before publication, replay or training.

        Both arms substitute for a serve by B under this court's rules.
        Check clearance in the recorded frame and again from qpos. MuJoCo
        body positions at the end of a step can lag its integrated state.
        """
        if context not in ("feed", "full"):
            raise ValueError(f"unknown drill context {context!r}")
        if not isinstance(entry, dict):
            raise ValueError("must be a drill entry")
        arrays = {
            "qpos": (self.model.nq,),
            "qvel": (self.model.nv,),
            "obs": (len(PADDLE_TENNIS_OBSERVATION_NAMES),),
            "head_a": (3,),
            "head_b": (3,),
        }
        required = {"serving_side", "rules"}
        if context == "full":
            required.add("sampler")
            arrays["qacc_warmstart"] = (self.model.nv,)
        missing = sorted((required | arrays.keys()) - entry.keys())
        if missing:
            raise ValueError(f"is missing field(s) {missing}")
        if entry["serving_side"] is not CourtSide.B:
            raise IneligibleDrill(
                "server",
                "was harvested from a non-policy-receiving point "
                f"({entry['serving_side']!r}). The drill requires a side-B serve",
            )
        rules = entry["rules"]
        if not isinstance(rules, RallyStateMachine) or (
            rules.rules != self._rally_rules or rules.court != PADDLE_COURT
        ):
            raise IneligibleDrill(
                "rules", "cannot mix rally rules or courts between harvest and replay"
            )
        snapshot = rules.snapshot()
        if snapshot.serving_side is not CourtSide.B or snapshot.terminated:
            raise IneligibleDrill("state", "requires a live side-B-serving point")
        if context == "full" and not isinstance(entry["sampler"], SubstepTennisEventSampler):
            raise ValueError("has an invalid event sampler")
        for name, shape in arrays.items():
            arr = entry[name]
            if (
                not isinstance(arr, np.ndarray)
                or arr.shape != shape
                or arr.dtype.kind not in "fiu"
                or not np.isfinite(arr).all()
            ):
                raise ValueError(f"field {name!r} must be a finite array of shape {shape}")

        quat = entry["qpos"][self._ball_qposadr + 3 : self._ball_qposadr + 7]
        if not np.isclose(_linalg.norm(quat), 1.0, rtol=0.0, atol=1e-8):
            raise ValueError("drill ball orientation must be a unit quaternion")

        state = mujoco.MjData(self.model)
        state.qpos[:] = entry["qpos"]
        mujoco.mj_kinematics(self.model, state)
        ball = state.qpos[self._ball_qposadr : self._ball_qposadr + 3]
        for side in ("a", "b"):
            for head in (entry[f"head_{side}"], state.body(f"player_{side}_head").xpos):
                if _linalg.norm(head - ball) < self._SERVE_CLEARANCE:
                    raise IneligibleDrill(
                        "clearance", f"violates launch clearance from paddle {side}"
                    )
        if (
            snapshot.pending_return_hitter is not CourtSide.B
            or snapshot.valid_return_count_a < 1
            or not is_drill_approach(ball[0], entry["qvel"][self._ball_dofadr])
        ):
            raise IneligibleDrill("approach", "is not a k=2 return approaching side A")

    def _launch_point(self, *, mid_episode: bool) -> None:
        """Start a point: draw + clearance, place the ball, fresh rules.

        On the episode reset path (``mid_episode=False``) the whole
        state is rebuilt from the init template — the frozen one-point
        behavior, bit-identical to the pre-amendment env. Mid-episode
        the ball alone is teleported to the cleared draw and the
        paddles stay exactly where play left them (the design's
        carryover), with the ordering the design pins: clear, teleport,
        THEN re-prime the event sampler from the new state.

        With the k=2 drill on, a policy-receiving launch (reset and
        mid-episode alike — the pre-freeze default for D3's
        first-point pin) first draws eligibility, then a library entry
        (that RNG-stream order is the §2 discipline; ineligible
        launches and the drill-off env consume nothing extra), and a
        clearance-passing entry replaces the serve draw entirely.
        """
        # Every launch path -- drawn serve and both drill arms, at
        # reset and mid-episode -- starts the policy's per-point
        # return count over (episode_rally_returns_a's k).
        self._point_returns_a = 0
        if self._drill_entries is not None and self._serving_side is CourtSide.B:
            if float(self.np_random.random()) < self.drill_fraction:
                index = int(self.np_random.integers(len(self._drill_entries)))
                entry = self._drill_entries[index]
                ball = entry["qpos"][self._ball_qposadr : self._ball_qposadr + 3]
                clear = all(
                    _linalg.norm(entry[key] - ball) >= self._SERVE_CLEARANCE
                    for key in ("head_a", "head_b")
                )
                if clear:
                    self._launch_drill(entry, index)
                    return
                # Unreachable for a well-formed library (D5 filters at
                # harvest time); a violating entry falls back to a
                # drawn serve, loudly counted.
                self._drill_fallback_count += 1
        self._drill_point_active = False
        self._drill_entry_index = -1
        if mid_episode:
            # Integrating the final substep advances qpos past the cached
            # paddle poses. Assess carryover at the actual relaunch state.
            mujoco.mj_kinematics(self.model, self.data)
            position, velocity = self._draw_serve()
            for _ in range(self._SERVE_REDRAWS):
                if self._clear_launch_envelope(position):
                    break
                position, velocity = self._draw_serve()
            if not self._clear_launch_envelope(position):
                self._nudge_paddle_clear(position)
                self._point_serve_nudged += 1
                # Re-verify against the nudged paddles' real heads
                # (kinematics only: set_state below recomputes every
                # derived quantity, so this changes nothing
                # downstream). Should a nudge ever leave the envelope
                # blocked, the protocol's own first remedy applies
                # again: redraw against where the paddles now stand.
                mujoco.mj_kinematics(self.model, self.data)
                for _ in range(self._SERVE_REDRAWS):
                    if self._clear_launch_envelope(position):
                        break
                    position, velocity = self._draw_serve()
            qpos = self.data.qpos.copy()
            qvel = self.data.qvel.copy()
        else:
            position, velocity = self.serve_config.initial_draw(
                self._serving_side, self.np_random
            )
            qpos = self.init_qpos.copy()
            qvel = self.init_qvel.copy()
        qpos[self._ball_qposadr : self._ball_qposadr + 3] = position
        qpos[self._ball_qposadr + 3 : self._ball_qposadr + 7] = [
            1.0,
            0.0,
            0.0,
            0.0,
        ]
        qvel[self._ball_dofadr : self._ball_dofadr + 6] = 0.0
        qvel[self._ball_dofadr : self._ball_dofadr + 3] = velocity
        self.set_state(qpos, qvel)
        if not self._clear_launch_envelope(position):
            raise ValueError("serve clearance failed against launch kinematics")

        self._rules = RallyStateMachine(
            serving_side=self._serving_side,
            rules=self._rally_rules,
            court=PADDLE_COURT,
        )
        self._event_sampler.reset(self.data, ball_side=self._serving_side)
        self._latest_event_batch = None
        self._last_serve_state = (position.copy(), velocity.copy())

    def _launch_drill(self, entry: dict[str, Any], index: int) -> None:
        """Launch the point directly into a harvested k=2 scenario.

        Ball and both paddles take the harvested joint state (design
        D4 — a self-consistent real state, clearance-checked by the
        caller against the harvest-recorded heads). Arm ``"feed"``
        re-primes fresh rules from a side-B feed; arm ``"full"``
        restores the harvested rally context — rules machine, event
        sampler, solver warm-start — so the launch observation
        reproduces the recorded one. The episode's own clock,
        counters, and escrow state are never touched: the drill
        substitutes what this point is, not where the episode stands
        (so ``episode_remaining_fraction`` reads the drilled
        episode's own clock, the one launch-observation component
        that departs from the harvest recording under arm "full").
        """
        self.set_state(entry["qpos"].copy(), entry["qvel"].copy())
        if self.drill_context == "full":
            # Without the harvested solver warm-start, restored
            # flights drift off the recorded trajectory (warm-start
            # differences amplify through bounces; measured in the
            # design's §3a restore validation).
            self.data.qacc_warmstart[:] = entry["qacc_warmstart"]
            self._rules = copy.deepcopy(entry["rules"])
            sampler = copy.deepcopy(entry["sampler"])
            sampler.model = self.model
            self._event_sampler = sampler
            # The restored machine carries the harvested rally's
            # crossing count; rebase the CONTINUITY OFFSET only, so
            # the episode counter continues from its own value
            # instead of jumping — _crossings_base is published as
            # completed_point_crossings and must keep its
            # completed-point meaning.
            snapshot = self._rules.snapshot()
            self._crossings_offset = self._crossings - max(
                0,
                int(snapshot.net_crossing_count) - int(snapshot.feed_crossed_net),
            )
        else:
            self._rules = RallyStateMachine(
                serving_side=CourtSide.B,
                rules=self._rally_rules,
                court=PADDLE_COURT,
            )
            self._event_sampler.reset(self.data, ball_side=CourtSide.B)
        self._latest_event_batch = None
        ball = entry["qpos"][self._ball_qposadr : self._ball_qposadr + 3]
        velocity = entry["qvel"][self._ball_dofadr : self._ball_dofadr + 3]
        self._last_serve_state = (ball.copy(), velocity.copy())
        self._drill_point_active = True
        self._drill_entry_index = index

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Reset; a seed restarts serve alternation at side A.

        The humanoid env's contract (``HumanoidTennisCoopEnv.reset``):
        passing a ``seed`` restarts the alternation, so the same seed
        and options always reproduce the same launch, observation and
        reset info -- the precondition for paired evaluation (the
        alternation used to ignore the seed, so the same seed twice
        served from different sides). Normal episode resets omit
        ``seed`` and alternate thereafter, across n-point relaunches
        too.

        ``options`` accepts one key, ``serve_side`` (``"a"``/``"b"``
        or a :class:`CourtSide`), which forces this episode's first
        serve; alternation continues from it. Drill eligibility and
        n-point relaunches follow the forced side exactly as they
        follow an alternated one. Unknown keys raise ``ValueError``.
        """
        serve_side = self._validate_reset_options(options or {})
        if seed is not None:
            self._next_serving_side = CourtSide.A
        self._reset_serve_side = serve_side
        try:
            return super().reset(seed=seed, options=options)
        finally:
            self._reset_serve_side = None

    @staticmethod
    def _validate_reset_options(options: dict[str, Any]) -> CourtSide | None:
        unknown = set(options) - {"serve_side"}
        if unknown:
            raise ValueError(f"unsupported reset options: {sorted(unknown)}")
        if "serve_side" not in options:
            return None
        value = options["serve_side"]
        if isinstance(value, CourtSide):
            return value
        if isinstance(value, str) and value.strip().lower() in ("a", "b"):
            return CourtSide.A if value.strip().lower() == "a" else CourtSide.B
        raise ValueError(
            f"serve_side must be 'a', 'b' or a CourtSide, got {value!r}"
        )

    def reset_model(self):
        self.step_number = 0
        self._crossings = 0
        self._crossings_base = 0
        self._crossings_offset = 0
        self._points_played = 0
        self._point_serve_nudged = 0
        self._point_end_counts = {}
        self._episode_contact_peaks.clear()
        self._pending_shaping = 0.0
        self._pending_reach = 0.0
        self._approach_paid = None
        self._pending_hold = 0.0
        self._hold_anchor_xy = None
        self._hold_travel = 0.0
        self._episode_legal_hits_a = 0
        self._episode_valid_returns_a = 0
        self._episode_rally_returns_a = 0
        self._episode_deep_returns_a = 0
        self._episode_contact_depth_sum_a = 0.0
        self._pending_contact_depth_a = None
        self._drill_fallback_count = 0
        self._last_transition = None
        self._serving_side = (
            self._reset_serve_side
            if self._reset_serve_side is not None
            else self._next_serving_side
        )
        self._initial_serving_side = self._serving_side
        self._next_serving_side = self._serving_side.opponent

        self._launch_point(mid_episode=False)
        self._refresh_court_markers()

        observation = self._get_obs()
        if not bool(np.isfinite(observation).all()):
            raise RuntimeError("reset produced a non-finite observation")
        self._remember_finite_observation(observation)
        return observation

    def _get_reset_info(self) -> dict[str, Any]:
        assert self._last_serve_state is not None
        position, velocity = self._last_serve_state
        return {
            "serve_side": self._serving_side.label,
            "serve_side_is_policy": (1.0 if self._serving_side is CourtSide.A else 0.0),
            "initial_serve_side_is_policy": float(self._initial_serving_side is CourtSide.A),
            # Full initial ball state, so recordings and audits can
            # reproduce the exact serve (the humanoid contract, and the
            # wall-ball review lesson: serve draws must be recoverable
            # from the info stream). For a drilled first point these
            # keys carry the harvested launch ball state, and the
            # drill keys below name the exact library entry (design
            # D3: every launch reproducible from the info stream).
            "serve_ball_position": tuple(float(v) for v in position),
            "serve_ball_velocity": tuple(float(v) for v in velocity),
            "drill_point": 1.0 if self._drill_point_active else 0.0,
            "drill_entry_index": float(self._drill_entry_index),
        }

    #: Human-readable labels matching the observation vector.
    observation_names: tuple[str, ...] = PADDLE_TENNIS_OBSERVATION_NAMES
    action_names: tuple[str, ...] = PADDLE_TENNIS_ACTION_NAMES


__all__ = [
    "PADDLE_TENNIS_ACTION_NAMES",
    "PADDLE_TENNIS_NORMALIZED_SLICE",
    "PADDLE_TENNIS_OBSERVATION_NAMES",
    "PaddleCourtServe",
    "PaddleTennisEnv",
]
