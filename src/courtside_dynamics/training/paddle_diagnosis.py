"""PaddleTennis behavioral diagnosis: the exchange/positioning instrument.

Package home of the instrument first shipped as
``tools/paddle_tennis_diagnosis_probe.py`` (which remains the CLI).
It walks every point's rules-event stream into per-shot, per-exchange,
and positioning records, so a policy's failure mode is separable into
hypotheses (see the tool's docstring and
``docs/paddle_tennis_diagnosis_20260808.md``, where this instrument
separated the ground-era pilot's plateau into "one memorized
serve-return macro, no general ball-reaching" -- H1 -- and rejected
the stroke-authority and opponent-asymmetry explanations).

Living in the package (not ``tools/``) so training can run it:
:class:`DiagnosisProbeCallback` replays the instrument against the
live model at every checkpoint save, writing one report per
checkpoint plus a cached policy-independent oracle reference row into
``reports/diagnosis/``. The callback is exception-isolated -- a
diagnosis failure must never kill a training run (the video-callback
lesson) -- and a failure skips only its own checkpoint; it disables
itself after three consecutive failures rather than failing every
checkpoint.
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from itertools import groupby
from pathlib import Path
from typing import Any

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from courtside_dynamics.envs._paddle_court import (
    PADDLE_COURT,
    scripted_ground_opponent,
)
from courtside_dynamics.envs.paddle_tennis import PaddleTennisEnv
from courtside_dynamics.envs.tennis_rules import (
    CourtSide,
    RallyEventKind,
    TerminationReason,
    _event_side,
)
from courtside_dynamics.experiments import records
from courtside_dynamics.experiments.campaign import DIAGNOSIS_SCHEMA
from courtside_dynamics.seed_ledger import (
    DIAGNOSIS_CALIBRATION,
    validate_diagnosis_seeds,
)
from courtside_dynamics.training.algos import CheckpointPolicy
from courtside_dynamics.training.return_summary import format_returns, summarize_returns

P_DIAG_SEED_START = DIAGNOSIS_CALIBRATION[0]
P_DIAG_EPISODES = 100

#: Exchange-survival table depth (policy hits per point worth reporting).
_MAX_EXCHANGE = 5
#: Steps excluded after the policy's own hit before the recovery-hold
#: window opens (~0.3 s: the swing follow-through is not "wandering").
FOLLOW_THROUGH_STEPS = 30


def native_checkpoint_policy(
    model_path: str | os.PathLike[str],
    vec_normalize_path: str | os.PathLike[str] | None = None,
    *,
    algo: str | None = None,
    allow_legacy: bool = False,
) -> CheckpointPolicy:
    """Load a PaddleTennis policy with its own frozen observation statistics.

    A supplied normalizer must match the bound file. With no path the
    run determines which statistics to use, including raw observations
    for policies trained without normalization.
    """
    checkpoint = records.resolve_checkpoint(
        model_path, normalizer_path=vec_normalize_path, allow_legacy=allow_legacy
    )
    return CheckpointPolicy(checkpoint, PaddleTennisEnv, algo=algo)


@dataclasses.dataclass(slots=True)
class ShotRecord:
    """One racket hit and what became of the ball it struck."""

    hitter: CourtSide
    exchange_index: int  # 1-based count of THIS hitter's hits this point
    crossed: bool = False
    landing_depth: float | None = None  # |x| in the landing half
    landing_lateral: float | None = None
    landed_in: bool | None = None
    outcome: str = "open"  # in | out | net | opponent_hit | terminal


@dataclasses.dataclass(slots=True)
class _FirstApproach:
    """One A-side approach per point. Positive X points from A toward B.

    Capture only the first incoming ball, even in long rallies. The rules
    sampler supplies physics-substep timestamps. Positions and velocities
    are sampled at control boundaries, never on a relaunched ball.
    """

    contact: bool = False
    bounce_substep: int | None = None
    bounce_gap_xy_m: float | None = None
    closest_gap_m: float | None = None
    bounce_to_hit_ms: float | None = None
    face_elevation_deg: float | None = None
    approach_angle_deg: float | None = None
    paddle_forward_m_s: float | None = None
    observation: np.ndarray | None = None

    def sample_gap(self, observation: np.ndarray) -> None:
        """Minimum 3D center distance in the playable window, before contact."""
        if self.bounce_substep is None or self.contact:
            return
        gap = float(np.linalg.norm(observation[21:24]))  # ball minus own head
        if math.isfinite(gap) and (
            self.closest_gap_m is None or gap < self.closest_gap_m
        ):
            self.closest_gap_m = gap

    def hit(self, env: PaddleTennisEnv, substep: int, before: np.ndarray) -> None:
        if self.bounce_substep is not None:
            self.bounce_to_hit_ms = (
                (substep - self.bounce_substep) * env.reading_interval_s * 1000
            )
        # The face is the thin X axis of a box on three slide joints.
        # Its orientation is fixed. The angle of approach can still change
        # with paddle motion. Use pre-step velocities to exclude the impulse.
        face = env.data.geom("player_a_racket_face").xmat.reshape(3, 3)[:, 0]
        self.face_elevation_deg = math.degrees(
            math.atan2(face[2], math.hypot(face[0], face[1]))
        )
        self.paddle_forward_m_s = float(before[12])
        self.observation = before
        relative = before[3:6] - before[12:15]
        speed = float(np.linalg.norm(relative))
        if speed > 0:
            cosine = float(-relative @ face) / speed
            self.approach_angle_deg = math.degrees(
                math.acos(min(1.0, max(-1.0, cosine)))
            )

    def record(
        self, shots: list[ShotRecord], termination: TerminationReason
    ) -> dict[str, Any]:
        """Read the first legal A shot from the existing ordered shot ledger."""
        shot = next((s for s in shots if s.hitter is CourtSide.A), None)
        outcome = shot.outcome if shot else "no_hit"
        if outcome == "open" and termination is not TerminationReason.NONE:
            outcome = {
                TerminationReason.FAILED_TO_CROSS: "failed_to_cross",
                TerminationReason.OUT_OF_BOUNDS: "out",
            }.get(termination, "terminal")
        return {
            "contact": self.contact,
            "legal_hit": shot is not None,
            "crossed": shot is not None and shot.crossed,
            "landed_in": outcome == "in",
            "outcome": outcome,
            "bounce_gap_xy_m": self.bounce_gap_xy_m,
            "closest_gap_m": self.closest_gap_m,
            "bounce_to_hit_ms": self.bounce_to_hit_ms,
            "face_elevation_deg": self.face_elevation_deg,
            "approach_angle_deg": self.approach_angle_deg,
            "paddle_forward_m_s": self.paddle_forward_m_s,
            "landing_x_m": shot.landing_depth if shot else None,
            "landing_y_m": shot.landing_lateral if shot else None,
        }


@dataclasses.dataclass(slots=True)
class EpisodeTrace:
    """Instrumented record of one point."""

    serve_side_is_policy: bool
    shots: list[ShotRecord]
    policy_hits: int
    crossings: int
    termination: str
    ender: str  # attribution label, see _attribute_ender
    recovery_travel: list[float]  # per policy hit: hold-window XY path (m)
    ready_errors: list[float]  # per incoming first bounce on policy side
    touched_after_bounce: list[bool]
    episode_seed: int = 0
    episode_step: int = 0
    episode_end: str | None = None
    episode_len: int = 0
    points_per_episode: int | None = 1
    episode_rally_returns_a: int = 0
    episode_valid_return_count_a: int = 0
    first_return: dict[str, Any] | None = None
    #: What the policy saw when it chose the command of its first legal hit.
    first_hit_observation: np.ndarray | None = None


def _attribute_ender(
    termination: TerminationReason,
    open_shot: ShotRecord | None,
    expected_returner: CourtSide | None,
) -> str:
    """Name who/what ended the point, from the rules' perspective.

    The rules decide the rally-state faults before the line call:
    an untouched ball that bounced IN and then skipped out ends
    SECOND_BOUNCE (the receiver who never reached it), and a shot
    that comes down on its hitter's own side ends FAILED_TO_CROSS, so
    OUT_OF_BOUNDS only ever means the open shot's (or the feed's)
    first landing was out. The rules used to call that skip-out
    OUT_OF_BOUNDS, and attributing it by hitter alone inverted H1
    evidence into H3 (adversarial review, 2026-08-08) -- the label
    itself is now right, so attribution needs no shot-ledger repair.
    """
    if termination is TerminationReason.NONE:
        return "cap"
    prefix_by_side = {CourtSide.A: "policy", CourtSide.B: "opponent"}
    if termination is TerminationReason.OUT_OF_BOUNDS:
        if open_shot is not None:
            return f"{prefix_by_side[open_shot.hitter]}_shot_out"
        return "feed_out"
    if termination is TerminationReason.BALL_NET:
        if open_shot is not None:
            return f"{prefix_by_side[open_shot.hitter]}_shot_net"
        return "feed_net"
    if termination is TerminationReason.SECOND_BOUNCE:
        if expected_returner is not None:
            return f"{prefix_by_side[expected_returner]}_never_reached"
        return "second_bounce"
    if termination is TerminationReason.VOLLEY_RETURN:
        if expected_returner is not None:
            return f"{prefix_by_side[expected_returner]}_volley_fault"
        return "volley_fault"
    return termination.name.lower()


def run_episode(
    env: PaddleTennisEnv,
    policy: Callable[[np.ndarray], np.ndarray],
    seed: int,
    *,
    first_server: str | None = None,
    point_limit: int | None = None,
) -> tuple[list[EpisodeTrace], list[float]]:
    """Walk an episode's event stream into per-POINT traces.

    Reads ``env._last_transition`` (the rules transition of the step
    just taken) for ordered semantic events with positions -- the same
    private surface the P3 harness reads on the prototype scene; the
    info dict does not carry event positions.

    Under the frozen one-point default this returns exactly one trace
    (and no inter-point travels). Under n-point play
    (docs/design_paddle_tennis_npoint.md) the rules machine still
    emits a terminated transition at each point's end -- the env
    absorbs it -- so the walk segments on those transitions: one
    trace per point (the truncation-cut partial point included, with
    its cap-style ender, exactly like a cap-truncated one-point
    episode), plus the era's new metric, one **inter-point recovery
    travel** per boundary: the policy paddle's XY path length from
    the point's end until the next feed's arrival (its first
    bounce; a feed that nets or dies without bouncing bounds its
    window at that point's end instead, and the cap bounds the
    last window at episode end).

    The episode's first serve continues the env's own alternation: a
    seeded reset restarts alternation at side A (the env's
    reproducible-reset contract), so the walk forces the side the
    alternation would serve next -- consecutive episodes on one env
    keep alternating exactly as the instrument always measured them.
    Use ``first_server`` to fix the first serve independently of the
    number of points in the previous episode.

    For isolated comparisons, stop after recording the requested point.
    The environment's original clock, observation and point endings stay
    intact. A prefix is not a completed episode.
    """
    if point_limit is not None and (type(point_limit) is not int or point_limit < 1):
        raise ValueError("point_limit must be a positive integer")
    observation, reset_info = env.reset(
        seed=seed,
        options={"serve_side": env._next_serving_side if first_server is None else first_server},
    )
    serve_side_is_policy = reset_info["serve_side_is_policy"] >= 0.5
    feed_receiver = CourtSide.B if serve_side_is_policy else CourtSide.A

    traces: list[EpisodeTrace] = []
    interpoint_travels: list[float] = []
    interpoint_active = False
    interpoint_travel = 0.0
    point_crossings_start = 0

    shots: list[ShotRecord] = []
    approach = _FirstApproach()
    open_shot: ShotRecord | None = None
    hits_by_side = {CourtSide.A: 0, CourtSide.B: 0}
    recovery_travel: list[float] = []
    ready_errors: list[float] = []
    touched_after_bounce: list[bool] = []
    feed_bounced = False

    # Recovery-hold window over the policy paddle: opens
    # FOLLOW_THROUGH_STEPS after its own legal hit (excluding the
    # swing), closes at the opponent's next legal hit or terminal.
    # Measures whether the player holds ground while its shot is away
    # -- the honest "wandering" number (the first draft's hit-to-bounce
    # window included the swing and the legitimate run-up, so the
    # designed hold-ground oracle itself measured as zipping).
    window_countdown = -1  # steps until the window opens; -1 = closed
    window_active = False
    window_travel = 0.0
    awaiting_touch = False
    raw = observation.copy()

    def close_window() -> None:
        nonlocal window_active, window_countdown, window_travel
        if window_active:
            recovery_travel.append(window_travel)
        window_active = False
        window_countdown = -1
        window_travel = 0.0

    info: dict = {}
    last_nudges = 0
    while True:
        before = raw
        previous_paddle = before[9:12]
        observation, _, terminated, truncated, info = env.step(policy(observation))
        raw = env.observation_for_side(CourtSide.A)
        paddle = raw[9:12]
        # A sanctioned relaunch nudge is a referee teleport, not
        # policy motion: its step contributes to neither travel
        # metric (the step's genuine motion is bounded by the
        # measured 0.123 m boundary jump, versus the up-to-0.45 m
        # teleport it would overcount).
        nudges_now = int(info.get("point_serve_nudged", 0))
        nudged_step = nudges_now > last_nudges
        last_nudges = nudges_now
        if window_countdown > 0:
            window_countdown -= 1
            if window_countdown == 0:
                window_active = True
        elif window_active and not nudged_step:
            window_travel += float(np.linalg.norm(paddle[:2] - previous_paddle[:2]))
        if interpoint_active and not nudged_step:
            interpoint_travel += float(np.linalg.norm(paddle[:2] - previous_paddle[:2]))
        transition = env._last_transition
        assert transition is not None
        # A racket event that the rules rejected as a terminal fault
        # (volley, double hit, wrong hitter...) is NOT a made hit:
        # only sides listed in valid_racket_hits earn ledger entries
        # (the first draft counted fault touches, inflating exchange
        # survival exactly where the H1 verdict looks).
        legal_credits = Counter(transition.valid_racket_hits)
        for event in transition.processed_events:
            if event.kind is RallyEventKind.BALL_RACKET_A:
                approach.contact = True
                if legal_credits[CourtSide.A] <= 0:
                    continue
                legal_credits[CourtSide.A] -= 1
                hits_by_side[CourtSide.A] += 1
                if hits_by_side[CourtSide.A] == 1:
                    approach.hit(env, event.substep, before)
                if open_shot is not None and open_shot.outcome == "open":
                    open_shot.outcome = "opponent_hit"
                open_shot = ShotRecord(
                    hitter=CourtSide.A,
                    exchange_index=hits_by_side[CourtSide.A],
                )
                shots.append(open_shot)
                close_window()
                window_countdown = FOLLOW_THROUGH_STEPS
                if awaiting_touch:
                    touched_after_bounce.append(True)
                    awaiting_touch = False
            elif event.kind is RallyEventKind.BALL_RACKET_B:
                if legal_credits[CourtSide.B] <= 0:
                    continue
                legal_credits[CourtSide.B] -= 1
                hits_by_side[CourtSide.B] += 1
                if open_shot is not None and open_shot.outcome == "open":
                    open_shot.outcome = "opponent_hit"
                open_shot = ShotRecord(
                    hitter=CourtSide.B,
                    exchange_index=hits_by_side[CourtSide.B],
                )
                shots.append(open_shot)
                # The ball is coming back: the hold window ends.
                close_window()
            elif event.kind in (
                RallyEventKind.NET_CROSSING_TO_A,
                RallyEventKind.NET_CROSSING_TO_B,
            ):
                if (
                    open_shot is not None
                    and _event_side(event.kind) is open_shot.hitter.opponent
                ):
                    open_shot.crossed = True
            elif event.kind in (
                RallyEventKind.BALL_COURT_A,
                RallyEventKind.BALL_COURT_B,
            ):
                if event.position is None:
                    continue
                in_bounds = bool(
                    event.in_bounds
                    if event.in_bounds is not None
                    else PADDLE_COURT.is_in_bounds(event.position[0], event.position[1])
                )
                incoming_first_bounce = False
                if (
                    open_shot is not None
                    and open_shot.crossed
                    and open_shot.outcome == "open"
                    and _event_side(event.kind) is open_shot.hitter.opponent
                ):
                    open_shot.landing_depth = abs(float(event.position[0]))
                    open_shot.landing_lateral = float(event.position[1])
                    open_shot.landed_in = in_bounds
                    open_shot.outcome = "in" if in_bounds else "out"
                    incoming_first_bounce = (
                        open_shot.hitter is CourtSide.B and in_bounds
                    )
                elif not feed_bounced and open_shot is None:
                    # The serve's own first bounce.
                    feed_bounced = True
                    incoming_first_bounce = feed_receiver is CourtSide.A and in_bounds
                    if interpoint_active:
                        # The new feed has arrived: the inter-point
                        # recovery window closes (npoint design §2).
                        interpoint_travels.append(interpoint_travel)
                        interpoint_active = False
                        interpoint_travel = 0.0
                if incoming_first_bounce and event.kind is RallyEventKind.BALL_COURT_A:
                    # A playable ball just bounced on the policy's
                    # side: ready-position snapshot. Guarded to
                    # incoming FIRST bounces only -- the first draft
                    # also fired on the policy's own failed-to-cross
                    # landings and second bounces, polluting the
                    # ready-error and touch-rate baselines.
                    head = previous_paddle if nudged_step else paddle
                    error = float(
                        np.hypot(
                            head[0] - float(event.position[0]),
                            head[1] - float(event.position[1]),
                        )
                    )
                    if not approach.contact and approach.bounce_substep is None:
                        approach.bounce_substep = event.substep
                        approach.bounce_gap_xy_m = error
                    ready_errors.append(error)
                    awaiting_touch = True
        point_ended = bool(transition.terminated_now and not terminated)
        if not point_ended and not terminated:
            approach.sample_gap(raw)
        if point_ended or terminated or truncated:
            # Finalize the current point's trace (boundary, episode
            # fault, or cap truncation mid-point).
            if awaiting_touch:
                touched_after_bounce.append(False)
                awaiting_touch = False
            close_window()
            # The info's point-scope termination keys name what ended
            # this step's point, including the env's forced-nonfinite
            # backstop (whose rules snapshot still reads "none"), so
            # unsafe endings are countable from traces alone.
            termination = TerminationReason(int(info["termination_reason"]))
            if (
                open_shot is not None
                and open_shot.outcome == "open"
                and termination is TerminationReason.BALL_NET
            ):
                open_shot.outcome = "net"
            traces.append(
                EpisodeTrace(
                    serve_side_is_policy=serve_side_is_policy,
                    shots=shots,
                    policy_hits=hits_by_side[CourtSide.A],
                    crossings=int(info["crossings"]) - point_crossings_start,
                    termination=str(info["termination_reason_name"]),
                    ender=_attribute_ender(
                        termination,
                        open_shot,
                        transition.after.expected_returner,
                    ),
                    recovery_travel=recovery_travel,
                    ready_errors=ready_errors,
                    touched_after_bounce=touched_after_bounce,
                    episode_seed=seed,
                    episode_step=int(env.step_number),
                    episode_end=(
                        "timeout"
                        if truncated
                        else str(info["termination_reason_name"])
                        if terminated
                        else None
                    ),
                    episode_len=env.episode_len,
                    points_per_episode=env.points_per_episode,
                    episode_rally_returns_a=int(info["episode_rally_returns_a"]),
                    episode_valid_return_count_a=int(info["episode_valid_return_count_a"]),
                    first_return=approach.record(shots, termination),
                    first_hit_observation=approach.observation,
                )
            )
            if len(traces) == point_limit:
                break
            point_crossings_start = int(info["crossings"])
            if point_ended and not (terminated or truncated):
                # A new point was relaunched inside this step: reset
                # the per-point state and open the inter-point
                # recovery window (env._serving_side already names
                # the new server).
                serve_side_is_policy = env._serving_side is CourtSide.A
                feed_receiver = CourtSide.B if serve_side_is_policy else CourtSide.A
                shots = []
                approach = _FirstApproach()
                open_shot = None
                hits_by_side = {CourtSide.A: 0, CourtSide.B: 0}
                recovery_travel = []
                ready_errors = []
                touched_after_bounce = []
                feed_bounced = False
                # One travel entry per boundary: if the previous
                # window never met its feed's first bounce (the feed
                # netted/died first), it closes here at the point's
                # end instead of being silently dropped.
                if interpoint_active:
                    interpoint_travels.append(interpoint_travel)
                interpoint_active = True
                interpoint_travel = 0.0
        if terminated or truncated:
            break

    if interpoint_active:
        interpoint_travels.append(interpoint_travel)

    return traces, interpoint_travels


def evaluation_kwargs(config: Mapping[str, Any]) -> dict[str, Any]:
    """Rebuild the recorded evaluation task for both CLI and notebook probes."""
    profile = config.get("evaluation_env")
    if not isinstance(profile, Mapping) or profile.get("class") != "PaddleTennisEnv":
        raise ValueError(
            "PaddleTennisEnv diagnosis requires recorded evaluation constructor kwargs"
        )
    kwargs = profile.get("constructor_kwargs")
    if not isinstance(kwargs, Mapping):
        raise ValueError("config.json records no evaluation constructor kwargs")
    from courtside_dynamics.task_identity import check_task_identity

    records.check_checkpoint_environment(config, PaddleTennisEnv)
    check_task_identity(profile, PaddleTennisEnv, label="evaluation_env")
    return dict(kwargs)


def opponent_failed(t: EpisodeTrace) -> bool | None:
    """Whether the opponent cost the policy its second hit of a point.

    None unless the policy's first shot landed in. True when the opponent
    then missed the ball or did not get it back, so the policy never had a
    second ball to play.
    """
    first = next((s for s in t.shots if s.hitter is CourtSide.A), None)
    if first is None or first.landed_in is not True:
        return None
    if t.policy_hits > 1:
        return False
    return (
        t.ender.startswith("opponent_")
        or t.ender == "racket_b_net"
        or (
            t.ender in ("failed_to_cross", "double_hit")
            and t.shots[-1].hitter is CourtSide.B
        )
    )


def paddle_campaign_metrics(
    traces: Sequence[EpisodeTrace], interpoint_travels: Sequence[float] | None = None
) -> dict[str, Any]:
    """Reduce points once for the checkpoint report, plot and campaign bars.

    Survival includes points cut short at the horizon. Contacts count legal
    touches per playable incoming bounce. Unobserved rates are null.
    """
    if not traces:
        raise ValueError("at least one diagnosis trace is required")

    touched = [flag for t in traces for flag in t.touched_after_bounce]
    successes = int(sum(touched))
    metrics: dict[str, Any] = {
        "points": len(traces),
        "partial_points": sum(t.ender == "cap" for t in traces),
        "unsafe_terminations": sum(
            t.termination in ("nonfinite_state", "unsafe_physics") for t in traces
        ),
        "touched_after_bounce_count": successes,
        "touched_after_bounce_samples": len(touched),
        "touched_after_bounce_rate": successes / len(touched) if touched else None,
        "crossings_mean": float(np.mean([t.crossings for t in traces])),
    }
    for label, serving in (("receiving", False), ("serving", True)):
        split = [t for t in traces if t.serve_side_is_policy == serving]
        metrics[f"{label}_points"] = len(split)
        metrics[f"{label}_partial_points"] = sum(t.ender == "cap" for t in split)
        for k in range(1, _MAX_EXCHANGE + 1):
            count = sum(t.policy_hits >= k for t in split)
            metrics[f"k{k}_{label}_count"] = count
            metrics[f"k{k}_{label}_survival"] = count / len(split) if split else None
        # Beside k=2: of the points whose first shot landed in, how many the
        # opponent ended.
        failed = [f for f in map(opponent_failed, split) if f is not None]
        metrics[f"first_in_{label}_count"] = len(failed)
        metrics[f"opponent_failed_{label}_count"] = sum(failed)
        metrics[f"opponent_failed_{label}_rate"] = (
            sum(failed) / len(failed) if failed else None
        )
    for k in (2, 3):
        rates = [metrics[f"k{k}_{side}_survival"] for side in ("receiving", "serving")]
        metrics[f"k{k}_either_survival"] = max(
            (x for x in rates if x is not None), default=None
        )

    for name, denominator, values in (
        (
            "ready_error",
            "ready_error_samples",
            [x for t in traces for x in t.ready_errors],
        ),
        (
            "recovery_hold_travel",
            "recovery_hold_samples",
            [x for t in traces for x in t.recovery_travel],
        ),
        ("interpoint_travel", "interpoint_boundaries", interpoint_travels),
    ):
        metrics[denominator] = len(values) if values is not None else None
        # Preserve unsafe endings even when an invalid position made a
        # distance undefined. Never write NaN or silently drop a sample.
        if values is None or not len(values) or not np.isfinite(values).all():
            metrics[f"{name}_mean"] = metrics[f"{name}_p90"] = None
        else:
            samples = np.asarray(values, dtype=np.float64)
            metrics[f"{name}_mean"] = float(np.mean(samples))
            metrics[f"{name}_p90"] = float(np.percentile(samples, 90))
    return metrics


def _shot_stats(shots: list[ShotRecord]) -> dict[str, Any]:
    result: dict[str, Any] = {
        "shots": len(shots),
        "crossed": sum(s.crossed for s in shots),
        "landed_in": sum(s.landed_in is True for s in shots),
    }
    for name, landed_in in (("in", True), ("out", False)):
        depths = [
            s.landing_depth
            for s in shots
            if s.landed_in is landed_in and s.landing_depth is not None
        ]
        result[f"{name}_depth_samples"] = len(depths)
        result[f"{name}_depth_mean"] = (
            float(np.mean(depths)) if depths and np.isfinite(depths).all() else None
        )
    return result


def point_record(t: EpisodeTrace) -> dict[str, Any]:
    """Serialize one point identically for continuous play and isolated replays."""
    return {
        "end_step": t.episode_step,
        "server": "A" if t.serve_side_is_policy else "B",
        "legal_hits_a": t.policy_hits,
        "crossings": t.crossings,
        "touches": sum(t.touched_after_bounce),
        "bounce_opportunities": len(t.touched_after_bounce),
        "partial": t.ender == "cap",
        "termination": t.termination,
        "ender": t.ender,
        "first_return": t.first_return,
    }


def diagnosis_record(
    traces: Sequence[EpisodeTrace],
    label: str,
    *,
    interpoint_travels: Sequence[float] | None = None,
    step: int | None = None,
    run_id: str | None = None,
    stop_reason: str | None = None,
) -> dict[str, Any]:
    """Build one JSON-compatible measurement, retaining point denominators."""
    metrics = paddle_campaign_metrics(traces, interpoint_travels)
    shot_ledger = {
        "policy, all": _shot_stats(
            [s for t in traces for s in t.shots if s.hitter is CourtSide.A]
        )
    }
    for name, serving in (("receiving", False), ("serving", True)):
        shots = [
            s
            for t in traces
            if t.serve_side_is_policy == serving
            for s in t.shots
            if s.hitter is CourtSide.A
        ]
        for k in (1, 2, 3):
            shot_ledger[f"policy {name}, hit #{k}"] = _shot_stats(
                [s for s in shots if s.exchange_index == k]
            )
    shot_ledger["opponent, all"] = _shot_stats(
        [s for t in traces for s in t.shots if s.hitter is CourtSide.B]
    )

    episodes: list[dict[str, Any]] = []
    for seed, group in groupby(traces, key=lambda t: t.episode_seed):
        points = list(group)
        if seed != traces[0].episode_seed + len(episodes):
            raise ValueError("diagnosis needs consecutive episode seeds")
        episodes.append(
            {
                "seed": seed,
                "steps": points[-1].episode_step,
                "stop_reason": points[-1].episode_end,
                "points": [point_record(t) for t in points],
            }
        )
    limit = traces[0].points_per_episode
    mode = (
        "continuous"
        if limit is None
        else ("one_point" if limit == 1 else "fixed_points")
    )
    return {
        "schema": DIAGNOSIS_SCHEMA,
        "run_id": run_id,
        "player": label,
        "step": step,
        "stop_reason": stop_reason,
        "mode": mode,
        "episode_len": traces[0].episode_len,
        "points_per_episode": limit,
        "episodes": len(episodes),
        "seed_start": traces[0].episode_seed,
        "seed_stop": traces[-1].episode_seed + 1,
        "metrics": metrics,
        "episode_records": episodes,
        "first_returns": summarize_returns(episodes),
        "shot_ledger": shot_ledger,
        "enders": dict(Counter(t.ender for t in traces).most_common()),
        "terminations": dict(Counter(t.termination for t in traces).most_common()),
    }


def format_diagnosis(record: Mapping[str, Any]) -> str:
    """Render the same counts and rates the campaign decision consumes."""
    m = record["metrics"]
    lines = [
        f"player: {record['player']}  ({m['points']} points)",
        f"{record['mode']} · {record['episodes']} episodes · seeds "
        f"{record['seed_start']}–{record['seed_stop'] - 1} · "
        f"{m['partial_points']} partial points · {m['unsafe_terminations']} unsafe endings",
    ]
    if record["stop_reason"] is not None:
        lines.append(f"training stop: {record['stop_reason']}")
    if record.get("first_returns"):
        lines.extend(format_returns(record["first_returns"]))
    lines.append("shot ledger:")
    for label, stats in record["shot_ledger"].items():
        n = stats["shots"]
        line = f"  {label:<26} n={n}"
        if n:
            line += f"  crossed {stats['crossed'] / n:4.0%} in {stats['landed_in'] / n:4.0%}"
            for name in ("in", "out"):
                depth = stats[f"{name}_depth_mean"]
                if depth is not None:
                    line += f"  {name}-depth {depth:.2f}"
        lines.append(line)
    for side in ("receiving", "serving"):
        n = m[f"{side}_points"]
        if n:
            rates = []
            for k in range(1, _MAX_EXCHANGE + 1):
                count = m[f"k{k}_{side}_count"]
                rate = m[f"k{k}_{side}_survival"]
                rates.append(f"k={k}:{rate:.0%} ({count}/{n})")
            lines.append(
                f"exchange survival, policy {side} ({n} points): " + "  ".join(rates)
            )
        # Records from before this count existed do not have it.
        landed = m.get(f"first_in_{side}_count")
        if landed:
            failed = m[f"opponent_failed_{side}_count"]
            lines.append(
                f"opponent failed after the policy's first shot landed in, {side}: "
                f"{failed / landed:.0%} ({failed}/{landed})"
            )

    lines.append(
        "point enders: " + ", ".join(f"{k} {v}" for k, v in record["enders"].items())
    )
    for label, name, denominator in (
        ("recovery hold", "recovery_hold_travel", "recovery_hold_samples"),
        ("ready position", "ready_error", "ready_error_samples"),
        ("inter-point recovery", "interpoint_travel", "interpoint_boundaries"),
    ):
        mean = m[f"{name}_mean"]
        if mean is not None:
            lines.append(
                f"{label}: mean {mean:.2f} m (p90 {m[f'{name}_p90']:.2f}) "
                f"over {m[denominator]} samples"
            )
    rate = m["touched_after_bounce_rate"]
    if rate is not None:
        lines.append(
            f"touched after bounce {rate:.0%} "
            f"({m['touched_after_bounce_count']}/{m['touched_after_bounce_samples']})"
        )
    lines.append(
        f"crossings mean {m['crossings_mean']:.2f} · terminations "
        + ", ".join(f"{k} {v}" for k, v in record["terminations"].items())
    )
    return "\n".join(lines)


def report(
    traces: list[EpisodeTrace],
    label: str,
    *,
    interpoint_travels: list[float] | None = None,
) -> str:
    return format_diagnosis(
        diagnosis_record(traces, label, interpoint_travels=interpoint_travels)
    )


def plot_diagnosis(probes: Iterable[Mapping[str, Any]]):
    """Plot one run's measurements in step order. Missing rates stay gaps."""
    import matplotlib.pyplot as plt

    rows = list(probes)
    if not rows or any(
        row.get("schema") != DIAGNOSIS_SCHEMA or type(row.get("step")) is not int
        for row in rows
    ):
        raise ValueError("provide scheduled diagnosis records with integer steps")
    rows.sort(key=lambda row: row["step"])
    keys = (
        "run_id",
        "mode",
        "episode_len",
        "points_per_episode",
        "seed_start",
        "seed_stop",
    )
    if any(row[key] != rows[0][key] for row in rows for key in keys):
        raise ValueError("cannot mix diagnosis tasks, runs or seed ranges")
    steps = [row["step"] for row in rows]
    if len(set(steps)) != len(steps):
        raise ValueError("duplicate diagnosis step")

    fig, (rates, errors) = plt.subplots(
        2, 1, sharex=True, figsize=(9, 6), layout="constrained"
    )
    for key, label in (
        ("touched_after_bounce_rate", "Touch after bounce"),
        ("k1_receiving_survival", "Receiving k=1"),
        ("k1_serving_survival", "Serving k=1"),
        ("k2_either_survival", "Either side k=2"),
    ):
        rates.plot(
            steps, [row["metrics"][key] for row in rows], marker="o", label=label
        )
    rates.set(
        ylabel="Point or bounce fraction",
        ylim=(-0.02, 1.02),
        title=f"PaddleTennis · {rows[0]['mode']}",
    )
    rates.legend(ncol=2, fontsize="small")
    errors.plot(steps, [row["metrics"]["ready_error_mean"] for row in rows], marker="o")
    errors.set(ylabel="Mean ready error (m)", xlabel="Training steps")
    return fig


def _write_probe(path: Path, record: Mapping[str, Any]) -> None:
    """Publish the strict JSON last, once the human report is complete."""
    data = json.dumps(record, allow_nan=False, indent=2)
    records.write_text_atomic(path.with_suffix(".txt"), format_diagnosis(record) + "\n")
    records.write_text_atomic(path, data + "\n")


def finalize_diagnosis(
    save_dir: str | os.PathLike[str],
    *,
    step: int,
    stop_reason: str | None,
    run_id: str | None = None,
) -> None:
    """Stamp a stop only at its real step, leaving earlier probes unchanged."""
    path = Path(save_dir) / f"diagnosis_probe_{step}.json"
    if not path.is_file() or stop_reason is None:
        return
    record = records.read_json_object(path)
    if (
        record.get("step") != step
        or record.get("run_id") != run_id
        or record.get("schema") != DIAGNOSIS_SCHEMA
    ):
        raise ValueError("cannot finalize a diagnosis record from another run or step")
    record["stop_reason"] = stop_reason
    try:
        _write_probe(path, record)
    except (KeyError, AttributeError, TypeError, ZeroDivisionError) as error:
        raise ValueError(f"malformed diagnosis evidence in {path}") from error


def run_player(
    policy: Callable[[np.ndarray], np.ndarray],
    *,
    episodes: int,
    seed_start: int,
    env_fn: Callable[[], PaddleTennisEnv] = PaddleTennisEnv,
    alternate_first_serve: bool = False,
) -> tuple[list[EpisodeTrace], list[float]]:
    """All point traces plus inter-point recovery travels.

    One trace per point (== one per episode under the frozen
    one-point default, where the travel list is always empty). Set
    ``alternate_first_serve`` to alternate A then B by episode, independently
    of point counts in earlier episodes.
    """
    if episodes <= 0:
        raise ValueError("episodes must be positive")
    validate_diagnosis_seeds(seed_start, episodes)
    env = env_fn()
    traces: list[EpisodeTrace] = []
    travels: list[float] = []
    try:
        for seed in range(seed_start, seed_start + episodes):
            first_server = (
                "ab"[(seed - seed_start) % 2] if alternate_first_serve else None
            )
            episode_traces, episode_travels = run_episode(
                env, policy, seed, first_server=first_server
            )
            traces.extend(episode_traces)
            travels.extend(episode_travels)
        return traces, travels
    finally:
        env.close()


class DiagnosisProbeCallback(BaseCallback):
    """Run the diagnosis instrument against the live model at checkpoints.

    ``save_freq`` uses callback-call units (the caller converts env
    steps, matching ``CheckpointCallback``). The oracle reference row
    is measured once, lazily, at the first trigger (it is
    policy-independent). Reports land in ``save_dir`` as
    ``diagnosis_probe_<num_timesteps>`` and ``diagnosis_probe_oracle``,
    each in JSON and text.

    ``env_fn`` is the probe-env factory; ``train()`` passes the run's
    resolved evaluation factory so a TOML ``[env]`` override reaches
    the diagnosis env too -- the instrument must measure the task the
    run actually trains on, never a silently different stock env.

    Any exception is caught and logged -- printed, and appended to
    ``diagnosis_probe_failures.txt`` in ``save_dir`` so an unattended
    run's artifacts explain their own gaps -- and costs only that
    checkpoint's report: a broken diagnosis must never cost the
    training run. A transient failure (one bad checkpoint, a full
    disk) skips one report; ``MAX_CONSECUTIVE_FAILURES`` failures in a
    row (a persistent fault: the wrong env for the instrument, a
    corrupt normalizer) disable the callback for the rest of the run
    rather than paying the probe's wall clock at every save.
    """

    #: Consecutive failed checkpoints that disable the probe.
    MAX_CONSECUTIVE_FAILURES = 3

    def __init__(
        self,
        *,
        save_dir: str,
        save_freq: int,
        episodes: int = 30,
        seed_start: int = P_DIAG_SEED_START,
        env_fn: Callable[[], PaddleTennisEnv] = PaddleTennisEnv,
        run_id: str | None = None,
        verbose: int = 0,
    ) -> None:
        super().__init__(verbose)
        if save_freq <= 0:
            raise ValueError("save_freq must be positive")
        if episodes <= 0:
            raise ValueError("episodes must be positive")
        validate_diagnosis_seeds(seed_start, episodes)
        self.run_id = run_id
        self.save_dir = save_dir
        self.save_freq = int(save_freq)
        self.episodes = int(episodes)
        self.seed_start = int(seed_start)
        self.env_fn = env_fn
        self._disabled = False
        self._consecutive_failures = 0
        self._oracle_written = False

    def _policy(self) -> Callable[[np.ndarray], np.ndarray]:
        vec_normalize = self.model.get_vec_normalize_env()

        def act(observation: np.ndarray) -> np.ndarray:
            normalized = observation
            if vec_normalize is not None:
                batch = vec_normalize.normalize_obs(
                    observation[None, :].astype(np.float64)
                )
                # Box observations normalize to an array, never a dict.
                assert isinstance(batch, np.ndarray)
                normalized = batch[0]
            action, _ = self.model.predict(normalized, deterministic=True)
            return np.asarray(action, dtype=np.float64)

        return act

    def _measure(
        self, policy: Callable[[np.ndarray], np.ndarray], step: int | None
    ) -> None:
        traces, travels = run_player(
            policy,
            episodes=self.episodes,
            seed_start=self.seed_start,
            env_fn=self.env_fn,
        )
        label = "ground oracle (reference)" if step is None else f"checkpoint@{step}"
        record = diagnosis_record(
            traces, label, interpoint_travels=travels, step=step, run_id=self.run_id
        )
        suffix = "oracle" if step is None else str(step)
        _write_probe(Path(self.save_dir) / f"diagnosis_probe_{suffix}.json", record)

    def _run_probe(self) -> None:
        if not self._oracle_written:
            self._measure(scripted_ground_opponent, None)
            self._oracle_written = True
        self._measure(self._policy(), self.num_timesteps)
        if self.verbose:
            print(f"[diagnosis] wrote probe report at {self.num_timesteps} steps")

    def _record_failure(self, message: str) -> None:
        """Best-effort durable copy of a failure line (never raises)."""
        try:
            os.makedirs(self.save_dir, exist_ok=True)
            path = os.path.join(self.save_dir, "diagnosis_probe_failures.txt")
            with open(path, "a", encoding="utf-8") as handle:
                handle.write(message + "\n")
        except OSError:
            pass

    def _on_step(self) -> bool:
        if self._disabled or self.n_calls % self.save_freq != 0:
            return True
        try:
            self._run_probe()
        except Exception as error:  # Isolation by design
            self._consecutive_failures += 1
            self._disabled = (
                self._consecutive_failures >= self.MAX_CONSECUTIVE_FAILURES
            )
            message = (
                f"[diagnosis] probe failed at {self.num_timesteps} steps "
                f"({self._consecutive_failures}/"
                f"{self.MAX_CONSECUTIVE_FAILURES} consecutive): {error!r}; "
                + (
                    "disabled for the rest of the run"
                    if self._disabled
                    else "skipping this checkpoint"
                )
            )
            print(message)
            self._record_failure(message)
        else:
            self._consecutive_failures = 0
        return True
