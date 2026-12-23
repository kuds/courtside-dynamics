"""First-return measurements against independent reads of court A and the ledger."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from courtside_dynamics.envs._paddle_court import (
    PADDLE_COURT,
    scripted_ground_opponent,
    scripted_lead_charge_opponent,
    scripted_lob_witness,
    scripted_statue_witness,
)
from courtside_dynamics.envs.paddle_tennis import PaddleTennisEnv
from courtside_dynamics.envs.tennis_rules import CourtSide, RallyEventKind
from courtside_dynamics.training.paddle_diagnosis import diagnosis_record, run_episode


def test_first_incoming_ball_in_a_multi_hit_rally():
    """Later exchanges cannot overwrite the first hit, even at timeout."""
    env = PaddleTennisEnv(episode_len=500, points_per_episode=None)
    positions = []
    velocities = []
    events = {}

    def observe(obs):
        if env._last_transition is not None:
            for event in env._last_transition.processed_events:
                events.setdefault(event.kind, (event, env.step_number))
        positions.append(
            (env._ball_position().copy(), env._paddle_position(CourtSide.A).copy())
        )
        velocities.append(
            (
                env._ball_velocity().copy(),
                env._paddles[CourtSide.A].velocity(env.data).copy(),
            )
        )
        return scripted_ground_opponent(obs)

    try:
        (trace,), _ = run_episode(env, observe, 1000, first_server="b")
        reading_s = env.reading_interval_s
    finally:
        env.close()
    assert trace.ender == "cap" and trace.policy_hits >= 2
    row = trace.first_return
    assert row["contact"] and row["legal_hit"] and row["crossed"]
    assert row["outcome"] == "in" and row["landed_in"]
    bounce, start = events[RallyEventKind.BALL_COURT_A]
    hit, end = events[RallyEventKind.BALL_RACKET_A]
    landing, _ = events[RallyEventKind.BALL_COURT_B]
    assert row["landing_x_m"] == landing.position[0]
    assert row["landing_y_m"] == landing.position[1]
    assert row["bounce_to_hit_ms"] == pytest.approx(
        (hit.substep - bounce.substep) * reading_s * 1000
    )
    assert row["bounce_gap_xy_m"] == pytest.approx(
        math.dist(positions[start][1][:2], bounce.position[:2])
    )
    assert row["closest_gap_m"] == pytest.approx(
        min(math.dist(ball, paddle) for ball, paddle in positions[start:end])
    )
    ball, paddle = velocities[end - 1]
    normal = np.array([math.cos(math.radians(10)), 0, math.sin(math.radians(10))])
    incoming = paddle - ball
    assert row["face_elevation_deg"] == pytest.approx(10)
    assert row["paddle_forward_m_s"] == paddle[0]
    assert row["approach_angle_deg"] == pytest.approx(
        math.degrees(math.acos(incoming @ normal / np.linalg.norm(incoming)))
    )


@pytest.mark.parametrize(("cap", "crossed"), [(105, False), (170, True)])
def test_first_shot_in_flight_at_the_cap(cap, crossed):
    env = PaddleTennisEnv(episode_len=cap, points_per_episode=None)
    try:
        (trace,), _ = run_episode(env, scripted_ground_opponent, 1000, first_server="b")
    finally:
        env.close()
    row = trace.first_return
    assert row["outcome"] == "open"
    assert row["contact"] and row["legal_hit"]
    assert row["crossed"] is crossed
    assert not row["landed_in"]
    assert row["landing_x_m"] is None and row["landing_y_m"] is None


@pytest.mark.parametrize(
    ("server", "player", "ender", "contact", "outcome"),
    [
        ("a", scripted_statue_witness, "policy_never_reached", False, "no_hit"),
        ("b", scripted_lead_charge_opponent, "policy_volley_fault", True, "no_hit"),
        ("b", scripted_lob_witness, "policy_shot_out", True, "out"),
    ],
)
def test_point_relaunch_and_faults(server, player, ender, contact, outcome):
    env = PaddleTennisEnv(points_per_episode=None, episode_len=305)
    try:
        traces, _ = run_episode(env, player, 1000, first_server=server)
    finally:
        env.close()
    record = diagnosis_record(traces, "control")
    json.dumps(record, allow_nan=False)
    first, *_, last = record["episode_records"][0]["points"]
    assert first["ender"] == ender
    row = first["first_return"]
    assert row["contact"] is contact
    assert row["outcome"] == outcome
    assert not row["landed_in"]
    if ender == "policy_never_reached":
        assert not row["legal_hit"]
        assert row["bounce_to_hit_ms"] is None
        assert row["closest_gap_m"] > 3  # No distance to the next serve.
    elif ender == "policy_volley_fault":
        assert not row["legal_hit"]
        assert row["closest_gap_m"] is None and row["bounce_gap_xy_m"] is None
        assert row["face_elevation_deg"] is None
    else:
        assert row["legal_hit"] and row["crossed"]
        assert row["landing_x_m"] > PADDLE_COURT.half_length
    assert last["partial"]
    assert not last["first_return"]["contact"]
    assert last["first_return"]["bounce_to_hit_ms"] is None
    assert last["first_return"]["landing_x_m"] is None
