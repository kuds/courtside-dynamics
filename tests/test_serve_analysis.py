"""Fresh scoring from synthetic points only, including partial and unequal games."""

from __future__ import annotations

import json

import numpy as np
import pytest

from courtside_dynamics.experiments import pilot_analysis
from courtside_dynamics.experiments import serve_analysis as sa


def _episodes(name):
    # More completed points in the first five episodes of just one arm.
    # The other pair has nonconstant performance but identical arms.
    for i in range(30):
        extra = name == "straight-1" and i < 5
        points = []
        n = 4 if extra else 2
        for j in range(n):
            server = "AB"[(i + j) % 2]
            b = server == "B"
            legal = b and i < (20 if name == "straight-1" else 15)
            crossed, landed = b and i < 12, b and i < 7
            partial = j == n - 1
            fault = b and not legal and not partial and i < 23
            if landed:
                outcome, ender, termination = (
                    "in",
                    "opponent_never_reached",
                    "second_bounce",
                )
            elif crossed:
                outcome, ender, termination = "out", "policy_shot_out", "out_of_bounds"
            elif legal:
                outcome, ender, termination = "net", "policy_shot_net", "ball_net"
            elif fault:
                outcome, ender, termination = (
                    "no_hit",
                    "policy_volley_fault",
                    "volley_return",
                )
            else:
                outcome, ender, termination = (
                    "no_hit",
                    "policy_never_reached",
                    "second_bounce",
                )
            if partial:
                ender, termination = "cap", "none"
                if legal and not landed:
                    outcome = "open"
            points.append(
                {
                    "server": server,
                    "partial": partial,
                    "end_step": (j + 1) * (1500 // n),
                    "ender": ender,
                    "termination": termination,
                    "legal_hits_a": int(legal) + int(b and i < 3),
                    "first_return": {
                        "contact": legal or fault,
                        "legal_hit": legal,
                        "crossed": crossed,
                        "landed_in": landed,
                        "outcome": outcome,
                        "bounce_gap_xy_m": 0.7,
                        "closest_gap_m": 0.3,
                        "bounce_to_hit_ms": 120 if legal else None,
                        "face_elevation_deg": None,
                        "approach_angle_deg": None,
                        "paddle_forward_m_s": None,
                        "landing_x_m": {"in": 2.0, "out": 8.0}.get(outcome),
                        "landing_y_m": 0.0 if outcome in ("in", "out") else None,
                    },
                }
            )
        yield {
            "seed": sa.FRESH[name][0] + i,
            "steps": 1500,
            "stop_reason": "timeout",
            "rally_returns_a": 0,
            "points": points,
        }


def _study():
    return {name: list(_episodes(name)) for name in sa.JOBS}


def test_rates_and_intervals_use_paired_whole_episodes_and_separate_denominators():
    result = sa.compare(_study())
    assert "decision" not in result
    full = result["jobs"]["full-1"]
    assert full["first_returns"]["receiving"]["legal_hit"] == 15
    assert full["serving"]["k1"]["count"] == 0
    assert full["serving"]["partial_points"] == 15
    r = full["receiving"]
    assert (r["points"], r["partial_points"]) == (30, 15)
    assert r["contact"]["count"] == 19
    assert r["k1"]["count"] == 15
    assert r["crossed"]["count"] == 12
    assert r["landed_in"]["count"] == 7
    assert r["k2"]["count"] == 3
    other = result["jobs"]["straight-1"]["receiving"]
    assert (other["points"], other["partial_points"]) == (35, 15)
    difference = result["pairs"]["1"]["receiving"]["k1"]
    assert difference["difference"] == 25 / 35 - 15 / 30
    assert difference["valid_draws"] == 10000
    draws = np.random.default_rng(732).integers(30, size=(10000, 30))
    extra = (draws < 5).sum(axis=1)
    delta = ((draws < 20).sum(axis=1) + extra) / (30 + extra) - (draws < 15).mean(
        axis=1
    )
    assert difference["ci95"] == pytest.approx(np.quantile(delta, [0.025, 0.975]))
    identical = result["pairs"]["2"]["receiving"]
    assert all(m["difference"] == 0 and m["ci95"] == [0, 0] for m in identical.values())
    report = sa.summary(json.loads(json.dumps(result, allow_nan=False)))
    assert "| straight-1 | receiving | 35 | 15 | 25 (71.4%)" in report
    assert "| 1 | receiving | 10000 | +21.4" in report


def test_drops_only_draws_missing_a_paired_denominator(monkeypatch):
    study = _study()
    # All full-1 episodes have only their first point. A draw of entirely
    # even or entirely odd seeds has one zero denominator in this arm.
    for episode in study["full-1"]:
        episode["points"] = [episode["points"][0]]
        point = episode["points"][0]
        point.update(end_step=1500, partial=True, ender="cap", termination="none")
        shot = point["first_return"]
        shot["contact"] = shot["legal_hit"]
        if shot["legal_hit"] and not shot["landed_in"]:
            shot.update(outcome="open", landing_x_m=None, landing_y_m=None)
    draws = np.array([[0] * 30, [1] * 30, list(range(30))])
    monkeypatch.setattr(pilot_analysis, "episode_draws", lambda: draws)
    result = sa.compare(study)
    for role in ("receiving", "serving"):
        assert result["pairs"]["1"][role]["contact"]["valid_draws"] == 2
        assert result["pairs"]["2"][role]["contact"]["valid_draws"] == 3


def test_rejects_incomplete_or_unregistered_arms():
    study = _study()
    del study["straight-2"]
    with pytest.raises(ValueError, match="both arms"):
        sa.compare(study)
    study["extra"] = study["straight-1"]
    with pytest.raises(ValueError, match="both arms"):
        sa.compare(study)


def test_rejects_mispaired_or_unsafe_episodes_and_malformed_geometry():
    rows = list(_episodes("full-1"))
    with pytest.raises(ValueError, match="seed"):
        sa.analyze_job("full-2", rows)
    rows[0]["steps"] -= 1
    with pytest.raises(ValueError, match="unsafe or short"):
        sa.analyze_job("full-1", rows)
    rows[0]["steps"] += 1
    rows[0]["points"][1]["first_return"]["crossed"] = False
    with pytest.raises(ValueError, match="inconsistent first-return"):
        sa.analyze_job("full-1", rows)
    for episode in rows:
        for point in episode["points"]:
            del point["first_return"]
    with pytest.raises(ValueError, match="missing first-return"):
        sa.analyze_job("full-1", rows)
