"""The human and machine reports share the same first-return denominator."""

import json

import pytest

from courtside_dynamics.training.return_summary import (
    format_returns,
    summarize_returns,
)


def _point(*, server="B", hit=False, partial=False, gap=None):
    return {
        "server": server,
        "legal_hits_a": int(hit),
        "partial": partial,
        "ender": "cap" if partial else "policy_never_reached",
        "first_return": {
            "contact": hit,
            "legal_hit": hit,
            "crossed": hit,
            "landed_in": hit and not partial,
            "outcome": ("open" if partial else "in") if hit else "no_hit",
            "bounce_gap_xy_m": None,
            "closest_gap_m": gap,
            "bounce_to_hit_ms": 200 if hit else None,
            "face_elevation_deg": 10 if hit else None,
            "approach_angle_deg": 18 if hit else None,
            "paddle_forward_m_s": -1.5 if hit else None,
            "landing_x_m": 2.0 if hit and not partial else None,
            "landing_y_m": 0.5 if hit and not partial else None,
        },
    }


def test_returns_count_partial_points_without_inventing_samples_or_misses():
    points = [
        _point(gap=0.25),
        _point(gap=0.75),
        _point(hit=True, partial=True),
        _point(partial=True, gap=2.0),
        _point(hit=True, server="A"),
    ]
    result = summarize_returns([{"points": points}])
    assert result["serving"]["landed_in"] == 1
    receiving = result["receiving"]
    assert receiving["points"] == 4
    assert receiving["partial_points"] == 2
    assert receiving["crossed"] == 1
    assert receiving["landed_in"] == 0
    assert receiving["outcomes"] == {"no_hit": 3, "open": 1}
    assert receiving["miss_closest_gap_m"] == {"samples": 2, "median": 0.5}
    assert receiving["measurements"]["bounce_to_hit_ms"] == {
        "samples": 1,
        "median": 200,
    }
    assert receiving["measurements"]["landing_y_m"] == {"samples": 0, "median": None}
    text = "\n".join(format_returns(result))
    assert "receiving · 4 points (2 partial)" in text
    assert "median 0.500 m (2 samples)" in text
    assert "median -1.500 m/s" in text
    json.dumps(result, allow_nan=False)


def test_missing_or_invalid_geometry_never_counts_as_zero():
    assert summarize_returns([{"points": [{}]}]) is None
    with pytest.raises(ValueError, match="incomplete"):
        summarize_returns([{"points": [_point(), {}]}])
    with pytest.raises(ValueError, match="invalid"):
        summarize_returns([{"points": [_point(gap=float("nan"))]}])
    bad = _point(hit=True)
    bad["first_return"]["crossed"] = False
    with pytest.raises(ValueError, match="inconsistent"):
        summarize_returns([{"points": [bad]}])


def test_diagnosis_cli_balances_episodes_and_reports_first_returns(capsys):
    from tools.paddle_tennis_diagnosis_probe import main

    assert (
        main(["--oracle", "--alternate-first-serve", "--episodes", "2", "--json"]) == 0
    )
    row = json.loads(capsys.readouterr().out)
    episodes = row["episode_records"]
    assert [ep["points"][0]["server"] for ep in episodes] == ["A", "B"]
    summary = row["first_returns"]
    assert summary == summarize_returns(episodes)
    for role in ("receiving", "serving"):
        assert summary[role]["legal_hit"] == row["metrics"][f"k1_{role}_count"]
        assert summary[role]["points"] == row["metrics"][f"{role}_points"]
