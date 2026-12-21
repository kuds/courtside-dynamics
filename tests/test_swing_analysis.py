"""Recount saved and synthetic point pairs without opening a policy."""

import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from courtside_dynamics.experiments.swing_analysis import paired_effects

ARCHIVE = Path(__file__).resolve().parents[1] / "docs/paddle_selection_evidence/fresh"


def _groups():
    data = json.loads((ARCHIVE / "straight-2-983040.json").read_bytes())
    return [ep["points"] for ep in data["diagnosis"]["episode_records"]]


def test_reproduces_published_identity_and_excludes_wide_only_landings():
    groups = _groups()
    result = paired_effects(groups, groups)
    assert result["baseline"] == result["variant"]
    receiving = result["baseline"]["receiving"]
    assert receiving["points"] == 97 and receiving["partial_points"] == 12
    assert receiving["landed_in"] == {"count": 1, "rate": 1 / 97}
    assert receiving["measurements"]["paddle_forward_m_s"]["samples"] == 19
    assert receiving["measurements"]["landing_x_m"]["samples"] == 13
    assert result["matched"]["receiving"]["original_long"]["count"] == 12
    assert result["baseline"]["serving"]["outcomes"]["out"] == 9
    assert result["matched"]["serving"]["original_long"]["count"] == 8
    for role in result["differences"].values():
        for metric in role.values():
            assert metric == {"difference": 0.0, "ci95": [0, 0], "valid_draws": 10_000}
    json.dumps(result, allow_nan=False)


def test_hit_changes_speed_and_long_outcomes_share_the_original_denominator():
    groups = _groups()
    variant = deepcopy(groups)
    receive = [p for ep in variant for p in ep if p["server"] == "B"]
    long = [p for p in receive if p["first_return"]["outcome"] == "out"]
    miss = next(p for p in receive if not p["legal_hits_a"] and not p["partial"])
    for p in receive:
        if p["legal_hits_a"]:
            p["first_return"]["paddle_forward_m_s"] -= 2
    long[0]["first_return"].update(outcome="in", landed_in=True, landing_x_m=5.0)
    long[0]["legal_hits_a"] = 2
    long[1]["first_return"].update(
        legal_hit=False,
        contact=False,
        crossed=False,
        outcome="no_hit",
        paddle_forward_m_s=None,
        landing_x_m=None,
        landing_y_m=None,
    )
    long[1]["legal_hits_a"] = 0
    long[2].update(partial=True, ender="cap", termination="none")
    long[2]["first_return"].update(outcome="open", landing_x_m=None, landing_y_m=None)
    miss["legal_hits_a"] = 1
    miss["first_return"].update(
        contact=True,
        legal_hit=True,
        outcome="failed_to_cross",
        paddle_forward_m_s=6.0,
    )
    result = paired_effects(groups, variant)
    row = result["matched"]["receiving"]
    assert (row["retained"], row["lost"], row["gained"]) == (18, 1, 1)
    assert row["speed_delta_m_s"] == {"samples": 18, "median": -2.0}
    assert row["original_long"] == {
        "count": 12,
        "outcomes": {"in": 1, "out": 9, "no_hit": 1, "open": 1},
        "converted_in": 1,
        "lost_hit": 1,
        "still_long": 9,
    }
    delta = result["differences"]["receiving"]
    assert delta["k1"]["difference"] == 0
    assert delta["landed_in"]["difference"] == delta["k2"]["difference"] == 1 / 97
    # Only episode 0 changed a landing. Recompute the sampled denominators
    # and the number of times this whole episode was drawn independently.
    sizes = np.array([sum(p["server"] == "B" for p in ep) for ep in groups])
    draws = np.random.default_rng(732).integers(30, size=(10_000, 30))
    changes = (draws == 0).sum(axis=1) / sizes[draws].sum(axis=1)
    assert delta["landed_in"]["ci95"] == pytest.approx(
        np.quantile(changes, [0.025, 0.975])
    )


def test_rejects_missing_changed_or_unsafe_replays():
    groups = _groups()
    variant = deepcopy(groups)
    with pytest.raises(ValueError, match="30 paired"):
        paired_effects(groups[:-1], variant[:-1])
    for change in (
        {"server": "B"},
        {"termination": "unsafe_physics"},
        {"legal_hits_a": -1},
    ):
        variant[0][0] = {**groups[0][0], **change}
        with pytest.raises(ValueError, match="invalid replay"):
            paired_effects(groups, variant)
    variant = deepcopy(groups)
    variant[0][0]["first_return"]["bounce_gap_xy_m"] = 100
    with pytest.raises(ValueError, match="approach changed"):
        paired_effects(groups, variant)
    variant[0].pop()
    with pytest.raises(ValueError, match="unmatched points"):
        paired_effects(groups, variant)
