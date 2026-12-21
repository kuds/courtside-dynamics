"""Recount small receiving-only comparisons without loading a policy."""

from copy import deepcopy

import pytest

from courtside_dynamics.experiments.receiving_analysis import compare


def _point(hits=0, returns=0, *, changed=0, double=None, partial=False):
    end = "double_hit" if double else "second_bounce"
    return {
        "partial": partial,
        "termination": "none" if partial else end,
        "ender": "cap" if partial else end,
        "legal_hits_a": hits,
        "returns_a": returns,
        "changed_steps": changed,
        "double_hit_a": double == "A",
        "first_return": {
            "contact": hits > 0,
            "legal_hit": hits > 0,
            "crossed": returns > 0,
            "landed_in": returns > 0,
            "outcome": "in" if returns else "terminal" if hits else "no_hit",
            "bounce_gap_xy_m": None,
            "closest_gap_m": None,
            "bounce_to_hit_ms": None,
            "face_elevation_deg": None,
            "approach_angle_deg": None,
            "paddle_forward_m_s": None,
            "landing_x_m": None,
            "landing_y_m": None,
        },
    }


def _episode(index, *points):
    for j, point in enumerate(points):
        point.update(server="AB"[(index + j) % 2], end_step=(j + 1) * 300)
    points[-1]["end_step"] = 1500
    return {
        "seed": 100 + index,
        "steps": 1500,
        "stop_reason": "timeout",
        "points": list(points),
        "rally_returns_a": sum(max(p["returns_a"] - 1, 0) for p in points),
        "valid_return_count_a": sum(p["returns_a"] for p in points),
        "changed_steps": sum(p["changed_steps"] for p in points),
    }


def _pairs():
    return [
        {
            "original": _episode(
                0, _point(), _point(1, double="A"), _point(), _point(partial=True)
            ),
            "receiving": _episode(
                0, _point(), _point(3, 3, changed=5), _point(1, 1, partial=True)
            ),
        },
        {
            "original": _episode(1, _point(2, 1, double="A"), _point(1, 1, double="B")),
            "receiving": _episode(
                1, _point(2, 1, changed=1, double="A"), _point(1, 1, double="B")
            ),
        },
    ]


def test_point_rates_include_partial_points_and_distinguish_legal_from_confirmed():
    result = compare(_pairs(), seed_start=100, episodes=2)
    assert result["opening_serve_pairs"] == 1
    before = result["arms"]["original"]["receiving"]
    after = result["arms"]["receiving"]["receiving"]
    assert before["points"] == 3 and before["partial_points"] == 1
    assert after["points"] == 2
    assert after["changed_steps"] == 6 and after["modified_points"] == 2
    assert after["confirmations"] == 4 and after["later_confirmations"] == 2
    assert after["k2"]["count"] == 2
    assert after["second_return_a"] == {"count": 1, "rate": 0.5}
    serving = result["arms"]["receiving"]["serving"]
    assert serving["double_hit_a"]["count"] == 0  # B was the offender
    assert serving["landed_in"]["count"] == 2  # includes the partial point
    assert serving["changed_steps"] == 0
    delta = result["differences"]["receiving"]
    # With two pairs the interval reaches each single-pair endpoint.
    for metric, change, interval in [
        ("k1", 1 / 3, [0, 0.5]),
        ("landed_in", 2 / 3, [0, 1]),
        ("k2", 2 / 3, [0, 1]),
        ("double_hit_a", -1 / 6, [-0.5, 0]),
        ("second_return_a", 0.5, [0, 1]),
    ]:
        assert delta[metric]["difference"] == pytest.approx(change)
        assert delta[metric]["ci95"] == interval
        assert delta[metric]["valid_draws"] == 10_000


def test_episode_effects_use_all_confirmations_and_keep_seed_pairs_together():
    pairs = _pairs()
    effects = compare(pairs, seed_start=100, episodes=2)["per_episode"]
    assert effects["valid_return_count_a"] == {
        "original": 1,
        "receiving": 3,
        "difference": 2,
        "ci95": [0, 4],
        "valid_draws": 10_000,
    }
    assert effects["rally_returns_a"]["difference"] == 1
    assert effects["rally_returns_a"]["ci95"] == [0, 2]
    for pair in pairs:
        pair["receiving"] = deepcopy(pair["original"])
    result = compare(pairs, seed_start=100, episodes=2)
    for effect in result["per_episode"].values():
        assert effect["ci95"] == [0, 0]
    for role in result["differences"].values():
        for effect in role.values():
            assert effect["ci95"] == [0, 0]


@pytest.mark.parametrize(
    ("changes", "error"),
    [
        ({"seed": 101}, "seed"),
        ({"steps": 1499}, "unsafe or short"),
        ({"stop_reason": "unsafe_physics"}, "unsafe or short"),
        ({"changed_steps": 4}, "changed steps"),
        ({"valid_return_count_a": 3}, "confirmed returns"),
        ({"rally_returns_a": 1}, "confirmed returns"),
    ],
)
def test_reject_invalid_episodes(changes, error):
    pairs = _pairs()
    pairs[0]["receiving"].update(changes)
    with pytest.raises(ValueError, match=error):
        compare(pairs, seed_start=100, episodes=2)


@pytest.mark.parametrize(
    ("arm", "index", "changes", "error"),
    [
        ("receiving", 0, {"server": "B"}, "serve schedule"),
        ("receiving", 0, {"end_step": 301}, "opening A serve"),
        ("receiving", 2, {"changed_steps": 1}, "changed steps"),
        ("original", 1, {"changed_steps": 1}, "changed steps"),
        ("receiving", 1, {"changed_steps": 301}, "changed steps"),
        ("receiving", 1, {"changed_steps": True}, "changed steps"),
        ("receiving", 1, {"returns_a": 1}, "invalid point confirmations"),
        ("receiving", 1, {"returns_a": 2}, "disagree with episode counter"),
        ("receiving", 2, {"returns_a": 0}, "invalid point confirmations"),
        ("receiving", 1, {"double_hit_a": True}, "double hit"),
        ("original", 1, {"double_hit_a": 1}, "double hit"),
    ],
)
def test_reject_invalid_points(arm, index, changes, error):
    pairs = _pairs()
    pairs[0][arm]["points"][index].update(changes)
    with pytest.raises(ValueError, match=error):
        compare(pairs, seed_start=100, episodes=2)


def test_reject_missing_seed_or_arm():
    pairs = _pairs()
    with pytest.raises(ValueError, match="expected 240"):
        compare(pairs, seed_start=100, episodes=240)
    del pairs[0]["receiving"]
    with pytest.raises(ValueError, match="arms"):
        compare(pairs, seed_start=100, episodes=2)
