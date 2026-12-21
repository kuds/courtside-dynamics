"""Check paired checkpoint scoring from existing points without rolling a policy."""

from pathlib import Path

import pytest

from courtside_dynamics.experiments import records, serve_analysis

EVIDENCE = Path(__file__).resolve().parents[1] / "docs" / "paddle_serve_evidence"
START = 1000


def _episodes(job="straight-2"):
    # Add the new episode counter to old traces with known confirmation totals.
    data = records.read_json_object(EVIDENCE / job / "fresh.json")
    episodes = data["diagnosis"]["episode_records"]
    for i, ep in enumerate(episodes):
        ep["seed"] = START + i
        ep["valid_return_count_a"] = sum(
            p["first_return"]["landed_in"] for p in ep["points"]
        )
    return episodes


def test_same_paired_estimates_as_published_on_unequal_point_counts():
    previous = records.read_json_object(EVIDENCE / "report.json")["pairs"]["2"]
    result = serve_analysis.compare_checkpoints(
        _episodes("full-2"), _episodes(), seed_start=START
    )
    assert result["reward"]["episode_valid_return_count_a_ep_mean"] == 0
    assert result["returns"]["episode_valid_return_count_a_ep_mean"] == 6 / 30
    for role in ("receiving", "serving"):
        assert result["differences"][role] == previous[role]


def test_first_landing_on_partial_point_and_later_confirmations_are_distinct():
    baseline = _episodes()
    challenger = _episodes()
    episode = challenger[0]
    # One extra confirmation in a rally and one first return previously in flight.
    episode["points"][-2]["legal_hits_a"] = 2
    episode["rally_returns_a"] = 1
    partial = episode["points"][-1]
    assert partial["partial"] and partial["first_return"]["outcome"] == "open"
    partial["first_return"].update(
        landed_in=True, outcome="in", landing_x_m=3.0, landing_y_m=1.0
    )
    episode["valid_return_count_a"] += 2
    result = serve_analysis.compare_checkpoints(baseline, challenger, seed_start=START)
    assert result["returns"]["episode_valid_return_count_a_ep_mean"] == 8 / 30
    delta = result["differences"]
    assert delta["receiving"]["landed_in"]["difference"] == 1 / 104
    assert delta["serving"]["landed_in"]["difference"] == 0
    assert delta["serving"]["k2"]["difference"] == 1 / 110


def test_identical_checkpoint_has_zero_paired_intervals():
    episodes = _episodes()
    result = serve_analysis.compare_checkpoints(episodes, episodes, seed_start=START)
    for role in result["differences"].values():
        for metric in role.values():
            assert metric == {"difference": 0, "ci95": [0, 0], "valid_draws": 10_000}


def test_reject_wrong_block_or_unreconciled_confirmation_counts():
    baseline, challenger = _episodes(), _episodes()
    with pytest.raises(ValueError, match="seed"):
        serve_analysis.compare_checkpoints(baseline, challenger, seed_start=START + 1)
    for invalid in (None, True, 0, 2):
        challenger[0]["valid_return_count_a"] = invalid
        with pytest.raises(ValueError, match="confirmed returns"):
            serve_analysis.compare_checkpoints(baseline, challenger, seed_start=START)
    challenger[0]["valid_return_count_a"] = 1
    challenger[0]["points"][-1]["legal_hits_a"] = 2
    with pytest.raises(ValueError, match="confirmed returns"):
        serve_analysis.compare_checkpoints(baseline, challenger, seed_start=START)
