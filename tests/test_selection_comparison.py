"""Paired checkpoint selection on synthetic batches, without running a policy."""

from dataclasses import replace

import pytest

from courtside_dynamics.experiments.protocols import get_protocol
from courtside_dynamics.experiments.selection_comparison import (
    compare_rules,
    rules,
    summarize,
)
from courtside_dynamics.experiments.selection_probe import CREDIT_A


def _batch(reward, returns, rally=0, success=0):
    return {
        "episode_rally_returns_a_ep_mean": rally,
        "success_rate": success,
        "episode_reward_mean": reward,
        CREDIT_A: returns,
        "episode_length": 1500,
        "term_nonfinite_ep_mean": 0,
        "rew_unsafe_ep_sum_mean": 0,
        "initial_serve_side_is_policy_ep_mean": 0.5,
    }


def _inputs(standards, original_confirmations):
    def archived(batch):
        return {k: v for k, v in batch.items() if k != CREDIT_A}

    rows = []
    original = []
    for step, batch in enumerate(standards, 1):
        rows.append({"step": step, "standard": batch})
        confirm = original_confirmations.get(step)
        original.append(
            {
                "step": step,
                "standard": archived(batch),
                "confirmation": archived(confirm) if confirm else None,
            }
        )
    return rows, original


def test_only_the_final_key_changes():
    baseline = get_protocol("paddle-npoint@v4").selection_rule()
    assert baseline.confirm and baseline.min_deltas[-1] == 0.25
    assert rules() == {
        "reward": baseline,
        "returns": replace(
            baseline,
            keys=(*baseline.keys[:-1], "episode_valid_return_count_a_ep_mean"),
        ),
    }


def test_union_is_lazy_and_each_rule_retains_its_own_paired_incumbent():
    standards = [
        _batch(-4, 0),
        _batch(-3, 0),  # Only reward qualifies.
        _batch(-4, 0.5),  # Only returns qualify.
        _batch(-2.75, 0.75),  # Exactly at each incumbent's tolerance.
        _batch(-2, 1),  # Both qualify. Confirmation ties on A returns.
        _batch(-2, 1),  # Retry after rejection. Only returns qualify.
    ]
    confirmations = {
        1: _batch(-4, 0),
        2: _batch(-3, 0),
        3: _batch(-4, 1),
        5: _batch(-2, 1),  # Beats step 3 on standard, ties its confirmation.
        6: _batch(-2, 1.5),
    }
    rows, original = _inputs(standards, {k: confirmations[k] for k in (1, 2, 5)})
    calls = []

    def collect(step):
        calls.append(step)
        return confirmations[step]

    result = compare_rules(rows, original, collect)
    assert calls == [1, 2, 3, 5, 6]
    assert result[3]["confirmation"] is None
    assert [row["reward"]["incumbent"] for row in result] == [1, 2, 2, 2, 5, 5]
    assert [row["returns"]["incumbent"] for row in result] == [1, 1, 3, 3, 3, 6]
    assert result[4]["returns"]["decision"] == "confirm_rejected"
    assert result[5]["reward"]["decision"] == "not_improved"
    assert summarize(result, 5) == {
        "selected": {"reward": 5, "returns": 6},
        "confirmations": {"reward": 3, "returns": 4, "union": 5},
    }
    with pytest.raises(ValueError, match="winning step"):
        summarize(result, 6)


def test_rally_and_success_outrank_both_tiebreakers_on_both_blocks():
    standards = [
        _batch(-1, 1),
        _batch(-3, 0.5, 0.1, 1 / 30),
        _batch(-4, 0.2, 0.1, 0.1),
        _batch(1, 2, 1 / 30, 1 / 30),
    ]
    confirmations = dict(enumerate(standards[:3], 1))
    rows, original = _inputs(standards, confirmations)
    result = compare_rules(rows, original, confirmations.__getitem__)
    for arm in ("reward", "returns"):
        assert [row[arm]["incumbent"] for row in result] == [1, 2, 3, 3]


def test_replay_refuses_incomplete_or_inconsistent_archive():
    batch = _batch(-4, 0)
    rows, original = _inputs([batch], {1: batch})
    with pytest.raises(ValueError, match="missing evaluation"):
        compare_rules([], [], lambda _: batch)
    with pytest.raises(ValueError):
        compare_rules(rows, [], lambda _: batch)
    with pytest.raises(ValueError, match="confirmation differs"):
        compare_rules(rows, original, lambda _: _batch(-3, 0))
    original[0]["confirmation"] = None
    with pytest.raises(ValueError, match="schedule"):
        compare_rules(rows, original, lambda _: batch)
    original[0]["standard"]["episode_reward_mean"] = -5
    with pytest.raises(ValueError, match="standard batch"):
        compare_rules(rows, original, lambda _: pytest.fail("unexpected draw"))


@pytest.mark.parametrize(
    "error, damage",
    [
        ("unsafe", {"episode_length": 1499}),
        ("finite", {CREDIT_A: float("nan")}),
        ("inconsistent", {"episode_rally_returns_a_ep_mean": 1}),
    ],
)
def test_extra_confirmation_requires_complete_safe_metrics(error, damage):
    first = _batch(-4, 0)
    rows, original = _inputs([first, _batch(-4, 1)], {1: first})
    with pytest.raises(ValueError, match=error):
        compare_rules(rows, original, {1: first, 2: first | damage}.__getitem__)
