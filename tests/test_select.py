"""Paired selection, complete evidence and live/offline agreement."""

from __future__ import annotations

import itertools
import random

import pytest

from courtside_dynamics.experiments.select import (
    CONFIRM_REJECTED,
    FIRST,
    IMPROVED,
    NOT_IMPROVED,
    SCORE_SCHEMA,
    SELECTION_RULE_VERSION,
    SelectionRule,
    improves,
    in_loop_select,
    select,
)

KEYS = ("headline_ep_mean", "success_rate", "episode_reward_mean")


def _row(step, headline, success, reward, confirm=None):
    row = {
        "step": step,
        "metrics": {
            "headline_ep_mean": headline,
            "success_rate": success,
            "episode_reward_mean": reward,
        },
        "confirm_metrics": None,
    }
    if confirm is not None:
        row["confirm_metrics"] = dict(zip(KEYS, confirm, strict=True))
    return row


def test_improves_is_the_in_loop_callbacks_comparison():
    """The callback delegates to improves(); pin them on random scores
    (ties and near-ties included) against the callback's own method."""
    from courtside_dynamics.callbacks.info_dict_eval import InfoDictEvalCallback

    class _Stub:
        num_envs = 1

    callback = InfoDictEvalCallback(
        _Stub(),  # type: ignore[arg-type]
        best_metric_keys=KEYS,
        best_metric_min_delta={"headline_ep_mean": 0.05, "episode_reward_mean": 0.25},
    )
    rng = random.Random(7)
    grid = (0.0, 0.03, 0.05, 0.06, 0.25, 0.3, 1.0)
    for _ in range(2000):
        score = tuple(rng.choice(grid) for _ in KEYS)
        best = tuple(rng.choice(grid) for _ in KEYS)
        assert callback._improves(score, best) is improves(
            score, best, (0.05, 0.0, 0.25)
        )
    assert improves((0.0,), None, (0.0,))
    assert not improves((1.0, 2.0), (1.0, 2.0), (0.0, 0.0))  # a full tie


def test_rule_validation():
    with pytest.raises(ValueError, match="at least one key"):
        SelectionRule((), ())
    with pytest.raises(ValueError, match="min_deltas"):
        SelectionRule(("a",), (0.1, 0.2))
    with pytest.raises(ValueError, match="nonnegative"):
        SelectionRule(("a",), (-0.1,))
    with pytest.raises(ValueError, match="repeat"):
        SelectionRule(("a", "a"), (0.0, 0.0))
    with pytest.raises(TypeError):
        SelectionRule(("a",), (0.0,), confirm=1)  # type: ignore[arg-type]


def test_select_is_lexicographic_with_per_key_deltas_and_ordered_by_step():
    rule = SelectionRule(KEYS, (0.5 / 30, 0.5 / 30, 0.25))
    rows = [
        _row(75_000, 0.1, 0.1, 9.0),  # a better headline wins on the first key
        _row(25_000, 0.0, 0.0, 5.0),
        _row(50_000, 0.0, 0.0, 5.2),  # within the reward delta: not a best
        _row(100_000, 0.1, 0.1, 50.0),  # a tied headline: the reward decides
    ]
    chosen = select(rows, rule)
    assert chosen.step == 100_000
    assert [d.step for d in chosen.decisions] == [25_000, 50_000, 75_000, 100_000]
    assert [d.decision for d in chosen.decisions] == [
        FIRST,
        NOT_IMPROVED,
        IMPROVED,
        IMPROVED,
    ]
    assert chosen.accepted_steps == (25_000, 75_000, 100_000)
    # Pure: the rows are untouched.
    assert rows[0]["metrics"]["headline_ep_mean"] == 0.1


def test_confirmation_compares_each_block_with_itself():
    """The 2.2 case: the first best reads 1.0 on the standard block and
    0.6 on the harder confirmation block; a candidate that beats it on
    both blocks (1.2 vs 1.0, 0.8 vs 0.6) is accepted by both paths."""
    rule = SelectionRule(("headline",), (0.0,), confirm=True)
    rows = [
        {"step": 1, "metrics": {"headline": 1.0}, "confirm_metrics": {"headline": 0.6}},
        {"step": 2, "metrics": {"headline": 1.2}, "confirm_metrics": {"headline": 0.8}},
    ]
    within = select(rows, rule)
    assert within.step == 2
    assert [d.decision for d in within.decisions] == [FIRST, IMPROVED]
    assert within.decisions[0].confirm_score == (0.6,)
    assert in_loop_select(rows, rule) == within
    # A candidate that fails its own confirmation is rejected by both.
    rows.append(
        {"step": 3, "metrics": {"headline": 2.0}, "confirm_metrics": {"headline": 0.7}}
    )
    assert select(rows, rule).decisions[-1].decision == CONFIRM_REJECTED
    # Reject a replacement that only improves on the standard block.
    after = [
        {"step": 1, "metrics": {"headline": 1.0}, "confirm_metrics": {"headline": 0.6}},
        {"step": 2, "metrics": {"headline": 1.2}, "confirm_metrics": {"headline": 1.1}},
        {"step": 3, "metrics": {"headline": 1.3}, "confirm_metrics": {"headline": 1.0}},
    ]
    assert [d.decision for d in in_loop_select(after, rule).decisions] == [
        FIRST,
        IMPROVED,
        CONFIRM_REJECTED,
    ]
    assert [d.decision for d in select(after, rule).decisions] == [
        FIRST,
        IMPROVED,
        CONFIRM_REJECTED,
    ]


def test_select_agrees_with_the_in_loop_replay_without_confirmation():
    """Without a confirmation block the two rules are one rule."""
    rule = SelectionRule(KEYS, (0.0, 0.0, 0.25))
    rng = random.Random(3)
    for _ in range(200):
        rows = [
            _row(
                step,
                rng.choice((0.0, 0.1, 0.2)),
                rng.choice((0.0, 0.5)),
                rng.uniform(-1, 1),
            )
            for step in range(1, 9)
        ]
        assert select(rows, rule).decisions == in_loop_select(rows, rule).decisions


def test_select_refuses_rows_it_cannot_order_or_score():
    rule = SelectionRule(KEYS, (0.0, 0.0, 0.0), confirm=True)
    with pytest.raises(ValueError, match="at least one"):
        select([], rule)
    with pytest.raises(ValueError, match="both at step"):
        select([_row(1, 0, 0, 0, (0, 0, 0)), _row(1, 0, 0, 0, (0, 0, 0))], rule)
    with pytest.raises(ValueError, match="integer 'step'"):
        select([{**_row(1, 0, 0, 0), "step": None}], rule)
    # The first best needs its confirmation score under a confirming rule.
    with pytest.raises(ValueError, match="confirm_metrics"):
        select([_row(1, 0, 0, 0)], rule)
    missing = _row(1, 0, 0, 0, (0, 0, 0))
    del missing["metrics"]["success_rate"]
    with pytest.raises(ValueError, match="success_rate"):
        select([missing], rule)
    with pytest.raises(ValueError, match="success_rate"):
        in_loop_select([missing], rule)
    with pytest.raises(TypeError, match="SelectionRule"):
        select([missing], object())


def test_select_accepts_a_protocol_as_the_rule():
    class _Protocol:
        def selection_rule(self):
            return SelectionRule(("a",), (0.0,))

    rows = [
        {"step": step, "metrics": {"a": value}, "confirm_metrics": None}
        for step, value in zip((1, 2, 3), (0.0, 2.0, 1.0), strict=True)
    ]
    assert select(rows, _Protocol()).step == 2


def test_in_loop_select_refuses_an_unpaired_confirming_protocol():
    """Verifier r3: in_loop_select replays the paired rule only. Unpaired
    with confirmation, the callback banks the weaker of a candidate's two
    samples, which is not replayed, so such a protocol is refused rather
    than its result presented as the in-loop pick."""
    rule = SelectionRule(("a",), (0.0,), confirm=True)

    class _Protocol:
        id = "unpaired@v1"
        confirm = True

        def __init__(self, paired):
            self.paired = paired

        def selection_rule(self):
            return rule

    rows = [
        {"step": step, "metrics": {"a": value}, "confirm_metrics": {"a": value}}
        for step, value in zip((1, 2), (0.0, 1.0), strict=True)
    ]
    with pytest.raises(ValueError, match="'unpaired@v1' is unpaired and confirms"):
        in_loop_select(rows, _Protocol(paired=False))
    assert in_loop_select(rows, _Protocol(paired=True)).step == 2
    # A bare rule carries no pairing: the caller vouches for it.
    assert in_loop_select(rows, rule).step == 2


def test_rows_order_does_not_matter():
    rule = SelectionRule(("a",), (0.0,))
    rows = [
        {"step": step, "metrics": {"a": value}}
        for step, value in ((1, 0.0), (2, 1.0), (3, 1.0), (4, 0.5))
    ]
    for permutation in itertools.permutations(rows):
        assert select(permutation, rule).step == 2


def test_improves_rejects_nan_and_recovers_from_nan_best():
    nan = float("nan")
    assert improves((nan,), None, (0.0,)) is False
    assert improves((1.0, nan), (0.0, 0.0), (0.0, 0.0)) is False
    assert improves((nan, 10.0), (0.0, 0.0), (0.0, 0.0)) is False
    assert improves((0.0,), (nan,), (0.0,)) is True
    assert not improves((float("-inf"),), None, (0.0,))
    assert not improves((float("inf"),), (0.0,), (0.0,))
    assert not improves((1.0,), None, (0.0, 0.0))
    assert not improves((), None, ())
    assert not improves((True,), None, (0.0,))


@pytest.mark.parametrize("block", ["metrics", "confirm_metrics"])
@pytest.mark.parametrize(
    "invalid", [float("nan"), float("inf"), -float("inf"), None, True, "3"]
)
def test_invalid_tie_breaker_cannot_win_even_on_the_first_row(block, invalid):
    rule = SelectionRule(KEYS, (0.0, 0.0, 0.0), confirm=True)
    row = _row(5, 2, 0, 0, (2, 0, 0))
    row[block]["episode_reward_mean"] = invalid
    for choose in (select, in_loop_select):
        with pytest.raises(ValueError, match=f"step 5 {block}.*episode_reward_mean"):
            choose([row], rule)
        with pytest.raises(ValueError, match=f"step 5 {block}.*episode_reward_mean"):
            choose([_row(1, 1, 0, 0, (1, 0, 0)), row], rule)


def test_offline_selection_requires_the_whole_requested_series():
    rule = SelectionRule(KEYS, (0.0, 0.0, 0.0), confirm=True)
    incumbent = _row(1, 2, 0, 0, (2, 0, 0))
    loser = _row(2, 1, 0, 0)
    with pytest.raises(ValueError, match="step 2 confirm_metrics"):
        select([incumbent, loser], rule)
    incumbent["selection_rule_version"] = "courtside-selection/1"
    with pytest.raises(ValueError, match="step 1.*selection_rule_version"):
        select([incumbent], rule)
    incumbent["selection_rule_version"] = SELECTION_RULE_VERSION
    assert select([incumbent], rule).step == 1


def test_an_incomplete_paired_incumbent_cannot_be_compared_cross_block():
    rule = SelectionRule(("a",), (0.0,), confirm=True)
    with pytest.raises(ValueError, match="incomplete paired incumbent"):
        rule.decide(
            10, {"a": 1}, best=(0.8,), best_confirm=None, confirmation={"a": 0.5}
        )


def test_live_and_offline_confirmation_decide_the_same_sequence(monkeypatch):
    from courtside_dynamics.callbacks.info_dict_eval import InfoDictEvalCallback

    rule = SelectionRule(KEYS, (0.05, 0.0, 0.25), confirm=True)
    cb = InfoDictEvalCallback(
        eval_env=object(),
        eval_seed=100,
        best_metric_keys=rule.keys,
        confirm_best=True,
        best_metric_min_delta=dict(zip(rule.keys, rule.min_deltas, strict=True)),
    )
    rows = [
        _row(10, 1, 0, 2, (0.2, 0, 0)),
        _row(20, 1.02, 0, 2.1, (4, 1, 5)),  # Standard score within tolerance.
        _row(30, 2, 0, 2, (0.1, 0, 0)),  # Confirmation regressed.
        _row(40, 1.2, 0, 2, (0.4, 0, 0)),
    ]
    accepted = []
    samples = []

    def confirm():
        samples.append(cb.num_timesteps)
        return rows[cb.num_timesteps // 10 - 1]["confirm_metrics"]

    monkeypatch.setattr(cb, "_collect_metrics", confirm)
    monkeypatch.setattr(
        cb, "_save_best", lambda *a, **kw: accepted.append(cb.num_timesteps)
    )
    for row in rows:
        cb.num_timesteps = row["step"]
        assert cb._update_best_and_maybe_stop(row["metrics"])
    assert samples == [10, 30, 40]
    assert select(rows, rule).accepted_steps == tuple(accepted) == (10, 40)


def _protocol_row(protocol):
    metrics = dict.fromkeys(protocol.selection_keys, 1.0)
    return {
        "step": 1,
        "schema": SCORE_SCHEMA,
        "selection_rule_version": SELECTION_RULE_VERSION,
        "run_id": "run-1",
        "artifact": "snapshot",
        "algo": "SAC",
        "device": protocol.device,
        "protocol": protocol.id,
        "protocol_fingerprint": protocol.fingerprint,
        "n_episodes": protocol.n_episodes,
        "seed_start": 1_000_000,
        "seed_source": "run_paired_block",
        "confirm_seed_start": 1_000_000 + protocol.confirm_seed_offset,
        "versions": {},
        "metrics": metrics,
        "confirm_metrics": metrics,
    }


def test_bare_selection_refuses_old_or_mixed_harness_rows():
    from courtside_dynamics.experiments.protocols import get_protocol

    protocol = get_protocol("paddle-npoint@v5")
    row = _protocol_row(protocol)
    assert select([row], protocol).step == 1
    with pytest.raises(ValueError, match="protocol_fingerprint"):
        select([row], get_protocol("paddle-shaped@v5"))
    for key in (
        "run_id",
        "artifact",
        "algo",
        "protocol_fingerprint",
        "seed_start",
        "confirm_seed_start",
        "device",
        "versions",
    ):
        with pytest.raises(ValueError, match=key):
            select(
                [row, {**row, key: "different", "step": 2}], protocol.selection_rule()
            )
    del row["selection_rule_version"]
    with pytest.raises(ValueError, match="selection_rule_version"):
        select([row], protocol)
    row["schema"] = "courtside-score/1"
    with pytest.raises(ValueError, match="schema"):
        select([row], protocol)


@pytest.mark.parametrize(
    "change,problem",
    [
        ({"protocol": "paddle-shaped@v5"}, "protocol"),
        ({"device": "cuda"}, "device"),
        ({"n_episodes": 1}, "n_episodes"),
        ({"seed_start": 100, "confirm_seed_start": 100}, "confirm_seed_start"),
        ({"seed_start": 2999, "confirm_seed_start": 102999}, "3000-3099"),
        ({"seed_start": True, "confirm_seed_start": 100001}, "seed_start"),
        ({"seed_source": "run_info_eval_env"}, "seed_source"),
        ({"confirm_seed_start": None}, "confirm_seed_start"),
        ({"confirm_seed_start": 1100000.0}, "confirm_seed_start"),
    ],
)
def test_protocol_validates_uniformly_wrong_rows_even_with_matching_fingerprint(
    change, problem
):
    from courtside_dynamics.experiments.protocols import get_protocol

    protocol = get_protocol("paddle-npoint@v5")
    row = {**_protocol_row(protocol), **change}
    for rows in ([row], [row, {**row, "step": 2}]):
        with pytest.raises(ValueError, match=problem):
            select(rows, protocol)


def test_protocol_checks_confirmation_bounds_and_fixed_seed_source():
    from courtside_dynamics.experiments.protocols import get_protocol

    protocol = get_protocol("paddle-npoint@v5").derive(
        "fixed@v1", seed_start=100, n_episodes=2, confirm_seed_offset=1000
    )
    row = {**_protocol_row(protocol), "seed_source": "protocol"}
    with pytest.raises(ValueError, match="seed_start"):
        select([row], protocol)
    row.update(seed_start=100, confirm_seed_start=1100)
    assert select([row], protocol).step == 1
    # The harness supports explicit overrides, still subject to both range checks.
    row.update(seed_source="explicit", seed_start=1999, confirm_seed_start=2999)
    with pytest.raises(ValueError, match="3000-3099"):
        select([row], protocol)
    row.update(seed_start=200, confirm_seed_start=1200)
    assert select([row], protocol).step == 1


def test_protocol_refuses_unrequested_confirmation_and_type_confusion():
    from courtside_dynamics.experiments.protocols import get_protocol

    protocol = get_protocol("paddle-npoint@v5").derive(
        "single@v1", n_episodes=1, confirm=False, device="cuda"
    )
    row = {**_protocol_row(protocol), "device": "cuda:0"}
    with pytest.raises(ValueError, match="confirm_seed_start"):
        select([row], protocol)
    row["confirm_seed_start"] = None
    with pytest.raises(ValueError, match="confirm_metrics"):
        select([row], protocol)
    row["confirm_metrics"] = None
    assert select([row], protocol).step == 1
    with pytest.raises(ValueError, match="n_episodes"):
        select([row, {**row, "step": 2, "n_episodes": True}], protocol)
