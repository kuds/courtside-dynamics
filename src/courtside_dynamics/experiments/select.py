"""Checkpoint selection shared by the training callback and offline scorer.

Selection compares a complete tuple of finite metrics in key order. A
difference within the key's noise tolerance passes the decision to the
next key. With paired confirmation, the first best and every replacement
must supply both scores. Each challenger competes against the incumbent
on the same seed block. Live evaluation only rolls a confirmation when
the standard score qualifies. Offline replay validates the complete
requested series before reporting a winner.

The selection rule version is independent of the evaluation fingerprint.
Earlier cross-block verdicts belong to their producing revision. This
module reads numbers and has no runtime dependency on the training stack.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from numbers import Real
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from courtside_dynamics.experiments.protocols import EvalProtocol

SELECTION_RULE_VERSION = "courtside-selection/2"
SCORE_SCHEMA = "courtside-score/2"

#: :class:`Decision` values.
FIRST = "first"
IMPROVED = "improved"
NOT_IMPROVED = "not_improved"
CONFIRM_REJECTED = "confirm_rejected"


class InvalidSelectionScore(ValueError):
    """A selection or confirmation batch lacks usable evidence."""


def selection_score(
    metrics: object, keys: Sequence[str], *, label: str = "metrics"
) -> tuple[float, ...]:
    """Read every ranking key, including tie-breakers, before comparison."""
    if not isinstance(metrics, Mapping):
        raise InvalidSelectionScore(f"{label} must be a mapping. Rescore this batch.")
    values: list[float] = []
    for key in keys:
        if key not in metrics:
            raise InvalidSelectionScore(f"{label} has no selection key {key!r}")
        value = metrics[key]
        if isinstance(value, bool) or not isinstance(value, Real):
            raise InvalidSelectionScore(
                f"{label} selection key {key!r} must be a real number"
            )
        try:
            number = float(value)
        except OverflowError as error:
            raise InvalidSelectionScore(
                f"{label} selection key {key!r} overflowed"
            ) from error
        if not math.isfinite(number):
            raise InvalidSelectionScore(f"{label} selection key {key!r} must be finite")
        values.append(number)
    return tuple(values)


def improves(
    score: Sequence[float],
    best: Sequence[float] | None,
    min_deltas: Sequence[float],
) -> bool:
    """A complete finite tuple wins on the first difference outside tolerance."""
    if not score or len(score) != len(min_deltas):
        return False
    if any(isinstance(value, bool) or not math.isfinite(value) for value in score):
        return False
    if best is None or not all(map(math.isfinite, best)):
        return True
    if len(score) != len(best):
        raise ValueError("candidate and incumbent scores have different lengths")
    for new, old, delta in zip(score, best, min_deltas, strict=True):
        if new > old + delta:
            return True
        if new < old - delta:
            return False
    return False


@dataclass(frozen=True)
class SelectionRule:
    """The lexicographic per-key-delta rule a protocol selects by.

    ``keys`` are metric names, compared in order; ``min_deltas`` the
    noise threshold of each (aligned with ``keys``); ``confirm`` asks a
    candidate to win on the confirmation block as well.
    """

    keys: tuple[str, ...]
    min_deltas: tuple[float, ...]
    confirm: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.keys, (str, bytes)) or not self.keys:
            raise ValueError(
                f"a selection rule needs at least one key, got {self.keys!r}"
            )
        keys = tuple(self.keys)
        if any(not isinstance(key, str) or not key for key in keys):
            raise TypeError(f"selection keys must be non-empty strings: {keys!r}")
        if len(set(keys)) != len(keys):
            raise ValueError(f"selection keys repeat: {keys!r}")
        deltas = tuple(self.min_deltas)
        if len(deltas) != len(keys):
            raise ValueError(f"{len(deltas)} min_deltas for {len(keys)} selection keys")
        for key, delta in zip(keys, deltas, strict=True):
            if (
                isinstance(delta, bool)
                or not isinstance(delta, (int, float))
                or not math.isfinite(delta)
                or delta < 0.0
            ):
                raise ValueError(
                    f"min_delta for {key!r} must be finite and nonnegative, "
                    f"got {delta!r}"
                )
        if not isinstance(self.confirm, bool):
            raise TypeError(f"confirm must be a bool, got {self.confirm!r}")
        object.__setattr__(self, "keys", keys)
        object.__setattr__(self, "min_deltas", tuple(float(d) for d in deltas))

    def decide(
        self,
        step: int,
        metrics: object,
        *,
        best: tuple[float, ...] | None,
        best_confirm: tuple[float, ...] | None,
        confirmation: object = None,
        collect_confirmation: Callable[[], Mapping[str, float]] | None = None,
        paired: bool = True,
    ) -> Decision:
        """Compare this evaluation with the best on each respective block.

        A recorded batch must be complete even when it loses. A live batch
        can defer the second rollout until the first beats the incumbent.
        Unpaired training uses a single incumbent for its two random draws
        and takes the first draw alone when there is no incumbent.
        """
        label = f"evaluation at step {step}"
        score = selection_score(metrics, self.keys, label=f"{label} metrics")
        improved = improves(score, best, self.min_deltas)
        confirm_score = None
        if self.confirm and (paired or best is not None):
            if paired and (best is None) != (best_confirm is None):
                raise InvalidSelectionScore(
                    f"{label} has an incomplete paired incumbent"
                )
            if collect_confirmation is not None:
                if not improved:
                    return Decision(step, NOT_IMPROVED, score, None)
                confirmation = collect_confirmation()
            confirm_score = selection_score(
                confirmation, self.keys, label=f"{label} confirm_metrics"
            )
        if not improved:
            return Decision(step, NOT_IMPROVED, score, None)
        if confirm_score is not None and not improves(
            confirm_score, best_confirm if paired else best, self.min_deltas
        ):
            return Decision(step, CONFIRM_REJECTED, score, confirm_score)
        return Decision(step, FIRST if best is None else IMPROVED, score, confirm_score)


@dataclass(frozen=True)
class Decision:
    """What the rule decided about one row (in step order)."""

    step: int
    decision: str
    score: tuple[float, ...]
    confirm_score: tuple[float, ...] | None

    @property
    def accepted(self) -> bool:
        return self.decision in (FIRST, IMPROVED)


@dataclass(frozen=True)
class Selection:
    """:func:`select`'s (or :func:`in_loop_select`'s) result.

    ``step`` and ``row`` are the selected row's; ``decisions`` holds one
    :class:`Decision` per row, in step order, so two selections over
    the same rows can be compared decision by decision.
    """

    rule: SelectionRule
    step: int
    row: Mapping[str, Any]
    decisions: tuple[Decision, ...]

    @property
    def accepted_steps(self) -> tuple[int, ...]:
        """Every step that became the best, in order (the last is ``step``)."""
        return tuple(decision.step for decision in self.decisions if decision.accepted)


def _rule_of(rule: Any) -> SelectionRule:
    if isinstance(rule, SelectionRule):
        return rule
    selection_rule = getattr(rule, "selection_rule", None)
    if callable(selection_rule):
        resolved = selection_rule()
        if isinstance(resolved, SelectionRule):
            return resolved
    raise TypeError(
        f"rule must be a SelectionRule or an evaluation protocol, got "
        f"{type(rule).__name__}"
    )


# One offline series may vary the checkpoint and its scores only. The
# harness verifies the individual artifacts against disk before cache reuse.
_SERIES_FIELDS = (
    "schema",
    "run_id",
    "artifact",
    "algo",
    "device",
    "protocol",
    "protocol_fingerprint",
    "n_episodes",
    "seed_start",
    "seed_source",
    "confirm_seed_start",
    "versions",
)


def _check_protocol(row: Mapping[str, Any], protocol: EvalProtocol) -> None:
    """Validate series-wide measurement settings without loading a model."""
    from courtside_dynamics.experiments.protocols import SeedBlock, device_type

    label = f"score row at step {row['step']}"
    if row["protocol_fingerprint"] != protocol.fingerprint:
        raise ValueError(f"{label} has a different protocol_fingerprint")
    if row["protocol"] != protocol.id:
        raise ValueError(f"{label} requires protocol {protocol.id!r}")
    if type(row["n_episodes"]) is not int or row["n_episodes"] != protocol.n_episodes:
        raise ValueError(f"{label} requires n_episodes={protocol.n_episodes}")
    if (
        not isinstance(row["device"], str)
        or device_type(row["device"]) != protocol.device
    ):
        raise ValueError(f"{label} requires device {protocol.device!r}")

    start, source = row["seed_start"], row["seed_source"]
    if type(start) is not int or start < 0:
        raise ValueError(f"{label} requires a nonnegative integer seed_start")
    # Explicit overrides take precedence over a fixed protocol block.
    # Run-relative starts can only be verified against the run by the harness.
    if source != "explicit":
        if protocol.seed_start is not None:
            if source != "protocol" or start != protocol.seed_start:
                raise ValueError(
                    f"{label} requires the protocol seed_start and seed_source"
                )
        elif source not in (
            ("run_paired_block", "run_seed_offset")
            if protocol.paired
            else ("run_info_eval_env",)
        ):
            raise ValueError(f"{label} has an incompatible seed_source")
        elif source == "run_seed_offset" and start < protocol.run_seed_offset:
            raise ValueError(f"{label} seed_start precedes the run seed offset")

    seeds = SeedBlock(start, source)
    seeds.for_block(protocol, "standard")
    expected = seeds.for_block(protocol, "confirm") if protocol.confirm else None
    actual = row["confirm_seed_start"]
    if type(actual) is not type(expected) or actual != expected:
        raise ValueError(f"{label} requires confirm_seed_start={expected}")


def _ordered_rows(
    scores: Iterable[Mapping[str, Any]], *, protocol: EvalProtocol | None
) -> list[Mapping[str, Any]]:
    """The rows in step order; refuses a row without a step, or a repeat.

    Two rows at one step are two candidates for one evaluation (a
    snapshot and a checkpoint saved at the same step hold the same
    policy): which comes first would decide ties, so the caller picks
    one artifact series.
    """
    rows = list(scores)
    if not rows:
        raise ValueError("select() needs at least one score row")
    seen: dict[int, int] = {}
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise TypeError(f"score row {index} is not a mapping: {row!r}")
        step = row.get("step")
        # Synthetic metric-only rows can be compared under a bare rule.
        # A persisted row must carry the current schema and rule version.
        persisted = (
            protocol is not None
            or "schema" in rows[0]
            or any(key in row for key in _SERIES_FIELDS)
        )
        if persisted:
            if row.get("schema") != SCORE_SCHEMA:
                raise ValueError(
                    f"score row at step {step} requires schema {SCORE_SCHEMA}"
                )
            for key in _SERIES_FIELDS:
                expected = rows[0].get(key)
                if (
                    key not in row
                    or type(row[key]) is not type(expected)
                    or row[key] != expected
                ):
                    raise ValueError(
                        f"score row at step {step} has missing or inconsistent {key}"
                    )
        if persisted or "selection_rule_version" in row:
            if row.get("selection_rule_version") != SELECTION_RULE_VERSION:
                raise ValueError(
                    f"score row at step {step} has an unsupported selection_rule_version"
                )
        if isinstance(step, bool) or not isinstance(step, int) or step < 0:
            raise ValueError(
                f"score row {index} has no integer 'step' ({step!r}); a best "
                f"model without a recorded step cannot be ordered"
            )
        if step in seen:
            raise ValueError(
                f"score rows {seen[step]} and {index} are both at step {step}: "
                f"select over one artifact series (the snapshots, or the "
                f"checkpoints), not both"
            )
        seen[step] = index
        if protocol is not None:
            # _SERIES_FIELDS are identical for each member, including types.
            if index == 0:
                _check_protocol(row, protocol)
            if not protocol.confirm and row.get("confirm_metrics") is not None:
                raise ValueError(
                    f"score row at step {step} has unexpected confirm_metrics"
                )
    return sorted(rows, key=lambda row: int(row["step"]))


def select(scores: Iterable[Mapping[str, Any]], rule: Any) -> Selection:
    """Replay a complete ordered series of measurements without loading models.

    Supply one artifact series and a :class:`SelectionRule` or protocol.
    Missing or nonfinite selection values raise :class:`InvalidSelectionScore`
    with the step, block and offending key. The caller can repair or rescore
    the run without reporting a winner from incomplete evidence.
    Use ``harness.validated_scores`` for cached artifacts. Selection checks
    that rows belong to one series. A concrete protocol also verifies the
    protocol identity, episode count, device and reset blocks. Checking the
    exact run-derived seed requires the run configuration in the harness.
    """
    resolved = _rule_of(rule)
    decisions: list[Decision] = []
    best_row: Mapping[str, Any] | None = None
    best: Decision | None = None
    protocol = rule if hasattr(rule, "fingerprint") else None
    for row in _ordered_rows(scores, protocol=protocol):
        decision = resolved.decide(
            row["step"],
            row.get("metrics"),
            best=best.score if best is not None else None,
            best_confirm=best.confirm_score if best is not None else None,
            confirmation=row.get("confirm_metrics"),
        )
        decisions.append(decision)
        if decision.accepted:
            best, best_row = decision, row
    assert best is not None and best_row is not None
    return Selection(resolved, best.step, best_row, tuple(decisions))


def in_loop_select(scores: Iterable[Mapping[str, Any]], rule: Any) -> Selection:
    """Replay current paired in-loop selection on offline measurements.

    An unpaired training run uses a continuous RNG stream and banks the
    weaker of two draws. Independent offline blocks cannot replay it.
    """
    if getattr(rule, "paired", True) is False and getattr(rule, "confirm", False):
        raise ValueError(
            f"protocol {getattr(rule, 'id', rule)!r} is unpaired and confirms: "
            "independent blocks cannot replay the in-loop stream"
        )
    return select(scores, rule)
