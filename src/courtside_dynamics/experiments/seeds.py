"""The effective seed allocation shared by training, rescoring and audits."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any

from courtside_dynamics.seed_ledger import (
    validate_confirmation_offset,
    validate_seed_range,
)


def info_episode_count(n_eval_episodes: int, *, selecting: bool) -> int:
    """Reporting-only batches use a quarter of the selection budget."""
    return n_eval_episodes if selecting else max(1, n_eval_episodes // 4)


@dataclass(frozen=True)
class SeedPlan:
    """Seeds passed to SB3, worker factories and paired episode resets.

    A stream key is present exactly when the evaluator runs. Its value
    is the first paired episode seed or None for an unpaired stream.
    Worker seeds initialize environments before any paired resets.
    """

    trainer: int | None
    train_workers: tuple[int | None, ...]
    reward_and_closing_worker: int | None
    info_workers: tuple[int | None, ...]
    final_info_worker: int | None
    video: int | None
    info_episodes: int
    streams: dict[str, int | None]

    def __post_init__(self) -> None:
        """Apply the same invariants to newly allocated and recorded plans."""
        if not self.train_workers or self.train_workers[0] != self.trainer:
            raise ValueError("seed_plan trainer must match the first training worker")
        if self.trainer is not None:
            validate_seed_range(self.trainer, 1)
        count = self.info_episodes
        enabled = "eval_info" in self.streams
        if (
            type(count) is not int or count < 0 or (count > 0) != enabled
            or bool(self.info_workers) != enabled or len(self.info_workers) > count
        ):
            raise ValueError("seed_plan has inconsistent info workers and episode count")
        selection = self.streams.get("eval_info")
        if selection is None and len(self.info_workers) > 1:
            raise ValueError("unpaired evaluation requires one info worker")
        for _, start, width in self.allocations():
            validate_seed_range(start, width)
        if "eval_info_confirmation" in self.streams:
            confirmation = self.streams["eval_info_confirmation"]
            if not enabled or (selection is None) != (confirmation is None):
                raise ValueError("seed_plan confirmation must match selection pairing")
            if selection is not None and confirmation is not None:
                validate_confirmation_offset(count, confirmation - selection)

    def allocations(self) -> Iterator[tuple[str, int, int]]:
        """Yield each recorded seed range as (source, first seed, count).

        An unpaired worker consumes one initialization seed. Its later
        episodes continue that RNG. Only paired resets add a seed per episode.
        """
        for label, workers in (
            ("train_workers", self.train_workers),
            ("info_workers", self.info_workers),
        ):
            for i, seed in enumerate(workers):
                if seed is not None:
                    yield f"{label}[{i}]", seed, 1
        for label, seed in (
            ("reward_and_closing_worker", self.reward_and_closing_worker),
            ("final_info_worker", self.final_info_worker),
            ("video", self.video),
        ):
            if seed is not None:
                yield label, seed, 1
        for name, start in self.streams.items():
            if start is not None:
                if name not in ("eval_info", "eval_info_confirmation"):
                    raise ValueError(f"seed_plan stream {name} cannot be paired")
                yield name, start, self.info_episodes

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> SeedPlan:
        """Read the exact allocation. Never reconstruct workers from offsets."""
        plan = config.get("seed_plan")
        if not isinstance(plan, Mapping) or not isinstance(plan.get("streams"), dict):
            raise ValueError("config.json lacks a complete seed_plan")
        data = dict(plan)
        for name in ("train_workers", "info_workers"):
            workers = data.get(name)
            if not isinstance(workers, (tuple, list)):
                raise ValueError(f"seed_plan lacks a valid {name} list")
            data[name] = tuple(workers)
        try:
            return cls(**data)
        except TypeError as error:
            raise ValueError(f"invalid seed_plan: {error}") from error
