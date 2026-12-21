"""CLI compatibility for the installed seed ledger."""

from __future__ import annotations

from collections.abc import Iterable

from courtside_dynamics.seed_ledger import (
    RESERVED_BLOCKS,
    ReservedSeedError,
    SeedBlock,
    validate_seed_range,
)

__all__ = ["RESERVED_BLOCKS", "SeedBlock", "refuse_reserved"]


def refuse_reserved(
    seed_start: int,
    episodes: int,
    *,
    allow: Iterable[tuple[int, int]] = (),
) -> None:
    """Preserve the probes' exit status on a reserved block."""
    try:
        validate_seed_range(seed_start, episodes, allow=allow)
    except ReservedSeedError as error:
        raise SystemExit(str(error)) from error
