"""Semantic task and observation versions shared by training and replay."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def task_identity(source: Any) -> dict[str, str]:
    """Return versions from an environment, its Box or a recorded profile.

    SB3 persists the Box with both the policy and its normalization statistics.
    Version fields therefore travel with these files even outside a run.
    """
    result: dict[str, str] = {}
    for key in ("task_id", "observation_id"):
        value = (
            source.get(key)
            if isinstance(source, Mapping)
            else getattr(source, key, None)
        )
        if isinstance(value, str) and value:
            result[key] = value
    return result


def check_task_identity(
    recorded: Any, target: Any, *, label: str
) -> None:
    """Reject absent or mismatched versions for versioned observations."""
    expected = task_identity(target)
    actual = task_identity(recorded)
    # The first version of an unchanged observation layout can also
    # read its original, untagged artifacts. A partial tag is invalid.
    if not actual and expected.get("observation_id", "").endswith("/1"):
        return
    if actual != expected:
        raise ValueError(
            f"{label} task or observation version mismatch. "
            f"Recorded {actual}, expected {expected}. "
            "Use the producing revision for historical artifacts."
        )
