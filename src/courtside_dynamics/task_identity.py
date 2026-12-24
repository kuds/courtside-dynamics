"""Semantic task and observation versions shared by training and replay."""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

#: Env options added after run records and protocol fingerprints existed.
#: The env records one only when it differs from this default, so older
#: records and fingerprints still match, and an absent one means this value.
UNRECORDED_ENV_DEFAULTS: Mapping[str, Any] = MappingProxyType(
    {"reach_mode": "bounce", "crossing_shaping": 0.0, "crossing_shaping_radius": 12.0}
)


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


def refuse_closed(source: Any) -> None:
    """Say where the code of WallBall is, for its name or one of its runs.

    ``source`` is the name of a recipe or protocol, or a run's
    ``config.json``. Reading the files of an old run needs no such check,
    only playing or training does.
    """
    if isinstance(source, Mapping):
        env = source.get("env")
        source = env.get("class") if isinstance(env, Mapping) else None
    if isinstance(source, str) and source.startswith(("WallBall", "wall-ball-")):
        raise ValueError(
            "WallBall is closed, and this version has no code for it. Commit "
            "dfe644a has the last version. A policy needs the commit that "
            "trained it, which is git_sha in its config.json"
        )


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
