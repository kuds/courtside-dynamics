"""Shared ``info``-dict filtering for the logging callbacks.

Both :class:`~courtside_dynamics.callbacks.video_record.VideoRecordCallback`
and :class:`~courtside_dynamics.callbacks.info_dict_eval.InfoDictEvalCallback`
need to decide which keys of a step ``info`` dict are env-authored scalars
worth logging. Keeping that logic in one neutral module avoids one callback
importing a private helper from the other.
"""
from __future__ import annotations

import math
import numbers
from collections.abc import Mapping
from typing import Any

import numpy as np

#: Keys that SB3 / gymnasium wrappers inject into ``info`` and that we
#: don't want showing up as training diagnostics. Anything with a ``.``
#: in its name is also filtered out (e.g. ``TimeLimit.truncated``).
_WRAPPER_INFO_KEYS = frozenset({"terminal_observation", "episode"})


#: Fast-path scalar types checked before ``np.ndarray`` and the slower
#: ``numbers.Number`` ABC check. ``np.bool_`` is listed explicitly: numpy
#: registers its integer and floating scalars with the ``numbers`` ABCs
#: but not its bool, so a flag computed as ``np.abs(x) > y`` would
#: otherwise be dropped from every aggregate.
_FAST_SCALAR_TYPES = (int, float, bool, np.floating, np.integer, np.bool_)


def _is_scalar_value(value: Any) -> bool:
    """Whether ``value`` is a loggable scalar (Python/numpy number, bool, or 0-D array)."""
    if isinstance(value, _FAST_SCALAR_TYPES):
        return True
    if isinstance(value, np.ndarray):
        return value.ndim == 0
    return isinstance(value, numbers.Number)


def _scalar_info_keys(info: Mapping) -> list[str]:
    """Return the sorted env-authored scalar keys of ``info``.

    Scalars are Python numbers/booleans, numpy scalars (``np.integer``,
    ``np.floating`` and ``np.bool_``), or numpy scalar arrays (0-D). The
    set excludes arrays/sequences so the auto-logger doesn't emit
    unbounded-width rows, and wrapper-injected keys (e.g.
    ``TimeLimit.truncated``) so the diagnostics only surface metrics the
    env itself emits. Keys are returned in sorted order so CSV column
    ordering is deterministic across runs.
    """
    keys: list[str] = []
    for key, value in info.items():
        name = str(key)
        if name in _WRAPPER_INFO_KEYS or "." in name:
            continue
        if _is_scalar_value(value):
            keys.append(name)
    return sorted(keys)


def _finite_number(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a real number")
    resolved = float(value)
    if not math.isfinite(resolved):
        raise ValueError(f"{name} must be finite")
    return resolved
