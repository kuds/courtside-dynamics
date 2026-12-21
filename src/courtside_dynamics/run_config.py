"""TOML run-configuration files for :func:`recipes.build_train_config`.

One file describes one experiment (docs/run_config_file_spec.md). Three
optional top-level tables:

- ``[train]``: :class:`~courtside_dynamics.training.train.TrainConfig`
  fields. Mapping-valued fields (``model_kwargs``, ``phase_labels``,
  ``info_eval_survival_thresholds``) deep-merge one level onto the
  recipe's values; ``performance_gate`` replaces wholesale (an ordered
  stage ladder has no unambiguous element-wise merge), and so does a
  ``[train.best_metric_min_delta]`` per-key table (a scalar and a
  mapping have no element-wise merge, and a partial merge would keep
  deltas for keys the file may have dropped); everything else
  replaces.
- ``[train.algo.sac]`` / ``[train.algo.ppo]``: the same fields for one
  algorithm family only (``training.algos.algo_family``; DemoSAC runs
  read ``sac``). The run family's table merges after the flat
  ``[train]`` table, with the same rules; the other family's table is
  ignored, so one file can carry both profiles.
- ``[env]``: environment constructor kwargs, applied to the training
  AND evaluation environments (like the recipe's own ``env_kwargs``
  layer, so a physics tweak cannot silently split the two).
- ``[eval_env]``: evaluation-only kwargs, applied after the recipe's
  ``eval_env_overrides`` re-assert the canonical evaluation setup.

Precedence overall: recipe (``extra_cfg``, then its ``algo_cfg``
block) < file (``[train]``, then ``[train.algo.<family>]``) <
``quick_test`` presets < explicit ``build_train_config`` keyword
arguments.

TOML has no ``None``; the sentinel string ``"none"`` (any case) converts
to ``None`` recursively throughout every table (including nested tables
such as ``model_kwargs.policy_kwargs`` and ``performance_gate`` stages).
Two exceptions: ``phase_labels`` values are display text (a phase
legitimately named ``"none"`` stays one; its keys -- TOML forces
strings -- convert strictly to ``int``, and values must be strings),
and a ``[train]`` key whose ``TrainConfig`` field is not Optional
(``n_envs``, ``model_kwargs``, ``record_video``, ...) rejects the
sentinel outright -- the smuggled ``None`` would only crash
mid-``train()`` or, worse for falsy-checked flags, silently disable
the feature while ``config.json`` records ``null``.
The quoted strings ``"true"``/``"false"`` are rejected recursively --
as Python strings both are truthy, silently enabling exactly what the
file tried to disable.

Everything fails loudly -- this repository's run history is a catalog of
silent no-ops: unknown tables and unknown/forbidden ``[train]`` keys
raise with did-you-mean suggestions rather than being ignored.
"""

from __future__ import annotations

import difflib
import hashlib
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

_ALLOWED_TABLES = ("train", "env", "eval_env")

# TrainConfig fields a file may never set: callables and runtime-only
# wiring belong to code, and builder-owned identity fields are written
# into the kwargs BEFORE the file merges, so a file value would silently
# invert the documented "file < explicit arguments" precedence and
# record false provenance (an algo= run relabeled, artifacts redirected
# away from the mandatory log_dir=, config.json naming a recipe that
# never ran). warm_start is data but needs a from-mapping constructor
# first (spec: v2).
_REJECTED_TRAIN_KEYS = {
    "env_fn": "environment factories are code; use [env] for kwargs",
    "eval_env_fn": "evaluation factories are code; use [eval_env]",
    "extra_callbacks": "callbacks are code and cannot be described in TOML",
    "info_row_fn": "callbacks are code and cannot be described in TOML",
    "warm_start": "not file-configurable until v2 grows a from-mapping "
    "constructor",
    "run_config_file": "set by the loader itself",
    "seed": "pass seed= to build_train_config so the trainer, workers "
    "and run record share one master seed",
    "algo": "pass algo= to build_train_config; the recipe's name_prefix "
    "derives from it before the file merges (per-family settings go in "
    "[train.algo.sac] / [train.algo.ppo] tables)",
    "log_dir": "pass log_dir= to build_train_config; a file must not "
    "silently redirect run artifacts",
    "reuse_log_dir": "pass reuse_log_dir= alongside log_dir=; whether a "
    "run may overwrite an earlier attempt's directory is the caller's "
    "decision, not the experiment's",
    "sync_dir": "pass sync_dir= alongside log_dir=; where a run's "
    "directory is mirrored is a property of the machine it runs on, not "
    "of the experiment",
    "recipe_name": "recorded from the recipe actually built",
}

# Mapping-valued TrainConfig fields that deep-merge one level onto the
# recipe's value. performance_gate is deliberately absent: it replaces
# wholesale.
DEEP_MERGE_TRAIN_KEYS = (
    "model_kwargs",
    "phase_labels",
    "info_eval_survival_thresholds",
)


@dataclass(frozen=True)
class RunFileConfig:
    """A parsed run-configuration file plus its provenance identity."""

    path: str
    sha256: str
    text: str
    train: dict[str, Any]
    env: dict[str, Any]
    eval_env: dict[str, Any]
    raw: dict[str, Any]
    #: The ``[train.algo.<family>]`` tables, parsed like ``train`` and
    #: keyed by family name (``"SAC"``, ``"PPO"``).
    train_algo: dict[str, dict[str, Any]] = field(default_factory=dict)


def _convert_none_sentinels(value: Any) -> Any:
    """Recursively convert the ``"none"`` sentinel to ``None``.

    Descends into tables and into tables nested inside arrays (e.g.
    ``performance_gate`` stages); scalar array elements are left alone
    -- a tuple-valued env kwarg has no meaningful ``None`` element.
    Always builds fresh containers, so ``raw`` keeps the file verbatim.
    """
    if isinstance(value, str) and value.lower() == "none":
        return None
    if isinstance(value, dict):
        return {key: _convert_none_sentinels(v) for key, v in value.items()}
    if isinstance(value, list):
        return [
            _convert_none_sentinels(v) if isinstance(v, (dict, list)) else v
            for v in value
        ]
    return value


def _reject_quoted_booleans(value: Any, path: str, context: str) -> None:
    # ``normalize_reward = "false"`` is a truthy string that would
    # silently enable the exact feature the user tried to disable.
    # Recursive for the same reason the sentinel is: a nested
    # ``policy_kwargs.ortho_init = "false"`` is the same footgun.
    if isinstance(value, dict):
        for key, item in value.items():
            if isinstance(item, str) and item.lower() in ("true", "false"):
                raise ValueError(
                    f"{path}: [{context}] key '{key}' is the quoted "
                    f"string {item!r}; use a bare TOML boolean "
                    f"({item.lower()})"
                )
            _reject_quoted_booleans(item, path, f"{context}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _reject_quoted_booleans(item, path, f"{context}[{index}]")


def _convert_phase_labels(labels: Any, path: str) -> dict[int, Any]:
    """Convert TOML's string keys to the env's integer phase ids.

    Label *values* are exempt from the ``"none"`` sentinel and the
    quoted-boolean rejection: a label is a display string, and a phase
    legitimately named ``"none"`` (or ``"false"``) must stay one.
    """
    if not isinstance(labels, dict):
        raise ValueError(f"{path}: [train.phase_labels] must be a table")
    converted: dict[int, Any] = {}
    for key, value in labels.items():
        # Strict digits only: bare int() also accepts "1_0" (-> 10),
        # "+2", and " 3 ", silently relabeling a different phase.
        if not (isinstance(key, str) and key.isascii() and key.isdigit()):
            raise ValueError(
                f"{path}: [train.phase_labels] key {key!r} is not an "
                f"integer phase id"
            )
        int_key = int(key)
        if not isinstance(value, str):
            # A non-string (a mistyped dotted key making a sub-table, a
            # number) would end up interpolated into TensorBoard tag
            # names as garbage instead of failing here.
            raise ValueError(
                f"{path}: [train.phase_labels] value for phase id "
                f"{int_key} must be a string label, got {value!r}"
            )
        if int_key in converted:
            raise ValueError(
                f"{path}: [train.phase_labels] keys collide at phase id "
                f"{int_key} after integer conversion"
            )
        converted[int_key] = value
    return converted


_GATE_REQUIRED_KEYS = ("metric_key", "threshold", "sustain_evals", "stages")


def _gate_known_keys() -> tuple[str, ...]:
    """The exact key set ``train()`` reads from a gate mapping.

    Imported from ``train`` (lazily -- it pulls in SB3/torch, and every
    caller of this helper is already inside a validation that imports
    it) so the TOML allowlist can never lag a new gate lever again: the
    0.24.0 ``stage_eval_budget`` pair was accepted by ``train()`` but
    rejected here for two releases while the lists were hand-copied.
    """
    from courtside_dynamics.training.train import PERFORMANCE_GATE_KEYS

    optional = sorted(PERFORMANCE_GATE_KEYS - set(_GATE_REQUIRED_KEYS))
    return _GATE_REQUIRED_KEYS + tuple(optional)


def _validate_performance_gate(gate: Any, path: str) -> None:
    """Check the gate so a broken one fails here, with the file named,
    instead of inside ``train()`` after environments and loggers have
    spun up. ``train()`` reads exactly the four required keys, so an
    unknown key is a silent no-op -- rejected like unknown ``[train]``
    keys. (Deep semantic validation -- metric existence, stage attrs --
    stays with ``PerformanceGatedEnvStagesCallback``.)"""
    if not isinstance(gate, dict):
        raise ValueError(
            f"{path}: [train.performance_gate] must be a table (or the "
            f'"none" sentinel to disable the recipe\'s gate)'
        )
    missing = [key for key in _GATE_REQUIRED_KEYS if key not in gate]
    if missing:
        raise ValueError(
            f"{path}: [train.performance_gate] replaces the recipe's gate "
            f"wholesale and must define {missing}"
        )
    known_keys = _gate_known_keys()
    unknown = sorted(set(gate) - set(known_keys))
    if unknown:
        suggestions = difflib.get_close_matches(unknown[0], known_keys, n=3)
        hint = (
            f"; did you mean {', '.join(map(repr, suggestions))}?"
            if suggestions
            else ""
        )
        raise ValueError(
            f"{path}: unknown [train.performance_gate] key(s) "
            f"{unknown}{hint} (train() reads exactly "
            f"{list(known_keys)}, so anything else would be "
            f"silently ignored)"
        )
    if not isinstance(gate["metric_key"], str):
        raise ValueError(
            f"{path}: [train.performance_gate] metric_key must be a "
            f"string, got {gate['metric_key']!r}"
        )
    threshold = gate["threshold"]
    if isinstance(threshold, bool) or not isinstance(
        threshold, (int, float)
    ):
        raise ValueError(
            f"{path}: [train.performance_gate] threshold must be a "
            f"number, got {threshold!r}"
        )
    sustain = gate["sustain_evals"]
    if isinstance(sustain, bool) or not isinstance(sustain, int):
        raise ValueError(
            f"{path}: [train.performance_gate] sustain_evals must be an "
            f"integer, got {sustain!r}"
        )
    stages = gate["stages"]
    if (
        not isinstance(stages, list)
        or not stages
        or not all(isinstance(stage, dict) and stage for stage in stages)
    ):
        raise ValueError(
            f"{path}: [train.performance_gate.stages] must be a non-empty "
            f"array of non-empty tables"
        )
    if "promotion_rule" in gate and not isinstance(
        gate["promotion_rule"], str
    ):
        raise ValueError(
            f"{path}: [train.performance_gate] promotion_rule must be a "
            f"string, got {gate['promotion_rule']!r}"
        )
    if "advance_update_pause_steps" in gate:
        pause = gate["advance_update_pause_steps"]
        if isinstance(pause, bool) or not isinstance(pause, int):
            raise ValueError(
                f"{path}: [train.performance_gate] "
                f"advance_update_pause_steps must be an integer, "
                f"got {pause!r}"
            )
    if "clear_replay_buffer_on_advance" in gate and not isinstance(
        gate["clear_replay_buffer_on_advance"], bool
    ):
        raise ValueError(
            f"{path}: [train.performance_gate] "
            f"clear_replay_buffer_on_advance must be a boolean, got "
            f"{gate['clear_replay_buffer_on_advance']!r}"
        )
    if "reset_entropy_on_advance" in gate and not isinstance(
        gate["reset_entropy_on_advance"], bool
    ):
        raise ValueError(
            f"{path}: [train.performance_gate] reset_entropy_on_advance "
            f"must be a boolean, got {gate['reset_entropy_on_advance']!r}"
        )
    if "entropy_reset_value" in gate and gate["entropy_reset_value"] is not None:
        value = gate["entropy_reset_value"]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(
                f"{path}: [train.performance_gate] entropy_reset_value "
                f'must be a number (or the "none" sentinel), got {value!r}'
            )
    if "stage_eval_budget" in gate and gate["stage_eval_budget"] is not None:
        budget = gate["stage_eval_budget"]
        if isinstance(budget, bool) or not isinstance(budget, int) or budget < 1:
            raise ValueError(
                f"{path}: [train.performance_gate] stage_eval_budget "
                f'must be a positive integer (or the "none" sentinel), '
                f"got {budget!r}"
            )
    if "stage_eval_budget_action" in gate and gate[
        "stage_eval_budget_action"
    ] not in ("stop", "advance"):
        raise ValueError(
            f"{path}: [train.performance_gate] stage_eval_budget_action "
            f"must be 'stop' or 'advance', got "
            f"{gate['stage_eval_budget_action']!r}"
        )


def _is_number(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float))


def _validate_evaluation_fields(train: dict[str, Any], path: str) -> None:
    """Shape-check the selection, pairing and monitor fields at load.

    TOML gives these no type of their own, and ``train()`` re-validates
    them against the resolved selection keys and the env -- but a
    malformed value should fail here with the file named, not after the
    recipe and file layers have merged. Semantics (subset of the
    selection keys, keys the env emits) stay with ``train()``.
    """
    if "best_metric_min_delta" in train:
        delta = train["best_metric_min_delta"]
        if isinstance(delta, dict):
            for key, value in delta.items():
                if not _is_number(value):
                    raise ValueError(
                        f"{path}: [train.best_metric_min_delta] {key} must "
                        f"be a number, got {value!r}"
                    )
        elif not _is_number(delta):
            raise ValueError(
                f"{path}: [train] best_metric_min_delta must be a number or "
                f"a table of per-selection-key numbers, got {delta!r}"
            )
    for key in ("degenerate_flat_keys", "monitor_info_keywords"):
        if key not in train or train[key] is None:
            continue
        value = train[key]
        if not isinstance(value, list) or not all(
            isinstance(item, str) for item in value
        ):
            raise ValueError(
                f"{path}: [train] {key} must be an array of strings, got "
                f"{value!r}"
            )
    if train.get("eval_n_envs") is not None and (
        isinstance(train["eval_n_envs"], bool)
        or not isinstance(train["eval_n_envs"], int)
        or train["eval_n_envs"] < 1
    ):
        raise ValueError(
            f"{path}: [train] eval_n_envs must be a positive integer "
            f'(or the "none" sentinel), got {train["eval_n_envs"]!r}'
        )
    if train.get("eval_seed") is not None and not (
        isinstance(train["eval_seed"], int)
        and not isinstance(train["eval_seed"], bool)
    ):
        raise ValueError(
            f"{path}: [train] eval_seed must be an integer (or the "
            f'"none" sentinel), got {train["eval_seed"]!r}'
        )
    options = train.get("eval_reset_options")
    if options is not None and (
        not isinstance(options, list)
        or not all(isinstance(entry, dict) for entry in options)
    ):
        raise ValueError(
            f"{path}: [train] eval_reset_options must be an array of "
            f'tables (e.g. [{{serve_side = "a"}}, {{serve_side = "b"}}]), '
            f"got {options!r}"
        )


def _ladder_cert_known_keys() -> tuple[str, ...]:
    """The exact spec keys ``train()``'s startup certification reads.

    Imported from ``ladder_certification`` (lazily, mirroring
    :func:`_gate_known_keys`) so the allowlist tracks the certifier:
    ``feasibility_ge2_floor`` shipped in 0.25.0 while the hand-copied
    list here still rejected it.
    """
    from courtside_dynamics.training.ladder_certification import SPEC_KEYS

    return tuple(sorted(SPEC_KEYS))


def _validate_ladder_certification(spec: Any, path: str) -> None:
    """Check the certification spec so a broken one fails here, with the
    file named, instead of at ``train()`` startup with a bare KeyError.
    Like ``performance_gate``, the table replaces the recipe's spec
    wholesale, so a partial override that drops ``oracle_probes`` is a
    load-time error, not a startup crash."""
    from courtside_dynamics.training.ladder_certification import PROBE_KINDS

    if not isinstance(spec, dict):
        raise ValueError(
            f"{path}: [train.ladder_certification] must be a table (or "
            f'the "none" sentinel to disable the recipe\'s certification)'
        )
    known_keys = _ladder_cert_known_keys()
    unknown = sorted(set(spec) - set(known_keys))
    if unknown:
        suggestions = difflib.get_close_matches(
            unknown[0], known_keys, n=3
        )
        hint = (
            f"; did you mean {', '.join(map(repr, suggestions))}?"
            if suggestions
            else ""
        )
        raise ValueError(
            f"{path}: unknown [train.ladder_certification] key(s) "
            f"{unknown}{hint} (train() reads exactly "
            f"{list(known_keys)}, so anything else would be "
            f"silently ignored)"
        )
    if "oracle_probes" not in spec:
        raise ValueError(
            f"{path}: [train.ladder_certification] replaces the recipe's "
            f"spec wholesale and must define oracle_probes (one table "
            f"with exactly one of "
            f"{'/'.join(repr(kind) for kind in PROBE_KINDS)} per gate "
            f"stage)"
        )
    probes = spec["oracle_probes"]
    if not isinstance(probes, list) or not probes:
        raise ValueError(
            f"{path}: [train.ladder_certification] oracle_probes must be "
            f"a non-empty array of tables"
        )
    for index, probe in enumerate(probes):
        if (
            not isinstance(probe, dict)
            or len(probe) != 1
            or next(iter(probe)) not in PROBE_KINDS
        ):
            raise ValueError(
                f"{path}: [train.ladder_certification] oracle_probes"
                f"[{index}] must be a table with exactly one of "
                f"{', '.join(repr(kind) for kind in PROBE_KINDS)}, "
                f"got {probe!r}"
            )
        value = next(iter(probe.values()))
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(
                f"{path}: [train.ladder_certification] oracle_probes"
                f"[{index}] value must be a number, got {value!r}"
            )
    for key, minimum in (("episodes", 1), ("seed_start", 0),
                         ("max_episode_steps", 1)):
        if key in spec:
            value = spec[key]
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value < minimum
            ):
                raise ValueError(
                    f"{path}: [train.ladder_certification] {key} must be "
                    f"an integer >= {minimum}, got {value!r}"
                )
    if "feasibility_ge2_floor" in spec:
        floor = spec["feasibility_ge2_floor"]
        if (
            floor is None
            or isinstance(floor, bool)
            or not isinstance(floor, (int, float))
            or not 0.0 < floor <= 1.0
        ):
            # None (the "none" sentinel) is rejected too: the certifier
            # calls float() on the value, so omit the key to keep the
            # stock floor instead.
            raise ValueError(
                f"{path}: [train.ladder_certification] "
                f"feasibility_ge2_floor must be a number in (0, 1] "
                f"(omit the key for the stock floor), got {floor!r}"
            )
    if "enforce" in spec and not isinstance(spec["enforce"], bool):
        raise ValueError(
            f"{path}: [train.ladder_certification] enforce must be a "
            f"boolean, got {spec['enforce']!r}"
        )


def _train_field_names() -> tuple[str, ...]:
    # Imported lazily: train.py pulls in SB3/torch, which a config-only
    # caller (or a docs build) should not pay for at module import time.
    from courtside_dynamics.training.train import TrainConfig

    return tuple(field.name for field in fields(TrainConfig))


def _optional_train_fields() -> frozenset[str]:
    """TrainConfig fields whose annotation admits ``None``.

    Only these may take the ``"none"`` sentinel: for any other field a
    smuggled ``None`` either crashes mid-``train()`` with the file
    unnamed (``dict(None)``, ``range(None)``) or -- worse, for flags
    read as ``if cfg.record_video`` -- silently disables the feature
    while ``config.json`` records ``null``.
    """
    import types
    import typing

    from courtside_dynamics.training.train import TrainConfig

    optional = set()
    for name, hint in typing.get_type_hints(TrainConfig).items():
        origin = typing.get_origin(hint)
        if origin in (typing.Union, types.UnionType) and type(
            None
        ) in typing.get_args(hint):
            optional.add(name)
    return frozenset(optional)


def _validate_train_table(
    table: dict[str, Any], path: str, context: str = "train"
) -> None:
    valid = _train_field_names()
    settable = [name for name in valid if name not in _REJECTED_TRAIN_KEYS]
    for key in table:
        if key in _REJECTED_TRAIN_KEYS:
            raise ValueError(
                f"{path}: [{context}] key '{key}' is not file-configurable "
                f"({_REJECTED_TRAIN_KEYS[key]})"
            )
        if key not in valid:
            suggestions = difflib.get_close_matches(key, settable, n=3)
            hint = (
                f"; did you mean {', '.join(map(repr, suggestions))}?"
                if suggestions
                else ""
            )
            raise ValueError(
                f"{path}: unknown [{context}] key '{key}'{hint} (valid keys "
                f"are TrainConfig fields)"
            )


def _split_algo_tables(
    train: dict[str, Any], path: str
) -> dict[str, dict[str, Any]]:
    """Pop the ``[train.algo.<family>]`` tables out of ``[train]``.

    ``algo`` itself stays builder-owned: a scalar ``algo = "PPO"`` is
    left in place for :func:`_validate_train_table` to refuse. A table
    may only hold family tables named by
    ``training.algos.FAMILIES``, lowercase (``sac``, ``ppo``); an
    unknown family would otherwise be a silent no-op that never matches
    any run.
    """
    tables = train.get("algo")
    if not isinstance(tables, dict):
        return {}
    del train["algo"]
    from courtside_dynamics.training.algos import FAMILIES

    names = sorted(family.lower() for family in FAMILIES)
    parsed: dict[str, dict[str, Any]] = {}
    for name, table in tables.items():
        if name not in names:
            suggestions = difflib.get_close_matches(name.lower(), names, n=1)
            hint = f"; did you mean '{suggestions[0]}'?" if suggestions else ""
            raise ValueError(
                f"{path}: unknown algorithm family table "
                f"[train.algo.{name}]{hint} (families: {names}; DemoSAC "
                f"runs read [train.algo.sac])"
            )
        if not isinstance(table, dict):
            raise ValueError(f"{path}: [train.algo.{name}] must be a table")
        parsed[name.upper()] = dict(table)
    return parsed


def _parse_train_table(
    train: dict[str, Any], resolved: Path, context: str
) -> dict[str, Any]:
    """Validate and convert one ``[train]``-shaped table.

    ``context`` names the table in messages (``train``, or
    ``train.algo.ppo`` for a family table); validators of nested tables
    get the table in their location prefix.
    """
    where = str(resolved) if context == "train" else f"{resolved} [{context}]"
    _validate_train_table(train, str(resolved), context)
    # phase_labels is handled apart from the recursive passes: its
    # values are display text, exempt from both the sentinel and the
    # quoted-boolean rejection.
    has_phase_labels = "phase_labels" in train
    phase_labels = train.pop("phase_labels", None)
    train = _convert_none_sentinels(train)
    _reject_quoted_booleans(train, str(resolved), context)
    optional_fields = _optional_train_fields()
    for key, value in train.items():
        if value is None and key not in optional_fields:
            raise ValueError(
                f'{resolved}: [{context}] {key} = "none" is not supported: '
                f"TrainConfig.{key} is never None, so the smuggled None "
                f"would only crash or silently misconfigure "
                f"mid-train(); omit the key to keep the recipe's value"
            )
    for key in DEEP_MERGE_TRAIN_KEYS:
        if key == "phase_labels" or key not in train:
            continue
        if not isinstance(train[key], dict):
            raise ValueError(f"{resolved}: [{context}.{key}] must be a table")
    if "seed" in train.get("model_kwargs", {}):
        raise ValueError(
            f"{resolved}: [{context}.model_kwargs] key 'seed' is not "
            f"file-configurable ({_REJECTED_TRAIN_KEYS['seed']})"
        )
    thresholds = train.get("info_eval_survival_thresholds")
    if isinstance(thresholds, dict):
        for tkey, tval in thresholds.items():
            if tval is None:
                # A threshold value is a sequence of step counts; None
                # cannot remove a recipe key under deep-merge and would
                # only fail inside train().
                raise ValueError(
                    f"{resolved}: [{context}.info_eval_survival_thresholds] "
                    f'{tkey} = "none" is not supported; thresholds are '
                    f"step-count arrays"
                )
    if has_phase_labels:
        if (
            isinstance(phase_labels, str)
            and phase_labels.lower() == "none"
        ):
            train["phase_labels"] = None
        else:
            train["phase_labels"] = _convert_phase_labels(phase_labels, where)
    _validate_evaluation_fields(train, where)
    gate = train.get("performance_gate")
    if gate is not None:
        _validate_performance_gate(gate, where)
    ladder_cert = train.get("ladder_certification")
    if ladder_cert is not None:
        _validate_ladder_certification(ladder_cert, where)
    return train


def load_run_config(path: str | Path) -> RunFileConfig:
    """Parse and validate a run-configuration file.

    Raises ``FileNotFoundError`` for a missing file (never silently
    skipped), ``tomllib.TOMLDecodeError`` wrapped with the path for
    malformed TOML, and ``ValueError`` for unknown tables or unknown /
    forbidden ``[train]`` keys.
    """
    resolved = Path(path)
    data = resolved.read_bytes()
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ValueError(
            f"{resolved}: not valid UTF-8 (TOML files must be UTF-8): "
            f"{error}"
        ) from error
    try:
        raw = tomllib.loads(text)
    except tomllib.TOMLDecodeError as error:
        # TOMLDecodeError's constructor signature differs across Python
        # versions; wrap with the path in a plain ValueError (its base
        # class) and chain the original for the parse position.
        raise ValueError(f"{resolved}: invalid TOML: {error}") from error

    unknown_tables = sorted(set(raw) - set(_ALLOWED_TABLES))
    if unknown_tables:
        raise ValueError(
            f"{resolved}: unknown table(s) {unknown_tables}; a run config "
            f"may only contain {list(_ALLOWED_TABLES)}"
        )
    for name in _ALLOWED_TABLES:
        if name in raw and not isinstance(raw[name], dict):
            raise ValueError(f"{resolved}: [{name}] must be a table")

    train = dict(raw.get("train", {}))
    algo_tables = _split_algo_tables(train, str(resolved))
    train = _parse_train_table(train, resolved, "train")
    train_algo = {
        family: _parse_train_table(
            table, resolved, f"train.algo.{family.lower()}"
        )
        for family, table in algo_tables.items()
    }

    env = _convert_none_sentinels(dict(raw.get("env", {})))
    _reject_quoted_booleans(env, str(resolved), "env")
    eval_env = _convert_none_sentinels(dict(raw.get("eval_env", {})))
    _reject_quoted_booleans(eval_env, str(resolved), "eval_env")

    return RunFileConfig(
        path=str(resolved),
        sha256=hashlib.sha256(data).hexdigest(),
        text=text,
        train=train,
        env=env,
        eval_env=eval_env,
        raw=raw,
        train_algo=train_algo,
    )


def available_run_configs() -> dict[str, Path]:
    """Packaged starter run-config files, keyed by recipe name.

    One starter ships per registered recipe
    (``courtside_dynamics/run_configs/<name_prefix>.toml``); each pins
    the recipe's calibrated values and documents the knobs worth
    turning. Copy one next to your runs (:func:`copy_starter_config`),
    edit the copy, and pass it as ``config_file=``.
    """
    from importlib.resources import files

    from courtside_dynamics.recipes import RECIPES

    root = files("courtside_dynamics") / "run_configs"
    catalog: dict[str, Path] = {}
    for name, recipe in RECIPES.items():
        candidate = root / f"{recipe.name_prefix}.toml"
        if candidate.is_file():
            catalog[name] = Path(str(candidate))
    return catalog


def available_experiment_configs() -> dict[str, Path]:
    """Packaged, committed experiment TOMLs keyed by stem name.

    Unlike recipe starters (which mirror recipe defaults one-to-one),
    experiment specs under ``courtside_dynamics/run_configs/experiments/``
    hold versioned, pre-registered run configurations committed in git so
    Colab sessions install and run them directly without hand-editing
    Drive files.
    """
    from importlib.resources import files

    root = files("courtside_dynamics") / "run_configs" / "experiments"
    if not root.is_dir():
        return {}
    catalog: dict[str, Path] = {}
    for entry in sorted(root.iterdir(), key=lambda item: item.name):
        if entry.is_file() and entry.name.endswith(".toml"):
            path = Path(str(entry))
            catalog[path.stem] = path
    return catalog


def resolve_experiment_config(name: str) -> Path:
    """Resolve a named packaged experiment TOML (with or without ``.toml``).

    Raises ``KeyError`` listing available specs if ``name`` is unknown.
    """
    if not isinstance(name, str) or not name.strip():
        raise ValueError(
            f"experiment config name must be a non-empty string, got {name!r}"
        )
    key = name.strip().removesuffix(".toml")
    catalog = available_experiment_configs()
    if key not in catalog:
        raise KeyError(
            f"Unknown packaged experiment config {name!r}; available: "
            f"{sorted(catalog)}"
        )
    return catalog[key]


def copy_starter_config(
    env_name: str, dest_dir: str | Path, *, overwrite: bool = False
) -> Path:
    """Copy a recipe's packaged starter TOML into ``dest_dir``.

    Returns the destination path (``<dest_dir>/<name_prefix>.toml``),
    creating the directory if needed. Rerun-safe: an existing copy that
    is still byte-identical to the packaged starter is simply returned
    (so a restarted Colab session can re-run every cell), but an
    *edited* copy is never clobbered unless ``overwrite=True`` --
    silently resetting those edits is exactly the kind of quiet config
    loss this module exists to prevent.
    """
    catalog = available_run_configs()
    if env_name not in catalog:
        raise KeyError(
            f"No packaged starter config for {env_name!r}; available: "
            f"{sorted(catalog)}"
        )
    source = catalog[env_name]
    root = Path(dest_dir)
    if root.exists() and not root.is_dir():
        raise NotADirectoryError(
            f"dest_dir {root} exists but is not a directory"
        )
    destination = root / source.name
    if destination.is_dir():
        raise IsADirectoryError(
            f"{destination} is a directory; expected a TOML file path"
        )
    payload = source.read_bytes()
    if destination.exists():
        if destination.read_bytes() == payload:
            return destination
        if not overwrite:
            raise FileExistsError(
                f"{destination} already exists with local edits; edit "
                f"it in place, point config_file= at it, or pass "
                f"overwrite=True to reset it to the packaged starter"
            )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(payload)
    return destination


def merge_train_overrides(
    base: dict[str, Any], file_train: dict[str, Any]
) -> dict[str, Any]:
    """Apply a file's ``[train]`` table onto accumulated config kwargs.

    Scalars and sequences replace; the mapping fields in
    :data:`DEEP_MERGE_TRAIN_KEYS` merge one level (and
    ``model_kwargs.policy_kwargs`` merges one level deeper) so a file
    can tweak a single ``model_kwargs`` or ``policy_kwargs`` key
    without silently discarding the rest of a recipe's calibrated
    bundle -- the exact footgun explicit keyword arguments have (and
    keep, for backward compatibility).
    """
    merged = dict(base)
    for key, value in file_train.items():
        if (
            key in DEEP_MERGE_TRAIN_KEYS
            and isinstance(value, dict)
            and isinstance(merged.get(key), dict)
        ):
            combined = {**merged[key], **value}
            if (
                key == "model_kwargs"
                and isinstance(merged[key].get("policy_kwargs"), Mapping)
                and isinstance(value.get("policy_kwargs"), Mapping)
            ):
                combined["policy_kwargs"] = {
                    **merged[key]["policy_kwargs"],
                    **value["policy_kwargs"],
                }
            merged[key] = combined
        else:
            merged[key] = value
    return merged
