"""Tests for evaluation snapshots, protocols, the offline harness, rescore
and the probe CLI (design M3 + L2).

The gate: on a fresh CPU-trained tiny run (SAC and PPO, PaddleTennis
with the recipe's paired evaluation), ``harness.evaluate`` on every
saved snapshot equals that evaluation's ``eval_info.csv`` row bit for
bit. Paired selection confirms the initial best and every replacement.
Offline selection reproduces the same decisions.
"""

from __future__ import annotations

import csv
import json
import os
import shutil
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from courtside_dynamics.experiments import harness, protocols, records, snapshots
from courtside_dynamics.experiments.protocols import (
    INLOOP,
    RECIPE_PROTOCOLS,
    EvalProtocol,
    from_run_config,
    from_train_config,
    get_protocol,
    protocol_for_run,
    registered_protocols,
    resolve_seed_block,
)
from courtside_dynamics.experiments.select import (
    SELECTION_RULE_VERSION,
    in_loop_select,
    select,
)
from courtside_dynamics.recipes import (
    RECIPES,
    build_train_config,
    make_env_fn,
    make_eval_env_fn,
)
from courtside_dynamics.training.train import TrainConfig, resolve_seed_plan, train
from tests._helpers import (
    TINY_BUDGET,
    TINY_EPISODE_LEN,
    TINY_EVAL_FREQ,
)
from tests._helpers import tiny_paddle_config as _tiny_paddle_config

REPOSITORY_ROOT = Path(__file__).parents[1]
_AUGUST_RUN = (
    REPOSITORY_ROOT
    / "tests/fixtures/run_index/training_runs/PaddleTennis/sac/20260815_180815"
)

#: The tiny runs' episode length and evaluation cadence (tests/_helpers.py).
_EPISODE_LEN = TINY_EPISODE_LEN
_EVAL_FREQ = TINY_EVAL_FREQ
_BUDGET = TINY_BUDGET


@pytest.fixture(scope="module")
def tiny_runs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """One fresh CPU-trained tiny run per algorithm family."""
    root = tmp_path_factory.mktemp("tiny_runs")
    runs = {}
    for algo in ("SAC", "PPO"):
        run_dir = root / algo.lower()
        cfg = _tiny_paddle_config(algo, run_dir)
        assert cfg.snapshot_evals is True  # the recipe's default
        train(cfg)
        runs[algo] = run_dir
    return runs


@pytest.fixture(scope="module")
def inloop_rows(tiny_runs: dict[str, Path]) -> dict[str, list[dict[str, Any]]]:
    """Each tiny run's snapshots rescored under its own in-loop protocol."""
    rows = {}
    for algo, run_dir in tiny_runs.items():
        [path] = harness.rescore([run_dir], INLOOP, which=("snapshots",))
        assert path == run_dir / "scores" / "inloop.jsonl"
        rows[algo] = harness.read_scores(path)
    return rows


def _eval_info_rows(run_dir: Path) -> dict[int, dict[str, float]]:
    rows: dict[int, dict[str, float]] = defaultdict(dict)
    with open(run_dir / "metrics" / "eval_info.csv", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            rows[int(row["timestep"])][row["metric"]] = float(row["value"])
    return dict(rows)


# -- the gate -------------------------------------------------------------------


@pytest.mark.parametrize("algo", ["SAC", "PPO"])
def test_harness_equals_every_in_loop_evaluation_bit_for_bit(tiny_runs, algo):
    run_dir = tiny_runs[algo]
    in_loop = _eval_info_rows(run_dir)
    protocol = protocol_for_run(run_dir)
    assert protocol.paired and protocol.confirm and protocol.n_episodes == 2
    # The run's own protocol is the recipe's, at this run's episode
    # length and episode count.
    recipe_protocol = get_protocol("paddle-npoint@v5").derive(
        "tiny@v1", env_overrides={"episode_len": _EPISODE_LEN}, n_episodes=2,
        min_deltas=(0.0, 0.0, 0.0),
    )
    assert protocol.fingerprint == recipe_protocol.fingerprint
    index = snapshots.read_snapshot_index(run_dir / "snapshots")
    assert [entry.timestep for entry in index.entries] == sorted(in_loop)
    assert sorted(in_loop) == list(range(_EVAL_FREQ, _BUDGET + 1, _EVAL_FREQ))
    for entry in index.entries:
        metrics = harness.evaluate(
            run_dir / "snapshots" / entry.model,
            run_dir / "snapshots" / entry.normalizer,
            protocol,
        )
        expected = dict(in_loop[entry.timestep])
        n_updates = expected.pop("n_updates", None)
        # Every metric column, compared as floats parsed from the CSV
        # (which writes repr, so a float round-trips exactly).
        assert metrics == expected, entry.timestep
        assert isinstance(entry.n_updates, int)
        assert n_updates == float(entry.n_updates)


@pytest.mark.parametrize("algo", ["SAC", "PPO"])
def test_select_over_harness_rows_picks_the_in_loop_best(tiny_runs, inloop_rows, algo):
    run_dir = tiny_runs[algo]
    rows = inloop_rows[algo]
    in_loop = _eval_info_rows(run_dir)
    for row in rows:
        assert row["artifact"] == "snapshot"
        assert row["protocol"] == f"{INLOOP}:{run_dir.name}"
        assert row["seed_source"] == "run_paired_block"
        assert row["seed_start"] == 1_000_000
        assert row["metrics"] == {
            k: v for k, v in in_loop[row["step"]].items() if k != "n_updates"
        }
        assert row["confirm_metrics"] is not None
    meta = json.loads((run_dir / "model" / "best_model_meta.json").read_text())
    rule = protocol_for_run(run_dir).selection_rule()
    within = select(rows, rule)
    # Paired in-loop selection now confirms its first best too, so
    # within-block offline select() reproduces the in-loop pick directly.
    assert within.step == meta["timestep"]
    assert "confirmation_values" in meta
    chosen = next(row for row in rows if row["step"] == meta["timestep"])
    for key, value in meta["confirmation_values"].items():
        assert chosen["confirm_metrics"][key] == value
    assert in_loop_select(rows, rule) == within
    assert meta["selection_rule_version"] == SELECTION_RULE_VERSION
    assert harness.validated_scores(
        run_dir / "scores/inloop.jsonl", run_dir, INLOOP, which=("snapshots",)
    ) == rows


@pytest.mark.parametrize(
    "field,value",
    [
        ("schema", "courtside-score/1"),
        ("selection_rule_version", "old"),
        ("run_id", "other"),
        ("artifact", "checkpoint"),
        ("step", 1024.0),  # equal in Python, invalid JSON step type
        ("n_updates", -1),
        ("bindings_verified", 1),
        ("model.path", "other.zip"),
        ("model.sha256", "0" * 64),
        ("normalizer.path", "other.pkl"),
        ("normalizer.sha256", "1" * 64),
        ("normalizer", None),
        ("algo", "DemoSAC"),
        ("device", "cuda"),
        ("protocol", "paddle-shaped@v5"),
        ("protocol_fingerprint", "old"),
        ("seed_start", 777),
        ("seed_source", "explicit"),
        ("n_episodes", 1),
        ("confirm_seed_start", 777),
        ("versions.torch", "old"),
        ("versions.libc", "other"),
        ("versions.cpu_numerics.pinned", False),
        ("versions.cpu_numerics.mkl_cbwr", "AUTO"),
        ("metrics.success_rate", float("nan")),
        ("confirm_metrics.episode_reward_mean", float("inf")),
        ("confirm_metrics", None),
    ],
)
def test_cached_scores_check_every_row(tmp_path, tiny_runs, inloop_rows, field, value):
    rows = json.loads(json.dumps(inloop_rows["SAC"]))
    node = rows[-1]
    *parents, name = field.split(".")
    for key in parents:
        node = node[key]
    node[name] = value
    cache = harness._write_rows(tmp_path / "stale.jsonl", rows)
    expected = "courtside-score/2" if field == "schema" else field.split(".")[0]
    with pytest.raises(ValueError, match=expected):
        harness.validated_scores(cache, tiny_runs["SAC"], INLOOP, which=("snapshots",))


def test_cache_is_bound_to_exact_series_and_report_inputs(tmp_path, tiny_runs, inloop_rows):
    run = tiny_runs["SAC"]
    protocol = protocol_for_run(run)
    rows = inloop_rows["SAC"]
    assert rows[0]["confirm_seed_start"] == rows[0]["seed_start"] + protocol.confirm_seed_offset
    cache = tmp_path / "scores.jsonl"

    def checked(**kwargs):
        return harness.validated_scores(cache, run, protocol, which=("snapshots",), **kwargs)

    harness._write_rows(cache, rows[:2])
    assert checked(steps=[256, 512]) == rows[:2]
    with pytest.raises(ValueError, match="expected 4 artifacts"):
        checked()
    with pytest.raises(ValueError, match="missing step"):
        checked(steps=[256, 768])
    with pytest.raises(ValueError, match="display_metric"):
        checked(steps=[256, 512], required_metrics=("display_metric",))
    with pytest.raises(ValueError, match="seed_start"):
        checked(steps=[256, 512], seed_start=777)
    harness._write_rows(cache, [*rows[:-1], rows[0]])
    with pytest.raises(ValueError, match="missing step"):
        checked()
    harness._write_rows(cache, [*rows, rows[-1]])
    with pytest.raises(ValueError, match="expected 4 artifacts"):
        checked()
    cache.write_text("")
    with pytest.raises(ValueError, match="empty"):
        checked()


def test_cached_scores_require_current_artifact_bindings(tmp_path, tiny_runs, inloop_rows):
    # A copied directory keeps the producer's run ID even if the basename changes.
    run = shutil.copytree(tiny_runs["PPO"], tmp_path / "alias")
    protocol = protocol_for_run(tiny_runs["PPO"])
    path = run / "scores/inloop.jsonl"
    assert harness.validated_scores(
        path, run, protocol, which=("snapshots",)
    ) == inloop_rows["PPO"]
    (run / "snapshots/snapshot_vecnormalize_512_steps.pkl").write_bytes(b"changed")
    with pytest.raises(ValueError, match="sha256 differs"):
        harness.validated_scores(path, run, protocol, which=("snapshots",))


def test_snapshots_are_recorded_sealed_and_survive_rescoring(tiny_runs, inloop_rows):
    run_dir = tiny_runs["SAC"]
    record = json.loads((run_dir / "run_record.json").read_text())
    assert record["snapshots"] == {
        "index": "snapshots/index.json",
        "count": 4,
        "timesteps": [256, 512, 768, 1024],
        "failures": [],
        "unindexed": [],
    }
    assert {"name": "snapshots_dir", "path": "snapshots"} in record["artifacts"]
    config = json.loads((run_dir / "config.json").read_text())
    assert config["train_config"]["snapshot_evals"] is True
    manifest = json.loads((run_dir / "sync_manifest.json").read_text())
    listed = {entry["path"] for entry in manifest["files"]}
    assert "snapshots/index.json" in listed
    assert "snapshots/snapshot_256_steps.zip" in listed
    assert "snapshots/snapshot_vecnormalize_1024_steps.pkl" in listed
    # The rescore wrote scores/ after the run sealed itself: tolerated,
    # like the notebooks' reports/.
    result = records.verify_run_dir(run_dir)
    assert result.complete, result.problems
    assert "scores/inloop.jsonl" in result.unlisted
    assert not records.verify_run_dir(run_dir, strict=True).complete
    # A snapshot loads through the run's recorded algorithm.
    from courtside_dynamics.training.algos import locate_run_config

    assert locate_run_config(run_dir / "snapshots" / "snapshot_256_steps.zip") == str(
        run_dir / "config.json"
    )


# -- rescoring ------------------------------------------------------------------


def _legacy_run(tmp_path: Path, source: Path) -> Path:
    """An August run directory (20260815_180815's config.json, summary and
    meta with current task profiles) holding a tiny run's real model files in the
    legacy names: checkpoints/paddle_tennis_sac_<N>_steps.zip with
    paddle_tennis_sac_vecnormalize_<N>_steps.pkl."""
    run_dir = tmp_path / "20260815_180815"
    shutil.copytree(_AUGUST_RUN, run_dir)
    # The layout is historical. The model and its task are current.
    config = json.loads((run_dir / "config.json").read_text())
    current = json.loads((source / "config.json").read_text())
    for key in ("env", "evaluation_env"):
        config[key] = current[key]
    (run_dir / "config.json").write_text(json.dumps(config))
    for name in ("best_model.zip", "best_vec_normalize.pkl", "final_model.zip", "vec_normalize.pkl"):
        shutil.copyfile(source / "model" / name, run_dir / "model" / name)
    (run_dir / "checkpoints" / "paddle_tennis_sac_1000000_steps.zip").unlink()
    shutil.copyfile(
        source / "checkpoints" / "paddle_tennis_sac_512_steps.zip",
        run_dir / "checkpoints" / "paddle_tennis_sac_512_steps.zip",
    )
    shutil.copyfile(
        source / "checkpoints" / "paddle_tennis_sac_vecnormalize_512_steps.pkl",
        run_dir / "checkpoints" / "paddle_tennis_sac_vecnormalize_512_steps.pkl",
    )
    # Bind the fixture's meta to the files now beside it.
    meta_path = run_dir / "model" / "best_model_meta.json"
    meta = json.loads(meta_path.read_text())
    meta["timestep"] = json.loads((source / "model/best_model_meta.json").read_text())["timestep"]
    meta["artifacts"] = {
        name: {"sha256": records.sha256_file(run_dir / "model" / name)}
        for name in ("best_model.zip", "best_vec_normalize.pkl")
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    return run_dir


def _legacy_protocol() -> EvalProtocol:
    return get_protocol("paddle-shaped@v5").derive(
        "paddle-npoint-short@v1",
        env_overrides={"episode_len": 150},
        n_episodes=1,
    )


def test_rescore_reads_the_august_runs_legacy_layout(tmp_path, tiny_runs):
    run_dir = _legacy_run(tmp_path, tiny_runs["SAC"])
    config = json.loads((run_dir / "config.json").read_text())
    # What the August records hold: an algorithm, env kwargs, no paired
    # block (eval_seed null, no evaluation_seeding).
    assert config["train_config"]["algo"] == "SAC"
    assert config["train_config"].get("eval_seed") is None
    assert "evaluation_seeding" not in config
    protocol = _legacy_protocol()
    with pytest.raises(ValueError, match="allow_legacy"):
        harness.rescore([run_dir], protocol, blocks=("standard",))
    [path] = harness.rescore([run_dir], protocol, blocks=("standard",), allow_legacy=True)
    assert path == run_dir / "scores" / "paddle-npoint-short@v1.jsonl"
    rows = harness.read_scores(path)
    assert [(row["artifact"], row["step"]) for row in rows] == [
        ("best", records.resolve_best_checkpoint(run_dir).step),
        ("checkpoint", 512),
    ]
    for row in rows:
        assert row["algo"] == "SAC"
        assert row["protocol_fingerprint"] == protocol.fingerprint
        # Today's derivation of the paired block from the run's seed 0.
        assert (row["seed_start"], row["seed_source"]) == (1_000_000, "run_seed_offset")
        assert row["confirm_metrics"] is None
        assert row["model"]["sha256"] == records.sha256_file(run_dir / row["model"]["path"])
    assert [row["bindings_verified"] for row in rows] == [True, False]
    checkpoint = rows[1]
    assert checkpoint["model"]["path"] == "checkpoints/paddle_tennis_sac_512_steps.zip"
    assert (
        checkpoint["normalizer"]["path"]
        == "checkpoints/paddle_tennis_sac_vecnormalize_512_steps.pkl"
    )
    assert checkpoint["metrics"] == harness.evaluate(
        run_dir / checkpoint["model"]["path"],
        run_dir / checkpoint["normalizer"]["path"],
        protocol,
        seed_start=1_000_000,
        allow_legacy=True,
    )
    # One combined file under out_dir, every run's rows in it.
    [combined] = harness.rescore(
        [run_dir], protocol, which=("checkpoints",), out_dir=tmp_path / "out", allow_legacy=True
    )
    assert combined == tmp_path / "out" / "scores" / "paddle-npoint-short@v1.jsonl"
    assert [row["metrics"] for row in harness.read_scores(combined)] == [
        checkpoint["metrics"]
    ]


def test_an_unreadable_model_zip_is_refused_before_scoring(tmp_path, tiny_runs):
    """Phase-4 verifier r2 (minor): the family check swallowed an
    unreadable zip, so a torn checkpoint passed the before-scoring check
    and SB3 raised "wasn't a zip-file" mid-rescore, after the best model
    and the earlier checkpoints had been scored (about an hour on an
    August run), naming only that file. Every model's zip is opened
    whole first, and every torn one is named."""
    run_dir = _legacy_run(tmp_path, tiny_runs["SAC"])
    checkpoints = run_dir / "checkpoints"
    for step, size in ((768, 1_000), (1024, 900)):
        torn = checkpoints / f"paddle_tennis_sac_{step}_steps.zip"
        shutil.copyfile(checkpoints / "paddle_tennis_sac_512_steps.zip", torn)
        with open(torn, "r+b") as handle:
            handle.truncate(size)
        shutil.copyfile(
            checkpoints / "paddle_tennis_sac_vecnormalize_512_steps.pkl",
            checkpoints / f"paddle_tennis_sac_vecnormalize_{step}_steps.pkl",
        )
    artifacts, problems = harness.run_artifacts(run_dir, ("best", "checkpoints"), allow_legacy=True)
    assert [(a.kind, a.step) for a in artifacts] == [("best", records.resolve_best_checkpoint(run_dir).step), ("checkpoint", 512)]
    assert len(problems) == 2
    for problem, step in zip(problems, (768, 1024), strict=True):
        assert problem.startswith(
            f"20260815_180815: checkpoints/paddle_tennis_sac_{step}_steps.zip is "
            f"not a readable zip (BadZipFile: "
        ), problem
        assert problem.endswith("torn or truncated")
    with pytest.raises(ValueError, match="refused before scoring anything"):
        harness.rescore([run_dir], _legacy_protocol(), blocks=("standard",), allow_legacy=True)
    assert not (run_dir / "scores").exists()
    from courtside_dynamics.training.algos import checkpoint_zip_problem

    assert checkpoint_zip_problem(checkpoints / "paddle_tennis_sac_512_steps.zip") is None
    assert checkpoint_zip_problem(checkpoints / "absent.zip", label="x") == "x is missing"


def test_score_rows_name_the_algorithm_as_the_run_records_it(tmp_path, tiny_runs):
    """Phase-4 verifier r2 (minor): a row's algo was upper-cased, so a
    DemoSAC run's rows read "DEMOSAC" while its config.json reads
    "DemoSAC" (train_config.algo and algorithm.name)."""
    run_dir = _legacy_run(tmp_path, tiny_runs["SAC"])
    config_path = run_dir / "config.json"
    config = json.loads(config_path.read_text())
    config["train_config"]["algo"] = "DemoSAC"
    config_path.write_text(json.dumps(config, indent=2))
    protocol = _legacy_protocol().derive("unconfirmed@v1", confirm=False)
    [path] = harness.rescore(
        [run_dir], protocol, which=("checkpoints",), allow_legacy=True
    )
    with pytest.raises(ValueError, match="allow_legacy"):
        harness.validated_scores(path, run_dir, protocol, which=("checkpoints",))
    [row] = harness.validated_scores(
        path, run_dir, protocol, which=("checkpoints",), allow_legacy=True
    )
    assert row["algo"] == "DemoSAC"
    assert row["bindings_verified"] is False
    assert row["confirm_seed_start"] is row["confirm_metrics"] is None
    harness._write_rows(path, [{**row, "confirm_metrics": row["metrics"]}])
    with pytest.raises(ValueError, match="expected null confirm_metrics"):
        harness.validated_scores(
            path, run_dir, protocol, which=("checkpoints",), allow_legacy=True
        )


def test_rescore_scores_only_the_steps_asked_for(tmp_path, tiny_runs, capsys):
    """``steps`` (the notebook's QUICK, the CLI's --steps) keeps the
    snapshots and checkpoints at those steps, besides the best model,
    and refuses a step the run does not have."""
    from courtside_dynamics.experiments.rescore import main

    run_dir = tmp_path / "run"
    shutil.copytree(tiny_runs["SAC"], run_dir)
    shutil.rmtree(run_dir / "scores", ignore_errors=True)
    assert harness.series_steps(run_dir, "snapshots") == [256, 512, 768, 1024]
    assert harness.series_steps(run_dir, "checkpoints") == [512, 1024]
    assert harness.series_steps(tmp_path, "checkpoints") == []
    with pytest.raises(ValueError, match="'snapshots' or 'checkpoints'"):
        harness.series_steps(run_dir, "best")
    best_step = json.loads((run_dir / "model" / "best_model_meta.json").read_text())[
        "timestep"
    ]
    artifacts, problems = harness.run_artifacts(
        run_dir, ("best", "snapshots"), steps=[512, 1024]
    )
    assert problems == []
    assert [(a.kind, a.step) for a in artifacts] == [
        ("best", best_step),
        ("snapshot", 512),
        ("snapshot", 1024),
    ]
    protocol = _legacy_protocol()
    [path] = harness.rescore(
        [run_dir], protocol, which=("best", "checkpoints"), steps=(1024,),
        blocks=("standard",), out_dir=tmp_path / "out",
    )
    assert [(r["artifact"], r["step"]) for r in harness.read_scores(path)] == [
        ("best", best_step),
        ("checkpoint", 1024),
    ]
    with pytest.raises(ValueError, match=r"no checkpoints artifact at step\(s\) \[300\]"):
        harness.rescore(
            [run_dir], protocol, which=("checkpoints",), steps=(1024, 300),
            out_dir=tmp_path / "refused",
        )
    assert not (tmp_path / "refused").exists()
    with pytest.raises(ValueError, match="steps select snapshots or checkpoints"):
        harness.run_artifacts(run_dir, ("best",), steps=(512,))
    assert main(
        ["--protocol", INLOOP, "--which", "snapshots", "--steps", "256,1024", str(run_dir)]
    ) == 0
    capsys.readouterr()
    rows = harness.read_scores(run_dir / "scores" / "inloop.jsonl")
    assert [r["step"] for r in rows] == [256, 1024]
    with pytest.raises(SystemExit):
        main(["--protocol", INLOOP, "--steps", "x", str(run_dir)])
    assert "--steps takes" in capsys.readouterr().err


def test_rescore_refuses_before_scoring_anything(tmp_path, tiny_runs):
    run_dir = _legacy_run(tmp_path, tiny_runs["SAC"])
    protocol = _legacy_protocol()
    # A best model the meta does not bind (a save split between renames).
    (run_dir / "model" / "best_vec_normalize.pkl").write_bytes(b"other")
    # A checkpoint without its normalizer, in a run that normalized.
    (run_dir / "checkpoints" / "paddle_tennis_sac_vecnormalize_512_steps.pkl").unlink()
    with pytest.raises(ValueError) as refused:
        harness.rescore([run_dir], protocol)
    message = str(refused.value)
    assert "best_vec_normalize.pkl (sha256 differs)" in message
    assert "paddle_tennis_sac_512_steps.zip has no normalizer" in message
    assert not (run_dir / "scores").exists()
    # A tampered snapshot is refused the same way.
    snapshot_run = tmp_path / "snap"
    shutil.copytree(tiny_runs["PPO"], snapshot_run)
    (snapshot_run / "snapshots" / "snapshot_512_steps.zip").write_bytes(b"torn")
    with pytest.raises(ValueError, match="snapshot_512_steps.zip \\(sha256 differs\\)"):
        harness.rescore([snapshot_run], INLOOP, which=("snapshots",))
    with pytest.raises(ValueError, match="must hold 'standard'"):
        harness.rescore([tiny_runs["PPO"]], protocol, blocks=("confirm",))
    with pytest.raises(ValueError, match="only blocks of protocol"):
        harness.rescore(
            [tiny_runs["PPO"]],
            protocol.derive("unconfirmed@v1", confirm=False),
            blocks=("standard", "confirm"),
        )
    with pytest.raises(ValueError, match="no best/snapshots/checkpoints"):
        empty = tmp_path / "empty"
        empty.mkdir()
        shutil.copyfile(run_dir / "config.json", empty / "config.json")
        harness.rescore([empty], protocol)


def test_evaluate_refuses_what_it_cannot_score_faithfully(tiny_runs, tmp_path):
    run_dir = tiny_runs["SAC"]
    model = run_dir / "snapshots" / "snapshot_256_steps.zip"
    protocol = protocol_for_run(run_dir)
    with pytest.raises(ValueError, match="normalize_obs=True"):
        harness.evaluate(model, None, protocol)
    # Verifier r3: outside its run, nothing says the model trained on
    # normalized observations, so no normalizer is refused unless the
    # caller vouches for raw observations.
    outside = tmp_path / "outside" / "snapshot_256_steps.zip"
    outside.parent.mkdir()
    shutil.copyfile(model, outside)
    with pytest.raises(ValueError, match="outside any run directory"):
        harness.evaluate(outside, None, protocol, algo="SAC", seed_start=5)
    with pytest.raises(ValueError, match="drop one or the other"):
        harness.evaluate(
            outside,
            run_dir / "snapshots" / "snapshot_vecnormalize_256_steps.pkl",
            protocol,
            algo="SAC",
            seed_start=5,
            raw_observations=True,
        )
    with pytest.raises(ValueError, match="normalize_obs=True"):
        harness.evaluate(model, None, protocol, raw_observations=True)
    with pytest.raises(ValueError, match="not this protocol's"):
        harness.evaluate(
            model, run_dir / "snapshots" / "snapshot_vecnormalize_256_steps.pkl",
            protocol, device="cuda",
        )
    with pytest.raises(ValueError, match="block"):
        harness.evaluate(
            model, run_dir / "snapshots" / "snapshot_vecnormalize_256_steps.pkl",
            protocol, block="held_out",
        )


def test_a_run_recording_the_wrong_algorithm_is_refused_before_scoring(
    tmp_path, tiny_runs
):
    """Verifier r3: a config.json naming PPO over SAC zips failed inside
    SB3 with a TypeError neither the CLI nor the notebook caught. The
    family check now runs for a recorded algorithm too, and the harness
    runs it on every artifact before scoring any."""
    from courtside_dynamics.training.algos import load_run_model

    run_dir = tmp_path / "wrongalgo"
    shutil.copytree(tiny_runs["SAC"], run_dir)
    shutil.rmtree(run_dir / "scores", ignore_errors=True)
    config = json.loads((run_dir / "config.json").read_text())
    config["train_config"]["algo"] = "PPO"
    (run_dir / "config.json").write_text(json.dumps(config))
    # Model a producer recording the wrong algorithm, not post-save tampering.
    records.write_sync_manifest(run_dir, run_id=harness.run_id_of(run_dir))
    artifacts, problems = harness.run_artifacts(run_dir, ("best", "snapshots"))
    assert artifacts == []
    assert len(problems) == 5
    assert problems[0] == (
        "wrongalgo: model/best_model.zip holds a "
        "stable_baselines3.sac.policies.SACPolicy, a SAC-family policy, so it "
        "cannot load as PPO (family PPO); its run's config.json records the "
        "wrong algorithm"
    )
    with pytest.raises(ValueError, match="refused before scoring anything"):
        harness.rescore([run_dir], _legacy_protocol())
    assert not (run_dir / "scores").exists()
    with pytest.raises(ValueError, match="records the wrong algorithm"):
        load_run_model(run_dir / "model" / "best_model.zip", device="cpu")


def test_snapshot_files_the_index_does_not_bind_are_named(tmp_path, tiny_runs):
    """Verifier r3: a snapshot interrupted between its renames left
    complete files the index did not list (and, at the first snapshot,
    no index): the record counted only the indexed ones and the harness
    ignored the orphans, or refused the whole run as unreadable. Both
    now name them."""
    run_dir = tmp_path / "run"
    shutil.copytree(tiny_runs["SAC"], run_dir)
    directory = run_dir / "snapshots"
    for suffix in ("_2048_steps.zip", "_vecnormalize_2048_steps.pkl"):
        source = directory / f"snapshot{suffix.replace('2048', '1024')}"
        shutil.copyfile(source, directory / f"snapshot{suffix}")
    summary = snapshots.snapshot_summary(run_dir)
    assert summary is not None
    assert summary["unindexed"] == [
        "snapshot_2048_steps.zip",
        "snapshot_vecnormalize_2048_steps.pkl",
    ]
    assert records.record_warnings({"snapshots": summary}) == [
        "2 snapshot file(s) that snapshots/index.json does not bind (a "
        "snapshot interrupted between its renames; never scored): "
        "snapshot_2048_steps.zip, snapshot_vecnormalize_2048_steps.pkl"
    ]
    artifacts, problems = harness.run_artifacts(run_dir, ("snapshots",))
    assert len(artifacts) == 4
    assert problems == [
        f"run: snapshots/{name} is not in index.json (a snapshot interrupted "
        f"between its renames): not bound, so not scored; pass steps the "
        f"index binds, or rescore without snapshots"
        for name in summary["unindexed"]
    ]
    # Steps the index binds score without them.
    artifacts, problems = harness.run_artifacts(run_dir, ("snapshots",), steps=[512])
    assert ([a.step for a in artifacts], problems) == ([512], [])
    # No index at all: every file is unbound.
    (directory / "index.json").unlink()
    summary = snapshots.snapshot_summary(run_dir)
    assert summary is not None
    assert summary["problem"].startswith("no snapshots/index.json, though snapshots/ holds 10")
    assert len(summary["unindexed"]) == 10
    artifacts, problems = harness.run_artifacts(run_dir, ("best", "snapshots"))
    assert [a.kind for a in artifacts] == ["best"]
    assert problems == [
        "run: snapshots/ holds 10 file(s) but no index.json (the first "
        "snapshot was interrupted between its renames): none is bound, so "
        "none is scored; rescore without snapshots"
    ]
    # Emptying a sealed directory loses the index promised by the producer.
    for path in directory.iterdir():
        path.unlink()
    assert snapshots.snapshot_summary(run_dir) is None
    assert harness.run_artifacts(run_dir, ("best", "snapshots"))[1] == [
        "run: missing or changed sealed snapshots/index.json"
    ]
    # A run sealed without a snapshot series is valid.
    record = records.read_json_object(run_dir / "run_record.json")
    record["snapshots"] = None
    records.write_run_record(run_dir, record)
    records.write_sync_manifest(run_dir, run_id=record["run_id"])
    assert harness.run_artifacts(run_dir, ("best", "snapshots"))[1] == []


def test_rescore_cli(tiny_runs, capsys, tmp_path):
    from courtside_dynamics.experiments.rescore import main

    run_dir = tmp_path / "run"
    shutil.copytree(tiny_runs["SAC"], run_dir)
    shutil.rmtree(run_dir / "scores", ignore_errors=True)
    assert main(["--protocol", INLOOP, "--which", "snapshots", str(run_dir)]) == 0
    out = capsys.readouterr().out
    assert "select() over the snapshots: step" in out
    assert "in-loop best_model: step" in out
    assert (run_dir / "scores" / "inloop.jsonl").is_file()
    assert main([
        "--protocol", INLOOP, "--which", "snapshots", "--steps", "256",
        "--out", str(tmp_path), str(run_dir),
    ]) == 0
    out = capsys.readouterr().out
    assert "Preview only (filtered steps): step 256" in out
    assert "select() over" not in out and "in-loop best_model" not in out
    assert main(["--protocol", "no-such@v1", str(run_dir)]) == 2
    assert "unknown evaluation protocol" in capsys.readouterr().err


def test_cli_isolates_incomplete_runs_and_publishes_successes_together(
    tiny_runs, capsys, tmp_path
):
    from courtside_dynamics.experiments.rescore import main

    out = tmp_path / "combined"
    args = [
        "--protocol", INLOOP, "--out", str(out),
        "--which", "snapshots", "--steps", "256", "--blocks", "standard",
    ]
    missing = str(tmp_path / "incomplete")
    first, second = (str(tiny_runs[algo]) for algo in ("SAC", "PPO"))
    # A duplicate ID must never put two candidates for one step in the file.
    assert main([*args, first, missing, second, first]) == 2
    captured = capsys.readouterr()
    assert missing in captured.err and "duplicate run_id" in captured.err
    assert "No selection without the confirmation block" in captured.out
    assert "select() over" not in captured.out
    result = out / "scores/inloop.jsonl"
    rows = harness.read_scores(result)
    assert [row["run_id"] for row in rows] == [
        harness.run_id_of(first), harness.run_id_of(second)
    ]
    assert [row["algo"] for row in rows] == ["SAC", "PPO"]
    before = result.read_bytes()
    assert main([*args, missing]) == 2
    assert result.read_bytes() == before


def test_cli_rechecks_the_output_before_combining_runs(
    tiny_runs, monkeypatch, capsys, tmp_path
):
    from courtside_dynamics.experiments import rescore

    def change_first_identity(roots, *args, **kwargs):
        [path] = harness.rescore(roots, *args, **kwargs)
        if roots[0] == tiny_runs["SAC"]:
            [row] = harness.read_scores(path)
            harness._write_rows(path, [{**row, "run_id": "another-run"}])
        return [path]

    monkeypatch.setattr(rescore, "rescore", change_first_identity)
    assert rescore.main([
        "--protocol", INLOOP, "--out", str(tmp_path),
        "--which", "best", str(tiny_runs["SAC"]), str(tiny_runs["PPO"]),
    ]) == 2
    assert "run_id" in capsys.readouterr().err
    [row] = harness.read_scores(tmp_path / "scores/inloop.jsonl")
    assert row["run_id"] == harness.run_id_of(tiny_runs["PPO"])


def test_a_failed_snapshot_is_a_gap_the_rescore_names(tiny_runs, capsys, tmp_path):
    """Phase-4 verifier r2 (minor): a snapshot listed in the index's
    failures (a disk error during training) vanished from the series
    without a word, and the CLI compared select() over the gapped series
    with the in-loop pick, which evaluated that step."""
    from courtside_dynamics.experiments.rescore import main

    run_dir = tmp_path / "run"
    shutil.copytree(tiny_runs["SAC"], run_dir)
    shutil.rmtree(run_dir / "scores", ignore_errors=True)
    index_path = run_dir / "snapshots" / "index.json"
    index = json.loads(index_path.read_text())
    [failed] = [entry for entry in index["snapshots"] if entry["timestep"] == 512]
    index["snapshots"].remove(failed)
    index["failures"] = [{"timestep": 512, "error": "OSError: No space left on device"}]
    index_path.write_text(json.dumps(index, indent=2))
    for entry in (failed["model"], failed["normalizer"]):
        (run_dir / "snapshots" / entry["path"]).unlink()
    # Reproduce the record and seal a failed write would have produced.
    record = records.read_json_object(run_dir / "run_record.json")
    record["snapshots"] = snapshots.snapshot_summary(run_dir)
    records.write_run_record(run_dir, record)
    records.write_sync_manifest(run_dir, run_id=record["run_id"])
    gap = (
        "run: the snapshot at 512 steps failed during training (OSError: No "
        "space left on device); the snapshot series has a gap there that the "
        "in-loop evaluation does not"
    )
    assert harness.snapshot_gaps(run_dir) == [gap]
    assert main(["--protocol", INLOOP, "--which", "snapshots", str(run_dir)]) == 0
    out = capsys.readouterr().out
    assert f"  note: {gap}\n" in out
    assert out.index(gap) < out.index("Preview only (snapshot gaps)")
    assert "select() over" not in out and "in-loop best_model" not in out
    # No snapshots, no gaps; an index unreadable now says so.
    assert harness.snapshot_gaps(tiny_runs["SAC"]) == []
    assert harness.snapshot_gaps(tmp_path / "absent") == []
    index_path.write_text("{not json")
    [note] = harness.snapshot_gaps(run_dir)
    assert note.startswith("run: snapshots/index.json is unreadable")
    assert note.endswith("so its gaps are unknown")


# -- protocols ------------------------------------------------------------------


@pytest.mark.parametrize(
    "old", ["paddle-npoint@v2", "paddle-npoint@v3", "paddle-npoint@v4"]
)
def test_paddle_retires_old_protocols_instead_of_changing_their_measurement(old):
    with pytest.raises(KeyError, match="unknown evaluation protocol"):
        get_protocol(old)


def test_paddle_legacy_permission_does_not_override_missing_task_versions(tiny_runs, tmp_path):
    run_dir = _legacy_run(tmp_path, tiny_runs["SAC"])
    config = json.loads((run_dir / "config.json").read_text())
    for profile in ("env", "evaluation_env"):
        config[profile].pop("observation_id")
    (run_dir / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="task or observation version mismatch"):
        harness.rescore([run_dir], _legacy_protocol(), which=("best",), allow_legacy=True)
    modern = json.loads((tiny_runs["SAC"] / "config.json").read_text())
    modern["evaluation_env"].pop("observation_id")
    with pytest.raises(ValueError, match="task or observation version mismatch"):
        from_run_config(modern, id="x")


def test_paddle_npoint_v5_is_todays_in_loop_selection_evaluation():
    """The literal protocol equals what train() wires for the recipe."""
    from courtside_dynamics.callbacks.info_dict_eval import CONFIRMATION_SEED_OFFSET
    from courtside_dynamics.training.train import EVAL_SEED_OFFSET

    v5 = get_protocol("paddle-npoint@v5")
    assert RECIPE_PROTOCOLS["PaddleTennis"] == "paddle-npoint@v5"
    identity = {"task_id": "paddle-tennis-ground/3", "observation_id": "paddle-world-spin/2"}
    assert RECIPES["PaddleTennis"].task_identity == identity
    assert v5.canonical().items() >= identity.items()
    for algo in ("SAC", "PPO"):
        cfg = build_train_config("PaddleTennis", algo=algo, log_dir="x", seed=0)
        derived = from_train_config(cfg, id="derived")
        assert derived.fingerprint == v5.fingerprint, algo
    assert v5.n_episodes == 30 and v5.paired and v5.confirm
    assert v5.seed_start is None  # the run's own block
    assert v5.confirm_seed_offset == CONFIRMATION_SEED_OFFSET
    assert v5.run_seed_offset == EVAL_SEED_OFFSET
    assert [dict(option) for option in v5.reset_options or ()] == [
        {"serve_side": "a"},
        {"serve_side": "b"},
    ]
    assert v5.selection_rule().min_deltas == (1 / 60, 1 / 60, 0.25)
    assert v5.env_kwargs["drill_fraction"] == 0.0
    assert v5.device == "cpu"
    # Training keeps the aids; only the evaluation env strips them.
    recipe = RECIPES["PaddleTennis"]
    assert recipe.env_kwargs["contact_shaping"] == 0.25
    assert recipe.env_kwargs["reach_shaping"] == 0.25
    for name in ("contact_shaping", "reach_shaping", "hold_shaping"):
        assert recipe.eval_env_overrides[name] == 0.0


#: The two v5 variants have independently pinned fingerprints.
_SHAPED_FINGERPRINT = "643efc74dc7f00e458e6b43c207ea683541ea331ead223cb344e18eab99bbc79"
_V5_FINGERPRINT = "a1dbb00abbb31fb01c2225a0f2b1a0167c230b4c41e93f648553389f6554f3a7"

#: The escrow channels @v5 zeroes (rew_* info keys).
_SHAPING_CHANNELS = (
    "rew_shaping",
    "rew_shaping_clawback",
    "rew_reach",
    "rew_reach_clawback",
    "rew_hold",
    "rew_hold_clawback",
)


def test_paddle_npoint_v5_is_control_without_the_training_aids():
    control = get_protocol("paddle-shaped@v5")
    v5 = get_protocol("paddle-npoint@v5")
    assert (control.fingerprint, v5.fingerprint) == (_SHAPED_FINGERPRINT, _V5_FINGERPRINT)
    assert {"paddle-shaped@v5", "paddle-npoint@v5"} <= set(registered_protocols())
    # Every field but the env's kwargs is the shaped control's ...
    content_control, content_v5 = control.canonical(), v5.canonical()
    assert content_control.pop("env_kwargs") != content_v5.pop("env_kwargs")
    assert content_control == content_v5
    # ... and the kwargs differ exactly in the shaping scales the shaped control had on.
    changed = {
        key: (control.env_kwargs[key], v5.env_kwargs[key])
        for key in control.env_kwargs
        if control.env_kwargs[key] != v5.env_kwargs[key]
    }
    assert changed == {"contact_shaping": (0.25, 0.0), "reach_shaping": (0.25, 0.0)}
    assert set(control.env_kwargs) == set(v5.env_kwargs)
    assert v5.env_kwargs["hold_shaping"] == 0.0 == control.env_kwargs["hold_shaping"]
    assert dict(protocols.PADDLE_TRAINING_AIDS_OFF) == {
        "contact_shaping": 0.0,
        "reach_shaping": 0.0,
        "hold_shaping": 0.0,
    }
    restored = v5.derive(
        "restored@v1", env_overrides={"contact_shaping": 0.25, "reach_shaping": 0.25}
    )
    assert restored.fingerprint == control.fingerprint


def test_derive_accepts_an_option_the_env_records_only_when_changed():
    """``reach_mode`` is absent from the registered kwargs: a probe can
    still set it, and its default leaves the fingerprint alone."""
    control = get_protocol("paddle-shaped@v5")
    assert "reach_mode" not in control.env_kwargs
    same = control.derive("same@v1", env_overrides={"reach_mode": "bounce"})
    assert same.fingerprint == control.fingerprint
    off = control.derive(
        "off@v1",
        env_overrides={"crossing_shaping": 0.0, "crossing_shaping_radius": 12.0},
    )
    assert off.fingerprint == control.fingerprint
    paid = control.derive("paid@v1", env_overrides={"crossing_shaping": 0.5})
    assert paid.fingerprint != control.fingerprint
    # Its reward term exists only while the option is on, and is reported.
    assert paid.info_keys == (*control.info_keys, "rew_crossing")
    assert paid.derive(
        "back@v1", env_overrides={"crossing_shaping": 0.0}
    ).fingerprint == control.fingerprint
    other = control.derive("other@v1", env_overrides={"reach_mode": "approach"})
    assert other.env_kwargs["reach_mode"] == "approach"
    assert other.fingerprint != control.fingerprint
    # An env without the option still refuses it.
    humanoid = get_protocol(
        next(p for p in protocols.registered_protocols() if p.startswith("humanoid"))
    )
    with pytest.raises(ValueError, match="env takes no"):
        humanoid.derive("x@v1", env_overrides={"reach_mode": "approach"})


def test_eval_protocol_record_names_the_registered_protocol_or_none():
    from courtside_dynamics.envs.paddle_tennis import PaddleTennisEnv

    cfg = build_train_config("PaddleTennis", log_dir="x", seed=0)
    assert protocols.eval_protocol_record(cfg, device="cpu") == {
        "id": "paddle-npoint@v5",
        "fingerprint": _V5_FINGERPRINT,
        "device": "cpu",
    }
    # Another episode count is no registered protocol: the record names
    # the nearest one and what differs.
    cfg.n_eval_episodes = 4
    assert protocols.eval_protocol_record(cfg, device="cpu") == {
        "id": None,
        "fingerprint": from_train_config(cfg, id="x").fingerprint,
        "device": "cpu",
        "nearest": "paddle-npoint@v5",
        "differs": ["n_episodes"],
    }
    cfg.n_eval_episodes = 30
    # An env whose constructor kwargs cannot be read: no record, said so.
    with pytest.warns(UserWarning, match="no evaluation protocol recorded"):
        assert (
            protocols.eval_protocol_record(cfg, env_cls=PaddleTennisEnv, env_kwargs=None)
            is None
        )
    with pytest.raises(ValueError, match="pass its env_cls"):
        from_train_config(cfg, id="x", env_kwargs={"episode_len": 1500})
    cfg.info_dict_eval = False
    assert protocols.eval_protocol_record(cfg) is None


def test_a_cpu_run_without_pinned_numerics_claims_no_cpu_protocol(
    tmp_path, monkeypatch
):
    """Review 2026-11-27 (N2): torch's CPU float32 matmuls follow MKL's
    per-host kernels unless MKL's CNR branch is pinned, so the same
    snapshot scored differently on AVX2 and AVX-512 hosts under one
    fingerprint. A CPU run whose numerics are not pinned records no
    protocol id (nearest @v5, ``cpu_numerics`` the difference), and the
    harness refuses to score a CPU protocol in such a process."""
    from courtside_dynamics import numerics

    cfg = build_train_config("PaddleTennis", log_dir=str(tmp_path), seed=0)
    assert numerics.cpu_numerics_problem() is None  # the package pinned it
    assert protocols.eval_protocol_record(cfg, device="cpu")["id"] == "paddle-npoint@v5"

    monkeypatch.setattr(numerics, "cpu_numerics_problem", lambda: "MKL runs AUTO")
    assert protocols.eval_protocol_record(cfg, device="cpu") == {
        "id": None,
        "fingerprint": _V5_FINGERPRINT,
        "device": "cpu",
        "nearest": "paddle-npoint@v5",
        "differs": ["cpu_numerics"],
    }
    cfg.n_eval_episodes = 4
    assert protocols.eval_protocol_record(cfg, device="cpu")["differs"] == [
        "n_episodes",
        "cpu_numerics",
    ]
    v5 = get_protocol("paddle-npoint@v5")
    assert harness._device_problem(v5, "cpu") == "MKL runs AUTO"
    with pytest.raises(ValueError, match="rescore refused before scoring") as refused:
        harness.rescore([tmp_path], "paddle-npoint@v5")
    assert "MKL runs AUTO" in str(refused.value)
    # A CUDA protocol does not ask for MKL's numerics.
    assert harness._device_problem(v5.derive("cuda", device="cuda"), "cuda") is None


def test_score_rows_record_the_c_library_and_cpu_numerics():
    from courtside_dynamics.training.artifacts import _versions as run_versions

    versions = harness._versions()
    recorded = run_versions()
    assert versions["libc"]
    assert recorded["libc"] == versions["libc"]
    if torch.backends.mkl.is_available():
        assert versions["cpu_numerics"]["pinned"] is True
        assert recorded["mkl_cbwr"] == "COMPATIBLE"
    else:  # nothing to pin (Apple silicon, aarch64)
        assert versions["cpu_numerics"]["blas"] == "other"
        assert recorded["mkl_cbwr"] == "other"


def test_a_run_evaluating_on_cuda_claims_no_cpu_protocol(tmp_path, monkeypatch):
    """Verifier r2 (phase 4, major): the in-loop protocol a run recorded
    left the device out, so an SB3 "auto" run on a Colab GPU recorded
    the CPU-pinned paddle-npoint@v5. The device the model is built on
    (CUDA mocked here) is now part of the recorded protocol: such a run
    records no id, names @v5 as nearest with the device as the one
    difference, rebuilds a CUDA ``inloop`` protocol, and a CPU score of
    it is refused before anything is scored."""
    from courtside_dynamics.training.artifacts import write_run_config
    from courtside_dynamics.training.train import inloop_eval_device

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    cfg = build_train_config("PaddleTennis", log_dir=str(tmp_path), seed=0)
    assert inloop_eval_device(cfg) == "cuda"
    cuda_v5 = get_protocol("paddle-npoint@v5").derive("cuda", device="cuda")
    expected = {
        "id": None,
        "fingerprint": cuda_v5.fingerprint,
        "device": "cuda",
        "nearest": "paddle-npoint@v5",
        "differs": ["device"],
    }
    assert cuda_v5.fingerprint != _V5_FINGERPRINT
    assert protocols.eval_protocol_record(cfg) == expected
    write_run_config(cfg, str(tmp_path))
    config = json.loads((tmp_path / "config.json").read_text())
    assert config["comparability_key"]["eval_protocol"] == expected
    rebuilt = protocol_for_run(tmp_path)
    assert (rebuilt.device, rebuilt.fingerprint) == ("cuda", cuda_v5.fingerprint)
    with pytest.raises(ValueError, match="rescore refused before scoring") as refused:
        harness.rescore([tmp_path], INLOOP)
    assert "in-loop evaluation ran on 'cuda'" in str(refused.value)
    # Under the registered protocol on CPU the device is no problem
    # (the empty run is refused for having nothing to score).
    with pytest.raises(ValueError) as cpu:
        harness.rescore([tmp_path], "paddle-npoint@v5")
    assert "not this protocol's" not in str(cpu.value)
    assert "no best/snapshots/checkpoints artifact" in str(cpu.value)
    # A run that asks for the CPU keeps @v5 on a GPU runtime.
    cfg.model_kwargs = {**cfg.model_kwargs, "device": "cpu"}
    assert protocols.eval_protocol_record(cfg)["id"] == "paddle-npoint@v5"


def test_a_runs_recorded_device_rebuilds_its_protocol(tmp_path):
    """An older config.json (no device in its eval_protocol) rebuilds
    on the model's recorded device: an August Colab run's in-loop
    evaluation ran on CUDA, so a CPU score is not its in-loop one."""
    from courtside_dynamics.training.artifacts import write_run_config

    cfg = build_train_config("PaddleTennis", log_dir=str(tmp_path), seed=0)
    write_run_config(cfg, str(tmp_path))
    config = json.loads((tmp_path / "config.json").read_text())
    assert protocols.recorded_eval_device(config) == "cpu"
    del config["comparability_key"]["eval_protocol"]["device"]
    config["resolved_model"] = {"device": "cuda:0"}
    assert protocols.recorded_eval_device(config) == "cuda"
    assert from_run_config(config, id="x").device == "cuda"
    del config["resolved_model"]
    config["comparability_key"]["eval_protocol"] = None
    assert protocols.recorded_eval_device(config) == "cpu"
    assert protocols.device_type("CUDA:1") == "cuda"
    with pytest.raises(ValueError, match="non-empty"):
        protocols.device_type(" ")


def test_a_model_built_off_the_recorded_device_is_refused():
    from types import SimpleNamespace

    from courtside_dynamics.training.train import _check_inloop_eval_device

    _check_inloop_eval_device(
        SimpleNamespace(device=torch.device("cpu")), "cpu"  # type: ignore[arg-type]
    )
    with pytest.raises(RuntimeError, match="never evaluated under"):
        _check_inloop_eval_device(
            SimpleNamespace(device=torch.device("cuda")), "cpu"  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("recipe", sorted(protocols.GATED_RECIPES))
def test_a_gated_recipe_records_no_protocol(recipe):
    """Verifier r3: the gate rescales its evaluator's env per stage, so
    the as-constructed eval env was never a gated run's selection
    evaluation (WallBallGoalRally and WallBallDepthCurriculum shared a
    fingerprint while their stage-0 evaluations differed)."""
    cfg = build_train_config(recipe, log_dir="x", seed=0)
    assert protocols.eval_protocol_record(cfg) == {
        "id": None,
        "fingerprint": None,
        "reason": "performance_gate",
    }
    with pytest.raises(protocols.GatedEvaluationError, match="performance gate"):
        from_train_config(cfg, id="x")


def _same_value(left: Any, right: Any) -> bool:
    if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
        return bool(np.array_equal(left, right))
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _same_value(left[key], right[key]) for key in left
        )
    return bool(left == right)


@pytest.mark.parametrize(("policy", "seed", "side"), [
    ("oracle", 6500, "a"), ("oracle", 6501, "b"), ("random", 6502, "a"),
])
def test_paddle_tennis_observations_carry_no_escrow_state(policy, seed, side):
    """@v5's premise. The observation is physical state, the rules'
    snapshot, the clock and the contact latches: no escrow balance, no
    hold window. So with the escrows on (the shaped control's eval env) and off
    (@v5's), the same seeds and actions give bit-identical observations,
    endings and non-reward info at every step while an escrow is
    pending, and the reward differs by exactly the escrow channels."""
    from courtside_dynamics.digests import scripted_policy
    from courtside_dynamics.training.artifacts import env_observation_names

    control = get_protocol("paddle-shaped@v5")
    v5 = get_protocol("paddle-npoint@v5")
    shaped, bare = control.make_env(), v5.make_env()
    names = env_observation_names(shaped)
    assert names == env_observation_names(bare)
    assert names is not None and len(names) == shaped.observation_space.shape[0]
    for fragment in ("shaping", "escrow", "reach", "hold", "clawback", "rew"):
        assert not any(fragment in name for name in names), fragment
    act_shaped = scripted_policy(policy, shaped, seed)
    act_bare = scripted_policy(policy, bare, seed)
    options = {"serve_side": side}
    obs_shaped, _ = shaped.reset(seed=seed, options=options)
    obs_bare, _ = bare.reset(seed=seed, options=options)
    paid = pending_steps = 0.0
    for _ in range(v5.env_kwargs["episode_len"]):
        assert obs_shaped.tobytes() == obs_bare.tobytes()
        action = np.asarray(act_shaped(obs_shaped))
        assert np.array_equal(action, np.asarray(act_bare(obs_bare)))
        obs_shaped, reward_shaped, term_shaped, trunc_shaped, info_shaped = shaped.step(action)
        obs_bare, reward_bare, term_bare, trunc_bare, info_bare = bare.step(action)
        assert (term_shaped, trunc_shaped) == (term_bare, trunc_bare)
        escrow = sum(info_shaped[key] for key in _SHAPING_CHANNELS)
        assert all(info_bare[key] == 0.0 for key in _SHAPING_CHANNELS)
        assert reward_shaped - reward_bare == pytest.approx(escrow, abs=1e-12)
        assert info_bare.keys() == info_shaped.keys()
        for key in info_shaped:
            if key not in _SHAPING_CHANNELS:
                assert _same_value(info_shaped[key], info_bare[key]), key
        paid += abs(escrow)
        pending_steps += shaped._pending_shaping > 0 or shaped._pending_reach > 0
        if term_shaped or trunc_shaped:
            break
    assert obs_shaped.tobytes() == obs_bare.tobytes()
    if policy == "oracle":
        # Not vacuous: the oracle collects shaping and holds an escrow
        # balance the observation never shows.
        assert paid > 0.5 and pending_steps > 50


#: The metrics the escrow channels feed: everything else must agree.
def _reward_metrics(metrics: dict[str, float]) -> set[str]:
    return {"episode_reward_mean"} | {
        key for key in metrics if key.startswith(("rew_shaping", "rew_reach", "rew_hold"))
    }


def _assert_control_v5_agree(control_metrics: dict[str, float], v5_metrics: dict[str, float]) -> float:
    """Every non-reward metric equal bit for bit; the reward apart by the
    escrows. Returns the escrow the batch collected under the shaped control."""
    assert control_metrics.keys() == v5_metrics.keys()
    reward_keys = _reward_metrics(control_metrics)
    for key in control_metrics.keys() - reward_keys:
        assert control_metrics[key] == v5_metrics[key], key
    for key in RECIPE_SELECTION_KEYS[:2]:
        assert control_metrics[key] == v5_metrics[key], key
    escrow = sum(
        control_metrics.get(f"{channel}_ep_sum_mean", 0.0) for channel in _SHAPING_CHANNELS
    )
    for channel in _SHAPING_CHANNELS:
        assert v5_metrics.get(f"{channel}_ep_sum_mean", 0.0) == 0.0
    # The VecEnv stores each step's reward as float32, so the shaped control sum
    # carries that rounding; the task reward itself is identical.
    assert control_metrics["episode_reward_mean"] - v5_metrics[
        "episode_reward_mean"
    ] == pytest.approx(escrow, abs=1e-5)
    for channel in ("rew_return", "rew_fault", "rew_unsafe"):
        key = f"{channel}_ep_sum_mean"
        assert control_metrics[key] == v5_metrics[key], key
    return escrow


#: The PaddleTennis selection keys, in order (headline, success, reward).
RECIPE_SELECTION_KEYS = (
    "episode_rally_returns_a_ep_mean",
    "success_rate",
    "episode_reward_mean",
)


def test_control_and_v5_differ_only_in_the_shaping_reward(tiny_runs, tmp_path):
    """Design L3's gate: for the same policy, the k>=2 headline and the
    other non-reward selection key (indeed every non-reward metric) are
    identical under the shaped control and @v5, on both blocks, while
    episode_reward_mean differs exactly by the shaping collected. The
    scripted oracle (which converts k>=2 and collects shaping) on full
    1,500-step episodes, and the tiny trained run's snapshots and best
    model on the 300-step episodes it trained on. Two episodes a block."""
    from courtside_dynamics.experiments.probe import score_scripted

    control = get_protocol("paddle-shaped@v5").derive("control-gate@v1", n_episodes=2)
    v5 = get_protocol("paddle-npoint@v5").derive("v5-gate@v1", n_episodes=2)
    assert control.selection_rule() == v5.selection_rule()
    assert v5.selection_rule().keys == RECIPE_SELECTION_KEYS
    for block in harness.BLOCKS:
        oracle_control = score_scripted("oracle", control, seed_start=6500, block=block)
        oracle_v5 = score_scripted("oracle", v5, seed_start=6500, block=block)
        escrow = _assert_control_v5_agree(oracle_control, oracle_v5)
        # The oracle converts k>=2 and receives shaping in the control.
        assert oracle_control["episode_rally_returns_a_ep_mean"] > 0.0
        assert escrow > 1.0
    run_dir = tiny_runs["SAC"]
    rows: dict[str, list[dict[str, Any]]] = {}
    short = {"episode_len": _EPISODE_LEN}
    short_control = control.derive("control-gate-short@v1", env_overrides=short)
    short_v5 = v5.derive("v5-gate-short@v1", env_overrides=short)
    for protocol in (short_control, short_v5):
        [path] = harness.rescore(
            [run_dir], protocol, which=("best", "snapshots"), out_dir=tmp_path / protocol.id
        )
        rows[protocol.id] = harness.read_scores(path)
    rows_control, rows_v5 = rows[short_control.id], rows[short_v5.id]
    assert [(r["artifact"], r["step"]) for r in rows_control] == [
        (r["artifact"], r["step"]) for r in rows_v5
    ]
    assert len(rows_control) == 5  # the best model and four snapshots
    for row_control, row_v5 in zip(rows_control, rows_v5, strict=True):
        assert row_control["seed_start"] == row_v5["seed_start"] == 1_000_000
        _assert_control_v5_agree(row_control["metrics"], row_v5["metrics"])
        _assert_control_v5_agree(row_control["confirm_metrics"], row_v5["confirm_metrics"])
    # The rule's first two keys never move, so select() can differ only
    # through the reward tie-break: the era boundary, and nothing else.
    snapshots_control = [r for r in rows_control if r["artifact"] == "snapshot"]
    snapshots_v5 = [r for r in rows_v5 if r["artifact"] == "snapshot"]
    for chosen in (select(snapshots_control, short_control), select(snapshots_v5, short_v5)):
        assert chosen.step in {r["step"] for r in snapshots_control}


def test_every_registered_protocol_is_its_recipes_in_loop_evaluation():
    # Every recipe is registered or gated (a staged evaluation, which no
    # protocol is), never both.
    assert set(RECIPE_PROTOCOLS) == set(RECIPES) - protocols.GATED_RECIPES
    assert protocols.GATED_RECIPES <= set(RECIPES)
    for recipe in RECIPES:
        cfg = build_train_config(recipe, log_dir="x", seed=0)
        assert bool(cfg.performance_gate) == (recipe in protocols.GATED_RECIPES), recipe
    # Every recipe's in-loop protocol, plus the shaped PaddleTennis control.
    assert set(registered_protocols()) == {
        *RECIPE_PROTOCOLS.values(),
        "paddle-shaped@v5",
    }
    for recipe, protocol_id in RECIPE_PROTOCOLS.items():
        assert protocols.PROTOCOL_ID.match(protocol_id), protocol_id
        protocol = get_protocol(protocol_id)
        cfg = build_train_config(recipe, log_dir="x", seed=0)
        assert from_train_config(cfg, id="x").fingerprint == protocol.fingerprint, recipe
        assert protocol.recipe == recipe
        assert get_protocol(protocol_id) is protocol  # cached


def test_a_recipe_change_refuses_its_pinned_protocol(monkeypatch):
    monkeypatch.setattr(protocols, "_CACHE", {})
    monkeypatch.setitem(
        protocols._PINNED_FINGERPRINTS, "ball-balance-inloop@v2", "0" * 64
    )
    with pytest.raises(ValueError, match="never re-pin"):
        get_protocol("ball-balance-inloop@v2")
    with pytest.raises(KeyError, match="paddle-shaped@v5"):
        get_protocol("paddle-npoint@v9")


def test_the_fingerprint_is_the_content():
    control = get_protocol("paddle-shaped@v5")
    renamed = control.derive("another@v1", description="same content")
    assert renamed.fingerprint == control.fingerprint
    for changes in (
        {"n_episodes": 31},
        {"seed_start": 5},
        {"confirm": False},
        {"min_deltas": (0.0, 1 / 60, 0.25)},
        {"device": "cuda"},
        {"reset_options": ({"serve_side": "b"}, {"serve_side": "a"})},
        {"info_keys": control.info_keys[:-1]},
    ):
        assert control.derive("x@v1", **changes).fingerprint != control.fingerprint, changes
    assert (
        control.derive("x@v1", env_overrides={"reach_shaping": 0.0}).fingerprint
        != control.fingerprint
    )
    with pytest.raises(ValueError, match="takes no"):
        control.derive("x@v1", env_overrides={"no_such_kwarg": 1})
    with pytest.raises(ValueError, match="paired"):
        control.derive("x@v1", paired=False)
    with pytest.raises(TypeError):
        control.env_kwargs["episode_len"] = 1  # type: ignore[index]


@pytest.mark.parametrize("recipe", ["PaddleTennis", "WallBallVolley", "BallBalance"])
def test_a_runs_config_json_rebuilds_its_in_loop_protocol(tmp_path, recipe):
    from courtside_dynamics.training.artifacts import write_run_config

    cfg = build_train_config(recipe, log_dir=str(tmp_path), seed=3)
    write_run_config(cfg, str(tmp_path))
    config = json.loads((tmp_path / "config.json").read_text())
    rebuilt = from_run_config(config, id="from-json")
    assert rebuilt.fingerprint == from_train_config(cfg, id="x").fingerprint
    assert rebuilt.fingerprint == get_protocol(RECIPE_PROTOCOLS[recipe]).fingerprint


def test_a_record_holding_object_reprs_cannot_rebuild_its_env(tmp_path):
    from courtside_dynamics.training.artifacts import write_run_config

    cfg = build_train_config(
        "HumanoidTennisStage1AnchoredReturn", log_dir=str(tmp_path), seed=0
    )
    write_run_config(cfg, str(tmp_path))
    config = json.loads((tmp_path / "config.json").read_text())
    with pytest.raises(ValueError, match="object's repr"):
        from_run_config(config, id="x")


def _seed_config(**settings):
    cfg = TrainConfig(env_fn=lambda: None, headline_key="score", **settings)
    return {"seed_plan": asdict(resolve_seed_plan(cfg))}


def test_seed_blocks_resolve_from_the_run_or_refuse():
    paired = get_protocol("paddle-shaped@v5")
    unpaired = get_protocol("ball-balance-inloop@v2")
    assert not unpaired.paired
    explicit = resolve_seed_block(paired, seed_start=6500)
    assert (explicit.start, explicit.source) == (6500, "explicit")
    assert explicit.for_block(paired, "confirm") == 106_500
    assert resolve_seed_block(paired.derive("x@v1", seed_start=7)).source == "protocol"
    recorded = _seed_config(seed=4, eval_seed=77, n_envs=8)
    recorded["train_config"] = {"seed": 8, "eval_seed": 42, "n_envs": 1}
    # Both replay paths use the recorded allocation, never requested values.
    block = resolve_seed_block(paired, run_config=recorded)
    assert (block.start, block.source) == (77, "run_paired_block")
    block = resolve_seed_block(unpaired, run_config=recorded)
    assert (block.start, block.source) == (13, "run_info_eval_env")
    # A paired protocol applied to an unpaired run defines a fresh measurement.
    unpaired_run = _seed_config(seed=4)
    block = resolve_seed_block(paired, run_config=unpaired_run)
    assert (block.start, block.source) == (1_000_004, "run_seed_offset")
    with pytest.raises(ValueError, match="pass seed_start"):
        resolve_seed_block(unpaired, run_config={"train_config": {"seed": 4, "n_envs": 8}})
    for protocol in (paired, unpaired):
        with pytest.raises(ValueError, match="seed_plan"):
            resolve_seed_block(protocol, run_config={"seed_plan": {}})
        with pytest.raises(ValueError, match="unseeded"):
            resolve_seed_block(protocol, run_config=_seed_config())
        with pytest.raises(ValueError, match="pass seed_start"):
            resolve_seed_block(protocol)
    with pytest.raises(ValueError, match="block must be"):
        explicit.for_block(paired, "held_out")


def test_ledger_checks_resolved_standard_and_confirmation_ranges():
    registered = get_protocol("paddle-npoint@v5")
    with pytest.raises(ValueError, match="confirmation seed ranges overlap"):
        registered.derive("overlap@v1", n_episodes=3, confirm_seed_offset=2)
    registered.derive("adjacent@v1", n_episodes=3, confirm_seed_offset=3)
    paired = get_protocol("paddle-npoint@v5").derive(
        "offset@v1", n_episodes=2, run_seed_offset=2000, confirm_seed_offset=1000
    )
    # All inputs below are dummy metadata. No environment is constructed.
    for config in (_seed_config(seed=999), _seed_config(eval_seed=2999, n_eval_episodes=1)):
        with pytest.raises(ValueError, match="3000-3099"):
            resolve_seed_block(paired, run_config=config)
    with pytest.raises(ValueError, match="3000-3099"):
        resolve_seed_block(paired.derive("fixed@v1", seed_start=2999))
    # The standard block is free. The last confirmation seed is held.
    assert resolve_seed_block(paired, seed_start=1999).start == 1999
    with pytest.raises(ValueError, match="3000-3099"):
        resolve_seed_block(paired, seed_start=1999, blocks=harness.BLOCKS)
    unpaired = get_protocol("ball-balance-inloop@v2")
    tampered = _seed_config(seed=4)
    tampered["seed_plan"]["info_workers"] = [4100]
    with pytest.raises(ValueError, match="4100-4199"):
        resolve_seed_block(unpaired, run_config=tampered)


def test_protocol_rebuild_requires_the_recorded_allocation(tmp_path):
    from courtside_dynamics.training.artifacts import write_run_config

    cfg = build_train_config("PaddleTennis", log_dir=str(tmp_path), seed=0)
    write_run_config(cfg, str(tmp_path))
    config = json.loads((tmp_path / "config.json").read_text())
    plan = config.pop("seed_plan")
    with pytest.raises(ValueError, match="seed_plan"):
        from_run_config(config, id="x")
    config["seed_plan"] = plan
    plan["info_episodes"] += 1
    with pytest.raises(ValueError, match="episode count"):
        from_run_config(config, id="x")
    plan["info_episodes"] -= 1
    plan["streams"]["eval_info_confirmation"] += 1
    with pytest.raises(ValueError, match="confirmation offset"):
        from_run_config(config, id="x")
    del plan["streams"]["eval_info_confirmation"]
    with pytest.raises(ValueError, match="confirmation differs"):
        from_run_config(config, id="x")


def test_probe_and_rescore_refuse_before_any_rollout(monkeypatch, tmp_path, capsys):
    from stable_baselines3.common import env_util

    from courtside_dynamics.experiments import probe, rescore

    def fail(*args, **kwargs):
        pytest.fail("the ledger check must run before any environment or model loads")

    monkeypatch.setattr(env_util, "make_vec_env", fail)
    monkeypatch.setattr(harness, "_make_base_eval_env", fail)
    monkeypatch.setattr(harness, "score_model", fail)
    assert probe.main([
        "--recipe", "PaddleTennis", "--protocol", "paddle-npoint@v5",
        "--policy", "zero", "--seed-start", "4100", "--episodes", "1",
    ]) == 2
    assert "4100-4199" in capsys.readouterr().err
    (tmp_path / "config.json").write_text("{}")
    assert rescore.main([
        "--protocol", "paddle-npoint@v5", "--seed-start", "2999",
        "--n-envs", "2", str(tmp_path),
    ]) == 2
    assert "3000-3099" in capsys.readouterr().err
    assert not (tmp_path / "scores").exists()


def test_an_unpaired_protocol_reproduces_the_first_in_loop_evaluation(tmp_path, capsys):
    """An unpaired run's stream continues across evaluations, so the
    harness (a fresh env per score) reproduces only its first row; the
    protocol's block is the info evaluator's env seed."""
    cfg = build_train_config(
        "BallBalance",
        log_dir=str(tmp_path / "run"),
        seed=0,
        n_envs=2,
        total_timesteps=400,
        eval_freq=200,
        n_eval_episodes=8,
        checkpoint_freq=0,
        video_freq=0,
        record_video=False,
        snapshot_evals=True,
        env_fn=make_env_fn("BallBalance", env_overrides={"episode_len": 50}),
        eval_env_fn=make_eval_env_fn("BallBalance", env_overrides={"episode_len": 50}),
        model_kwargs={"buffer_size": 1_000, "learning_starts": 50, "batch_size": 32},
    )
    train(cfg)
    run_dir = tmp_path / "run"
    protocol = protocol_for_run(run_dir)
    assert not protocol.paired and not protocol.selection_keys
    assert protocol.n_episodes == 2  # the reporting stream's quarter
    first = snapshots.read_snapshot_index(run_dir / "snapshots").entries[0]
    metrics = harness.evaluate(
        run_dir / "snapshots" / first.model,
        run_dir / "snapshots" / first.normalizer,
        protocol,
    )
    row = _eval_info_rows(run_dir)[first.timestep]
    # A replay measures the policy's behavior. The update count belongs
    # to the snapshot that produced the policy.
    assert isinstance(first.n_updates, int) and first.n_updates > 0
    assert row.pop("n_updates") == first.n_updates
    assert metrics == row
    with pytest.raises(ValueError, match="no selection keys"):
        protocol.selection_rule()
    # The rescore CLI says which of its rows can match eval_info.csv.
    from courtside_dynamics.experiments.rescore import main

    assert main(["--protocol", INLOOP, "--which", "snapshots", str(run_dir)]) == 0
    assert "note: the run evaluated unpaired, so only its first" in (
        capsys.readouterr().out
    )


def test_a_gated_run_is_refused_its_in_loop_rescore(tmp_path, capsys):
    """Verifier r3 (blocker): a performance gate writes stage 0 into the
    info evaluator's env at training start (and the next stage at every
    advance) and stamps the stage index into every row, so the protocol
    rebuilt from config.json scored an evaluation the run never ran and
    disagreed with eval_info.csv silently. A gated run records no
    protocol, and its in-loop rescore is refused before anything is
    scored."""
    from courtside_dynamics.experiments.rescore import main

    run_dir = tmp_path / "gated"
    cfg = build_train_config(
        "WallBallBootstrap",
        algo="SAC",
        log_dir=str(run_dir),
        total_timesteps=600,
        seed=4,
        eval_freq=200,
        n_eval_episodes=2,
        n_envs=1,
        checkpoint_freq=0,
        video_freq=0,
        record_video=False,
        snapshot_evals=True,
        model_kwargs={"learning_starts": 50, "buffer_size": 1_000, "batch_size": 32},
    )
    assert cfg.performance_gate
    train(cfg)
    # What no protocol reproduces: the stage, stamped into every row.
    assert all(
        "curriculum_stage_index" in row for row in _eval_info_rows(run_dir).values()
    )
    gated = {"id": None, "fingerprint": None, "reason": "performance_gate"}
    config = json.loads((run_dir / "config.json").read_text())
    assert config["comparability_key"]["eval_protocol"] == gated
    record = json.loads((run_dir / "run_record.json").read_text())
    assert record["task"]["eval_protocol"] == gated
    with pytest.raises(protocols.GatedEvaluationError, match="performance gate"):
        protocol_for_run(run_dir)
    with pytest.raises(protocols.GatedEvaluationError):
        from_run_config(config, id="x")
    with pytest.raises(ValueError, match="refused before scoring anything") as refused:
        harness.rescore([run_dir], INLOOP)
    assert "performance gate" in str(refused.value)
    assert not (run_dir / "scores").exists()
    assert main(["--protocol", INLOOP, str(run_dir)]) == 2
    assert "performance gate" in capsys.readouterr().err


# -- snapshots ------------------------------------------------------------------


def _writer_files(directory: Path) -> list[str]:
    return sorted(path.name for path in directory.iterdir())


def test_snapshot_writer_binds_each_pair_atomically(tmp_path):
    directory = tmp_path / "snapshots"
    writer = snapshots.SnapshotWriter(directory, run_id="run")
    writer.open()

    def save(content: bytes):
        return lambda path: Path(path).write_bytes(content)

    writer.write(100, save_model=save(b"m100"), save_normalizer=save(b"n100"), n_updates=3)
    writer.write(200, save_model=save(b"m200"), n_updates=None)
    assert _writer_files(directory) == [
        "index.json",
        "snapshot_100_steps.zip",
        "snapshot_200_steps.zip",
        "snapshot_vecnormalize_100_steps.pkl",
    ]
    index = snapshots.read_snapshot_index(directory)
    assert [entry.timestep for entry in index.entries] == [100, 200]
    assert index.entries[0].normalizer == "snapshot_vecnormalize_100_steps.pkl"
    assert index.entries[1].normalizer is None
    assert index.entries[0].n_updates == 3
    assert index.entries[0].model_sha256 == records.sha256_file(
        directory / "snapshot_100_steps.zip"
    )
    assert all(snapshots.snapshot_unbound(directory, e) is None for e in index.entries)
    # A failing save leaves the previous index whole and no temporary.
    before = (directory / "index.json").read_bytes()

    def broken(path: str) -> None:
        Path(path).write_bytes(b"partial")
        raise OSError("disk full")

    with pytest.raises(OSError):
        writer.write(300, save_model=broken)
    assert (directory / "index.json").read_bytes() == before
    assert _writer_files(directory) == [
        "index.json",
        "snapshot_100_steps.zip",
        "snapshot_200_steps.zip",
        "snapshot_vecnormalize_100_steps.pkl",
    ]
    writer.note_failure(300, OSError(28, "No space left on device"))
    index = snapshots.read_snapshot_index(directory)
    assert index.failures == ({"timestep": 300, "error": "OSError: No space left on device"},)
    assert snapshots.snapshot_summary(tmp_path) == {
        "index": "snapshots/index.json",
        "count": 2,
        "timesteps": [100, 200],
        "failures": [300],
        "unindexed": [],
    }
    with pytest.raises(ValueError, match="already written"):
        writer.write(100, save_model=save(b"again"))
    # A tampered file no longer binds.
    (directory / "snapshot_200_steps.zip").write_bytes(b"other")
    assert "sha256 differs" in str(snapshots.snapshot_unbound(directory, index.entries[1]))
    # A second writer refuses the directory: its entries are not this run's.
    with pytest.raises(FileExistsError, match="previous attempt"):
        snapshots.SnapshotWriter(directory, run_id="again").open()


def test_snapshot_index_parsing_refuses_malformed_entries(tmp_path):
    directory = tmp_path / "snapshots"
    directory.mkdir()
    assert snapshots.snapshot_summary(tmp_path) is None
    good = {"path": "snapshot_1_steps.zip", "sha256": "a" * 64}
    for entry, match in (
        ({"timestep": -1, "model": good}, "timestep"),
        ({"timestep": 1, "model": {"path": "../x.zip", "sha256": "a" * 64}}, "file name"),
        ({"timestep": 1, "model": {"path": "x.zip"}}, "sha256"),
        ({"timestep": 1, "n_updates": "3", "model": good}, "n_updates"),
    ):
        (directory / "index.json").write_text(
            json.dumps({"schema": snapshots.SNAPSHOT_INDEX_SCHEMA, "snapshots": [entry]})
        )
        with pytest.raises(ValueError, match=match):
            snapshots.read_snapshot_index(directory)
    (directory / "index.json").write_text(json.dumps({"schema": "other/1"}))
    with pytest.raises(ValueError, match="schema"):
        snapshots.read_snapshot_index(directory)
    assert "schema" in snapshots.snapshot_summary(tmp_path)["problem"]


def _ball_balance_config(log_dir: Path, **overrides: Any) -> TrainConfig:
    return build_train_config(
        "BallBalance",
        log_dir=str(log_dir),
        seed=0,
        n_envs=2,
        total_timesteps=600,
        eval_freq=200,
        n_eval_episodes=2,
        checkpoint_freq=0,
        video_freq=0,
        record_video=False,
        env_fn=make_env_fn("BallBalance", env_overrides={"episode_len": 50}),
        eval_env_fn=make_eval_env_fn("BallBalance", env_overrides={"episode_len": 50}),
        model_kwargs={"buffer_size": 1_000, "learning_starts": 50, "batch_size": 32},
        **overrides,
    )


def test_snapshots_change_no_training_stream(tmp_path):
    """The snapshot callback only reads the model: the same seeded run with
    and without it trains the same weights, evaluates the same rows and
    leaves the global RNGs in the same state."""
    results = {}
    for flag in (False, True):
        model = train(_ball_balance_config(tmp_path / str(flag), snapshot_evals=flag))
        results[flag] = (
            {k: v.detach().clone() for k, v in model.policy.state_dict().items()},
            (tmp_path / str(flag) / "metrics" / "eval_info.csv").read_text(),
            np.random.get_state()[1].copy(),
            torch.get_rng_state().clone(),
        )
    (weights_off, csv_off, np_off, torch_off), (weights_on, csv_on, np_on, torch_on) = (
        results[False],
        results[True],
    )
    assert weights_off.keys() == weights_on.keys()
    assert all(torch.equal(weights_off[k], weights_on[k]) for k in weights_off)
    assert csv_off == csv_on
    assert np.array_equal(np_off, np_on)
    assert torch.equal(torch_off, torch_on)
    assert not (tmp_path / "False" / "snapshots").exists()
    assert json.loads((tmp_path / "False" / "run_record.json").read_text())["snapshots"] is None
    entries = snapshots.read_snapshot_index(tmp_path / "True" / "snapshots").entries
    assert [entry.timestep for entry in entries] == [200, 400, 600]


def test_snapshot_evals_is_validated_and_reuse_sees_previous_snapshots(tmp_path):
    with pytest.raises(TypeError, match="snapshot_evals must be a bool"):
        train(_ball_balance_config(tmp_path / "bad", snapshot_evals="yes"))
    assert not (tmp_path / "bad").exists()
    stale = tmp_path / "stale"
    (stale / "snapshots").mkdir(parents=True)
    (stale / "snapshots" / "index.json").write_text("{}")
    with pytest.raises(ValueError, match="snapshots/index.json"):
        train(_ball_balance_config(stale, snapshot_evals=True))


def test_a_failed_snapshot_is_listed_and_training_continues(tmp_path, monkeypatch, capsys):
    real_write = snapshots.SnapshotWriter.write

    def flaky(self, timestep, **kwargs):
        if timestep == 400:
            raise OSError(5, "Input/output error")
        return real_write(self, timestep, **kwargs)

    monkeypatch.setattr(snapshots.SnapshotWriter, "write", flaky)
    train(_ball_balance_config(tmp_path / "run", snapshot_evals=True))
    assert "could not save the evaluation snapshot at 400 steps" in capsys.readouterr().out
    record = json.loads((tmp_path / "run" / "run_record.json").read_text())
    assert record["status"] == "completed"
    assert record["snapshots"]["timesteps"] == [200, 600]
    assert record["snapshots"]["failures"] == [400]


def test_scores_are_a_post_training_location():
    assert records.is_post_training_path("scores/paddle-shaped@v5.jsonl")
    assert not records.is_post_training_path("snapshots/index.json")


# -- the probe CLI --------------------------------------------------------------


def test_probe_scores_a_witness_under_a_derived_protocol(capsys):
    from courtside_dynamics.experiments.probe import (
        main,
        probe_protocol,
        score_scripted,
    )

    argv = [
        "--recipe", "PaddleTennis", "--policy", "oracle",
        "--protocol", "paddle-shaped@v5",
        "--env", "episode_len=150", "--episodes", "2", "--seed-start", "6500",
    ]
    assert main([*argv, "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    derived = probe_protocol(
        get_protocol("paddle-shaped@v5"), env_overrides={"episode_len": 150}, episodes=2
    )
    assert report["protocol"] == derived.id
    assert report["protocol_fingerprint"] == derived.fingerprint
    assert report["seed_start"] == 6500
    assert report["metrics"] == score_scripted("oracle", derived, seed_start=6500)
    assert report["metrics"]["serve_side_is_policy_ep_mean"] == 0.5
    assert main(argv) == 0
    assert "episode_reward_mean" in capsys.readouterr().out
    # Refusals exit 2 with the reason.
    assert main([*argv[:6], "--episodes", "1"]) == 2
    assert "pass seed_start" in capsys.readouterr().err
    assert main(["--recipe", "WallBall", *argv[2:]]) == 2
    assert "evaluates PaddleTennisEnv" in capsys.readouterr().err
    assert main([*argv, "--normalizer", "x.pkl"]) == 2
    assert "raw observations" in capsys.readouterr().err


def test_probe_scores_a_snapshot_like_the_harness(tiny_runs, capsys, tmp_path):
    from courtside_dynamics.experiments.probe import main

    run_dir = tiny_runs["PPO"]
    model = run_dir / "snapshots" / "snapshot_512_steps.zip"
    normalizer = run_dir / "snapshots" / "snapshot_vecnormalize_512_steps.pkl"
    assert (
        main(
            [
                "--recipe", "PaddleTennis", "--policy", str(model),
                "--normalizer", str(normalizer), "--protocol", "paddle-npoint@v5",
                "--env", f"episode_len={_EPISODE_LEN}", "--episodes", "2", "--json",
            ]
        )
        == 0
    )
    report = json.loads(capsys.readouterr().out)
    # The run's own paired block, read from its config.json.
    assert report["seed_start"] == 1_000_000
    assert report["metrics"] == {
        k: v for k, v in _eval_info_rows(run_dir)[512].items() if k != "n_updates"
    }
    # Verifier r3: copied out of its run, the model is scored without a
    # normalizer only when --raw-observations says it trained so.
    outside = tmp_path / "snapshot_512_steps.zip"
    shutil.copyfile(model, outside)
    argv = [
        "--recipe", "PaddleTennis", "--policy", str(outside), "--algo", "PPO",
        "--protocol", "paddle-npoint@v5", "--seed-start", "5",
    ]
    assert main(argv) == 2
    assert "outside any run directory" in capsys.readouterr().err
    assert main([*argv, "--raw-observations", "--normalizer", str(normalizer)]) == 2
    assert "drop one or the other" in capsys.readouterr().err


def test_experiments_modules_import_without_the_training_stack():
    import subprocess
    import sys
    import textwrap

    code = textwrap.dedent(
        """
        import sys
        sys.modules["stable_baselines3"] = None
        sys.modules["torch"] = None
        import courtside_dynamics.experiments.select
        import courtside_dynamics.experiments.snapshots
        import courtside_dynamics.experiments.protocols
        import courtside_dynamics.experiments.harness
        print("ok")
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ},
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"


def test_rescore_refuses_partial_in_place_overwrite_of_full_score_file(
    tmp_path, tiny_runs
):
    """eval-2: a quick partial rescore (--steps, --which subset, or
    standard-only blocks) without out_dir refuses before scoring rather
    than clobbering an existing fuller <run>/scores/<protocol>.jsonl."""
    run_dir = tmp_path / "run"
    shutil.copytree(tiny_runs["SAC"], run_dir)
    shutil.rmtree(run_dir / "scores", ignore_errors=True)
    protocol = _legacy_protocol()
    [full_path] = harness.rescore([run_dir], protocol, which=("best", "checkpoints"))
    full_bytes = full_path.read_bytes()
    assert len(harness.read_scores(full_path)) == 3  # best + 512 + 1024

    # 1. Partial steps subset without out_dir is refused.
    with pytest.raises(ValueError, match="not covered by this partial rescore"):
        harness.rescore(
            [run_dir], protocol, which=("best", "checkpoints"), steps=(512,)
        )
    # 2. Partial which subset without out_dir is refused.
    with pytest.raises(ValueError, match="not covered by this partial rescore"):
        harness.rescore([run_dir], protocol, which=("best",))
    # 3. Dropping confirm block without out_dir is refused.
    with pytest.raises(ValueError, match="confirmation-block scores"):
        harness.rescore(
            [run_dir],
            protocol,
            which=("best", "checkpoints"),
            blocks=("standard",),
        )
    assert full_path.read_bytes() == full_bytes

    # 4. Writing the same partial query to out_dir succeeds and leaves run_dir untouched.
    [out_path] = harness.rescore(
        [run_dir],
        protocol,
        which=("best",),
        blocks=("standard",),
        out_dir=tmp_path / "quick",
    )
    assert len(harness.read_scores(out_path)) == 1
    assert full_path.read_bytes() == full_bytes


def test_rescore_combined_out_separates_same_basename_legs(
    tmp_path, tiny_runs, capsys
):
    """records-1: two runs both stored under ``attempt_01`` keep distinct
    ``run_id``s in combined ``--out`` rows and CLI summaries."""
    from courtside_dynamics.experiments.rescore import main

    leg1 = tmp_path / "leg1" / "attempt_01"
    leg2 = tmp_path / "leg2" / "attempt_01"
    shutil.copytree(tiny_runs["SAC"], leg1)
    shutil.copytree(tiny_runs["PPO"], leg2)
    for leg, suffix in ((leg1, "aaaaaaaa"), (leg2, "bbbbbbbb")):
        rec_path = leg / "run_record.json"
        rec = json.loads(rec_path.read_text())
        rec["run_id"] = f"attempt_01-{suffix}"
        rec_path.write_text(json.dumps(rec, indent=2) + "\n")
        index_path = leg / "snapshots/index.json"
        index = records.read_json_object(index_path)
        index["run_id"] = rec["run_id"]
        records.write_json_atomic(index_path, index)
        records.write_sync_manifest(leg, run_id=rec["run_id"])

    out_dir = tmp_path / "combined"
    assert (
        main(
            [
                "--protocol",
                INLOOP,
                "--which",
                "best",
                "--blocks",
                "standard",
                "--out",
                str(out_dir),
                str(leg1),
                str(leg2),
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "attempt_01-aaaaaaaa" in out
    assert "attempt_01-bbbbbbbb" in out
    rows = harness.read_scores(out_dir / "scores" / "inloop.jsonl")
    assert [row["run_id"] for row in rows] == [
        "attempt_01-aaaaaaaa",
        "attempt_01-bbbbbbbb",
    ]


def test_harness_parallel_n_envs_matches_single_worker_bit_for_bit(
    tmp_path, tiny_runs, inloop_rows
):
    """Track 2.1: paired evaluate/rescore with n_envs=2 matches n_envs=1 bit for bit,
    and unpaired protocols refuse n_envs > 1 loudly."""
    from courtside_dynamics.experiments.rescore import main

    run_dir = tiny_runs["PPO"]
    protocol = protocol_for_run(run_dir)
    index = snapshots.read_snapshot_index(run_dir / "snapshots")
    first = index.entries[0]

    single = harness.evaluate(
        run_dir / "snapshots" / first.model,
        run_dir / "snapshots" / first.normalizer,
        protocol,
        n_envs=1,
    )
    parallel = harness.evaluate(
        run_dir / "snapshots" / first.model,
        run_dir / "snapshots" / first.normalizer,
        protocol,
        n_envs=2,
    )
    assert parallel == single

    # Shared SubprocEvalVecEnv across all snapshots via CLI --n-envs 2 matches
    # the n_envs=1 inloop_rows metric for metric (standard + confirm blocks).
    out_dir = tmp_path / "parallel_rescore"
    assert (
        main(
            [
                "--protocol",
                INLOOP,
                "--which",
                "snapshots",
                "--n-envs",
                "2",
                "--out",
                str(out_dir),
                str(run_dir),
            ]
        )
        == 0
    )
    parallel_rows = harness.read_scores(out_dir / "scores" / "inloop.jsonl")
    assert len(parallel_rows) == len(inloop_rows["PPO"])
    for got, expected in zip(parallel_rows, inloop_rows["PPO"], strict=True):
        assert got["step"] == expected["step"]
        assert got["metrics"] == expected["metrics"]
        assert got["confirm_metrics"] == expected["confirm_metrics"]

    # Unpaired protocol refuses n_envs > 1 before scoring anything.
    unpaired = protocol.derive(
        "unpaired-test@v1", paired=False, confirm=False, reset_options=None
    )
    with pytest.raises(ValueError, match="unpaired"):
        harness.evaluate(
            run_dir / "snapshots" / first.model,
            run_dir / "snapshots" / first.normalizer,
            unpaired,
            n_envs=2,
        )
    with pytest.raises(ValueError, match="positive integer"):
        harness.evaluate(
            run_dir / "snapshots" / first.model,
            run_dir / "snapshots" / first.normalizer,
            protocol,
            n_envs=0,
        )


def test_probe_enforces_protocol_confirm_and_reports_confirm_seed_start(capsys):
    """probe.score_scripted and SeedBlock.for_block refuse confirm on
    non-confirming protocols, and probe --block confirm reports the confirm
    block's starting seed rather than the standard block's (eval-3)."""
    from courtside_dynamics.experiments import probe

    no_confirm = get_protocol("ball-balance-inloop@v2")
    assert not no_confirm.confirm
    with pytest.raises(ValueError, match="defines no confirmation block"):
        probe.score_scripted("zero", no_confirm, seed_start=0, block="confirm")
    with pytest.raises(ValueError, match="defines no confirmation block"):
        resolve_seed_block(no_confirm, seed_start=0).for_block(no_confirm, "confirm")

    rc = probe.main(
        [
            "--recipe",
            "PaddleTennis",
            "--policy",
            "zero",
            "--protocol",
            "paddle-npoint@v5",
            "--episodes",
            "1",
            "--seed-start",
            "6500",
            "--block",
            "confirm",
            "--json",
        ]
    )
    assert rc == 0
    report = json.loads(capsys.readouterr().out)
    assert report["block"] == "confirm"
    assert report["seed_start"] == 106_500


def test_from_run_config_preserves_int_enum_kwargs_fingerprint(tmp_path):
    """eval-4: HumanoidTennisCoopSmoke's initial_serve_side=CourtSide.A
    round-trips through config.json as plain int 0; from_run_config restores
    the IntEnum so the rebuilt protocol matches the registered fingerprint."""
    from courtside_dynamics.envs.tennis_rules import CourtSide
    from courtside_dynamics.training.artifacts import write_run_config

    cfg = build_train_config(
        "HumanoidTennisCoopSmoke", log_dir=str(tmp_path), seed=0
    )
    write_run_config(cfg, str(tmp_path))
    config = json.loads((tmp_path / "config.json").read_text())
    assert type(config["evaluation_env"]["constructor_kwargs"]["initial_serve_side"]) is int

    rebuilt = from_run_config(config, id="inloop:smoke")
    registered = get_protocol("humanoid-tennis-coop-smoke-inloop@v2")
    assert rebuilt.env_kwargs["initial_serve_side"] is CourtSide.A
    assert rebuilt.fingerprint == registered.fingerprint



@pytest.mark.parametrize(
    ("damage", "reason"),
    [
        ("interrupted", "first save interrupted"),
        ("unbound", "writer rejected the pair"),
        ("swapped", "sha256 differs"),
        ("unlisted", "does not bind best_vec_normalize.pkl"),
        ("wrong_step", "timestep"),
        ("wrong_run", "run_id"),
        ("missing_record", "run_record.json"),
        ("missing_manifest", "sync_manifest.json"),
        ("missing_meta", "best_model_meta.json"),
        ("bad_record", "run_record.json"),
        ("old_schema", "unsupported record schema"),
        ("wrong_task", "task.env_class"),
        ("wrong_layout", "observation_names_sha256"),
        ("changed_config", "config.json"),
    ],
)
def test_direct_and_batch_scoring_reject_the_same_damaged_best(
    tiny_runs, tmp_path, monkeypatch, damage, reason
):
    from courtside_dynamics.training import algos

    run = shutil.copytree(tiny_runs["SAC"], tmp_path / "run", ignore=shutil.ignore_patterns("scores"))
    model = run / "model/best_model.zip"
    norm = model.with_name("best_vec_normalize.pkl")
    meta_path = model.with_name("best_model_meta.json")
    rec_path = run / "run_record.json"
    record = records.read_json_object(rec_path)
    meta = records.read_json_object(meta_path)
    if damage in ("interrupted", "unbound"):
        record["selection"] = records.unbound_selection(None, reason)
        if damage == "interrupted":
            meta_path.unlink()
        records.write_run_record(run, record)
    elif damage == "swapped":
        shutil.copyfile(tiny_runs["PPO"] / "model" / norm.name, norm)
    elif damage == "unlisted":
        del meta["artifacts"][norm.name]
        records.write_json_atomic(meta_path, meta)
    elif damage == "wrong_step":
        # Even matching record + metadata cannot relabel a different model.
        meta["timestep"] += 1
        record["selection"]["timestep"] = meta["timestep"]
        records.write_json_atomic(meta_path, meta)
        records.write_run_record(run, record)
        records.write_sync_manifest(run, run_id=record["run_id"])
    elif damage == "wrong_run":
        record["run_id"] = "different-run"
        records.write_run_record(run, record)
    elif damage == "missing_record":
        rec_path.unlink()
    elif damage == "missing_manifest":
        (run / "sync_manifest.json").unlink()
    elif damage == "missing_meta":
        meta_path.unlink()
    elif damage == "bad_record":
        rec_path.write_text("[]")
    elif damage == "old_schema":
        record["schema"] = "courtside-run-record/1"
        records.write_run_record(run, record)
        records.write_sync_manifest(run, run_id=record["run_id"])
    elif damage in ("wrong_task", "wrong_layout"):
        key = "env_class" if damage == "wrong_task" else "observation_names_sha256"
        record["task"][key] = "different"
        records.write_run_record(run, record)
    elif damage == "changed_config":
        config = records.read_json_object(run / "config.json")
        config["train_config"]["seed"] = 777
        records.write_json_atomic(run / "config.json", config)

    def must_not_load(*args, **kwargs):
        pytest.fail("invalid save reached SB3")

    monkeypatch.setattr(algos, "load_run_model", must_not_load)
    with pytest.raises(ValueError, match=reason):
        harness.evaluate(model, norm, _legacy_protocol(), allow_legacy=True)
    with pytest.raises(ValueError, match=reason):
        harness.rescore([run], _legacy_protocol(), which=("best",), allow_legacy=True)
    assert not (run / "scores").exists()


@pytest.mark.parametrize("kind", ["best", "snapshot", "checkpoint"])
def test_direct_score_and_probe_refuse_a_different_normalizer(tiny_runs, kind, capsys):
    from courtside_dynamics.experiments.probe import main

    run = tiny_runs["SAC"]
    artifacts, problems = harness.run_artifacts(run)
    assert not problems
    artifact = next(a for a in artifacts if a.kind == kind)
    model = run / artifact.model
    wrong = run / "model/vec_normalize.pkl"
    with pytest.raises(ValueError, match="not the bound normalizer"):
        harness.evaluate(model, wrong, _legacy_protocol())
    assert main([
        "--recipe", "PaddleTennis", "--policy", str(model), "--normalizer", str(wrong),
        "--protocol", "paddle-npoint@v5",
    ]) == 2
    assert "not the bound normalizer" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("damage", "reason"),
    [
        ("foreign", "run_id"),
        ("wrong_step", "disagrees with timestep"),
        ("swapped", "disagrees with timestep"),
        ("absent", "not bound by snapshots/index.json"),
        ("unlisted", "has no normalizer"),
    ],
)
def test_direct_snapshot_requires_its_own_index_entry(tiny_runs, tmp_path, damage, reason):
    run = shutil.copytree(tiny_runs["PPO"], tmp_path / "copy")
    folder = run / "snapshots"
    index = records.read_json_object(folder / "index.json")
    first, second = index["snapshots"][:2]
    model = folder / first["model"]["path"]
    norm = folder / first["normalizer"]["path"]
    if damage == "foreign":
        index["run_id"] = "foreign"
    elif damage == "wrong_step":
        first["timestep"] += 1
    elif damage == "swapped":
        first["normalizer"] = second["normalizer"]
    elif damage == "absent":
        index["snapshots"].pop(0)
    else:
        first["normalizer"] = None
    records.write_json_atomic(folder / "index.json", index)
    with pytest.raises((ValueError, FileNotFoundError), match=reason):
        harness.evaluate(model, norm, _legacy_protocol(), allow_legacy=True)
    assert harness.run_artifacts(run, ("snapshots",))[1]


@pytest.mark.parametrize("reward_only", [False, True])
def test_raw_run_does_not_require_observation_statistics(tmp_path, reward_only):
    cfg = _tiny_paddle_config("PPO", tmp_path)
    cfg.total_timesteps = cfg.eval_freq = 128
    cfg.normalize_obs = False
    cfg.normalize_reward = reward_only
    cfg.normalize_obs_excluded_indices = ()
    train(cfg)
    checkpoint = records.resolve_best_checkpoint(tmp_path)
    assert checkpoint.verified
    assert (checkpoint.normalizer is not None) == reward_only
    actual = harness.evaluate(checkpoint.model, None, protocol_for_run(tmp_path))
    expected = _eval_info_rows(tmp_path)[128]
    expected.pop("n_updates")
    assert actual == expected


@pytest.mark.parametrize("remove_normalizer", [False, True])
def test_missing_sealed_checkpoint_refuses_truncated_series(tiny_runs, tmp_path, remove_normalizer):
    run = shutil.copytree(tiny_runs["SAC"], tmp_path / "copy")
    folder = run / "checkpoints"
    (folder / "paddle_tennis_sac_512_steps.zip").unlink()
    if remove_normalizer:
        (folder / "paddle_tennis_sac_vecnormalize_512_steps.pkl").unlink()

    assert harness.series_steps(run, "checkpoints") == [512, 1024]
    with pytest.raises(ValueError, match="missing sealed checkpoint checkpoints/paddle_tennis_sac_512"):
        harness.rescore(
            [run], INLOOP, which=("best", "checkpoints"), out_dir=tmp_path / "out",
            allow_legacy=True,
        )
    assert not (tmp_path / "out").exists()

    # A snapshot at the same step cannot cover for the absent checkpoint.
    artifacts, problems = harness.run_artifacts(run, ("snapshots", "checkpoints"), steps=[512])
    assert [(a.kind, a.step) for a in artifacts] == [("snapshot", 512)]
    assert len(problems) == 1 and "missing sealed checkpoint" in problems[0]
    artifacts, problems = harness.run_artifacts(run, ("checkpoints",), steps=[1024])
    assert not problems
    assert [a.step for a in artifacts] == [1024]


def test_missing_sealed_checkpoint_directory_is_not_an_empty_series(tiny_runs, tmp_path):
    run = shutil.copytree(tiny_runs["SAC"], tmp_path / "copy")
    shutil.rmtree(run / "checkpoints")
    artifacts, problems = harness.run_artifacts(run, ("best", "checkpoints"))
    assert [a.kind for a in artifacts] == ["best"]
    assert len(problems) == 2
    assert all("missing sealed checkpoint" in problem for problem in problems)
    assert not harness.run_artifacts(run, ("best",))[1]


@pytest.mark.parametrize("empty_index", [True, False])
def test_best_save_cannot_mask_lost_snapshot_history(tiny_runs, tmp_path, empty_index):
    run = shutil.copytree(tiny_runs["PPO"], tmp_path / "run")
    folder = run / "snapshots"
    index = records.read_json_object(folder / "index.json")
    shutil.rmtree(folder)
    if empty_index:
        records.write_json_atomic(folder / "index.json", {**index, "snapshots": []})
    artifacts, problems = harness.run_artifacts(run, ("best", "snapshots"))
    assert [row.kind for row in artifacts] == ["best"]
    assert any("sealed snapshots/index.json" in message for message in problems)
    with pytest.raises(ValueError, match="sealed snapshots/index.json"):
        harness.series_steps(run, "snapshots")
    assert harness.run_artifacts(run, ("best",))[1] == []
