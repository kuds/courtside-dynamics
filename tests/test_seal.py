"""Sealing a killed run (``experiments.seal``).

A process that is killed with SIGKILL leaves a ``"running"`` record and
no manifest. The command must make its good snapshots usable, refuse a
run that ended or may still be alive, and never make a half-written file
acceptable. The last test kills a real training process while it writes a
snapshot; the others build the directory by hand.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import textwrap
import time
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from courtside_dynamics.experiments import seal
from courtside_dynamics.experiments.records import (
    RUN_RECORD_NAME,
    SYNC_MANIFEST_NAME,
    build_run_record,
    read_json_object,
    resolve_best_checkpoint,
    resolve_checkpoint,
    run_files,
    sha256_file,
    verify_run_dir,
    write_json_atomic,
    write_run_record,
    write_sync_manifest,
)
from courtside_dynamics.experiments.seal import main, seal_killed_run
from courtside_dynamics.experiments.snapshots import SnapshotWriter

_CONFIG: dict[str, Any] = {
    "env": {"class": "BallBalanceEnv", "constructor_kwargs": {"episode_len": 50}},
    "train_config": {
        "algo": "PPO",
        "total_timesteps": 1_000,
        "normalize_obs": False,
        "normalize_reward": False,
        "snapshot_evals": True,
    },
}


def _save_model(step: int):
    def save(path: str) -> None:
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("data", json.dumps({"num_timesteps": step}))
            archive.writestr("policy.pth", os.urandom(4096))

    return save


def _age(run_dir: Path, seconds: float = 3600.0) -> float:
    """Make every file ``seconds`` old; returns the time they now carry."""
    then = float(int(time.time() - seconds))
    for name in run_files(run_dir):
        os.utime(run_dir / name, (then, then))
    return then


def _bytes(run_dir: Path) -> dict[str, str]:
    return {name: sha256_file(run_dir / name) for name in run_files(run_dir)}


def _snapshot(run_dir: Path, step: int) -> Path:
    return run_dir / "snapshots" / f"snapshot_{step}_steps.zip"


@pytest.fixture
def killed(tmp_path: Path) -> Path:
    """What a SIGKILL leaves: two snapshots, a running record, no manifest."""
    run_dir = tmp_path / "killed"
    run_dir.mkdir()
    write_json_atomic(run_dir / "config.json", _CONFIG)
    write_run_record(
        run_dir,
        build_run_record(
            _CONFIG,
            run_id="killed-1",
            created_at="2026-12-23T00:00:00+00:00",
            status="running",
            git_dirty=False,
            preflight_warnings=("a warning",),
        ),
    )
    writer = SnapshotWriter(run_dir / "snapshots", run_id="killed-1")
    writer.open()
    for step in (200, 400):
        writer.write(step, save_model=_save_model(step))
    (run_dir / "metrics").mkdir()
    (run_dir / "metrics" / "progress.csv").write_text("time/total_timesteps\n400\n")
    _age(run_dir)
    return run_dir


def test_a_killed_run_is_sealed_as_crashed_and_its_snapshots_resolve(killed, capsys):
    with pytest.raises(ValueError, match=SYNC_MANIFEST_NAME):
        resolve_checkpoint(_snapshot(killed, 400))
    last_write = _age(killed)
    before = _bytes(killed)
    assert main([str(killed)]) == 0
    assert "2 snapshot(s) up to step 400" in capsys.readouterr().out
    # Only the record changed.
    after = _bytes(killed)
    assert after.pop(RUN_RECORD_NAME) != before.pop(RUN_RECORD_NAME)
    assert after == before
    record = read_json_object(killed / RUN_RECORD_NAME)
    assert record["status"] == "crashed"
    assert record["stop_reason"].startswith(seal.STOP_REASON)
    assert datetime.fromisoformat(record["finished_at"]) == datetime.fromtimestamp(
        last_write, UTC
    )
    assert record["run_id"] == "killed-1"
    assert record["created_at"] == "2026-12-23T00:00:00+00:00"
    assert record["preflight_warnings"] == ["a warning"]
    assert record["git"]["dirty"] is False
    # What only the dead process knew is not guessed.
    assert record["budget"]["trained_timesteps"] is None
    assert record["snapshots"]["timesteps"] == [200, 400]
    assert verify_run_dir(killed, strict=True).clean
    for step in (200, 400):
        checkpoint = resolve_checkpoint(_snapshot(killed, step))
        assert checkpoint.verified and checkpoint.step == step


@pytest.mark.parametrize("status", ["completed", "early_stop", "interrupted", "crashed"])
def test_a_run_that_ended_by_itself_is_refused(killed, status):
    record = read_json_object(killed / RUN_RECORD_NAME)
    write_run_record(killed, {**record, "status": status, "stop_reason": "crashed: x"})
    _age(killed)
    before = _bytes(killed)
    with pytest.raises(ValueError, match=f"its record says '{status}'"):
        seal_killed_run(killed, dead=True)
    assert _bytes(killed) == before
    assert not (killed / SYNC_MANIFEST_NAME).exists()


def test_a_sealed_run_is_refused(killed, capsys):
    """A mid-run mirror is one too: a running record under a manifest."""
    manifest = write_sync_manifest(killed, run_id="killed-1")
    assert main(["--dead", str(killed)]) == 1
    assert f"already has a {SYNC_MANIFEST_NAME}" in capsys.readouterr().err
    assert read_json_object(killed / SYNC_MANIFEST_NAME) == manifest
    assert read_json_object(killed / RUN_RECORD_NAME)["status"] == "running"


def test_a_directory_that_is_no_modern_run_is_refused(killed, tmp_path):
    with pytest.raises(ValueError, match="config.json"):
        seal_killed_run(tmp_path / "absent")
    (killed / RUN_RECORD_NAME).unlink()
    with pytest.raises(ValueError, match=RUN_RECORD_NAME):
        seal_killed_run(killed)
    assert not (killed / SYNC_MANIFEST_NAME).exists()


def test_a_run_that_changed_a_moment_ago_needs_dead(killed):
    (killed / "metrics" / "progress.csv").write_text("still going\n")
    before = _bytes(killed)
    with pytest.raises(ValueError, match="pass --dead"):
        seal_killed_run(killed)
    assert _bytes(killed) == before
    seal_killed_run(killed, dead=True)
    assert verify_run_dir(killed).clean


@pytest.mark.skipif(not Path("/proc/self/fdinfo").is_dir(), reason="needs /proc")
def test_a_run_that_a_process_still_writes_is_refused_even_with_dead(killed):
    log = killed / "metrics" / "progress.csv"
    with open(log, "a"):
        assert seal.writers(killed) == [os.getpid()]
        with pytest.raises(ValueError, match=f"written by process {os.getpid()}"):
            seal_killed_run(killed, dead=True)
        assert not (killed / SYNC_MANIFEST_NAME).exists()
    # A reader (TensorBoard, tail) does not hold it back.
    with open(log):
        assert seal.writers(killed) == []
        seal_killed_run(killed)
    # Finishing an interrupted seal makes the same check.
    (killed / SYNC_MANIFEST_NAME).unlink()
    with open(log, "a"), pytest.raises(ValueError, match="still being written"):
        seal_killed_run(killed)


@pytest.mark.skipif(not Path("/proc/self/fdinfo").is_dir(), reason="needs /proc")
def test_a_descriptor_that_closes_during_the_check_hides_no_writer(killed, monkeypatch):
    readlink = os.readlink

    def closed(path):
        target = readlink(path)
        if not target.startswith(str(killed)):
            raise FileNotFoundError(path)
        return target

    with open(killed / "metrics" / "progress.csv", "a"):
        monkeypatch.setattr(seal.os, "readlink", closed)
        assert seal.writers(killed) == [os.getpid()]


def test_a_file_from_the_future_does_not_become_the_end_time(killed):
    ahead = time.time() + 3 * 86_400
    os.utime(killed / "metrics" / "progress.csv", (ahead, ahead))
    with pytest.raises(ValueError, match="progress.csv is dated in the future"):
        seal_killed_run(killed)
    record, _ = seal_killed_run(killed, dead=True)
    assert datetime.fromisoformat(record["finished_at"]) <= datetime.now(UTC)


def test_without_the_train_extra_the_command_says_so(killed, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "courtside_dynamics.training.algos", None)
    before = _bytes(killed)
    assert main([str(killed)]) == 1
    assert "needs the train extra" in capsys.readouterr().err
    assert _bytes(killed) == before


def test_half_written_files_never_become_acceptable(killed, capsys):
    directory = killed / "snapshots"
    # Died inside a model's write: half a zip under its temporary name.
    _save_model(600)(str(directory / "whole.zip"))
    whole = (directory / "whole.zip").read_bytes()
    (directory / "whole.zip").unlink()
    temporary = directory / ".snapshot_600_steps.zip.tmp-123"
    temporary.write_bytes(whole[: len(whole) // 2])
    # Died between two renames: a model the index does not name.
    _save_model(800)(str(_snapshot(killed, 800)))
    # Lost its tail in a power cut, after the index named it.
    with open(_snapshot(killed, 200), "r+b") as stream:
        stream.truncate(100)
    (killed / "checkpoints").mkdir()
    checkpoint = killed / "checkpoints" / "rl_model_600_steps.zip"
    checkpoint.write_bytes(whole[: len(whole) // 2])
    _age(killed)

    assert main([str(killed)]) == 0
    out = capsys.readouterr().out
    assert "WARNING: snapshots: index.json does not bind the snapshot at 200" in out
    assert "snapshot_800_steps.zip" in out
    assert f"until you delete them): snapshots/{temporary.name}" in out
    assert "WARNING: checkpoints/rl_model_600_steps.zip is not a readable zip" in out
    for path, reason in (
        (temporary, "not bound by snapshots/index.json"),
        (_snapshot(killed, 800), "not bound by snapshots/index.json"),
        (_snapshot(killed, 200), "sha256 differs"),
        (checkpoint, "torn or truncated"),
    ):
        with pytest.raises(ValueError, match=reason):
            resolve_checkpoint(path)
    assert resolve_checkpoint(_snapshot(killed, 400)).step == 400
    # Nothing was deleted, and verify never calls the directory clean.
    assert temporary.is_file()
    assert not verify_run_dir(killed).complete
    temporary.unlink()
    result = verify_run_dir(killed)
    assert result.complete and not result.clean


def test_a_first_best_save_cut_short_is_marked_unbound(killed):
    (killed / "model").mkdir()
    _save_model(200)(str(killed / "model" / "best_model.zip"))
    record, _ = seal_killed_run(killed, dead=True)
    assert record["selection"]["bindings"] == "unbound"
    with pytest.raises(ValueError, match="unbound"):
        resolve_best_checkpoint(killed)


def test_a_seal_that_was_stopped_halfway_can_be_finished(killed, monkeypatch, capsys):
    def disk_full(*_args, **_kwargs):
        raise OSError(28, "No space left on device")

    with monkeypatch.context() as patch:
        patch.setattr(seal, "write_sync_manifest", disk_full)
        assert main([str(killed)]) == 1
    assert "then run the same command again" in capsys.readouterr().err
    record = read_json_object(killed / RUN_RECORD_NAME)
    assert record["status"] == "crashed"
    # What a kill during the manifest's write leaves does not count as a change.
    leftover = killed / f".{SYNC_MANIFEST_NAME}.tmp-1"
    leftover.write_text("half")
    assert seal_killed_run(killed) == (record, [leftover.name])
    leftover.unlink()
    assert verify_run_dir(killed).clean


@pytest.mark.parametrize(
    "damaged", ["snapshots/snapshot_200_steps.zip", "metrics/progress.csv"]
)
def test_a_damaged_copy_of_a_sealed_run_is_refused(killed, tmp_path, damaged):
    """Without its manifest it looks like a seal that was stopped halfway."""
    seal_killed_run(killed)
    whole, copy = tmp_path / "whole", tmp_path / "copy"
    for target in (whole, copy):
        shutil.copytree(killed, target)
        (target / SYNC_MANIFEST_NAME).unlink()
    seal_killed_run(whole)
    assert verify_run_dir(whole).clean
    # Cut short, with its size as the only trace: the file time is kept.
    path = copy / damaged
    then = path.stat().st_mtime
    os.truncate(path, 5)
    os.utime(path, (then, then))
    before = _bytes(copy)
    with pytest.raises(ValueError, match="copy it again from the original"):
        seal_killed_run(copy, dead=True)
    path.unlink()
    with pytest.raises(ValueError, match="copy it again from the original"):
        seal_killed_run(copy, dead=True)
    assert _bytes(copy).items() <= before.items()
    assert not (copy / SYNC_MANIFEST_NAME).exists()


def test_a_real_run_killed_inside_a_snapshot_write_is_sealed_and_scored(tmp_path):
    from courtside_dynamics.experiments.harness import read_scores, rescore

    run_dir = tmp_path / "run"
    script = textwrap.dedent(
        f"""
        import os, signal
        from courtside_dynamics.recipes import (
            build_train_config, make_env_fn, make_eval_env_fn
        )
        from courtside_dynamics.training import train
        from stable_baselines3 import PPO

        save = PPO.save

        def half_save(self, path, *args, **kwargs):
            save(self, path, *args, **kwargs)
            if "snapshot_384_steps" in str(path):
                os.truncate(path, os.path.getsize(path) // 2)
                os.kill(os.getpid(), signal.SIGKILL)

        PPO.save = half_save
        short = {{"episode_len": 50}}
        train(build_train_config(
            "BallBalance", algo="PPO", log_dir={str(run_dir)!r}, seed=0,
            n_envs=1, total_timesteps=1024, eval_freq=128, n_eval_episodes=2,
            checkpoint_freq=0, video_freq=0, record_video=False,
            snapshot_evals=True, early_stop_patience=None,
            env_fn=make_env_fn("BallBalance", env_overrides=short),
            eval_env_fn=make_eval_env_fn("BallBalance", env_overrides=short),
            model_kwargs={{"n_steps": 128, "batch_size": 64, "n_epochs": 1}},
        ))
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        env={**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
        capture_output=True, text=True, timeout=240, check=False,
    )
    assert result.returncode == -signal.SIGKILL, result.stderr
    assert not verify_run_dir(run_dir).complete
    with pytest.raises(ValueError, match="sync_manifest"):
        rescore([run_dir], "inloop", which=("snapshots",))
    with pytest.raises(ValueError, match="pass --dead"):
        seal_killed_run(run_dir)

    record, half_written = seal_killed_run(run_dir, dead=True)
    [name] = half_written
    assert name.startswith("snapshots/.snapshot_384_steps.zip.tmp-")
    assert record["snapshots"]["timesteps"] == [128, 256]
    assert record["selection"]["bindings"] == "verified"
    assert resolve_best_checkpoint(run_dir).verified
    [path] = rescore([run_dir], "inloop", which=("best", "snapshots"))
    assert [row["step"] for row in read_scores(path) if row["artifact"] == "snapshot"] == [
        128, 256,
    ]
