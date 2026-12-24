"""WallBall is closed. Its old runs can be read, but not played or trained.

The code is at commit dfe644a. The two run folders are the August fixtures of
``test_run_index.py``, which also reads them with the run index.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import zipfile
from pathlib import Path

import pytest

from courtside_dynamics import recipes, run_config
from courtside_dynamics.callbacks import video_record
from courtside_dynamics.envs import BallBalanceEnv
from courtside_dynamics.experiments import probe, protocols, rescore
from courtside_dynamics.notebook_utils import (
    print_stage_summary,
    record_best_model_video,
    resolve_run_config_file,
)
from courtside_dynamics.task_identity import refuse_closed
from courtside_dynamics.training.train import TrainConfig, WarmStartConfig, train

RUNS = Path(__file__).parent / "fixtures/run_index/training_runs"
BASELINE = RUNS / "WallBallBaseline/sac/20260714_050506"
GATED = RUNS / "WallBallGoalRally/sac/20260728_224706"
CLOSED = "WallBall is closed.*Commit dfe644a.*git_sha"


@pytest.fixture
def old_run(tmp_path):
    """The fixture run, with a selection that names its stand-in files."""
    run = Path(shutil.copytree(BASELINE, tmp_path / "old_run"))
    meta_file = run / "best_model_meta.json"
    meta = json.loads(meta_file.read_text())
    with zipfile.ZipFile(run / "best_model.zip", "w") as archive:
        archive.writestr("data", json.dumps({"num_timesteps": meta["timestep"]}))
    meta["artifacts"] = {
        name: {"sha256": hashlib.sha256((run / name).read_bytes()).hexdigest()}
        for name in meta["artifacts"]
    }
    meta_file.write_text(json.dumps(meta))
    return run


@pytest.mark.parametrize(
    "build",
    [
        recipes.make_env_fn,
        recipes.make_eval_env_fn,
        lambda name: recipes.build_train_config(name, log_dir="unused"),
        lambda name: run_config.copy_starter_config(name, "unused"),
    ],
    ids=["env", "eval-env", "train-config", "starter-file"],
)
def test_the_old_names_say_where_the_code_is(build):
    for name in ("WallBall", "WallBallTrueBaseline"):
        with pytest.raises(ValueError, match=CLOSED):
            build(name)
    with pytest.raises(ValueError, match=CLOSED):
        protocols.get_protocol("wall-ball-inloop@v2")
    with pytest.raises(KeyError, match="PaddleTennis"):
        build("NoSuchRecipe")


@pytest.mark.parametrize("run", [BASELINE, GATED], ids=["baseline", "gated"])
@pytest.mark.parametrize(
    "protocol", ["inloop", "paddle-npoint@v5", "wall-ball-inloop@v2"]
)
def test_rescore_refuses_an_old_run_without_a_traceback(run, protocol, tmp_path, capsys):
    run = shutil.copytree(run, tmp_path / "run")
    assert rescore.main(["--protocol", protocol, str(run)]) == 2
    assert "WallBall is closed" in capsys.readouterr().err
    assert not (run / "scores").exists()
    with pytest.raises(ValueError, match=CLOSED):
        protocols.protocol_for_run(run)


def test_probe_refuses_the_recipe_without_a_traceback(old_run, capsys):
    policy = str(old_run / "best_model.zip")
    argv = ["--recipe", "WallBall", "--policy", policy, "--protocol", "paddle-npoint@v5"]
    assert probe.main(argv) == 2
    assert "Commit dfe644a" in capsys.readouterr().err


def test_an_old_policy_cannot_start_a_new_run(old_run, tmp_path):
    config = TrainConfig(
        env_fn=BallBalanceEnv,
        log_dir=str(tmp_path / "new"),
        warm_start=WarmStartConfig(source_run_dir=str(old_run)),
    )
    with pytest.raises(ValueError, match=CLOSED):
        train(config)
    assert not (tmp_path / "new").exists()


def test_an_old_policy_cannot_be_filmed(old_run, monkeypatch):
    monkeypatch.setattr(video_record, "rendering_unavailable_reason", lambda: None)
    with pytest.raises(ValueError, match=CLOSED):
        record_best_model_video(old_run, BallBalanceEnv, allow_legacy=True)


def test_old_files_can_still_be_read(old_run, tmp_path, capsys):
    print_stage_summary(old_run)
    assert "WallBall" in capsys.readouterr().out
    # This notebook helper only looks for a starter file. Building the run refuses.
    assert resolve_run_config_file("WallBall", local_root=str(tmp_path)) is None


def test_other_sources_are_not_refused():
    for source in ("BallBalance", None, {}, {"env": None}, {"env": {"class": "BallBalanceEnv"}}):
        refuse_closed(source)
