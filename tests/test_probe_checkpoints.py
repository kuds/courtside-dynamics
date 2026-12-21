"""Probe loaders must validate the checkpoint before loading any model."""

from __future__ import annotations

import json
import shutil

import numpy as np
import pytest

from courtside_dynamics.envs.paddle_tennis import PaddleTennisEnv
from courtside_dynamics.experiments import records
from courtside_dynamics.training import algos, train
from courtside_dynamics.training.paddle_diagnosis import native_checkpoint_policy
from tests._helpers import tiny_paddle_config
from tools import paddle_tennis_diagnosis_probe as diagnosis
from tools import paddle_tennis_k2_harvest as drill
from tools import paddle_tennis_postswing_target_probe as postswing
from tools.paddle_tennis_p5_transfer import champion_policy
from tools.ppo_learning_probe import score_best_model


@pytest.fixture(scope="module")
def paddle_run(tmp_path_factory):
    run = tmp_path_factory.mktemp("probe_checkpoint")
    cfg = tiny_paddle_config("PPO", run)
    cfg.total_timesteps = 256
    cfg.eval_freq = 128
    train(cfg)
    return run


def test_probe_refuses_final_stats_before_loading_model(paddle_run, monkeypatch):
    def fail_load(*args, **kwargs):
        pytest.fail("unverified checkpoint reached the model loader")

    monkeypatch.setattr(algos, "load_run_model", fail_load)
    model = paddle_run / "model" / "best_model.zip"
    final = paddle_run / "model" / "vec_normalize.pkl"
    with pytest.raises(ValueError, match="normaliz"):
        native_checkpoint_policy(model, final)
    with pytest.raises(ValueError, match="normaliz"):
        diagnosis.main(["--model", str(model), "--vec-normalize", str(final)])
    with pytest.raises(ValueError, match="normaliz"):
        drill.harvest(str(model), str(final), 1000, 1, 1)
    with pytest.raises(ValueError, match="normaliz"):
        postswing.run_probe(str(model), str(final), 1, 1000)


def test_probe_validates_task_before_loading_model(paddle_run, monkeypatch):
    def fail_load(*args, **kwargs):
        pytest.fail("incompatible checkpoint reached the model loader")

    monkeypatch.setattr(algos, "load_run_model", fail_load)
    model = paddle_run / "model" / "best_model.zip"
    normalizer = paddle_run / "model" / "best_vec_normalize.pkl"
    with pytest.raises(ValueError, match="WallBall"):
        champion_policy(str(model), str(normalizer))
    with pytest.raises(ValueError, match="BallBalance"):
        score_best_model(str(paddle_run), seed_start=1000, episodes=1)
    monkeypatch.setattr(
        PaddleTennisEnv, "observation_names", PaddleTennisEnv.observation_names[::-1]
    )
    with pytest.raises(ValueError, match="observation layout"):
        native_checkpoint_policy(model, normalizer)


def test_probes_use_the_verified_stats_and_report_their_hash(paddle_run):
    model = paddle_run / "model" / "best_model.zip"
    normalizer = paddle_run / "model" / "best_vec_normalize.pkl"
    explicit = native_checkpoint_policy(model, normalizer)
    # CLI users often point into a sibling run by traversing "..".
    automatic = native_checkpoint_policy(
        paddle_run / ".." / paddle_run.name / "model" / model.name
    )
    obs = np.linspace(0, 1, 48)
    np.testing.assert_array_equal(automatic(obs), explicit(obs))
    library = drill.harvest(str(model), None, 1000, 0, 1)
    bound = json.loads((model.parent / "best_model_meta.json").read_text())["artifacts"]
    assert library["checkpoint_verified"] is True
    assert library["model_sha256"] == bound[model.name]["sha256"]
    assert library["vec_normalize_sha256"] == bound[normalizer.name]["sha256"]


def test_probe_preserves_raw_observations(tmp_path):
    cfg = tiny_paddle_config("PPO", tmp_path)
    cfg.total_timesteps = cfg.eval_freq = 128
    cfg.normalize_obs = cfg.normalize_reward = False
    cfg.normalize_obs_excluded_indices = ()
    train(cfg)
    model = tmp_path / "model" / "best_model.zip"
    obs = np.linspace(0, 1, 48)
    expected = algos.load_run_model(model, device="cpu").predict(
        obs, deterministic=True
    )[0]
    policy = native_checkpoint_policy(model, None)
    np.testing.assert_array_equal(policy(obs), expected)


def test_probe_explicit_legacy_does_not_bypass_an_unbound_record(paddle_run, tmp_path):
    run = shutil.copytree(paddle_run, tmp_path / "broken")
    model = run / "model" / "best_model.zip"
    (model.parent / "best_model_meta.json").unlink()
    record = records.read_json_object(run / "run_record.json")
    record["selection"] = records.unbound_selection(None, "interrupted first save")
    records.write_run_record(run, record)
    with pytest.raises(ValueError, match="interrupted first save"):
        native_checkpoint_policy(model, None, allow_legacy=True)


def test_loose_checkpoint_requires_explicit_legacy_opt_in(paddle_run, tmp_path):
    model = shutil.copyfile(
        paddle_run / "model" / "best_model.zip", tmp_path / "loose.zip"
    )
    normalizer = shutil.copyfile(
        paddle_run / "model" / "best_vec_normalize.pkl", tmp_path / "stats.pkl"
    )
    with pytest.raises(ValueError, match="legacy"):
        native_checkpoint_policy(model, normalizer, algo="PPO")
    with pytest.warns(UserWarning, match="unverified legacy"):
        policy = native_checkpoint_policy(
            model, normalizer, algo="PPO", allow_legacy=True
        )
    assert policy.checkpoint.verified is False
    assert policy(np.zeros(48)).shape == (3,)

    # An explicit opt-in cannot make an untagged normalizer compatible.
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.vec_env import VecNormalize

    env = make_vec_env(PaddleTennisEnv, n_envs=1)
    try:
        stats = VecNormalize.load(str(normalizer), env)
        del stats.observation_space.observation_id
        stats.save(str(normalizer))
    finally:
        env.close()
    with (
        pytest.warns(UserWarning, match="unverified legacy"),
        pytest.raises(ValueError, match="normalizer task or observation"),
    ):
        native_checkpoint_policy(model, normalizer, algo="PPO", allow_legacy=True)
