"""Files made for an earlier PaddleTennis or a trial control are refused.

The observation did not change with version 3, so nothing else would stop
an old policy, its statistics or its library from being used.
"""

from __future__ import annotations

import pickle

import pytest

from courtside_dynamics.envs import PaddleTennisEnv
from courtside_dynamics.experiments import records
from courtside_dynamics.experiments.records import check_checkpoint_environment
from courtside_dynamics.training.algos import CheckpointPolicy

RETIRED = (
    "paddle-tennis-ground/2",
    "paddle-tennis-ground/3-trial-position",
    "paddle-tennis-ground/3-trial-limit",
    "paddle-tennis-ground/3-trial-speed",
)
#: The message names both versions and says what to do.
MESSAGE = (
    r"{label}.* task or observation version mismatch\. Recorded .*{old}.*, "
    r"expected .*paddle-tennis-ground/3'.* Use the producing revision"
)


@pytest.fixture(params=RETIRED)
def retired(request, monkeypatch):
    """An environment class with a retired id, and the matching message."""
    old = type("PaddleTennisEnv", (PaddleTennisEnv,), {"task_id": request.param})
    assert old.observation_id == PaddleTennisEnv.observation_id
    return old, lambda label: MESSAGE.format(label=label, old=request.param)


def test_a_policy_and_its_statistics(retired, tmp_path):
    from stable_baselines3 import PPO
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.vec_env import VecNormalize

    old, message = retired
    model, statistics = tmp_path / "model.zip", tmp_path / "vec_normalize.pkl"
    venv = VecNormalize(make_vec_env(old, n_envs=1))
    current = make_vec_env(PaddleTennisEnv, n_envs=1)
    try:
        PPO("MlpPolicy", venv, n_steps=8, batch_size=8, device="cpu").save(model)
        venv.save(str(statistics))
        with pytest.raises(ValueError, match=message("policy")):
            CheckpointPolicy(
                records.resolve_checkpoint(
                    model, allow_legacy=True, raw_observations=True
                ),
                PaddleTennisEnv,
                algo="PPO",
            )
        # The statistics are checked even beside a current policy.
        PPO("MlpPolicy", current, n_steps=8, batch_size=8, device="cpu").save(model)
        with pytest.raises(ValueError, match=message("normalizer")):
            CheckpointPolicy(
                records.resolve_checkpoint(
                    model, normalizer_path=statistics, allow_legacy=True
                ),
                PaddleTennisEnv,
                algo="PPO",
            )
    finally:
        venv.close()
        current.close()


def test_a_run_folder(retired):
    old, message = retired
    config = {"env": {"class": "PaddleTennisEnv", "task_id": old.task_id}}
    config["env"]["observation_id"] = old.observation_id
    with pytest.raises(ValueError, match=message("checkpoint")):
        check_checkpoint_environment(config, PaddleTennisEnv)


def test_a_drill_library(retired, tmp_path):
    old, message = retired
    path = tmp_path / "drills.pkl"
    path.write_bytes(
        pickle.dumps(
            {
                "schema": PaddleTennisEnv.DRILL_LIBRARY_SCHEMA,
                "task_id": old.task_id,
                "observation_id": old.observation_id,
                "entries": [{}],
            }
        )
    )
    with pytest.raises(ValueError, match=message("drill_library")):
        PaddleTennisEnv(drill_library=str(path), drill_fraction=1.0)


def test_a_demo_library(retired, tmp_path):
    from stable_baselines3.common.vec_env import DummyVecEnv

    from courtside_dynamics.training.demo_sac import DEMO_LIBRARY_SCHEMA, DemoSAC

    old, message = retired
    path = tmp_path / "demos.pkl"
    path.write_bytes(
        pickle.dumps(
            {
                "schema": DEMO_LIBRARY_SCHEMA,
                "task_id": old.task_id,
                "observation_id": old.observation_id,
                "trajectories": [],
            }
        )
    )
    env = DummyVecEnv([PaddleTennisEnv])
    try:
        model = DemoSAC(
            "MlpPolicy",
            env,
            demo_library=str(path),
            demo_fraction=0.25,
            buffer_size=100,
            device="cpu",
        )
        with pytest.raises(ValueError, match=message("demo_library")):
            model._ensure_demo_loaded()
    finally:
        env.close()
