"""Copy the scripted player into PPO's network. No PPO update is made.

The network learns the scripted player's action for every observation, while it
gradually takes over the play (docs/repo_review_20261221.md, Appendix). The
copy is saved as normal run folders, so that a study's arm can start from it::

    "copy": kit.Arm(copying, make=make, forms={"held": kit.same, "plain": plain})

The forms have the same weights and input scaling. They differ only in the
numbers that hold PPO's exploration noise, because a run cannot load a policy
that was saved with the other kind of noise.
"""

from __future__ import annotations

import dataclasses
import hashlib
import time
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from courtside_dynamics.envs import PaddleTennisEnv
from courtside_dynamics.experiments import records
from courtside_dynamics.experiments.snapshots import (
    SNAPSHOTS_DIR_NAME,
    SnapshotWriter,
    snapshot_summary,
)
from courtside_dynamics.training import SelectiveVecNormalize, TrainConfig
from courtside_dynamics.training.artifacts import _git_dirty, write_run_config

#: Rounds of play, and the steps of each environment in one round.
ROUNDS, STEPS = 12, 750
#: The scripted player acts with probability SHARE**round, else the network.
SHARE = 0.5
#: Every action that is played gets this much noise.
NOISE = 0.05
#: After each round: passes over all the data so far, with Adam.
PASSES, BATCH, RATE = 6, 512, 1e-3
#: The loss is quadratic for errors below this and linear above.
BETA = 0.05


def plain(base: TrainConfig) -> TrainConfig:
    """Draw new exploration noise at every step, instead of every 64 steps."""
    return dataclasses.replace(
        base, model_kwargs={**base.model_kwargs, "use_sde": False}
    )


def copying(base: TrainConfig) -> TrainConfig:
    """The setup for as many steps as the copying plays."""
    steps = ROUNDS * STEPS * base.n_envs
    return dataclasses.replace(base, total_timesteps=steps, eval_freq=steps)


def digest(model: Any, scaling: Any) -> str:
    """The sha256 of the numbers. The files also hold the time of the save."""
    found = hashlib.sha256()
    for name, value in sorted(model.policy.state_dict().items()):
        found.update(name.encode() + value.numpy().tobytes())
    for number in (scaling.mean, scaling.var, scaling.count):
        found.update(np.asarray(number, dtype=np.float64).tobytes())
    return found.hexdigest()


def imitate(config: TrainConfig) -> tuple[Any, Any, list[float]]:
    """The copy, its environments with their input scaling, and each round's loss."""
    import torch  # after the package, as studies/_kit.py does
    from stable_baselines3 import PPO
    from stable_baselines3.common.env_util import make_vec_env

    if config.seed is None:
        raise ValueError("a copy needs a seed")
    env = SelectiveVecNormalize(
        make_vec_env(config.env_fn, n_envs=config.n_envs, seed=config.seed),
        norm_obs=True,
        norm_reward=False,
        clip_obs=config.clip_obs,
        clip_reward=config.clip_reward,
        normalize_obs_excluded_indices=config.normalize_obs_excluded_indices,
    )
    # This also seeds torch, which shuffles the batches below.
    model = PPO(config.policy, env, seed=config.seed, **config.model_kwargs)
    policy: Any = model.policy
    adam = torch.optim.Adam(policy.parameters(), lr=RATE)
    rng = np.random.default_rng(config.seed)
    seen, wanted, history = [], [], []
    observations: Any = env.reset()
    for number in range(ROUNDS):
        for _ in range(STEPS):
            raw: Any = env.get_original_obs()
            shown = np.stack([PaddleTennisEnv.scripted_player(row) for row in raw])
            shown = np.clip(shown, -1.0, 1.0)
            seen.append(raw.astype(np.float32))
            wanted.append(shown.astype(np.float32))
            own, _states = model.predict(observations, deterministic=True)
            teaches = rng.random(config.n_envs) < SHARE**number
            action = np.where(teaches[:, None], shown, own)
            action = action + rng.normal(0.0, NOISE, action.shape)
            action = np.clip(action, -1.0, 1.0).astype(np.float32)
            observations, *_ = env.step(action)
        inputs = env.normalize_obs(np.concatenate(seen)).astype(np.float32)
        states, targets = torch.as_tensor(inputs), torch.as_tensor(np.concatenate(wanted))
        losses = []
        for _ in range(PASSES):
            for batch in torch.randperm(len(states)).split(BATCH):
                mean = policy.action_net(policy.mlp_extractor.forward_actor(states[batch]))
                loss = torch.nn.functional.smooth_l1_loss(mean, targets[batch], beta=BETA)
                adam.zero_grad()
                loss.backward()
                adam.step()
                losses.append(loss.item())
        # The loss of the last pass.
        history.append(round(float(np.mean(losses[-(len(losses) // PASSES) :])), 5))
    return model, env, history


def make(forms: Mapping[str, TrainConfig]) -> None:
    """Make one copy and save it in every form, each in its own ``log_dir``."""
    from stable_baselines3 import PPO

    created, start = records.utc_now(), time.monotonic()
    first = next(iter(forms.values()))
    model, env, losses = imitate(first)
    weights = model.policy.state_dict()
    for config in forms.values():
        saved = PPO(config.policy, env, seed=config.seed, **config.model_kwargs)
        noise = saved.policy.state_dict()["log_std"]
        saved.policy.load_state_dict({**weights, "log_std": noise}, strict=True)
        saved.num_timesteps, saved._n_updates = config.total_timesteps, 0
        folder = Path(config.log_dir)
        folder.mkdir(parents=True)
        path = write_run_config(config, str(folder))
        found = records.read_json_object(path)
        found["made"] = {
            "by": "imitation of the scripted player, without PPO",
            "rounds": ROUNDS,
            "steps_per_env_and_round": STEPS,
            "scripted_player_acts": f"with probability {SHARE}**round",
            "action_noise": NOISE,
            "passes": PASSES,
            "batch_size": BATCH,
            "learning_rate": RATE,
            "smooth_l1_beta": BETA,
            "loss_of_each_round": losses,
            # Equal seeds must give equal numbers here, on one machine.
            "weights_sha256": digest(saved, env.obs_rms),
        }
        records.write_json_atomic(path, found)
        run_id = f"copy-{uuid.uuid4().hex}"
        writer = SnapshotWriter(folder / SNAPSHOTS_DIR_NAME, run_id=run_id)
        writer.open()
        writer.write(
            config.total_timesteps,
            save_model=saved.save,
            save_normalizer=env.save,
            n_updates=0,
        )
        record = records.build_run_record(
            found,
            run_id=run_id,
            created_at=created,
            finished_at=records.utc_now(),
            status=records.COMPLETED,
            stop_reason="made by imitation of the scripted player, no PPO update",
            trained_timesteps=config.total_timesteps,
            n_updates=0,
            git_dirty=_git_dirty(),
            wall_clock={"total_seconds": round(time.monotonic() - start, 1)},
            snapshots=snapshot_summary(folder),
        )
        records.write_run_record(folder, record)
        records.write_sync_manifest(folder, run_id=run_id)
    env.close()
