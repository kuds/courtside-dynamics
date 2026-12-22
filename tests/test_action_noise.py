"""The noise floor acts on the policy's real action spread, not on log_std."""

from __future__ import annotations

import math

import gymnasium as gym
import numpy as np
import pytest
import torch
from gymnasium import spaces
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import BaseCallback, CallbackList
from stable_baselines3.common.logger import Logger

from courtside_dynamics.callbacks import ActionNoiseFloorCallback


class _Env(gym.Env):
    """Three actions that never matter, so noise only moves by learning."""

    observation_space = spaces.Box(-5.0, 5.0, (4,), np.float32)
    action_space = spaces.Box(-1.0, 1.0, (3,), np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._steps = 0
        return self._observe(), {}

    def step(self, action):
        self._steps += 1
        return self._observe(), float(-np.square(action).sum()), False, self._steps >= 32, {}

    def _observe(self):
        return self.np_random.normal(size=4).astype(np.float32)


def _model(use_sde=True, log_std_init=-2.0, **policy_kwargs):
    return PPO(
        "MlpPolicy",
        _Env(),
        n_steps=64,
        batch_size=32,
        n_epochs=2,
        use_sde=use_sde,
        sde_sample_freq=8 if use_sde else -1,
        policy_kwargs={"log_std_init": log_std_init, **policy_kwargs},
        seed=3,
        device="cpu",
    )


class _Watch(BaseCallback):
    """Record the noise each rollout after the first is collected with."""

    def __init__(self, floor: ActionNoiseFloorCallback) -> None:
        super().__init__()
        self.floor = floor
        self.seen: list[np.ndarray] = []
        self.logged: list[float] = []

    def _on_step(self) -> bool:
        return True

    def _on_rollout_start(self) -> None:
        if self.floor._states is not None:
            self.seen.append(self.floor.action_std().numpy())
            self.logged.append(self.logger.name_to_value["train/action_std"])
            if self.model.use_sde:
                dist = self.model.policy.action_dist
                # The noise in force was drawn from the raised log_std.
                np.testing.assert_allclose(
                    dist.weights_dist.stddev.detach().numpy(),
                    self.model.policy.log_std.exp().detach().expand(-1, 3).numpy(),
                )


def _learn(model, floor, rollouts=5):
    callback = ActionNoiseFloorCallback(floor)
    watch = _Watch(callback)
    model.learn(64 * rollouts, callback=CallbackList([callback, watch]))
    return callback, watch


@pytest.mark.parametrize("use_sde", [True, False])
def test_every_later_rollout_starts_at_or_above_the_floor(use_sde):
    floor = 1.5
    _callback, watch = _learn(_model(use_sde), floor)
    assert len(watch.seen) == 4
    for std, logged in zip(watch.seen, watch.logged, strict=True):
        assert std.min() >= floor * (1 - 1e-5)
        assert logged == pytest.approx(std.min())
    # The first raise lands exactly on the floor from far below it.
    assert watch.seen[0] == pytest.approx([floor] * 3, rel=1e-4)


def test_the_saved_model_keeps_the_floor():
    callback, _watch = _learn(_model(), 1.5, rollouts=2)
    assert callback.action_std().numpy().min() >= 1.5 * (1 - 1e-5)


def test_only_the_low_action_is_raised_and_its_pattern_kept():
    model = _model()
    with torch.no_grad():
        model.policy.log_std += torch.tensor([0.0, -3.0, 0.0])
        model.policy.log_std += torch.linspace(-0.5, 0.5, 64)[:, None]
    before = model.policy.log_std.detach().clone()
    callback = ActionNoiseFloorCallback(0.1)
    callback.init_callback(model)
    callback._states = np.random.default_rng(0).normal(size=(200, 4)).astype(np.float32)
    std = callback.action_std()
    assert std[1] < 0.1 < min(std[0], std[2])
    model.set_logger(Logger(folder=None, output_formats=[]))
    callback._apply()
    shift = model.policy.log_std.detach() - before
    assert torch.equal(shift[:, [0, 2]], torch.zeros(64, 2))
    assert shift[:, 1].numpy() == pytest.approx(math.log(0.1 / float(std[1])), rel=1e-4)


@pytest.mark.parametrize("floor", [0.0, 1e-4])
def test_a_floor_that_never_binds_changes_nothing(floor):
    plain = _model()
    plain.learn(64 * 4)
    watched = _model()
    _callback, watch = _learn(watched, floor, rollouts=4)
    for name, value in plain.policy.state_dict().items():
        assert torch.equal(value, watched.policy.state_dict()[name]), name
    assert min(watch.logged) > 1e-4


def test_measuring_leaves_batch_statistics_alone():
    """The last measurement follows the last update, which leaves the
    policy in training mode: it must not feed a batch-norm layer."""
    from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

    class Extractor(BaseFeaturesExtractor):
        def __init__(self, space):
            super().__init__(space, 4)
            self.norm = torch.nn.BatchNorm1d(4)

        def forward(self, observations):
            return self.norm(observations)

    plain = _model(features_extractor_class=Extractor)
    plain.learn(64 * 2)
    watched = _model(features_extractor_class=Extractor)
    _learn(watched, 0.0, rollouts=2)
    for name, value in plain.policy.state_dict().items():
        assert torch.equal(value, watched.policy.state_dict()[name]), name


def test_state_dependent_noise_is_larger_than_the_logged_number():
    """The reason for the callback: ``train/std`` is not the action noise."""
    callback, _watch = _learn(_model(net_arch=[256, 256], ortho_init=True), 0.0, 2)
    logged = float(callback.model.policy.log_std.detach().exp().mean())
    assert callback.action_std().min() > 3 * logged


def test_one_shared_column_is_raised_for_the_lowest_action():
    callback, watch = _learn(_model(full_std=False), 1.5, rollouts=2)
    assert callback.model.policy.log_std.shape == (64, 1)
    assert watch.seen[0].min() >= 1.5 * (1 - 1e-5)


@pytest.mark.parametrize("bad", [-0.1, math.nan, math.inf, True, "0.2", None])
def test_refuses_a_malformed_floor(bad):
    with pytest.raises((TypeError, ValueError), match="action_noise_floor"):
        ActionNoiseFloorCallback(bad)


def test_refuses_models_whose_noise_it_cannot_read():
    sac = SAC("MlpPolicy", _Env(), device="cpu", buffer_size=100)
    with pytest.raises(ValueError, match="on-policy runs only"):
        sac.learn(8, callback=ActionNoiseFloorCallback(0.1))
    with pytest.raises(ValueError, match="use_expln"):
        _model(use_expln=True).learn(64, callback=ActionNoiseFloorCallback(0.1))
