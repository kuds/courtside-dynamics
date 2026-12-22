"""The command-limit cost is the loss term it says it is, and nothing else."""

from __future__ import annotations

import math

import gymnasium as gym
import numpy as np
import pytest
import torch
from gymnasium import spaces
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import BaseCallback, CallbackList

from courtside_dynamics.callbacks import (
    ActionBoundCostCallback,
    ActionNoiseFloorCallback,
)

#: Unequal ranges, one of them off centre: the limits are not all at 1.
LOW, HIGH = np.array([-1.0, -2.0, 0.0]), np.array([1.0, 2.0, 1.0])


class _Env(gym.Env):
    """Pays for the first command's low limit, so it runs past it."""

    observation_space = spaces.Box(-5.0, 5.0, (4,), np.float32)
    action_space = spaces.Box(np.float32(LOW), np.float32(HIGH))

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._steps = 0
        return self._observe(), {}

    def step(self, action):
        self._steps += 1
        return self._observe(), float(-action[0]), False, self._steps >= 32, {}

    def _observe(self):
        return self.np_random.normal(size=4).astype(np.float32)


def _model(use_sde=True, bias=None, **kwargs):
    policy_kwargs = {"log_std_init": -2.0, **kwargs.pop("policy_kwargs", {})}
    model = PPO(
        "MlpPolicy",
        _Env(),
        n_steps=64,
        batch_size=32,
        n_epochs=2,
        use_sde=use_sde,
        policy_kwargs=policy_kwargs,
        seed=3,
        device="cpu",
        **kwargs,
    )
    if bias is not None:
        with torch.no_grad():
            model.policy.action_net.bias.copy_(torch.tensor(bias))
    return model


def _by_hand(mean: torch.Tensor) -> torch.Tensor:
    """The cost as the documentation states it."""
    low, high = torch.tensor(LOW), torch.tensor(HIGH)
    half_ranges = (mean - (low + high) / 2) / ((high - low) / 2)
    return ((half_ranges.abs() - 1.1).clamp(min=0) ** 2).sum(dim=1).mean()


@pytest.mark.parametrize("use_sde", [True, False])
@pytest.mark.parametrize("weight", [0.01, 3.0])
def test_the_gradient_is_that_of_the_added_loss_term(use_sde, weight):
    model = _model(use_sde, bias=[-4.0, 2.5, 0.5])
    policy = model.policy
    states = torch.as_tensor(
        np.random.default_rng(0).normal(size=(32, 4)), dtype=torch.float32
    )
    actions = torch.zeros(32, 3)

    def gradients(term):
        policy.zero_grad()
        values, log_prob, _entropy = policy.evaluate_actions(states, actions)
        loss = -log_prob.mean() / 50 + values.square().mean()
        if term:
            loss = loss + weight * _by_hand(
                policy.get_distribution(states).distribution.mean
            )
        loss.backward()
        return {name: p.grad.clone() for name, p in policy.named_parameters()}

    plain, expected = gradients(False), gradients(True)
    callback = ActionBoundCostCallback(weight, ramp_steps=100)
    callback.init_callback(model)
    callback._on_training_start()
    callback.num_timesteps = 100  # the end of the ramp
    actual = gradients(False)
    assert not torch.allclose(plain["action_net.bias"], expected["action_net.bias"])
    for name, value in expected.items():
        torch.testing.assert_close(actual[name], value, rtol=1e-5, atol=1e-7, msg=name)
    mean = policy.get_distribution(states).distribution.mean.detach()
    assert float(callback._costs[0]) == pytest.approx(float(_by_hand(mean)), rel=1e-5)
    callback.num_timesteps = 25  # a quarter of the weight
    early, bias = gradients(False), "action_net.bias"
    added = (expected[bias] - plain[bias]) / 4
    torch.testing.assert_close(early[bias] - plain[bias], added, rtol=1e-3, atol=1e-6)


class _Means(BaseCallback):
    """The first command's mean, and the logged cost, after each update."""

    def __init__(self):
        super().__init__()
        self.means: list[float] = []
        self.logged: list[float] = []

    def _on_step(self) -> bool:
        return True

    def _on_rollout_start(self) -> None:
        with torch.no_grad():
            states = torch.zeros(1, 4)
            self.means.append(
                float(
                    self.model.policy.get_distribution(states).distribution.mean[0, 0]
                )
            )
        cost = self.logger.name_to_value.get("train/action_bound_cost")
        if cost is not None:
            self.logged.append(cost)

    def _on_training_end(self) -> None:
        self._on_rollout_start()


def _learn(model, *callbacks, rollouts=30):
    watch = _Means()
    model.learn(64 * rollouts, callback=CallbackList([*callbacks, watch]))
    return watch


def test_the_cost_holds_a_command_that_would_run_away():
    options = {"learning_rate": 1e-2, "bias": [-1.0, 0.0, 0.5]}
    free = _learn(_model(**options), ActionBoundCostCallback(0.0))
    held = _learn(_model(**options), ActionBoundCostCallback(10.0))
    assert free.means[-1] < -1.5 < -1.2 < held.means[-1] < -0.9
    assert len(free.logged) == len(held.logged) == 30  # one per update
    assert free.logged[-1] > 0.5 > 0.05 > held.logged[-1]


def test_weight_zero_and_commands_inside_the_limits_change_nothing():
    plain = _model(bias=[-4.0, 2.5, 0.5])
    plain.learn(64 * 4)
    logged = _model(bias=[-4.0, 2.5, 0.5])
    watch = _learn(logged, ActionBoundCostCallback(0.0), rollouts=4)
    assert min(watch.logged) > 1.0
    inside = _model(bias=[0.0, 0.0, 0.5])
    inside.learn(64 * 4)
    charged = _model(bias=[0.0, 0.0, 0.5])
    watch = _learn(charged, ActionBoundCostCallback(10.0), rollouts=4)
    assert max(watch.logged) == 0.0
    for one, other in ((plain, logged), (inside, charged)):
        for name, value in one.policy.state_dict().items():
            assert torch.equal(value, other.policy.state_dict()[name]), name


def test_the_hook_goes_when_training_ends_and_the_model_reloads(tmp_path):
    model = _model()
    callback = ActionBoundCostCallback(1.0)
    for _ in range(2):  # a second learn() charges once, not twice
        model.learn(
            64, callback=CallbackList([ActionNoiseFloorCallback(0.1), callback])
        )
        assert not model.policy.action_net._forward_hooks
    model.save(tmp_path / "model.zip")
    loaded = PPO.load(tmp_path / "model.zip", device="cpu")
    assert not loaded.policy.action_net._forward_hooks


def test_every_minibatch_of_every_update_is_charged_once():
    """A later SB3 that evaluates the policy twice would double the cost."""
    callback, counts = ActionBoundCostCallback(1.0), []
    log = callback._log

    def counted():
        counts.append(len(callback._costs))
        log()

    callback._log = counted
    _model(bias=[-4.0, 2.5, 0.5]).learn(64 * 3, callback=callback)
    assert counts == [0, 4, 4, 4]  # 2 epochs of 2 minibatches


def test_the_limits_follow_a_box_with_more_dimensions():
    callback = ActionBoundCostCallback(1.0)
    callback.init_callback(_model())
    callback.model.action_space = spaces.Box(-2.0, 6.0, (3, 1), np.float32)
    callback._on_training_start()
    assert (
        callback._middle.tolist() == [2.0] * 3 and callback._half.tolist() == [4.0] * 3
    )


@pytest.mark.parametrize("bad", [-0.1, math.nan, math.inf, True, "0.2", None])
def test_refuses_a_malformed_weight(bad):
    with pytest.raises((TypeError, ValueError), match="action_bound_cost"):
        ActionBoundCostCallback(bad)


@pytest.mark.parametrize("bad", [-1, 1.5, True, "8", None])
def test_refuses_a_malformed_ramp(bad):
    with pytest.raises(ValueError, match="action_bound_ramp_steps"):
        ActionBoundCostCallback(0.1, bad)


def test_refuses_models_it_cannot_charge():
    sac = SAC("MlpPolicy", _Env(), device="cpu", buffer_size=100)
    with pytest.raises(ValueError, match="on-policy runs only"):
        sac.learn(8, callback=ActionBoundCostCallback(0.1))
    squashed = _model(policy_kwargs={"squash_output": True})
    with pytest.raises(ValueError, match="squash_output"):
        squashed.learn(64, callback=ActionBoundCostCallback(0.1))
    discrete = PPO("MlpPolicy", "CartPole-v1", n_steps=64, device="cpu")
    with pytest.raises(ValueError, match="Box action space"):
        discrete.learn(64, callback=ActionBoundCostCallback(0.1))
