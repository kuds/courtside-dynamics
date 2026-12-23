"""Charge an on-policy run for commanding actions beyond their limits.

SB3 clips an action to the action space only when it reaches the
environment. The policy's own output has no limit, and past the limit the
reward no longer changes with it, so nothing pulls it back. Once it is far
out, exploration noise can hardly reach the actions inside the limits either.
See ``docs/paddle_long_runs.md``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.distributions import (
    DiagGaussianDistribution,
    StateDependentNoiseDistribution,
)
from stable_baselines3.common.on_policy_algorithm import OnPolicyAlgorithm

from courtside_dynamics.callbacks.env_attr_schedule import _finite_number


class ActionBoundCostCallback(BaseCallback):
    """Add ``weight`` times the policy's excess beyond the limits to its loss.

    Each action's mean is measured from the middle of its range in half
    ranges, so the limits are at -1 and 1. The cost of a state is the sum
    over its actions of the squared distance beyond :attr:`SOFT_LIMIT`,
    and the loss gets ``weight`` times the minibatch mean. On actions in
    ``[-1, 1]`` this is the "bounds loss" of ``rl_games``.

    SB3's update has no place for another loss term, so the term's gradient
    is added where it enters the network: to the gradient of the action
    mean, during the update's backward pass and before gradient clipping.
    That is the gradient the loss term itself would give. SB3's own
    ``train/loss`` does not include it.

    ``weight=0`` only measures. ``train/action_bound_cost`` records the
    cost, before the weight, averaged over the update's minibatches.

    With ``ramp_steps``, the weight rises in a straight line from 0 at step
    0 to ``weight`` at that step. A policy trained without the cost can be
    so far beyond the limits that the full weight would overwrite it in
    one update.

    SB3 calls no callback when ``learn()`` raises, so code that calls it
    directly must then call :meth:`detach`, or the model stays charged.
    ``train()`` does.
    """

    #: Where the cost starts, in half ranges. The small margin lets a
    #: policy hold an action at its limit for free.
    SOFT_LIMIT = 1.1

    def __init__(self, weight: float, ramp_steps: int = 0, verbose: int = 0) -> None:
        super().__init__(verbose)
        self.weight = _finite_number("action_bound_cost", weight)
        if self.weight < 0.0:
            raise ValueError("action_bound_cost must be nonnegative")
        if type(ramp_steps) is not int or ramp_steps < 0:
            raise ValueError(
                f"action_bound_ramp_steps must be a nonnegative integer, got {ramp_steps!r}"
            )
        self.ramp_steps = ramp_steps
        self._costs: list[torch.Tensor] = []
        self._hook: Any = None

    def _on_training_start(self) -> None:
        model = self.model
        if not isinstance(model, OnPolicyAlgorithm):
            raise ValueError("action_bound_cost applies to on-policy runs only")
        space, dist = model.action_space, model.policy.action_dist
        gaussian = isinstance(dist, DiagGaussianDistribution) or (
            isinstance(dist, StateDependentNoiseDistribution) and dist.bijector is None
        )
        if not gaussian or not isinstance(space, spaces.Box):
            raise ValueError(
                "action_bound_cost needs a Box action space and a Gaussian policy "
                "without squash_output"
            )
        low, high = (
            torch.as_tensor(np.ravel(limit), dtype=torch.float32, device=model.device)
            for limit in (space.low, space.high)
        )
        self._middle, self._half = (high + low) / 2, (high - low) / 2
        self._costs = []
        self.detach()
        self._hook = model.policy.action_net.register_forward_hook(self._charge)

    def _on_step(self) -> bool:
        return True

    def _on_rollout_start(self) -> None:
        self._log()

    def _on_training_end(self) -> None:
        self._log()
        self.detach()

    def _charge(self, _net: torch.nn.Module, _inputs: Any, mean: torch.Tensor) -> None:
        if not mean.requires_grad:  # collecting a rollout or evaluating
            return
        scaled = (mean.detach() - self._middle) / self._half
        excess = scaled - scaled.clamp(-self.SOFT_LIMIT, self.SOFT_LIMIT)
        self._costs.append(excess.square().sum(dim=1).mean())
        weight = self.weight
        if self.ramp_steps:
            weight *= min(1.0, self.num_timesteps / self.ramp_steps)
        if weight:
            extra = 2.0 * weight / len(mean) * excess / self._half
            mean.register_hook(lambda gradient: gradient + extra)

    def _log(self) -> None:
        if self._costs:
            cost = float(torch.stack(self._costs).mean())
            self.logger.record("train/action_bound_cost", cost)
            self._costs = []

    def detach(self) -> None:
        """Stop charging the model. Safe to call at any time."""
        if self._hook is not None:
            self._hook.remove()
            self._hook = None
