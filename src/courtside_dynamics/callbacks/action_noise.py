"""Keep an on-policy run's exploration noise from dying out.

SB3 logs ``train/std``, the mean of ``exp(log_std)``. With
state-dependent exploration (``use_sde``) that is not the spread of the
actions: the noise is summed over the policy's last hidden layer, so the
real spread is several times larger and grows with the layer. This
callback reads the real spread from the policy's own action distribution,
in action units, logs it, and holds it at a floor.
"""

from __future__ import annotations

import math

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


class ActionNoiseFloorCallback(BaseCallback):
    """Log the policy's real action noise and raise it to ``floor``.

    After every update, before the next rollout starts, the policy's
    action standard deviation is measured on up to :attr:`MAX_STATES`
    states of the rollout it just trained on. Each action's typical value
    is the median over those states. An action below ``floor`` has its
    whole ``log_std`` column shifted up, which scales its noise in every
    state by the same factor and puts the median exactly on the floor.
    Actions at or above it are untouched, so a floor that never binds
    changes nothing about the run.

    ``floor=0`` only measures. ``train/action_std`` records the smallest
    of the per-action medians in force for the next rollout. The first
    rollout has nothing to measure yet and is never raised.
    """

    #: States measured per update, spread evenly over the rollout.
    MAX_STATES = 512

    def __init__(self, floor: float, verbose: int = 0) -> None:
        super().__init__(verbose)
        self.floor = _finite_number("action_noise_floor", floor)
        if self.floor < 0.0:
            raise ValueError("action_noise_floor must be nonnegative")
        self._states: np.ndarray | None = None

    def _on_training_start(self) -> None:
        model = self.model
        if not isinstance(model, OnPolicyAlgorithm):
            raise ValueError("action_noise_floor applies to on-policy runs only")
        dist = model.policy.action_dist
        exact = isinstance(dist, DiagGaussianDistribution) or (
            isinstance(dist, StateDependentNoiseDistribution)
            and not dist.use_expln
            and dist.bijector is None
        )
        if not exact or not isinstance(model.observation_space, spaces.Box):
            raise ValueError(
                "action_noise_floor needs a Box observation space and a Gaussian "
                "policy without use_expln or squash_output"
            )
        self._states = None

    def _on_step(self) -> bool:
        return True

    def _on_rollout_end(self) -> None:
        # Copied now: SB3 clears the buffer before the next rollout starts.
        model = self.model
        assert isinstance(model, OnPolicyAlgorithm)
        states = model.rollout_buffer.observations
        states = states.reshape(-1, *model.observation_space.shape)  # type: ignore[misc]
        picked = np.linspace(0, len(states) - 1, min(len(states), self.MAX_STATES))
        self._states = states[picked.astype(int)].copy()

    def _on_rollout_start(self) -> None:
        self._apply()

    def _on_training_end(self) -> None:
        self._apply()

    def action_std(self) -> torch.Tensor:
        """Each action's median standard deviation over the kept states."""
        assert self._states is not None
        policy = self.model.policy
        # SB3 leaves the policy in training mode after the last update.
        policy.set_training_mode(False)
        with torch.no_grad():
            states = torch.as_tensor(self._states, device=self.model.device)
            distribution = policy.get_distribution(states).distribution  # type: ignore[operator]
            return distribution.stddev.median(dim=0).values

    def _apply(self) -> None:
        if self._states is None:
            return
        std = self.action_std()
        low = std < self.floor
        if bool(low.any()):
            model = self.model
            log_std = model.policy.log_std
            assert isinstance(log_std, torch.Tensor)
            shift = torch.where(low, math.log(self.floor) - std.log(), 0.0)
            if log_std.shape[-1] == 1:  # full_std=False shares one column
                shift = shift.max()
            with torch.no_grad():
                log_std += shift
            if getattr(model, "use_sde", False):
                # The exploration matrix in force was drawn before the shift.
                assert model.env is not None
                model.policy.reset_noise(model.env.num_envs)  # type: ignore[operator]
            std = self.action_std()
        self.logger.record("train/action_std", float(std.min()))
