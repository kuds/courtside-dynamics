"""Calibrated three-axis paddle of both court players.

A normalized action targets a position around the home pose, inside the
paddle's whole physical workspace.
"""
from __future__ import annotations

import numpy as np

from courtside_dynamics.envs._base import piecewise_targets


class PaddleInterface:
    """One calibrated paddle: normalized 3-action targets in, ctrl out.

    ``home_x`` is the world x that a zero x-action targets. The instance
    owns its actuator/joint indices, so two paddles in one model each
    write only their own ``ctrl`` entries. Callers must have run
    mj_forward before constructing.
    """

    def __init__(
        self,
        model,
        data,
        *,
        home_x: float,
        joint_names: tuple[str, str, str],
        actuator_names: tuple[str, str, str],
        head_body_name: str,
    ) -> None:
        self.head_body_name = head_body_name
        self._actuator_indices = np.array(
            [int(model.actuator(name).id) for name in actuator_names],
            dtype=np.intp,
        )
        self._x_qposadr = int(model.joint(joint_names[0]).qposadr[0])
        self._dofadrs = tuple(int(model.joint(name).dofadr[0]) for name in joint_names)

        # World-space origin of the x slide: body x at the current pose
        # minus the joint's current qpos.
        self._x_origin = float(data.body(head_body_name).xpos[0]) - float(
            data.qpos[self._x_qposadr]
        )
        limits = model.actuator_ctrlrange[self._actuator_indices]
        self._control_low = limits[:, 0].astype(np.float64)
        self._control_high = limits[:, 1].astype(np.float64)
        self._physical_world_range = (
            self._x_origin + float(self._control_low[0]),
            self._x_origin + float(self._control_high[0]),
        )
        self._control_home = np.array([home_x - self._x_origin, 0.0, 0.0])

    @property
    def physical_world_range(self) -> tuple[float, float]:
        """World-space x span the paddle can physically reach."""
        return self._physical_world_range

    def position(self, data) -> np.ndarray:
        """Read the current head pose without exposing a mutable MuJoCo view."""
        return data.body(self.head_body_name).xpos.copy()

    def velocity(self, data) -> np.ndarray:
        """The x, y and z slides carry the head's world-frame velocity."""
        return data.qvel[list(self._dofadrs)]

    def world_x(self, data) -> float:
        """Current world x of the paddle head."""
        return self._x_origin + float(data.qpos[self._x_qposadr])

    def targets(self, normalized: np.ndarray) -> np.ndarray:
        """Clip a normalized [-1, 1]^3 action and map it to ctrl values."""
        normalized = np.asarray(normalized, dtype=np.float64)
        if normalized.shape != (3,):
            raise ValueError(
                f"action must have shape (3,), got {normalized.shape}"
            )
        if not bool(np.isfinite(normalized).all()):
            raise ValueError("action must contain only finite values")
        return piecewise_targets(
            np.clip(normalized, -1.0, 1.0),
            self._control_low,
            self._control_home,
            self._control_high,
        )

    def apply(self, data, normalized: np.ndarray) -> np.ndarray:
        """Write :meth:`targets` into this paddle's ctrl entries."""
        targets = self.targets(normalized)
        data.ctrl[self._actuator_indices] = targets
        return targets
