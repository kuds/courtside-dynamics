"""Calibrated three-axis paddle shared by WallBall and both court players.

The caller chooses a world-space x mapping. A normalized action targets
a position around a movable home pivot. An optional fence clamps that
target without changing the scale. Joint damping controls the power
ceiling and can be restored to the compiled XML value.
"""
from __future__ import annotations

import numpy as np

from courtside_dynamics.envs._base import piecewise_targets


class PaddleInterface:
    """One calibrated paddle: normalized 3-action targets in, ctrl out.

    Parameters mirror the WallBall kwargs they were extracted from:

    - ``home_x``: world x that a zero x-action targets (the mapping
      pivot; movable later via :meth:`set_home_x`).
    - ``x_target_range``: world-space span the normalized x action maps
      onto; ``None`` uses the full physical workspace. Must lie within
      the physical workspace, and ``home_x`` within it.
    - ``x_fence``: optional world-space clamp applied to the *target*
      (not the mapping): in-fence actions mean the same thing whatever
      the fence, only where out-of-fence targets saturate moves.
    - ``joint_damping``: per-instance slide-damping override; ``None``
      keeps the XML value (captured at construction and restorable).

    The instance owns its actuator/joint indices, so two paddles in one
    model each write only their own ``ctrl`` entries.
    """

    def __init__(
        self,
        model,
        data,
        *,
        home_x: float,
        joint_names: tuple[str, str, str] = (
            "paddle_slide_x",
            "paddle_slide_y",
            "paddle_slide_z",
        ),
        actuator_names: tuple[str, str, str] = (
            "paddle_target_x",
            "paddle_target_y",
            "paddle_target_z",
        ),
        head_body_name: str = "paddle_head",
        x_target_range: tuple[float, float] | None = None,
        x_fence: tuple[float, float] | None = None,
        joint_damping: float | None = None,
    ) -> None:
        self.model = model
        self.joint_names = tuple(joint_names)
        self.actuator_names = tuple(actuator_names)
        self.head_body_name = head_body_name

        self._actuator_indices = np.array(
            [int(model.actuator(name).id) for name in self.actuator_names],
            dtype=np.intp,
        )
        self._x_qposadr = int(model.joint(self.joint_names[0]).qposadr[0])
        self._dofadrs = tuple(
            int(model.joint(name).dofadr[0]) for name in self.joint_names
        )
        # Capture the compiled damping before applying any override.
        self._xml_damping = tuple(
            float(model.dof_damping[dofadr]) for dofadr in self._dofadrs
        )

        # World-space origin of the x slide: body x at the CURRENT
        # (assumed home/keyframe) pose minus the joint's current qpos —
        # the same resolution WallBallEnv performs after mj_forward.
        # Callers must have run mj_forward before constructing.
        x_joint_qpos = float(data.qpos[self._x_qposadr])
        self._x_origin = (
            float(data.body(head_body_name).xpos[0]) - x_joint_qpos
        )

        ctrl_low = np.array(
            [
                float(model.actuator_ctrlrange[index, 0])
                for index in self._actuator_indices
            ]
        )
        ctrl_high = np.array(
            [
                float(model.actuator_ctrlrange[index, 1])
                for index in self._actuator_indices
            ]
        )
        self._physical_world_range = (
            self._x_origin + float(ctrl_low[0]),
            self._x_origin + float(ctrl_high[0]),
        )
        self._control_low = ctrl_low
        self._control_high = ctrl_high
        self._control_home = np.zeros(3, dtype=np.float64)

        self._home_x = float(home_x)
        self._x_fence: tuple[float, float] | None = None
        self._joint_damping: float | None = None
        self.set_x_target_range(x_target_range)  # validates home too
        self.set_fence(x_fence)
        self.set_damping(joint_damping)

    # -- world-space views ------------------------------------------------

    @property
    def home_x(self) -> float:
        """World x that a zero x-action maps to (the mapping pivot)."""
        return self._home_x

    @property
    def x_target_range(self) -> tuple[float, float]:
        """World-space span the normalized x action maps onto."""
        return self._x_target_range

    @property
    def x_fence(self) -> tuple[float, float] | None:
        """World-space clamp on the x position target; None disables."""
        return self._x_fence

    @property
    def physical_world_range(self) -> tuple[float, float]:
        """World-space span the paddle can physically reach."""
        return self._physical_world_range

    @property
    def joint_damping(self) -> float | None:
        """Per-instance slide damping; ``None`` keeps the XML value."""
        return self._joint_damping

    def position(self, data) -> np.ndarray:
        """Read the current head pose without exposing a mutable MuJoCo view."""
        return data.body(self.head_body_name).xpos.copy()

    def velocity(self, data) -> np.ndarray:
        """The x, y and z slides carry the head's world-frame velocity."""
        return data.qvel[list(self._dofadrs)]

    def world_x(self, data) -> float:
        """Current world x of the paddle head."""
        return self._x_origin + float(data.qpos[self._x_qposadr])

    def qpos_x_for_world(self, world_x: float) -> float:
        """Convert a world x to the x slide's qpos coordinate."""
        return float(world_x) - self._x_origin

    @property
    def reachable_world_range(self) -> tuple[float, float]:
        """Project the calibrated x controls back to the current world lane."""
        low = float(self._x_origin + self._control_low[0])
        high = float(self._x_origin + self._control_high[0])
        if self._x_fence is not None:
            low = max(low, self._x_fence[0])
            high = min(high, self._x_fence[1])
        return low, high

    def reset_x(
        self, qpos: np.ndarray, init_qpos: np.ndarray, *, start_x: float | None
    ) -> None:
        """Keep the sampled x noise while relocating the home pose.

        An explicit start can be anywhere in the physical workspace.
        Otherwise clamp to the configured action range. Enforce the
        current fence in either case.
        """
        index = self._x_qposadr
        noise = qpos[index] - init_qpos[index]
        if start_x is None:
            start = self._control_home[0]
            low, high = self._control_low[0], self._control_high[0]
        else:
            start = self.qpos_x_for_world(start_x)
            low, high = map(self.qpos_x_for_world, self.physical_world_range)
        if self._x_fence is not None:
            low = max(low, self.qpos_x_for_world(self._x_fence[0]))
            high = min(high, self.qpos_x_for_world(self._x_fence[1]))
        qpos[index] = np.clip(start + noise, low, high)

    def _world_range(
        self, name: str, value: tuple[float, float]
    ) -> tuple[float, float]:
        if len(value) != 2:
            raise ValueError(f"{name} must contain two values")
        low, high = float(value[0]), float(value[1])
        if not np.isfinite((low, high)).all():
            raise ValueError(f"{name} must be finite")
        if low >= high:
            raise ValueError(f"{name} must be strictly increasing")
        physical = self.physical_world_range
        if low < physical[0] - 1e-9 or high > physical[1] + 1e-9:
            raise ValueError(
                f"{name} must stay within the physical world-space range "
                f"{physical}, got {(low, high)}"
            )
        return low, high

    # -- schedulable knobs ------------------------------------------------

    def set_x_target_range(
        self, value: tuple[float, float] | None
    ) -> None:
        """Use the full physical workspace by default on a fresh court.

        WallBall supplies its explicit historical range, even on the
        wider true-baseline XML.
        """
        target = (
            self._physical_world_range
            if value is None
            else self._world_range("paddle_x_target_range", value)
        )
        self._check_home(self._home_x, target)
        self._x_target_range = target
        self._control_low[0] = target[0] - self._x_origin
        self._control_high[0] = target[1] - self._x_origin
        self._control_home[0] = self._home_x - self._x_origin

    @staticmethod
    def _check_home(home: float, target: tuple[float, float]) -> None:
        if not np.isfinite(home):
            raise ValueError("paddle_home_x must be finite")
        if not target[0] - 1e-9 <= home <= target[1] + 1e-9:
            raise ValueError(
                "paddle_home_x must lie inside paddle_x_target_range; "
                f"got home {home} and range {target}"
            )

    def set_home_x(self, value: float) -> None:
        """Move the mapping pivot and its derived control together."""
        home = float(value)
        self._check_home(home, self._x_target_range)
        self._home_x = home
        self._control_home[0] = home - self._x_origin

    def set_fence(self, value: tuple[float, float] | None) -> None:
        """Clamp x position targets to a world-space window."""
        self._x_fence = (
            None if value is None else self._world_range("paddle_x_fence", value)
        )

    def set_damping(self, value: float | None) -> None:
        """Override the slide damping (``None`` restores the XML value).

        Terminal velocity under the position servo's force cap is
        (force cap / damping), so this knob IS the paddle's calibrated
        power ceiling — the probe battery froze damping 8 for the
        paddle court.
        """
        if value is not None and (
            not np.isfinite(value) or float(value) <= 0.0
        ):
            raise ValueError(
                "paddle_joint_damping must be None or finite and positive"
            )
        self._joint_damping = None if value is None else float(value)
        for dofadr, xml_default in zip(
            self._dofadrs, self._xml_damping, strict=True
        ):
            self.model.dof_damping[dofadr] = (
                xml_default
                if self._joint_damping is None
                else self._joint_damping
            )

    # -- the control mapping ----------------------------------------------

    def targets(self, normalized: np.ndarray) -> np.ndarray:
        """Map a normalized [-1, 1]^3 action to this paddle's ctrl values.

        Clip, map around home, then fence-clamp the x target.
        """
        normalized = np.asarray(normalized, dtype=np.float64)
        if normalized.shape != (3,):
            raise ValueError(
                f"action must have shape (3,), got {normalized.shape}"
            )
        if not bool(np.isfinite(normalized).all()):
            raise ValueError("action must contain only finite values")
        normalized = np.clip(normalized, -1.0, 1.0)
        targets = piecewise_targets(
            normalized,
            self._control_low,
            self._control_home,
            self._control_high,
        )
        if self._x_fence is not None:
            targets[0] = np.clip(
                targets[0],
                self._x_fence[0] - self._x_origin,
                self._x_fence[1] - self._x_origin,
            )
        return targets

    def apply(self, data, normalized: np.ndarray) -> np.ndarray:
        """Write :meth:`targets` into this paddle's ctrl entries."""
        targets = self.targets(normalized)
        data.ctrl[self._actuator_indices] = targets
        return targets
