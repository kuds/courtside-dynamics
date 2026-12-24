"""PaddleInterface extraction and the paddle-court prototype (P4).

Three concerns, in dependency order:

1. The shared ``PaddleInterface`` preserves WallBall's calibrated
   control mapping and each court player's distinct physical range.
2. The prototype scene wires the probe-frozen court through the shared
   rules/events machinery without robots.
3. Probe P4 (design_paddle_tennis.md §6): a mirrored state produces
   bit-for-bit mirrored side-relative observations, mirrored actions
   produce exactly mirrored control targets, and mirrored dynamics stay
   mirrored through real physics.
"""
from __future__ import annotations

import mujoco
import numpy as np
import pytest

from courtside_dynamics.envs import WallBallEnv
from courtside_dynamics.envs._paddle import PaddleInterface
from courtside_dynamics.envs._paddle_court import (
    PADDLE_COURT,
    PADDLE_HOME_X,
    PADDLE_LOCAL_X_RANGE,
    PADDLE_LOCAL_Y_SPAN,
    PADDLE_LOCAL_Z,
    PaddleCourtScene,
    PaddleCourtServe,
)
from courtside_dynamics.envs.tennis_rules import CourtSide


class TestPaddleInterface:
    """Independent reference for the WallBall mapping before delegation."""

    @pytest.mark.parametrize(
        ("kwargs", "lane", "home", "fence"),
        [
            ({}, (-4.7, 0.3), -1.7, None),
            (
                {
                    "paddle_home_x": -2.5,
                    "paddle_x_target_range": (-4.0, 0.0),
                    "paddle_x_fence": (-3.5, -1.0),
                    "paddle_joint_damping": 8.0,
                },
                (-4.0, 0.0), -2.5, (-3.5, -1.0),
            ),
            (
                {"paddle_x_target_range": (-8.2, 0.3)},
                (-8.2, 0.3), -1.7, None,
            ),
        ],
        ids=["default", "fenced", "true-baseline"],
    )
    def test_wall_ball_control_calibration(self, kwargs, lane, home, fence):
        with WallBallEnv(**kwargs) as env:
            assert env.paddle_x_target_range == lane
            assert env._paddle.physical_world_range == pytest.approx((-8.2, 0.3))
            assert env._paddle.reachable_world_range == pytest.approx(fence or lane)
            assert env.paddle_home_x == home
            assert env.paddle_x_fence == fence
            origin = -1.7
            low = np.array([lane[0] - origin, -3.0, -0.9])
            high = np.array([lane[1] - origin, 3.0, 2.0])
            rng = np.random.default_rng(7)
            actions = np.vstack([
                np.repeat(np.linspace(-1, 1, 5)[:, None], 3, axis=1),
                rng.uniform(-1.2, 1.2, size=(50, 3)),
            ]).astype(np.float32)
            for target_home in (home, -2.8):
                env.paddle_home_x = target_home
                pivot = np.array([target_home - origin, 0.0, 0.0])
                for action in actions:
                    value = np.clip(action.astype(np.float64), -1.0, 1.0)
                    span = np.where(value >= 0, high - pivot, pivot - low)
                    expected = pivot + value * span
                    if fence is not None:
                        expected[0] = np.clip(
                            expected[0], fence[0] - origin, fence[1] - origin
                        )
                    np.testing.assert_array_equal(env._action_to_controls(action), expected)

    def test_wall_ball_default_and_full_range_are_distinct(self):
        with WallBallEnv() as env:
            physical = PaddleInterface(env.model, env.data, home_x=-1.7)
            assert physical.x_target_range == physical.physical_world_range
            assert env.paddle_x_target_range == (-4.7, 0.3)
            assert physical.x_target_range[0] < env.paddle_x_target_range[0]

    def test_validation_matches_wall_ball_contracts(self):
        env = WallBallEnv()
        try:
            interface = env._paddle
            with pytest.raises(ValueError, match="must stay within"):
                interface.set_x_target_range((-9.0, 0.3))
            with pytest.raises(ValueError, match="must lie inside"):
                interface.set_home_x(2.0)
            with pytest.raises(ValueError, match="strictly increasing"):
                interface.set_fence((-1.0, -2.0))
            with pytest.raises(ValueError, match="finite and positive"):
                interface.set_damping(0.0)
            with pytest.raises(ValueError, match="two values"):
                interface.set_x_target_range((-4.0, -2.0, 0.0))
            with pytest.raises(ValueError, match="strictly increasing"):
                interface.set_x_target_range((-2.0, -2.0))
            # Damping override writes and None restores the XML value.
            dofadr = int(env.unwrapped.model.joint("paddle_slide_x").dofadr[0])
            xml_value = float(env.unwrapped.model.dof_damping[dofadr])
            interface.set_damping(9.0)
            assert float(env.unwrapped.model.dof_damping[dofadr]) == 9.0
            interface.set_damping(None)
            assert float(env.unwrapped.model.dof_damping[dofadr]) == xml_value
        finally:
            env.close()


def _mirror_scene_state(
    source: PaddleCourtScene, target: PaddleCourtScene
) -> None:
    """Write the exact 180-degree rotation of ``source`` into ``target``.

    The court rotation swaps the paddle roles: side B's slides in the
    target take the mirror of side A's in the source (their bases and
    ranges are exact mirrors, so the mirrored world pose is
    ``qpos' = -qpos`` for x/y and identical z), and vice versa.

    The ball rotates with the court, so its local angular velocity
    stays unchanged. Left-multiply its orientation by the court turn.
    """
    src, dst = source.data, target.data
    model = source.model
    for a_joint, b_joint in (
        ("player_a_slide_x", "player_b_slide_x"),
        ("player_a_slide_y", "player_b_slide_y"),
        ("player_a_slide_z", "player_b_slide_z"),
    ):
        sign = -1.0 if a_joint.endswith(("_x", "_y")) else 1.0
        for one, other in ((a_joint, b_joint), (b_joint, a_joint)):
            qposadr = int(model.joint(one).qposadr[0])
            dofadr = int(model.joint(one).dofadr[0])
            other_qposadr = int(model.joint(other).qposadr[0])
            other_dofadr = int(model.joint(other).dofadr[0])
            dst.qpos[other_qposadr] = sign * src.qpos[qposadr]
            dst.qvel[other_dofadr] = sign * src.qvel[dofadr]
    ball_q = source._ball_qposadr
    ball_d = source._ball_dofadr
    dst.qpos[ball_q : ball_q + 7] = src.qpos[ball_q : ball_q + 7]
    dst.qpos[ball_q] = -src.qpos[ball_q]
    dst.qpos[ball_q + 1] = -src.qpos[ball_q + 1]
    dst.qvel[ball_d : ball_d + 6] = src.qvel[ball_d : ball_d + 6]
    dst.qvel[ball_d] = -src.qvel[ball_d]
    dst.qvel[ball_d + 1] = -src.qvel[ball_d + 1]
    mujoco.mju_mulQuat(
        dst.qpos[ball_q + 3 : ball_q + 7],
        np.array([0.0, 0.0, 0.0, 1.0]),
        src.qpos[ball_q + 3 : ball_q + 7],
    )
    mujoco.mj_forward(target.model, target.data)


def _randomize_scene(scene: PaddleCourtScene, rng: np.random.Generator):
    data, model = scene.data, scene.model
    for name, low, high in (
        ("player_a_slide_x", -1.0, 1.0),
        ("player_a_slide_y", -1.5, 1.5),
        ("player_a_slide_z", -0.5, 0.5),
        ("player_b_slide_x", -1.0, 1.0),
        ("player_b_slide_y", -1.5, 1.5),
        ("player_b_slide_z", -0.5, 0.5),
    ):
        qposadr = int(model.joint(name).qposadr[0])
        dofadr = int(model.joint(name).dofadr[0])
        data.qpos[qposadr] = rng.uniform(low, high)
        data.qvel[dofadr] = rng.uniform(-1.0, 1.0)
    ball_q, ball_d = scene._ball_qposadr, scene._ball_dofadr
    data.qpos[ball_q : ball_q + 3] = [
        rng.uniform(-5.0, 5.0),
        rng.uniform(-3.0, 3.0),
        rng.uniform(0.3, 2.5),
    ]
    data.qpos[ball_q + 3 : ball_q + 7] = [1.0, 0.0, 0.0, 0.0]
    data.qvel[ball_d : ball_d + 3] = rng.uniform(-8.0, 8.0, size=3)
    data.qvel[ball_d + 3 : ball_d + 6] = rng.uniform(-20.0, 20.0, size=3)
    mujoco.mj_forward(model, data)


class TestPaddleCourtPrototype:
    def test_observation_names_pin_the_candidate_layout(self):
        from courtside_dynamics.envs._paddle_court import (
            PADDLE_COURT_OBSERVATION_NAMES,
        )

        scene = PaddleCourtScene()
        for side in (CourtSide.A, CourtSide.B):
            assert scene.observation(side).shape == (
                len(PADDLE_COURT_OBSERVATION_NAMES),
            )

    def test_scene_wires_the_shared_machinery_without_robots(self):
        scene = PaddleCourtScene()
        assert not scene.index.humanoid_a_geoms
        assert not scene.index.humanoid_b_geoms
        assert scene.index.racket_a_geoms and scene.index.racket_b_geoms
        assert scene.rules.court is PADDLE_COURT
        assert scene.sampler.court is PADDLE_COURT
        # Probe-frozen paddle calibration: damping 8 baked into the XML.
        for joint in ("player_a_slide_x", "player_b_slide_x"):
            dofadr = int(scene.model.joint(joint).dofadr[0])
            assert float(scene.model.dof_damping[dofadr]) == 8.0

    @pytest.mark.parametrize("side", list(CourtSide))
    def test_python_workspace_matches_the_compiled_court(self, side):
        """The scripted players read these constants, the paddles the XML."""
        model = PaddleCourtScene().model
        player = f"player_{side.label}"
        z_base, z_low, z_high = PADDLE_LOCAL_Z
        base = np.array([-PADDLE_HOME_X, 0.0, z_base])
        # Slide limits around the base.
        limits = np.array(
            [
                [x + PADDLE_HOME_X for x in PADDLE_LOCAL_X_RANGE],
                [-PADDLE_LOCAL_Y_SPAN, PADDLE_LOCAL_Y_SPAN],
                [z_low, z_high],
            ]
        )
        if side is CourtSide.B:  # Side A turned by 180 degrees.
            base[:2] *= -1
            limits[:2] = -limits[:2, ::-1]
        np.testing.assert_allclose(model.body(f"{player}_paddle_base").pos, base)
        joints = [model.joint(f"{player}_slide_{axis}") for axis in "xyz"]
        motors = [model.actuator(f"{player}_target_{axis}") for axis in "xyz"]
        np.testing.assert_allclose([joint.range for joint in joints], limits)
        np.testing.assert_allclose([motor.ctrlrange for motor in motors], limits)

    @pytest.mark.parametrize(
        "names",
        [
            (
                "court_line_baseline_a",
                "court_line_baseline_b",
                "court_line_side_left",
                "court_line_side_right",
            ),
            (
                "court_tennis_baseline_a",
                "court_tennis_baseline_b",
                "court_tennis_singles_left",
                "court_tennis_singles_right",
            ),
        ],
        ids=["diagnostic", "tennis"],
    )
    def test_boundary_lines_paint_inside_the_rules_boundary(self, names):
        """A line ball is in (the rules' convention), so a boundary
        line belongs to the court: its outer edge sits exactly on the
        rules boundary. The diagnostic lines used to be centred on it,
        painting half their width out of bounds. Render-only sites --
        and never collidable."""
        scene = PaddleCourtScene()
        baseline_a, baseline_b, side_left, side_right = (
            scene.model.site(name) for name in names
        )
        for site, axis, sign, bound in (
            (baseline_a, 0, -1.0, PADDLE_COURT.half_length),
            (baseline_b, 0, 1.0, PADDLE_COURT.half_length),
            (side_left, 1, -1.0, PADDLE_COURT.half_width),
            (side_right, 1, 1.0, PADDLE_COURT.half_width),
        ):
            centre = sign * float(site.pos[axis])
            half_width = float(site.size[axis])
            assert centre + half_width == pytest.approx(bound, abs=1e-9)
            assert centre - half_width < bound
        site_names = {scene.model.site(i).name for i in range(scene.model.nsite)}
        geom_names = {scene.model.geom(i).name for i in range(scene.model.ngeom)}
        assert set(names) <= site_names
        assert not set(names) & geom_names

    def test_serve_launches_a_legal_feed_that_the_rules_score(self):
        scene = PaddleCourtScene()
        rng = np.random.default_rng(0)
        position, velocity = scene.serve(
            PaddleCourtServe(), serving_side=CourtSide.A, rng=rng
        )
        assert position[0] < 0 and velocity[0] > 0
        crossed = False
        for step in range(400):
            batch = scene.step_control_frame(step)
            transition = scene.rules.advance(
                batch.events, contact_peaks=batch.contact_peaks
            )
            crossed = crossed or transition.after.net_crossing_count > 0
            if transition.after.terminated:
                break
        assert crossed, "the seeded serve must cross the net"
        assert transition.after.terminated, (
            "an unreturned serve must terminate through the rules"
        )

    def test_serve_config_validates_through_the_shared_feed_contract(self):
        with pytest.raises(ValueError, match="serve.*one court half"):
            PaddleCourtServe(start_distance_from_net=7.0)  # > 6.5 half
        with pytest.raises(ValueError, match="speed must remain positive"):
            PaddleCourtServe(speed=1.0, speed_noise=2.0)
        with pytest.raises(ValueError, match="angle noise"):
            PaddleCourtServe(lateral_noise_degrees=-1.0)

    def test_a_straight_serve_changes_only_the_sideways_angle(self):
        full, straight = PaddleCourtServe(), PaddleCourtServe(lateral_noise_degrees=0.0)
        rngs = [np.random.default_rng(12700) for _ in range(2)]
        for side in (CourtSide.A, CourtSide.B) * 12:
            start, velocity = full.draw(side, rngs[0])
            same_start, level = straight.draw(side, rngs[1])
            np.testing.assert_array_equal(start, same_start)
            assert velocity[1] != 0 and level[1] == 0
            assert velocity[2] == level[2]
            assert np.linalg.norm(velocity) == pytest.approx(np.linalg.norm(level))
        # Both draw the same random numbers, so later feeds stay paired too.
        assert rngs[0].bit_generator.state == rngs[1].bit_generator.state


class TestP4MirroringIdentity:
    """design_paddle_tennis.md §6 P4, on the candidate contracts."""

    def test_mirrored_states_produce_identical_observations(self):
        """obs(A, S) == obs(B, mirror(S)) bit-for-bit, over many states."""
        scene = PaddleCourtScene()
        mirrored = PaddleCourtScene()
        rng = np.random.default_rng(8100)
        for _ in range(25):
            _randomize_scene(scene, rng)
            _mirror_scene_state(scene, mirrored)
            obs_a = scene.observation(CourtSide.A)
            obs_b = mirrored.observation(CourtSide.B)
            assert np.array_equal(obs_a, obs_b)
            # And the other pairing: B's view of S == A's view of mirror(S).
            assert np.array_equal(
                scene.observation(CourtSide.B),
                mirrored.observation(CourtSide.A),
            )

    def test_rotated_spin_agrees_with_mujoco_and_both_mirrored_views(self):
        scene, mirrored = PaddleCourtScene(), PaddleCourtScene()
        rng = np.random.default_rng(230)
        for _ in range(10):
            _randomize_scene(scene, rng)
            q = scene._ball_qposadr + 3
            quat = rng.normal(size=4)
            scene.data.qpos[q : q + 4] = quat / np.linalg.norm(quat)
            mujoco.mj_forward(scene.model, scene.data)
            _mirror_scene_state(scene, mirrored)
            velocity = np.empty(6)
            mujoco.mj_objectVelocity(
                scene.model, scene.data, mujoco.mjtObj.mjOBJ_BODY,
                scene.model.body("ball").id, velocity, 0,
            )
            for side, signs in ((CourtSide.A, [1, 1, 1]), (CourtSide.B, [-1, -1, 1])):
                obs = scene.observation(side)
                np.testing.assert_allclose(obs[6:9], velocity[:3] * signs, atol=1e-12)
                np.testing.assert_allclose(obs, mirrored.observation(side.opponent), atol=1e-12)

    def test_mirrored_actions_produce_mirrored_targets(self):
        """The same side-local action commands the exact court-mirrored
        world target through either paddle (sign-exact in IEEE)."""
        scene = PaddleCourtScene()
        rng = np.random.default_rng(11)
        for _ in range(50):
            local_action = rng.uniform(-1.0, 1.0, size=3)
            targets_a = scene.apply_action(CourtSide.A, local_action)
            targets_b = scene.apply_action(CourtSide.B, local_action)
            # x targets are in each paddle's qpos space; add the
            # origins back to compare world-space targets, which must
            # mirror exactly.
            a_world_x = (
                targets_a[0] + scene.paddles[CourtSide.A]._x_origin
            )
            b_world_x = (
                targets_b[0] + scene.paddles[CourtSide.B]._x_origin
            )
            assert a_world_x == -b_world_x
            assert targets_a[1] == -targets_b[1]
            assert targets_a[2] == targets_b[2]

    def test_mirrored_dynamics_stay_mirrored_through_physics(self):
        """Playing the same side-local policy from mirrored states keeps
        the trajectories mirrored through real contact-rich physics.

        Not asserted bit-for-bit: MuJoCo's constraint assembly orders
        the two paddles' contacts differently on the two sides, so
        float association can differ at the ulp level. The tolerance is
        far below anything a policy or the rules machinery can resolve;
        the measured drift is recorded in the P3/P4 probe doc.
        """
        scene = PaddleCourtScene()
        mirrored = PaddleCourtScene()
        rng = np.random.default_rng(8150)
        policy_rng = np.random.default_rng(9)
        for _ in range(5):
            _randomize_scene(scene, rng)
            _mirror_scene_state(scene, mirrored)
            actions = policy_rng.uniform(-1.0, 1.0, size=(40, 3))
            for local_action in actions:
                scene.apply_action(CourtSide.A, local_action)
                scene.apply_action(
                    CourtSide.B, np.array([0.1, -0.2, 0.0])
                )
                mirrored.apply_action(CourtSide.B, local_action)
                mirrored.apply_action(
                    CourtSide.A, np.array([0.1, -0.2, 0.0])
                )
                for _ in range(5):
                    mujoco.mj_step(scene.model, scene.data)
                    mujoco.mj_step(mirrored.model, mirrored.data)
            ball = scene.ball_position()
            ball_m = mirrored.ball_position()
            assert ball[0] == pytest.approx(-ball_m[0], abs=1e-6)
            assert ball[1] == pytest.approx(-ball_m[1], abs=1e-6)
            assert ball[2] == pytest.approx(ball_m[2], abs=1e-6)


class TestP3Harness:
    """The serve-rules probe harness (tools/paddle_tennis_probes.py)."""

    def test_quick_sweep_produces_paired_alternation_cells(self):
        from tools.paddle_tennis_probes import (
            format_report,
            sweep_serve_rules,
        )

        cells = sweep_serve_rules(quick=True)
        # One config, both serving sides, sharing a seed block.
        assert len(cells) == 2
        sides = {cell.serving_side for cell in cells}
        assert sides == {CourtSide.A, CourtSide.B}
        # P4's mirror identity, observed end to end: the alternation
        # twin must reproduce the primary cell's statistics.
        primary, twin = cells
        assert primary.legal_serve_rate == twin.legal_serve_rate
        assert primary.mean_crossings == twin.mean_crossings
        report = format_report(cells)
        assert "| depth | speed | elev | side |" in report

    def test_lead_charge_controller_yields_parks_and_charges(self):
        from tools.paddle_tennis_probes import lead_charge_local_action

        # Outgoing ball: neutral yield (exactly zero action).
        outgoing = lead_charge_local_action(
            np.array([-3.0, 0.5, 1.5]),
            np.array([6.0, 0.0, 2.0]),
            np.array([-1.7, 0.0, 1.2]),
        )
        assert np.array_equal(outgoing, np.zeros(3))
        # Incoming far ball: hold the home column, track y.
        waiting = lead_charge_local_action(
            np.array([3.0, 1.0, 2.0]),
            np.array([-8.0, 0.0, 1.0]),
            np.array([-1.7, 0.0, 1.2]),
        )
        assert waiting[0] == pytest.approx(0.0)
        assert waiting[1] > 0.0
        # Incoming ball inside the commit gap: swing toward the net.
        charging = lead_charge_local_action(
            np.array([-1.2, 0.0, 1.4]),
            np.array([-7.0, 0.0, -1.0]),
            np.array([-1.7, 0.0, 1.2]),
        )
        assert charging[0] > 0.0


@pytest.mark.parametrize("side", list(CourtSide))
def test_probe_and_live_court_share_physical_channels_and_controls(side):
    """Both sides keep their own XML limits and the same local calibration."""
    from courtside_dynamics.envs import PaddleTennisEnv
    from courtside_dynamics.envs._paddle_court import (
        FORWARD_LIMIT,
        LEAD_S,
        PADDLE_COURT_OBSERVATION_NAMES,
    )

    scene = PaddleCourtScene()
    with PaddleTennisEnv() as env:
        env.reset(seed=42)
        assert env.observation_names[:24] == PADDLE_COURT_OBSERVATION_NAMES
        offset = 0 if side is CourtSide.A else 3
        sign = 1 if side is CourtSide.A else -1
        for value in (-1.0, -0.5, 0.0, 0.5, 1.0):
            action = np.full(3, value)
            action.flags.writeable = False
            env._apply_side_action(side, action)
            measured = scene.apply_action(side, action)
            np.testing.assert_array_equal(env.data.ctrl[offset : offset + 3], measured)
            expected = np.array([
                sign * (5.8 if value < 0 else 1.6), sign * 3.0, 0.9 if value < 0 else 2.0
            ]) * value
            # The paddle stands at home, so forward targets reach the limit.
            expected[0] = sign * min(sign * expected[0], FORWARD_LIMIT * LEAD_S)
            np.testing.assert_allclose(measured, expected, atol=1e-14, rtol=0)

        for _ in range(8):
            env.step(np.array([0.1, 0.2, -0.1]))
            # Match the cached body poses as well as qpos and qvel.
            mujoco.mj_forward(env.model, env.data)
            scene.data.qpos[:] = env.data.qpos
            scene.data.qvel[:] = env.data.qvel
            mujoco.mj_forward(scene.model, scene.data)
            before = scene.data.qvel.copy()
            np.testing.assert_array_equal(
                scene.observation(side), env.observation_for_side(side)[:24]
            )
            np.testing.assert_array_equal(scene.data.qvel, before)
