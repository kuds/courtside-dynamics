"""Smoke tests for the Courtside Dynamics environments.

These tests are intentionally short. They catch three classes of bug:

1. The env doesn't construct at all (XML, observation space, MujocoEnv init).
2. The env violates the Gymnasium API (caught by ``check_env``).
3. The reward function pays when it shouldn't or stays silent when it
   should pay (the random rollout below plus the targeted
   ``TestBallBounceEvents`` suite).
"""
from __future__ import annotations

import importlib

import numpy as np
import pytest

import courtside_dynamics  # noqa: F401  (triggers registration)
from courtside_dynamics.envs import (
    BallBalanceEnv,
    BallBounceEnv,
    HumanoidTennisCoopEnv,
    PaddleTennisEnv,
)

ENV_CLASSES = [
    BallBalanceEnv,
    BallBounceEnv,
    PaddleTennisEnv,
    HumanoidTennisCoopEnv,
]

# Construction kwargs mirroring what each notebook uses at training time.
# Contact-force thresholds are kept aligned with the corresponding recipes.
ENV_CLASSES_WITH_KWARGS = [
    (BallBalanceEnv, {}),
    (BallBounceEnv, {"min_force": 100.0}),
    (PaddleTennisEnv, {}),
    (HumanoidTennisCoopEnv, {}),
]


def _seeded_reset(env, seed=0):
    """``env.reset(seed=seed)`` with the action space seeded to match.

    ``reset(seed=...)`` seeds the env's own RNG only: the action space
    keeps a separate, unseeded generator, so ``action_space.sample()``
    rollouts drew different actions on every run and a NaN one of them
    found could never be replayed (2026-08-28 review section 3).
    """
    result = env.reset(seed=seed)
    env.action_space.seed(seed)
    return result


@pytest.mark.parametrize("env_cls,kwargs", ENV_CLASSES_WITH_KWARGS)
def test_random_rollouts_replay_exactly(env_cls, kwargs):
    """Two runs of the random-rollout procedure draw the same actions
    and observations, so any failure they find is reproducible."""

    def rollout():
        env = env_cls(**kwargs)
        try:
            obs, _ = _seeded_reset(env)
            actions, observations = [], [obs]
            for _ in range(5):
                action = env.action_space.sample()
                obs, *_ = env.step(action)
                actions.append(action)
                observations.append(obs)
            return np.stack(actions), np.stack(observations)
        finally:
            env.close()

    first_actions, first_observations = rollout()
    second_actions, second_observations = rollout()
    assert np.array_equal(first_actions, second_actions)
    assert np.array_equal(first_observations, second_observations)


@pytest.mark.parametrize("env_cls,kwargs", ENV_CLASSES_WITH_KWARGS)
def test_env_constructs_and_steps(env_cls, kwargs):
    env = env_cls(**kwargs)
    try:
        obs, info = _seeded_reset(env)
        assert obs.shape == env.observation_space.shape
        for _ in range(5):
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            assert obs.shape == env.observation_space.shape
            assert np.isfinite(reward)
    finally:
        env.close()


@pytest.mark.parametrize("env_cls", ENV_CLASSES)
def test_env_passes_sb3_check_env(env_cls):
    """Run the Stable-Baselines3 env checker on each env."""
    sb3_env_checker = importlib.import_module(
        "stable_baselines3.common.env_checker"
    )
    env = env_cls()
    try:
        sb3_env_checker.check_env(env)
    finally:
        env.close()


@pytest.mark.parametrize("env_cls", ENV_CLASSES)
def test_random_rollout_runs_without_nan(env_cls):
    env = env_cls()
    try:
        _seeded_reset(env)
        for _ in range(200):
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            assert np.all(np.isfinite(obs))
            if terminated or truncated:
                env.reset(seed=0)
    finally:
        env.close()


class TestBallBounceEvents:
    """Pin down deliberate, substep-resolved BallBounce events."""

    @staticmethod
    def _zero_action(env):
        return np.zeros(env.action_space.shape, dtype=np.float32)

    @staticmethod
    def _set_ball_state(env, *, position, velocity):
        qpos = env.init_qpos.copy()
        qvel = env.init_qvel.copy()
        joint = env.model.joint("ball_freejoint")
        qposadr = int(joint.qposadr[0])
        dofadr = int(joint.dofadr[0])
        qpos[qposadr : qposadr + 3] = position
        qpos[qposadr + 3 : qposadr + 7] = [1.0, 0.0, 0.0, 0.0]
        qvel[:] = 0.0
        qvel[dofadr : dofadr + 3] = velocity
        env.set_state(qpos, qvel)

    def test_controlled_upward_strike_earns_one_bounce(self):
        """A powered top-face rebound is detected once and exposed in info."""
        env = BallBounceEnv(min_force=100.0, release_substeps=5)
        try:
            env.reset(seed=0)
            env.set_state(env.init_qpos.copy(), env.init_qvel.copy())
            action = np.array([0, 0, 0, 1, 0, 0], dtype=np.float32)

            info = {}
            reward = 0.0
            saw_contact = False
            for _ in range(60):
                _, reward, terminated, truncated, info = env.step(action)
                if info["contact_started"]:
                    saw_contact = True
                    assert reward == 0.0
                    assert info["contact_latched"]
                if reward > 0.0 or terminated or truncated:
                    break

            assert saw_contact
            assert reward == 1.0
            assert info["valid_bounce"] == 1
            assert info["bounce_count"] == env.bounce_count == 1
            assert info["contact_peak_force"] > 100.0
            assert info["impact_relative_speed"] <= -env.min_impact_speed
            assert (
                info["paddle_normal_speed_at_impact"]
                >= env.min_paddle_upward_speed
            )
            assert info["rebound_relative_speed"] >= env.min_rebound_speed
            assert not info["contact_latched"]

            # The same physical contact cannot pay again while the ball is
            # separating from the paddle.
            for _ in range(10):
                _, reward, terminated, truncated, info = env.step(action)
                assert reward == 0.0
                assert info["bounce_count"] == 1
                assert not terminated and not truncated
        finally:
            env.close()

    def test_rotation_only_top_face_strike_uses_contact_point_velocity(self):
        """Angular paddle motion at an edge can qualify without origin motion."""
        env = BallBounceEnv(min_force=20.0)
        try:
            env.reset(seed=0)
            qpos = env.init_qpos.copy()
            qvel = env.init_qvel.copy()
            rotate_y = env.model.joint("rotate_y")
            qvel[int(rotate_y.dofadr[0])] = 2.0
            ball = env.model.joint("ball_freejoint")
            qposadr = int(ball.qposadr[0])
            dofadr = int(ball.dofadr[0])
            qpos[qposadr : qposadr + 3] = [-0.15, 0.0, 0.068]
            qpos[qposadr + 3 : qposadr + 7] = [1.0, 0.0, 0.0, 0.0]
            qvel[dofadr : dofadr + 6] = 0.0
            qvel[dofadr + 2] = -2.0
            env.set_state(qpos, qvel)

            total_reward = 0.0
            info = {}
            for _ in range(5):
                _, reward, terminated, truncated, info = env.step(
                    self._zero_action(env)
                )
                total_reward += reward
                if reward > 0.0 or terminated or truncated:
                    break

            assert total_reward == 1.0
            assert info["paddle_normal_speed_at_impact"] > 0.05
            assert info["bounce_count"] == 1
        finally:
            env.close()

    def test_brief_between_frame_contact_is_sampled_but_not_rewarded(self):
        """A passive impact that is zero at the frame boundary is still seen."""
        env = BallBounceEnv(min_force=100.0)
        try:
            env.reset(seed=0)
            self._set_ball_state(
                env,
                position=(0.0, 0.0, 0.068),
                velocity=(0.0, 0.0, -2.0),
            )

            _, reward, terminated, truncated, info = env.step(
                self._zero_action(env)
            )
            assert float(env.data.sensor("touch_sensor").data[0]) == 0.0
            assert info["touch_sensor"] > 100.0
            assert info["contact_started"]
            assert info["contact_episode_count"] == 1
            assert info["contact_rejection_reason"] == "passive_paddle"
            assert reward == 0.0
            assert info["bounce_count"] == 0
            assert not terminated and not truncated
        finally:
            env.close()

    def test_underside_contact_is_rejected_and_terminates(self):
        env = BallBounceEnv()
        try:
            env.reset(seed=0)
            qpos = env.init_qpos.copy()
            qvel = env.init_qvel.copy()
            slider = env.model.joint("slider_z")
            qpos[int(slider.qposadr[0])] = 0.2
            ball = env.model.joint("ball_freejoint")
            qposadr = int(ball.qposadr[0])
            dofadr = int(ball.dofadr[0])
            qpos[qposadr : qposadr + 3] = [0.0, 0.0, 0.132]
            qpos[qposadr + 3 : qposadr + 7] = [1.0, 0.0, 0.0, 0.0]
            qvel[:] = 0.0
            qvel[dofadr + 2] = 2.0
            env.set_state(qpos, qvel)

            _, reward, terminated, truncated, info = env.step(
                self._zero_action(env)
            )
            assert info["touch_sensor"] > 0.0
            assert info["contact_rejection_reason"] == "underside_or_edge"
            assert info["bounce_count"] == 0
            assert reward == 0.0
            assert terminated and not truncated
            assert info["termination_reason"] == "ball_below_paddle"
            assert info["term_ball_dropped"]
            assert not info["term_nonfinite"]
            assert not info["term_timeout"]
        finally:
            env.close()

    def test_lateral_clearance_rearms_after_two_substeps(self):
        """Leaving over an edge is a real release even near paddle height."""
        env = BallBounceEnv(release_substeps=2, release_clearance=0.002)
        try:
            env.reset(seed=0)
            self._set_ball_state(
                env,
                position=(0.4, 0.0, 0.06),
                velocity=(0.0, 0.0, 0.0),
            )
            env._contact_latched = True
            env._contact_candidate = False
            env._contact_local_position[:] = (0.2, 0.0, 0.02)

            env._step_mujoco_simulation(self._zero_action(env), 1)
            assert env._contact_latched
            assert env._contact_release_progress == 1

            env._step_mujoco_simulation(self._zero_action(env), 1)
            assert not env._contact_latched
            assert env._contact_release_progress == 0
        finally:
            env.close()

    def test_ball_below_elevated_paddle_terminates_without_contact(self):
        env = BallBounceEnv()
        try:
            env.reset(seed=0)
            qpos = env.init_qpos.copy()
            qvel = env.init_qvel.copy()
            slider = env.model.joint("slider_z")
            qpos[int(slider.qposadr[0])] = 0.2
            ball = env.model.joint("ball_freejoint")
            qposadr = int(ball.qposadr[0])
            qpos[qposadr : qposadr + 3] = [0.5, 0.0, 0.15]
            qpos[qposadr + 3 : qposadr + 7] = [1.0, 0.0, 0.0, 0.0]
            qvel[:] = 0.0
            env.set_state(qpos, qvel)

            obs, reward, terminated, truncated, info = env.step(
                self._zero_action(env)
            )
            assert obs[2] > 0.0
            assert info["contact_episode_count"] == 0
            assert reward == 0.0
            assert terminated and not truncated
            assert info["term_ball_dropped"]
        finally:
            env.close()

    def test_hidden_nonfinite_state_terminates_with_finite_outputs(self):
        env = BallBounceEnv()
        try:
            env.reset(seed=0)
            ball = env.model.joint("ball_freejoint")
            dofadr = int(ball.dofadr[0])
            env.data.qvel[dofadr + 3] = np.nan

            obs, reward, terminated, truncated, info = env.step(
                self._zero_action(env)
            )
            assert np.isfinite(obs).all()
            assert np.isfinite(reward)
            assert terminated and not truncated
            assert info["term_nonfinite"]
            assert info["termination_reason"] == "nonfinite_state"
        finally:
            env.close()

    def test_noop_cannot_earn_a_valid_bounce(self):
        """Gravity/passive restitution must not satisfy the training metric."""
        for seed in range(20):
            env = BallBounceEnv(min_force=100.0, episode_len=300)
            try:
                env.reset(seed=seed)
                info = {}
                while True:
                    _, reward, terminated, truncated, info = env.step(
                        self._zero_action(env)
                    )
                    assert reward == 0.0
                    if terminated or truncated:
                        break
                assert info["bounce_count"] == env.bounce_count == 0
            finally:
                env.close()

    def test_scripted_oracle_reaches_sustained_juggling_gate(self):
        from courtside_dynamics.scripted_policies import (
            ball_bounce_oracle_action,
        )

        counts = []
        for seed in range(20):
            env = BallBounceEnv(min_force=100.0)
            try:
                observation, _ = env.reset(seed=seed)
                while True:
                    observation, _, terminated, truncated, info = env.step(
                        ball_bounce_oracle_action(observation)
                    )
                    if terminated or truncated:
                        break
                counts.append(info["bounce_count"])
            finally:
                env.close()

        assert np.mean(counts) >= 9.0
        assert sum(count >= 10 for count in counts) >= 15

    def test_reset_states_respect_limits_and_unit_quaternion(self):
        env = BallBounceEnv()
        try:
            for seed in range(100):
                env.reset(seed=seed)
                for name in (
                    "rotate_x",
                    "rotate_y",
                    "rotate_z",
                    "slider_x",
                    "slider_y",
                    "slider_z",
                ):
                    joint = env.model.joint(name)
                    value = float(env.data.qpos[int(joint.qposadr[0])])
                    assert float(joint.range[0]) <= value <= float(joint.range[1])
                quaternion = env.data.joint("ball_freejoint").qpos[3:7]
                assert np.linalg.norm(quaternion) == pytest.approx(1.0)
        finally:
            env.close()

    def test_rotation_units_and_vertical_motor_authority(self):
        env = BallBounceEnv()
        try:
            np.testing.assert_allclose(
                env.model.joint("rotate_x").range, [-0.3, 0.3]
            )
            assert float(env.model.actuator("slider_z_motor").gear[0]) == 100.0
            assert len(env.action_names) == env.action_space.shape[0]
            assert env.action_names == tuple(
                env.model.actuator(index).name
                for index in range(env.model.nu)
            )
        finally:
            env.close()


@pytest.mark.parametrize("env_cls", ENV_CLASSES)
def test_episode_truncates_at_exactly_episode_len(env_cls):
    """``episode_len=N`` must mean N steps, not N+1.

    Regression test for the ``step_number > episode_len`` off-by-one
    that made every env run one extra step (and the README report 751
    for a 750-step BallBalance episode).
    """
    env = env_cls(episode_len=20)
    try:
        env.reset(seed=0)
        steps = 0
        truncated = False
        for _ in range(40):
            _, _, terminated, truncated, _ = env.step(
                np.zeros(env.action_space.shape, dtype=np.float32)
            )
            steps += 1
            if terminated or truncated:
                break
        # BallBalance can't terminate early under zero action; the other
        # envs might, in which case the truncation
        # boundary isn't exercised -- only assert when truncation fired.
        if truncated:
            assert steps == 20, (
                f"{env_cls.__name__} truncated after {steps} steps, "
                "expected exactly episode_len=20"
            )
        elif env_cls is BallBalanceEnv:
            raise AssertionError(
                "BallBalance episode neither terminated nor truncated "
                "within 2x episode_len"
            )
    finally:
        env.close()


@pytest.mark.parametrize(
    "env_cls,kwargs",
    [
        (BallBalanceEnv, {}),
        (BallBounceEnv, {"min_force": 100.0}),
    ],
)
def test_random_rollout_produces_some_reward(env_cls, kwargs):
    """Random actions should hit at least one nonzero reward over 2000 steps.

    For Ball Balance the reward is +1/step so this is trivial. For Ball
    Bounce random powered paddle motion produces deliberate rebound events.
    """
    env = env_cls(**kwargs)
    try:
        _seeded_reset(env)
        total = 0.0
        for _ in range(2_000):
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            total += reward
            if terminated or truncated:
                env.reset(seed=0)
        assert total > 0.0, f"No reward observed in random rollout of {env_cls.__name__}"
    finally:
        env.close()


def test_gymnasium_make_ids():
    """The registered env ids resolve via ``gymnasium.make``."""
    import gymnasium

    for env_id in (
        "CourtsideDynamics/BallBalance",
        "CourtsideDynamics/BallBounce",
        "CourtsideDynamics/PaddleTennis",
        "CourtsideDynamics/HumanoidTennisCoop",
    ):
        env = gymnasium.make(env_id)
        try:
            assert env.spec is not None
            assert env.spec.id == env_id
            assert env.spec.version is None
            env.reset(seed=0)
        finally:
            env.close()


def test_asset_path_returns_existing_files():
    from pathlib import Path

    from courtside_dynamics.assets import asset_path

    for name in (
        "ball_balance.xml",
        "ball_bounce.xml",
        "humanoid_tennis.xml",
        "paddle_court.xml",
    ):
        p = Path(asset_path(name))
        assert p.is_file(), f"Missing asset: {name}"


def test_smoke_wheel_floor_matches_the_registry():
    """``tools/smoke_wheel.py`` fails the wheel build when fewer env ids
    register than its floor. The floor sat at 4 after the fifth env
    shipped, so losing any one registration passed silently; pin it to
    the live count so the next env must raise it too."""
    from tools.smoke_wheel import MIN_EXPECTED_ENV_COUNT, _registered_env_ids

    assert len(_registered_env_ids()) == MIN_EXPECTED_ENV_COUNT


def _k2_snapshot_after_a_completed_point():
    """A ``tools/paddle_tennis_k2_harvest.py`` snapshot taken mid-rally in
    the episode's second point (``crossings_base > 0``), plus the live
    env it came from and the observation it was taken on. Seed 1000 is
    in the burned bring-up block; side A rallies to two crossings,
    concedes the point as a statue, then rallies again."""
    from courtside_dynamics.envs._paddle_court import (
        scripted_ground_opponent,
        scripted_statue_witness,
    )
    from tools.paddle_tennis_k2_harvest import _snapshot_env
    from tools.paddle_tennis_k2_step0 import _make_env

    env = _make_env()
    obs, _ = env.reset(seed=1000)
    for _ in range(1500):
        conceding = env._crossings >= 2 and env._points_played == 0
        policy = scripted_statue_witness if conceding else scripted_ground_opponent
        obs, _, terminated, truncated, _ = env.step(policy(obs))
        assert not (terminated or truncated)
        if env._points_played >= 1 and env._crossings > env._crossings_base:
            return env, obs, _snapshot_env(env, obs)
    raise AssertionError("no mid-rally instant after a completed point")


def test_k2_step0_full_restore_keeps_the_crossings_counter_continuous():
    """The step-0 tool's full-context arm restores the harvested instant
    exactly -- including the step-time crossings formula's continuity
    offset. Restoring ``_crossings`` and ``_crossings_base`` alone left
    ``_crossings_offset`` at reset's 0, so the first replayed step
    dropped the episode counter by every crossing of the completed
    points."""
    from courtside_dynamics.envs._paddle_court import scripted_ground_opponent
    from tools.paddle_tennis_k2_step0 import _launch_full, _make_env

    live, obs, entry = _k2_snapshot_after_a_completed_point()
    replay = _make_env()
    legacy = _make_env()
    try:
        assert entry["crossings_base"] > 0
        assert entry["crossings_offset"] == live._crossings_offset
        action = scripted_ground_opponent(obs)
        _, _, _, _, live_info = live.step(action)

        replay.reset(seed=1000)
        _launch_full(replay, entry)
        assert replay._crossings_offset == entry["crossings_offset"]
        _, _, _, _, replay_info = replay.step(action)
        assert replay_info["crossings"] == live_info["crossings"]
        assert replay_info["crossings"] >= entry["crossings"]

        # A library harvested before the snapshot recorded the offset
        # came from a drill-off env, where it equals crossings_base.
        old_entry = {k: v for k, v in entry.items() if k != "crossings_offset"}
        legacy.reset(seed=1000)
        _launch_full(legacy, old_entry)
        assert legacy._crossings_offset == entry["crossings_base"]
        _, _, _, _, legacy_info = legacy.step(action)
        assert legacy_info["crossings"] == live_info["crossings"]
    finally:
        live.close()
        replay.close()
        legacy.close()


@pytest.mark.parametrize("env_cls", ENV_CLASSES)
def test_observation_names_match_obs_shape(env_cls):
    """Each env declares labels in lockstep with its observation vector."""
    env = env_cls()
    try:
        names = env.observation_names
        assert len(names) == env.observation_space.shape[0], (
            f"{env_cls.__name__}.observation_names has {len(names)} labels "
            f"but observation_space.shape is {env.observation_space.shape}"
        )
        assert len(set(names)) == len(names), (
            f"{env_cls.__name__}.observation_names has duplicate labels: "
            f"{[n for n in names if names.count(n) > 1]}"
        )
    finally:
        env.close()


class TestSharedBaseGuards:
    """The _base.py helpers every env (and the next one) shares."""

    def test_piecewise_mapping_and_inverse_round_trip(self):
        from courtside_dynamics.envs._base import (
            invert_piecewise_target,
            piecewise_targets,
        )

        low, home, high = -4.7, -1.7, 0.3  # an asymmetric range
        # Action zero is exactly home; the endpoints map to the limits
        # (to float associativity -- home + (high - home) regroups).
        assert piecewise_targets(0.0, low, home, high) == home
        assert float(
            piecewise_targets(-1.0, low, home, high)
        ) == pytest.approx(low, abs=1e-12)
        assert float(
            piecewise_targets(1.0, low, home, high)
        ) == pytest.approx(high, abs=1e-12)
        for normalized in (-1.0, -0.5, -0.1, 0.0, 0.25, 0.9, 1.0):
            target = float(
                piecewise_targets(normalized, low, home, high)
            )
            recovered = invert_piecewise_target(target, low, home, high)
            assert recovered == pytest.approx(normalized, abs=1e-12)
        # Vectorized form matches per-element scalars.
        lows = np.array([low, -3.0, 0.0])
        homes = np.array([home, 0.0, 2.0])
        highs = np.array([high, 3.0, 2.9])
        actions = np.array([-0.75, 0.5, -0.25])
        vec = piecewise_targets(actions, lows, homes, highs)
        for index in range(3):
            assert vec[index] == pytest.approx(
                float(
                    piecewise_targets(
                        actions[index],
                        lows[index],
                        homes[index],
                        highs[index],
                    )
                )
            )
        # A home pivoted onto a mapping endpoint zeroes one half-span;
        # the inverse stays finite (the caller's legal pivot).
        assert np.isfinite(
            invert_piecewise_target(-5.0, -4.7, -4.7, 0.3)
        )

    def test_shared_validators(self):
        from courtside_dynamics.envs._base import (
            finite_nonnegative,
            finite_positive,
        )

        assert finite_nonnegative("knob", 0) == 0.0
        assert finite_positive("knob", 2) == 2.0
        for bad in (float("nan"), float("inf"), -1.0):
            with pytest.raises(ValueError, match="knob"):
                finite_nonnegative("knob", bad)
        for bad in (float("nan"), 0.0, -1.0):
            with pytest.raises(ValueError, match="knob"):
                finite_positive("knob", bad)

    def test_ball_balance_rejects_nonfinite_actions_without_physics(self):
        """MuJoCo reacts to NaN ctrl by warning and resetting its state
        mid-episode; BallBalance -- previously the one env without the
        guard its siblings carry -- must end the episode on the last
        finite observation instead of stepping physics with the NaN."""
        env = BallBalanceEnv(episode_len=50)
        try:
            env.reset(seed=0)
            healthy_obs, *_ = env.step(np.zeros(6))
            qpos_before = env.unwrapped.data.qpos.copy()
            # The shape half of the validation, pinned alongside the
            # finiteness half.
            with pytest.raises(ValueError, match="action must have shape"):
                env.step(np.zeros(3))
            bad = np.full(6, np.nan)
            obs, reward, terminated, truncated, _ = env.step(bad)
            assert terminated
            assert reward == 0.0
            assert bool(np.isfinite(obs).all())
            assert np.array_equal(obs, healthy_obs)
            # Physics was never stepped with the NaN control.
            assert np.array_equal(env.unwrapped.data.qpos, qpos_before)
        finally:
            env.close()


class TestTrack22EnvAndAssetInvariants:
    def test_ball_balance_echoes_last_finite_observation(self):
        """A solver blow-up must terminate on the echoed observation,
        not deliver NaNs to VecNormalize (the guard ball_bounce
        already had)."""
        env = BallBalanceEnv(episode_len=50)
        try:
            env.reset(seed=0)
            healthy_obs, *_ = env.step(np.zeros(6))
            env.unwrapped.data.qpos[:] = np.nan
            obs, _, terminated, _, _ = env.step(np.zeros(6))
            assert terminated
            assert bool(np.isfinite(obs).all())
            assert np.array_equal(obs, healthy_obs)
        finally:
            env.close()

    @pytest.mark.parametrize(
        "env_cls",
        [
            BallBalanceEnv,
            BallBounceEnv,
            PaddleTennisEnv,
            HumanoidTennisCoopEnv,
        ],
    )
    @pytest.mark.parametrize("bad_len", [0, -1, True, False, 1.5])
    def test_episode_len_rejects_invalid_values_across_all_envs(
        self, env_cls, bad_len
    ):
        expected_exc = TypeError if isinstance(bad_len, (bool, float)) else ValueError
        with pytest.raises((TypeError, ValueError)) as exc_info:
            env_cls(episode_len=bad_len)
        assert isinstance(exc_info.value, (expected_exc, ValueError))

    def test_terminated_and_truncated_mutually_exclusive_on_final_step(
        self, monkeypatch
    ):
        # BallBalanceEnv: drop on step == episode_len -> terminated=True, truncated=False
        bb = BallBalanceEnv(episode_len=1)
        try:
            bb.reset(seed=0)
            bb.data.joint("ball").qpos[2] = -0.5
            _, _, term, trunc, _ = bb.step(np.zeros(6))
            assert term is True
            assert trunc is False
        finally:
            bb.close()

        # BallBounceEnv: drop on step == episode_len -> terminated=True, truncated=False
        bnc = BallBounceEnv(episode_len=1)
        try:
            bnc.reset(seed=0)
            bnc.data.joint("ball_freejoint").qpos[2] = -5.0
            _, _, term, trunc, info = bnc.step(np.zeros(6))
            assert term is True
            assert trunc is False
            assert info["term_timeout"] is False
        finally:
            bnc.close()

        # HumanoidTennisCoopEnv: rules fault on step == episode_len -> terminated=True, truncated=False
        ht = HumanoidTennisCoopEnv(episode_len=1)
        try:
            ht.reset(seed=0)
            from courtside_dynamics.envs._tennis_events import TennisStepEventBatch
            from courtside_dynamics.envs.tennis_rules import (
                RallyEvent,
                RallyEventKind,
            )

            def inject_net_fault(_ctrl, _n_frames):
                ht._latest_event_batch = TennisStepEventBatch(
                    control_step=1,
                    substeps_sampled=10,
                    events=(RallyEvent(kind=RallyEventKind.BALL_NET, substep=1),),
                    contact_peaks={},
                    active_contact_latches=frozenset(),
                )

            monkeypatch.setattr(ht, "_step_mujoco_simulation", inject_net_fault)
            _, _, term, trunc, info = ht.step(ht.neutral_action)
            assert term is True
            assert trunc is False
            assert info["term_timeout"] is False
        finally:
            ht.close()

    def test_ball_balance_post_step_nonfinite_pays_zero_reward(self, monkeypatch):
        env = BallBalanceEnv(episode_len=50)
        try:
            env.reset(seed=0)
            healthy_obs, *_ = env.step(np.zeros(6))

            def blow_up(_ctrl, _n_frames):
                env.data.qvel[0] = np.nan

            monkeypatch.setattr(env, "do_simulation", blow_up)
            obs, reward, terminated, truncated, _ = env.step(np.zeros(6))
            assert terminated is True
            assert truncated is False
            assert reward == 0.0
            assert np.array_equal(obs, healthy_obs)
        finally:
            env.close()

    def test_asset_path_keeps_zip_extracted_file_alive(self, monkeypatch, tmp_path):
        from contextlib import contextmanager
        from pathlib import Path

        from courtside_dynamics import assets

        extracted_path = tmp_path / "extracted_dummy.xml"
        exited = {"called": False}

        class _FakeTraversable:
            def joinpath(self, name: str):
                return self

            def __str__(self) -> str:
                return str(tmp_path / "nonexistent_in_zip" / "dummy.xml")

        @contextmanager
        def fake_as_file(_resource):
            extracted_path.write_text("<mujoco/>", encoding="utf-8")
            try:
                yield extracted_path
            finally:
                exited["called"] = True
                extracted_path.unlink(missing_ok=True)

        monkeypatch.setattr(assets, "files", lambda _pkg: _FakeTraversable())
        monkeypatch.setattr(assets, "as_file", fake_as_file)
        monkeypatch.setattr(assets, "_EXTRACTED_ASSETS", {})
        resolved = assets.asset_path("dummy_track22.xml")
        assert Path(resolved).is_file()
        assert exited["called"] is False
        # Subsequent lookup returns the cached extracted path without re-extracting.
        assert assets.asset_path("dummy_track22.xml") == resolved
