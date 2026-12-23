"""Regression checks for the review's horizon, unsafe endings and k=2 drills."""

import pickle
from types import SimpleNamespace

import gymnasium as gym
import mujoco
import numpy as np
import pytest

from courtside_dynamics.envs import PaddleCourtServe, PaddleTennisEnv
from courtside_dynamics.envs._paddle_court import (
    scripted_ground_opponent,
    scripted_lob_witness,
)
from courtside_dynamics.envs.tennis_rules import CourtSide, RallyEventKind
from tools import paddle_tennis_k2_demo_harvest as demo
from tools import paddle_tennis_k2_harvest as harvest
from tools import paddle_tennis_k2_step0 as replay


@pytest.mark.parametrize(
    "name",
    ["BallBalance", "BallBounce", "WallBall", "PaddleTennis", "HumanoidTennisCoop"],
)
def test_registered_limit_is_the_internal_horizon(name):
    env_id = f"CourtsideDynamics/{name}"
    with gym.make(env_id, max_episode_steps=1) as env:
        assert env.unwrapped.episode_len == 1
        assert env.spec.max_episode_steps is None
        with gym.make(env.spec) as clone:
            assert clone.unwrapped.episode_len == 1
        with pytest.raises(ValueError, match="conflicts with episode_len"):
            gym.make(env.spec, max_episode_steps=2)
        with type(env.unwrapped)(episode_len=1) as direct:
            np.testing.assert_array_equal(env.reset(seed=9)[0], direct.reset(seed=9)[0])
            action = np.zeros(env.action_space.shape)
            obs, reward, term, trunc, _ = env.step(action)
            other, direct_reward, direct_term, direct_trunc, _ = direct.step(action)
            np.testing.assert_array_equal(obs, other)
            assert reward == direct_reward
            assert (term, trunc) == (direct_term, direct_trunc) == (False, True)
    with pytest.raises(ValueError, match="conflicts with episode_len"):
        gym.make(env_id, max_episode_steps=2, episode_len=1)


@pytest.mark.parametrize("horizon", [477, 1501])
def test_registered_and_direct_continuous_play_settle_at_the_same_step(horizon):
    config = dict(points_per_episode=None, reach_shaping=0.25, contact_shaping=0.25)
    limit = {"max_episode_steps" if horizon == 477 else "episode_len": horizon}
    with (
        PaddleTennisEnv(episode_len=horizon, **config) as direct,
        gym.make("CourtsideDynamics/PaddleTennis", **config, **limit) as registered,
    ):
        for env in (direct, registered):
            env.reset(seed=0, options={"serve_side": "b"})
        total = 0.0
        for step in range(1, horizon + 1):
            obs, reward, term, trunc, info = registered.step(np.zeros(3))
            other, other_reward, other_term, other_trunc, _ = direct.step(np.zeros(3))
            np.testing.assert_array_equal(obs, other)
            assert reward == other_reward
            assert (
                (term, trunc) == (other_term, other_trunc) == (False, step == horizon)
            )
            total += reward
        assert info["term_timeout"] == 1
        assert (
            registered.unwrapped._pending_reach
            == registered.unwrapped._pending_shaping
            == 0
        )
        if horizon == 477:  # the third point's ball bounces on this step
            assert total == -1
            assert info["rew_reach"] == -info["rew_reach_clawback"] > 0


@pytest.mark.parametrize(
    "points_per_episode, horizon, fatal",
    [(None, 1, False), (1, 1, False), (None, 1, True), (1, 1, True), (None, 2, True)],
)
def test_fault_coinciding_with_timeout_or_unsafe_substep(
    monkeypatch, points_per_episode, horizon, fatal
):
    with PaddleTennisEnv(
        points_per_episode=points_per_episode, episode_len=horizon
    ) as env:
        initial, _ = env.reset(seed=17)
        env._pending_shaping, env._pending_reach, env._pending_hold = 0.25, 0.125, 0.1
        simulate = mujoco.mj_step
        substep = 0

        def force_fault(model, data, steps):
            nonlocal substep
            if substep == 0:
                data.qpos[env._ball_qposadr : env._ball_qposadr + 3] = [-0.08, 0, 0.4]
            if fatal and substep == 1:
                raise mujoco.FatalError("injected after the point fault")
            substep += 1
            return simulate(model, data, steps)

        monkeypatch.setattr(mujoco, "mj_step", force_fault)
        monkeypatch.setattr(
            env, "_launch_point", lambda **kw: pytest.fail("relaunched")
        )
        obs, reward, term, trunc, info = env.step(np.zeros(3))
        timeout = points_per_episode is None and not fatal
        assert (term, trunc) == (not timeout, timeout)
        assert info["term_timeout"] == timeout
        assert info["term_ball_net"] == (not timeout and not fatal)
        assert info["points_played"] == info["point_end_ball_net"] == 1
        assert info["point_termination_reason_name"] == "ball_net"
        assert info["term_unsafe_physics"] == info["term_nonfinite"] == fatal
        assert info["rew_fault"] == -1
        assert info["rew_unsafe"] == (-2 if fatal else 0)
        assert info["rew_shaping_clawback"] == -0.25
        assert info["rew_reach_clawback"] == -0.125
        assert info["rew_hold_clawback"] == -0.1
        assert reward == pytest.approx(-1.475 - (2 if fatal else 0))
        assert env._pending_shaping == env._pending_reach == env._pending_hold == 0
        if fatal:
            np.testing.assert_array_equal(obs, initial)
            assert info["termination_reason_name"] == "unsafe_physics"
            events = env._last_transition.observed_events
            assert events[-1].kind is RallyEventKind.UNSAFE_PHYSICS
            assert events[-1].substep > events[0].substep


def test_point_peak_restarts_but_episode_peak_tracks_all_steps():
    with PaddleTennisEnv(points_per_episode=None) as env:
        obs, _ = env.reset(seed=23)
        episode_peak = point_peak = 0.0
        points = 0
        for _ in range(env.episode_len):
            obs, _, _, _, info = env.step(scripted_lob_witness(obs))
            step_peak = info["step_contact_peak_ball_racket_a"]
            episode_peak = max(episode_peak, step_peak)
            point_peak = max(point_peak, step_peak)
            assert info["point_contact_peak_ball_racket_a"] == point_peak
            assert info["episode_contact_peak_ball_racket_a"] == episode_peak
            if point_peak < episode_peak:
                break
            if info["points_played"] > points:
                points += 1
                point_peak = 0.0
        else:
            pytest.fail("expected a new point after a side-A contact")
        env.reset(seed=23)
        assert env.step(np.zeros(3))[-1]["episode_contact_peak_ball_racket_a"] == 0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"lateral_degrees": np.nan},
        {"speed_noise": np.inf},
        {"elevation_noise_degrees": np.inf},
        {"lateral_noise_degrees": np.nan},
        {"position_noise": (0, 0)},
        {"position_noise": (0, 0, 0, 0)},
        {"position_noise": ((0,), (0,), (0,))},
        {"start_distance_from_net": 1.7, "height": 1.2, "position_noise": (0, 0, 0)},
    ],
)
def test_invalid_serve_is_rejected_before_reset(kwargs):
    with pytest.raises(ValueError):
        PaddleCourtServe(**kwargs)


@pytest.mark.parametrize("side", [CourtSide.A, CourtSide.B])
def test_first_serve_redraws_a_noisy_overlap(side):
    cfg = PaddleCourtServe(
        start_distance_from_net=1.7, height=1.2, position_noise=(1.0, 0.0, 0.0)
    )
    raw, _ = cfg.draw(side, np.random.default_rng(0))
    assert abs(abs(raw[0]) - 1.7) < 0.45
    with PaddleTennisEnv(serve_config=cfg) as env:
        env.reset(seed=0, options={"serve_side": side})
        position, _ = env._last_serve_state
        assert env._clear_launch_envelope(position)
        assert not np.array_equal(raw, position)


@pytest.fixture(scope="module")
def library():
    def policy(obs):
        return scripted_ground_opponent(obs)

    policy.checkpoint = SimpleNamespace(
        model_sha256="a" * 64, normalizer_sha256="b" * 64, verified=True
    )
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(harvest, "native_checkpoint_policy", lambda *args, **kw: policy)
        return harvest.harvest("scripted", None, 82_000_022, 3, 200)


def test_harvest_identifies_the_ineligible_point(library):
    assert [(e["seed"], e["serving_side"]) for e in library["entries"]] == [
        (seed, CourtSide.B) for seed in (82_000_022, 82_000_023, 82_000_024)
    ]
    # Every episode also has a point that A serves.
    assert [r["seed"] for r in library["rejected"]] == [
        entry["seed"] for entry in library["entries"]
    ]
    for rejected in library["rejected"]:
        assert rejected["code"] == "server"
        assert rejected["serving_side"] == "a"
        assert "non-policy-receiving" in rejected["reason"]


@pytest.mark.parametrize("arm", ["feed", "full"])
def test_review_drills_replay_and_train_in_both_modes(tmp_path, library, arm):
    report = replay.run_arm(arm, library, scripted_ground_opponent, 300, 25)
    assert report["entries"] == 3
    assert report["legal_hit_rate"] == 1
    if arm == "full":
        assert report["cont_divergence_max"] == 0
    path = tmp_path / "library.pkl"
    for entry in library["entries"]:
        path.write_bytes(pickle.dumps(dict(library, entries=[entry])))
        with PaddleTennisEnv(
            drill_library=str(path),
            drill_context=arm,
            drill_fraction=1.0,
            points_per_episode=None,
        ) as env:
            obs, _ = env.reset(seed=23, options={"serve_side": "b"})
            for _ in range(300):
                obs, _, _, _, info = env.step(scripted_ground_opponent(obs))
                assert info["drill_point"] == 1
                if info["event_valid_racket_hit_a"]:
                    break
            else:
                pytest.fail("the oracle should legally hit each drilled ball")


def test_demo_harvest_keeps_all_three_eligible_drills(tmp_path, library):
    path = tmp_path / "library.pkl"
    path.write_bytes(pickle.dumps(library))
    trajectories, counts = demo.harvest_library(
        str(path), max_steps=300, holdout_every=5
    )
    assert len(trajectories) == counts["launched"] == counts["kept"] == 3


@pytest.mark.parametrize("arm", ["feed", "full"])
def test_replay_and_training_reject_corrupt_drills(tmp_path, library, arm):
    entry = library["entries"][0]
    with PaddleTennisEnv() as env:
        bad_quat = entry["qpos"].copy()
        bad_quat[env._ball_qposadr + 3 : env._ball_qposadr + 7] = 0.0
        qpos = entry["qpos"].copy()
        qpos[env._ball_qposadr : env._ball_qposadr + 3] = entry["head_a"]
    for fields, reason in (
        ({"qpos": qpos}, "clearance"),
        ({"qpos": bad_quat}, "unit quaternion"),
        ({"head_a": np.full(3, np.nan)}, "finite"),
        ({"serving_side": CourtSide.A}, "non-policy-receiving"),
        ({"rules": None}, "rally rules"),
        ({"qvel": np.zeros_like(entry["qvel"])}, "approaching side A"),
    ):
        damaged = dict(library, entries=[dict(entry, **fields)])
        with pytest.raises(ValueError, match=reason):
            replay.run_arm(arm, damaged, scripted_ground_opponent, 10, 25)
        path = tmp_path / "bad.pkl"
        path.write_bytes(pickle.dumps(damaged))
        with pytest.raises(ValueError, match=reason):
            PaddleTennisEnv(
                drill_library=str(path), drill_context=arm, drill_fraction=1.0
            )


def test_harvest_refuses_to_publish_an_empty_library(monkeypatch, tmp_path):
    path = tmp_path / "empty.pkl"
    monkeypatch.setattr(
        harvest, "harvest", lambda *a, **kw: {"entries": [], "rejected": [{"code": "server"}]}
    )
    with pytest.raises(SystemExit, match=r"no eligible drill entries \(1 rejected\)"):
        harvest.main(["--model", "policy.zip", "--out", str(path)])
    assert not path.exists()
