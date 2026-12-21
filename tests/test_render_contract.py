"""Public Gymnasium, rendering and replay behavior for the full curriculum."""

from types import SimpleNamespace

import gymnasium as gym
import imageio.v2 as imageio
import numpy as np
import pytest

from courtside_dynamics.envs import (
    BallBalanceEnv,
    BallBounceEnv,
    HumanoidTennisCoopEnv,
    PaddleTennisEnv,
    WallBallEnv,
)


def _capture_draws(monkeypatch, env):
    # A spy keeps the human-mode checks usable on a headless CI worker.
    times = []
    base = env.unwrapped
    monkeypatch.setattr(base, "render", lambda: times.append(base.data.time))
    return times


@pytest.mark.parametrize(
    ("name", "env_cls"),
    [
        ("BallBalance", BallBalanceEnv),
        ("BallBounce", BallBounceEnv),
        ("WallBall", WallBallEnv),
        ("PaddleTennis", PaddleTennisEnv),
        ("HumanoidTennisCoop", HumanoidTennisCoopEnv),
    ],
)
def test_direct_and_registered_transitions_and_draws(name, env_cls, monkeypatch):
    kwargs = dict(render_mode="human", episode_len=2)
    with (
        env_cls(**kwargs) as direct,
        gym.make(f"CourtsideDynamics/{name}", **kwargs) as registered,
    ):
        envs = direct, registered
        draws = [_capture_draws(monkeypatch, env) for env in envs]
        for env in envs:
            assert env.metadata["render_fps"] * env.unwrapped.dt == pytest.approx(1.0)

        def compare_observations(observations):
            for env, obs in zip(envs, observations, strict=True):
                assert env.observation_space.contains(obs)
                assert np.isfinite(obs).all()
            np.testing.assert_array_equal(*observations)

        def compare_step(action, *, terminated, truncated):
            steps = [env.step(action) for env in envs]
            compare_observations([step[0] for step in steps])
            assert np.isfinite(steps[0][1])
            assert steps[0][1:4] == steps[1][1:4]
            assert steps[0][2:4] == (terminated, truncated)

        compare_observations([env.reset(seed=0)[0] for env in envs])
        action = np.zeros(direct.action_space.shape, dtype=direct.action_space.dtype)
        compare_step(action, terminated=False, truncated=False)
        compare_step(action, terminated=False, truncated=True)

        # Also cover early termination before simulation advances.
        compare_observations([env.reset(seed=1)[0] for env in envs])
        compare_step(np.full_like(action, np.nan), terminated=True, truncated=False)
        for times in draws:
            assert times == pytest.approx([0, direct.dt, 2 * direct.dt, 0, 0])


@pytest.mark.parametrize(("fps", "expected"), [(None, 80), (30, 30), (0, None)])
def test_replay_respects_frame_rate(tmp_path, monkeypatch, fps, expected):
    from courtside_dynamics import notebook_utils as nu
    from courtside_dynamics.callbacks import video_record

    env = BallBalanceEnv(render_mode="rgb_array", episode_len=2)
    monkeypatch.setattr(env, "metadata", {**env.metadata, "render_fps": 80})
    rendered = []

    def render():
        rendered.append(env.step_number)
        return np.zeros((2, 2, 3), dtype=np.uint8)

    monkeypatch.setattr(env, "render", render)
    monkeypatch.setattr(video_record, "rendering_unavailable_reason", lambda: None)
    monkeypatch.setattr(video_record, "note_rendered", lambda: None)
    checkpoint = nu.run_records.VerifiedCheckpoint(
        model=tmp_path / "best_model.zip",
        normalizer=None,
        model_sha256="0" * 64,
        normalizer_sha256=None,
        config={"env": {"task_id": env.task_id, "observation_id": env.observation_id}},
        step=2,
        verified=True,
    )
    monkeypatch.setattr(nu.run_records, "resolve_best_checkpoint", lambda *a, **kw: checkpoint)
    model = SimpleNamespace(
        action_space=env.action_space,
        observation_space=env.observation_space,
        predict=lambda obs, deterministic: (np.zeros(env.action_space.shape), None),
    )
    monkeypatch.setattr(nu, "_load_best_model", lambda *a: model)
    monkeypatch.setattr(nu, "_load_obs_normalizer", lambda *a: lambda obs: obs)
    captures = []
    monkeypatch.setattr(
        imageio,
        "mimsave",
        lambda path, frames, **kw: captures.append((len(frames), kw["fps"])),
    )
    if expected is None:
        with pytest.raises(ValueError, match="positive integer"):
            nu.record_best_model_video(tmp_path, lambda: env, fps=fps)
        assert not captures
        assert not rendered
    else:
        nu.record_best_model_video(tmp_path, lambda: env, fps=fps)
        assert captures == [(2, expected)]
        assert rendered == [1, 2]
