"""Tests for ``VideoRecordCallback`` and ``InfoDictEvalCallback``.

The video recorder is the main entry point for per-step CSV logging, and
its auto-detection of scalar ``info`` keys is what gives WallBall runs
their bounce/hit-count diagnostics "for free". These tests verify:

1. Scalar-only filtering (arrays and non-numeric keys are skipped).
2. Explicit ``info_row_fn`` still wins over auto-detection.
3. The CSV header is emitted before any row, and row length matches.
4. ``InfoDictEvalCallback`` aggregates per-episode info scalars with the
   right derived metrics (mean, last, max, phase fractions).
"""
from __future__ import annotations

import csv
import json
import os
import sys
from typing import Any, ClassVar

import gymnasium as gym
import numpy as np
import pytest
from stable_baselines3.common.vec_env import VecEnvWrapper

from courtside_dynamics.callbacks.video_record import (
    _no_display_reason as _REAL_NO_DISPLAY_REASON,
)
from courtside_dynamics.callbacks.video_record import (
    _scalar_info_keys,
)


@pytest.fixture(autouse=True)
def _isolated_render_guard(monkeypatch):
    """Every test starts with a clean process-wide render guard.

    The guard's state is module-global (it must outlive one callback), so
    a test that trips it would otherwise leak into the rest of the worker:
    the first failure, the "a frame has rendered" bit, and the
    ``MUJOCO_GL=disable`` a trip writes. The no-display check is off too:
    these tests stub the recorder and never open a render context, and
    the tests of the check turn it back on.
    """
    from courtside_dynamics.callbacks import video_record

    monkeypatch.setattr(video_record, "_rendering_failure", None)
    monkeypatch.setattr(video_record, "_rendered_in_process", False)
    monkeypatch.setattr(video_record, "_no_display_reason", lambda: None)
    original = os.environ.get("MUJOCO_GL")
    yield
    if original is None:
        os.environ.pop("MUJOCO_GL", None)
    else:
        os.environ["MUJOCO_GL"] = original


class _PassthroughVideoRecorder(VecEnvWrapper):
    """Drop-in replacement for ``VecVideoRecorder`` that skips encoding.

    The real recorder requires ``moviepy``/``rgb_array`` rendering, neither
    of which is needed to exercise the CSV/TensorBoard logging path. This
    stub preserves the callback's call pattern (wrap ``venv``, forward
    ``reset``/``step``, expose ``close``) and ignores everything else.
    """

    def __init__(self, venv, video_folder, record_video_trigger,
                 video_length, name_prefix):
        super().__init__(venv)

    def reset(self):  # type: ignore[override]
        return self.venv.reset()

    def step_wait(self):
        return self.venv.step_wait()

    def close(self) -> None:
        self.venv.close()


@pytest.fixture
def _stub_video_recorder(monkeypatch):
    """Stub the VecVideoRecorder so tests don't require moviepy."""
    monkeypatch.setattr(
        "courtside_dynamics.callbacks.video_record.VecVideoRecorder",
        _PassthroughVideoRecorder,
    )


def test_scalar_info_keys_filters_arrays_and_non_numeric():
    info = {
        "phase": 0,
        "rally_count": 3,
        "paddle_touch": 12.5,
        "ball_velocity": np.array([1.0, 2.0, 3.0]),  # array -> skip
        "zero_d_array": np.array(1.0),  # 0-D -> keep
        "label": "approach_paddle",  # string -> skip
        "is_serving": True,  # bool -> keep
        # SB3/gymnasium wrapper injections -> skip.
        "TimeLimit.truncated": False,
        "terminal_observation": np.zeros(4),
        "episode": {"r": 1.0, "l": 100},
    }
    keys = _scalar_info_keys(info)
    assert set(keys) == {
        "phase", "rally_count", "paddle_touch",
        "zero_d_array", "is_serving",
    }
    # Ensure determinism.
    assert keys == sorted(keys)


def test_scalar_info_keys_empty_dict():
    assert _scalar_info_keys({}) == []


class _FakeLogger:
    def __init__(self) -> None:
        self.records: dict[str, float] = {}

    def record(self, key: str, value) -> None:
        self.records[key] = value


class _FakeModel:
    """Stand-in for an SB3 algorithm.

    SB3's ``BaseCallback.logger`` proxies to ``self.model.logger``; tests
    use ``_FakeLogger`` so we can assert which TB tags were emitted.
    """

    def __init__(self, action_dim: int = 1) -> None:
        self.action_dim = action_dim
        self.logger = _FakeLogger()

    def predict(self, obs, deterministic: bool = False):
        # VecEnv expects shape (n_envs, action_dim); the recorder and
        # eval callback both run a single env so n_envs == 1. The
        # ``deterministic`` kwarg mirrors ``BaseAlgorithm.predict`` so the
        # eval callback can forward it without special-casing.
        del deterministic
        return np.zeros((1, self.action_dim), dtype=np.float32), None


def _run_callback_once(callback) -> None:
    """Drive a single recording pass without a real training loop.

    We bypass ``_on_step``'s schedule check by pre-setting ``n_calls`` so
    the modulo trigger fires immediately.
    """
    callback.n_calls = callback.save_freq  # trigger on first _on_step
    callback.num_timesteps = callback.save_freq
    callback._on_step()


def test_auto_log_populates_csv_and_tensorboard(tmp_path, _stub_video_recorder):
    """End-to-end: WallBall's info keys land in CSV + TB on auto-detect."""
    from courtside_dynamics.callbacks.video_record import VideoRecordCallback
    from courtside_dynamics.envs import WallBallEnv

    cb = VideoRecordCallback(
        env_fn=lambda: WallBallEnv(),
        save_path=str(tmp_path),
        video_length=20,
        save_freq=1,
        name_prefix="test",
    )
    cb.model = _FakeModel(action_dim=3)
    _run_callback_once(cb)

    # CSV: the scalar info keys + default reward columns should be in the
    # header, and every row should match that width.
    csv_files = list(tmp_path.glob("*.csv"))
    assert len(csv_files) == 1
    with open(csv_files[0]) as f:
        rows = list(csv.reader(f))
    assert len(rows) >= 2  # header + at least one data row
    header = rows[0]
    for required in (
        "bounce_count",
        "wall_contact_count",
        "paddle_hit_count",
        "paddle_touch",
        "wall_touch",
        "reward",
        "total_reward",
        "done",
    ):
        assert required in header, f"missing column: {required}"
    for data_row in rows[1:]:
        assert len(data_row) == len(header), (
            f"row width {len(data_row)} != header width {len(header)}"
        )

    # TensorBoard: mean scalars under videorecord/<key>_mean plus the
    # total-reward summary.
    tb = cb.model.logger.records
    assert "videorecord/total_reward" in tb
    assert "videorecord/episode_length" in tb
    assert "videorecord/bounce_count_mean" in tb
    assert "videorecord/paddle_touch_mean" in tb


def test_explicit_info_row_fn_overrides_auto_detection(tmp_path, _stub_video_recorder):
    from courtside_dynamics.callbacks.video_record import VideoRecordCallback
    from courtside_dynamics.envs import WallBallEnv

    cb = VideoRecordCallback(
        env_fn=lambda: WallBallEnv(),
        save_path=str(tmp_path),
        video_length=5,
        save_freq=1,
        name_prefix="explicit",
        csv_header=["bounce_count", "reward"],
        info_row_fn=lambda info, r, tr, d: [info["bounce_count"], r],
    )
    cb.model = _FakeModel(action_dim=3)
    _run_callback_once(cb)

    csv_files = list(tmp_path.glob("*.csv"))
    with open(csv_files[0]) as f:
        rows = list(csv.reader(f))
    # User header wins; auto-detection doesn't inject extra columns.
    assert rows[0] == ["bounce_count", "reward"]
    for data_row in rows[1:]:
        assert len(data_row) == 2

    # Auto-detection was skipped, so no info-mean tags should appear.
    tb_keys = set(cb.model.logger.records)
    assert not any(k.endswith("_mean") for k in tb_keys)


def test_auto_log_handles_empty_info(tmp_path, _stub_video_recorder):
    """BallBalance returns ``{}`` — auto-logger should degrade gracefully."""
    from courtside_dynamics.callbacks.video_record import VideoRecordCallback
    from courtside_dynamics.envs import BallBalanceEnv

    cb = VideoRecordCallback(
        env_fn=lambda: BallBalanceEnv(),
        save_path=str(tmp_path),
        video_length=10,
        save_freq=1,
        name_prefix="empty",
    )
    cb.model = _FakeModel(action_dim=6)
    _run_callback_once(cb)

    csv_files = list(tmp_path.glob("*.csv"))
    with open(csv_files[0]) as f:
        rows = list(csv.reader(f))
    # Header falls back to the default reward triple.
    assert rows[0] == ["reward", "total_reward", "done"]


def test_video_callback_rejects_header_without_row_fn(tmp_path):
    """A pinned ``csv_header`` under the auto row formatter writes rows
    of a different width than the header -- a silently corrupt CSV. A
    TOML can produce exactly this pairing (``csv_header`` is
    file-configurable, ``info_row_fn`` never is), so it must fail at
    construction, not misalign every diagnostic row."""
    from courtside_dynamics.callbacks.video_record import VideoRecordCallback

    with pytest.raises(ValueError, match="csv_header without info_row_fn"):
        VideoRecordCallback(
            env_fn=lambda: None,
            save_path=str(tmp_path),
            video_length=5,
            csv_header=["bounce_count", "reward"],
        )


def test_video_recording_failure_does_not_stop_training(
    tmp_path, monkeypatch, capsys
):
    """Recording is an optional diagnostic (Cardinal Rule 7): a missing
    GL backend or codec must be logged and skipped, not propagate out
    of ``model.learn()`` and cost the run its final artifacts."""
    from courtside_dynamics.callbacks import video_record
    from courtside_dynamics.callbacks.video_record import VideoRecordCallback

    def broken_make_vec_env(*args, **kwargs):
        raise RuntimeError("no GL backend")

    monkeypatch.setattr(video_record, "make_vec_env", broken_make_vec_env)
    cb = VideoRecordCallback(
        env_fn=lambda: None,
        save_path=str(tmp_path),
        video_length=5,
        save_freq=1,
    )
    cb.model = _FakeModel(action_dim=3)
    cb.n_calls = cb.num_timesteps = 1
    assert cb._on_step() is True
    out = capsys.readouterr().out
    assert "failed and was skipped" in out
    assert "no GL backend" in out


def _broken_recorder(monkeypatch, fail):
    """Make every recording attempt call ``fail`` (which raises); count
    the attempts."""
    from courtside_dynamics.callbacks import video_record

    attempts = []

    def broken_make_vec_env(*args, **kwargs):
        attempts.append(1)
        fail()

    monkeypatch.setattr(video_record, "make_vec_env", broken_make_vec_env)
    return attempts


def _video_callback(tmp_path, save_freq=1):
    from courtside_dynamics.callbacks.video_record import VideoRecordCallback

    cb = VideoRecordCallback(
        env_fn=lambda: None,
        save_path=str(tmp_path),
        video_length=5,
        save_freq=save_freq,
    )
    cb.model = _FakeModel(action_dim=3)
    return cb


def test_video_recording_failure_turns_recording_off_for_the_run(
    tmp_path, monkeypatch, capsys
):
    """A failed recording is never retried within the run: after a failed
    GL context MuJoCo aborts the interpreter on the next attempt, and a
    codec failure only repeats. A non-MuJoCo error stays local to this
    callback, so another run in the process may still record."""
    from courtside_dynamics.callbacks import video_record

    def no_codec():
        raise RuntimeError("no codec")

    attempts = _broken_recorder(monkeypatch, no_codec)
    cb = _video_callback(tmp_path)
    for step in (1, 2, 3):
        cb.n_calls = cb.num_timesteps = step
        assert cb._on_step() is True
    assert len(attempts) == 1
    out = capsys.readouterr().out
    assert out.count("failed and was skipped") == 1
    assert "off for the rest of this run" in out
    assert video_record.rendering_failure() is None

    fresh = _video_callback(tmp_path)
    fresh.n_calls = fresh.num_timesteps = 1
    fresh._on_step()
    assert len(attempts) == 2


def test_mujoco_render_failure_turns_recording_off_for_the_process(
    tmp_path, monkeypatch, capsys
):
    """A ``mujoco.FatalError`` (what a failed GL context raises) poisons
    rendering for the whole process: the next render context would abort
    the interpreter with SIGABRT, so a later recorder -- another campaign
    leg in the same notebook kernel -- must not try at all, and later
    gymnasium renders anywhere are fenced off through MUJOCO_GL."""
    import mujoco

    from courtside_dynamics.callbacks import video_record

    fatal = mujoco.FatalError("an OpenGL platform library has not been loaded")

    def gl_context_fails():
        # Wrapped, as a renderer layer may re-raise it: the chain counts.
        raise RuntimeError("render failed") from fatal

    attempts = _broken_recorder(monkeypatch, gl_context_fails)
    cb = _video_callback(tmp_path)
    cb.n_calls = cb.num_timesteps = 1
    cb._on_step()
    failure = video_record.rendering_failure()
    assert isinstance(failure, mujoco.FatalError)
    assert failure.args == fatal.args
    assert failure.__traceback__ is None, "the global must not pin frames"
    assert os.environ["MUJOCO_GL"] == "disable"
    assert "every later recorder in this process" in capsys.readouterr().out

    later = _video_callback(tmp_path)
    for step in (1, 2):
        later.n_calls = later.num_timesteps = step
        assert later._on_step() is True
    assert len(attempts) == 1, "a later recorder retried a poisoned renderer"
    out = capsys.readouterr().out
    assert out.count("rendering already failed in this process") == 1


def test_note_rendering_failure_keeps_only_context_failures():
    """Only a MuJoCo fatal error before any frame has rendered is a
    context failure; the first one is kept, as a frameless copy."""
    import mujoco

    from courtside_dynamics.callbacks import video_record

    assert video_record.note_rendering_failure(ValueError("codec")) is False
    assert video_record.rendering_failure() is None
    first = mujoco.FatalError("first")
    try:
        try:
            raise first
        except mujoco.FatalError:
            raise RuntimeError("context")  # noqa: B904 -- __context__ chain
    except RuntimeError as wrapped:
        assert video_record.note_rendering_failure(wrapped) is True
    assert video_record.note_rendering_failure(mujoco.FatalError("later"))
    assert video_record.rendering_failure().args == ("first",), "root cause kept"


def test_a_fatal_error_after_a_rendered_frame_does_not_poison(
    tmp_path, monkeypatch, capsys
):
    """Once a frame has rendered, a render context exists, so a later
    ``FatalError`` (a physics stack overflow mid-recording) is not a
    context failure: it turns recording off for that run only."""
    import mujoco

    from courtside_dynamics.callbacks import video_record

    video_record.note_rendered()

    def physics_overflow():
        raise mujoco.FatalError("mj_stackAlloc: out of memory, stack overflow")

    attempts = _broken_recorder(monkeypatch, physics_overflow)
    cb = _video_callback(tmp_path)
    cb.n_calls = cb.num_timesteps = 1
    cb._on_step()
    assert video_record.rendering_failure() is None
    assert "off for the rest of this run" in capsys.readouterr().out
    fresh = _video_callback(tmp_path)
    fresh.n_calls = fresh.num_timesteps = 1
    fresh._on_step()
    assert len(attempts) == 2


def test_no_display_skips_recording_without_trying(tmp_path, monkeypatch, capsys):
    """On Linux with MUJOCO_GL unset (or glfw) and no DISPLAY or
    WAYLAND_DISPLAY, gymnasium settles on GLFW and fails in
    mjr_makeContext: the recorder must not open a render context at all."""
    from courtside_dynamics.callbacks import video_record

    monkeypatch.setattr(video_record, "_no_display_reason", _REAL_NO_DISPLAY_REASON)
    monkeypatch.setattr(video_record.sys, "platform", "linux")
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    monkeypatch.setenv("MUJOCO_GL", "glfw")

    def must_not_run():
        raise AssertionError("tried to render with no display")

    attempts = _broken_recorder(monkeypatch, must_not_run)
    cb = _video_callback(tmp_path)
    for step in (1, 2):
        cb.n_calls = cb.num_timesteps = step
        cb._on_step()
    assert attempts == []
    assert capsys.readouterr().out.count("no display") == 1

    monkeypatch.delenv("MUJOCO_GL")
    assert video_record.rendering_unavailable_reason() is not None
    monkeypatch.setenv("DISPLAY", ":0")
    assert video_record.rendering_unavailable_reason() is None
    monkeypatch.delenv("DISPLAY")
    monkeypatch.setenv("MUJOCO_GL", "egl")
    assert video_record.rendering_unavailable_reason() is None


_GUARD_SCRIPT = """
import os, sys
from stable_baselines3 import PPO
from courtside_dynamics.callbacks.video_record import VideoRecordCallback
from courtside_dynamics.envs import BallBalanceEnv

model = PPO("MlpPolicy", BallBalanceEnv(), n_steps=64, batch_size=64, device="cpu")

def recorder():
    cb = VideoRecordCallback(
        env_fn=lambda: BallBalanceEnv(render_mode="rgb_array"),
        save_path=sys.argv[1], video_length=5, save_freq=1, max_episodes=1,
    )
    cb.init_callback(model)
    return cb

first = recorder()
for step in (1, 2):
    first.n_calls = first.num_timesteps = step
    first._on_step()
later = recorder()  # the next campaign leg in the same kernel
later.n_calls = later.num_timesteps = 1
later._on_step()
env = BallBalanceEnv(render_mode="rgb_array")
env.reset(seed=0)
try:
    env.render()
    print("USER RENDER OK")
except RuntimeError as error:
    print("USER RENDER REFUSED", error)
except Exception as error:
    print("USER RENDER FAILED", type(error).__name__)
print("SURVIVED")
"""


def _run_guard_script(tmp_path, **env_overrides):
    import subprocess
    import sys

    env = {
        key: value
        for key, value in os.environ.items()
        if key not in {"DISPLAY", "WAYLAND_DISPLAY", "MUJOCO_GL", "PYOPENGL_PLATFORM"}
    }
    env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", **env_overrides)
    return subprocess.run(
        [sys.executable, "-c", _GUARD_SCRIPT, str(tmp_path)],
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
    )


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="GLFW/X11 path")
def test_no_display_host_records_nothing_and_never_opens_a_context(tmp_path):
    """End to end, in a subprocess with no display and no MUJOCO_GL: no
    recorder opens a render context. The callback used to retry after the
    first FatalError and die of SIGABRT (returncode -6) with the run."""
    result = _run_guard_script(tmp_path)
    assert result.returncode == 0, (result.returncode, result.stderr[-2000:])
    assert "SURVIVED" in result.stdout
    assert result.stdout.count("no display") == 2  # both recorders
    assert "failed and was skipped" not in result.stdout


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="GLFW/X11 path")
def test_a_failed_render_context_poisons_rendering_for_the_process(tmp_path):
    """End to end, in a subprocess whose DISPLAY names no X server: the
    first render context really fails (mujoco.FatalError). The run's second
    cadence and a later recorder must not try again (that attempt aborted
    the interpreter: returncode -6), and a later plain env.render() must
    raise instead of aborting."""
    result = _run_guard_script(tmp_path, DISPLAY=":9876")
    assert result.returncode == 0, (result.returncode, result.stderr[-2000:])
    assert "SURVIVED" in result.stdout
    out = result.stdout
    if "failed and was skipped" in out:  # GLFW really failed to open :9876
        assert out.count("failed and was skipped") == 1
        assert "FatalError" in out
        assert "rendering already failed in this process" in out
        assert "USER RENDER REFUSED" in out
    else:  # an X server answered on :9876 after all: rendering worked
        assert "USER RENDER OK" in out


def test_auto_sum_survives_a_key_turning_non_numeric(
    tmp_path, _stub_video_recorder
):
    """Once a non-numeric value drops a key from the TB averages, later
    numeric occurrences must stay dropped: the subscript load in
    ``auto_sums[k] += ...`` runs before ``float()``, so revisiting a
    popped key used to raise an uncaught KeyError mid-recording."""
    import gymnasium as gym
    from gymnasium import spaces

    from courtside_dynamics.callbacks.video_record import VideoRecordCallback

    class _FlakyInfoEnv(gym.Env):
        metadata: ClassVar[dict[str, Any]] = {"render_modes": []}

        def __init__(self):
            self.observation_space = spaces.Box(
                -1, 1, shape=(2,), dtype=np.float32
            )
            self.action_space = spaces.Box(
                -1, 1, shape=(1,), dtype=np.float32
            )
            self._step_count = 0

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            self._step_count = 0
            return np.zeros(2, dtype=np.float32), {}

        def step(self, action):
            self._step_count += 1
            # Numeric on the first step (auto-detection sees a scalar),
            # then a string, then numeric again.
            value = (
                "oops" if self._step_count == 2 else float(self._step_count)
            )
            return (
                np.zeros(2, dtype=np.float32),
                0.0,
                False,
                False,
                {"metric": value},
            )

    cb = VideoRecordCallback(
        env_fn=_FlakyInfoEnv,
        save_path=str(tmp_path),
        video_length=6,
        save_freq=1,
    )
    cb.model = _FakeModel(action_dim=1)
    _run_callback_once(cb)  # used to raise KeyError on the third step
    # The flaky key's average is dropped, not crashed on.
    assert "videorecord/metric_mean" not in cb.model.logger.records
    # The guard, not _on_step's broad exception isolation, must be what
    # saved the rollout: without the guard the KeyError aborts recording
    # mid-rollout (truncated CSV, no rollout TB tags) and the isolation
    # masks it from this test's assertion above. Requiring the full
    # 6-step CSV and the rollout summary tags pins the guard itself.
    csv_files = list(tmp_path.glob("*.csv"))
    assert len(csv_files) == 1
    with open(csv_files[0]) as f:
        rows = list(csv.reader(f))
    assert len(rows) == 1 + 6, "recording aborted before video_length"
    assert "videorecord/total_reward" in cb.model.logger.records


def test_eval_normalization_sync_failure_warns_loudly(capsys):
    """A wrapper-stack mismatch between the training and eval envs used
    to be swallowed silently, scoring every evaluation (and best-model
    selection) on stale stats -- the silent-no-op class this repo bans.
    The callback keeps evaluating but must say so."""
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.vec_env import VecNormalize

    from courtside_dynamics.callbacks.info_dict_eval import (
        InfoDictEvalCallback,
    )
    from courtside_dynamics.envs import BallBalanceEnv

    train_env = VecNormalize(
        make_vec_env(lambda: BallBalanceEnv(episode_len=8), n_envs=1)
    )
    eval_env = make_vec_env(lambda: BallBalanceEnv(episode_len=8), n_envs=1)

    class _NormalizedFakeModel(_FakeModel):
        def __init__(self, env):
            super().__init__(action_dim=6)
            self._env = env

        def get_env(self):
            return self._env

        def get_vec_normalize_env(self):
            return self._env

    cb = InfoDictEvalCallback(
        eval_env=eval_env,
        n_eval_episodes=1,
        eval_freq=1,
    )
    cb.model = _NormalizedFakeModel(train_env)
    cb.n_calls = cb.num_timesteps = 1
    try:
        assert cb._on_step() is True
    finally:
        train_env.close()
        eval_env.close()
    out = capsys.readouterr().out
    assert "could not sync normalization stats" in out


def test_video_recorder_continues_past_episode_ends(
    tmp_path, _stub_video_recorder
):
    """The recorder must not stop at the first episode end: run
    20260721_004722's best-model 'video' was one 104-step episode against
    a 10,000-step budget, an n=1 behavioral record. With auto-resetting
    VecEnvs the rollout continues into the next episode until
    ``max_episodes`` or the ``video_length`` cap."""
    import gymnasium as gym
    from gymnasium import spaces

    from courtside_dynamics.callbacks.video_record import VideoRecordCallback

    class _ShortEpisodeEnv(gym.Env):
        def __init__(self) -> None:
            self.observation_space = spaces.Box(
                -1.0, 1.0, (1,), dtype=np.float32
            )
            self.action_space = spaces.Box(-1.0, 1.0, (1,), dtype=np.float32)
            self._t = 0

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            self._t = 0
            return np.zeros(1, dtype=np.float32), {}

        def step(self, action):
            del action
            self._t += 1
            return (
                np.zeros(1, dtype=np.float32),
                1.0,
                self._t >= 3,
                False,
                {},
            )

    cb = VideoRecordCallback(
        env_fn=_ShortEpisodeEnv,
        save_path=str(tmp_path),
        video_length=50,
        save_freq=1,
        name_prefix="multi",
        max_episodes=3,
    )
    cb.model = _FakeModel(action_dim=1)
    _run_callback_once(cb)

    csv_files = list(tmp_path.glob("*.csv"))
    with open(csv_files[0]) as f:
        rows = list(csv.reader(f))
    data_rows = rows[1:]
    # Three 3-step episodes, then the recorder stops.
    assert len(data_rows) == 9
    done_flags = [row[-1] == "True" for row in data_rows]
    assert done_flags == [False, False, True] * 3
    # total_reward restarts with each episode.
    totals = [float(row[-2]) for row in data_rows]
    assert totals == [1.0, 2.0, 3.0] * 3

    tb = cb.model.logger.records
    assert tb["videorecord/episodes"] == 3
    assert tb["videorecord/total_reward"] == pytest.approx(3.0)
    assert tb["videorecord/episode_length"] == 3

    # The video_length cap still binds when episodes are long: an
    # unbounded max_episodes stops at the cap.
    cb_capped = VideoRecordCallback(
        env_fn=_ShortEpisodeEnv,
        save_path=str(tmp_path / "capped"),
        video_length=7,
        save_freq=1,
        name_prefix="capped",
        max_episodes=None,
    )
    cb_capped.model = _FakeModel(action_dim=1)
    _run_callback_once(cb_capped)
    with open(next((tmp_path / "capped").glob("*.csv"))) as f:
        capped_rows = list(csv.reader(f))
    assert len(capped_rows[1:]) == 7  # 2 full episodes + 1 partial step
    assert cb_capped.model.logger.records["videorecord/episodes"] == 2


def test_video_callback_save_freq_zero_disables_recording(tmp_path):
    """``save_freq=0`` must be a no-op (matching InfoDictEvalCallback's
    ``eval_freq <= 0`` contract), not a ZeroDivisionError in the modulo
    schedule check."""
    from courtside_dynamics.callbacks.video_record import VideoRecordCallback
    from courtside_dynamics.envs import BallBalanceEnv

    cb = VideoRecordCallback(
        env_fn=lambda: BallBalanceEnv(),
        save_path=str(tmp_path),
        video_length=5,
        save_freq=0,
    )
    # No model attached: reaching past the guard would crash, so a clean
    # True return proves the early exit fired.
    cb.n_calls = 1
    assert cb._on_step() is True
    assert not list(tmp_path.iterdir()), "recording artifacts were written"


def test_video_callback_preserves_selective_normalizer_contract(
    tmp_path,
    monkeypatch,
):
    from stable_baselines3.common.env_util import make_vec_env

    from courtside_dynamics.callbacks.video_record import VideoRecordCallback
    from courtside_dynamics.envs import BallBalanceEnv
    from courtside_dynamics.training import SelectiveVecNormalize

    captured: dict[str, object] = {}

    class _CaptureRecorder(_PassthroughVideoRecorder):
        def __init__(
            self,
            venv,
            video_folder,
            record_video_trigger,
            video_length,
            name_prefix,
        ):
            captured["normalizer"] = venv
            super().__init__(
                venv,
                video_folder,
                record_video_trigger,
                video_length,
                name_prefix,
            )

    monkeypatch.setattr(
        "courtside_dynamics.callbacks.video_record.VecVideoRecorder",
        _CaptureRecorder,
    )
    train_env = SelectiveVecNormalize(
        make_vec_env(lambda: BallBalanceEnv(episode_len=5), n_envs=1),
        norm_obs=True,
        norm_reward=False,
        normalize_obs_excluded_indices=(0, 2),
    )
    model = _FakeModel(action_dim=6)
    model.get_vec_normalize_env = lambda: train_env  # type: ignore[attr-defined]
    model.get_env = lambda: train_env  # type: ignore[attr-defined]
    callback = VideoRecordCallback(
        env_fn=lambda: BallBalanceEnv(episode_len=5),
        save_path=str(tmp_path),
        video_length=2,
        save_freq=1,
    )
    callback.model = model  # type: ignore[assignment]
    try:
        _run_callback_once(callback)
        recorder_normalizer = captured["normalizer"]
        assert isinstance(recorder_normalizer, SelectiveVecNormalize)
        assert recorder_normalizer.normalize_obs_excluded_indices == (0, 2)
    finally:
        train_env.close()


class TestSaveBestOnNewBest:
    """The reward path's new-best save: the model, its paired stats, a meta.

    The stats snapshot is what makes ``best_model.zip`` replayable:
    without it, ``vec_normalize.pkl`` is only written at end of training,
    so its running stats reflect the final train_env state — not the
    moment best_model was saved. ``record_best_model_video`` would then
    feed best_model obs normalized by mismatched stats. Every file is
    written under a temporary name and the set renamed together, the
    meta last, so an interrupt inside a write never leaves a torn file
    (verifier r2: a real SIGINT left a 16 kB ``best_model.zip`` the run
    directory then sealed). The meta binds the pair and records the
    save's step (phase-4 verifier r2: after an interrupted save, the
    summary named the evaluations.npz argmax, a step no file held).
    """

    @staticmethod
    def _callback(model_path, normalizer_path, meta_path, **kwargs):
        from types import SimpleNamespace

        from courtside_dynamics.training.train import _SaveBestOnNewBest

        cb = _SaveBestOnNewBest(
            str(model_path), str(normalizer_path), meta_path=str(meta_path), **kwargs
        )
        # EvalCallback sets itself as the parent, best_mean_reward updated.
        cb.parent = SimpleNamespace(best_mean_reward=2.5)  # type: ignore[assignment]
        return cb

    @staticmethod
    def _build_vec_normalize():
        from stable_baselines3.common.env_util import make_vec_env
        from stable_baselines3.common.vec_env import VecNormalize

        from courtside_dynamics.envs import BallBalanceEnv

        venv = make_vec_env(lambda: BallBalanceEnv(), n_envs=1)
        return VecNormalize(venv, norm_obs=True, norm_reward=False)

    def test_writes_paired_file_when_vec_normalize_present(self, tmp_path):
        from stable_baselines3.common.vec_env import (
            DummyVecEnv,
            VecNormalize,
        )

        from courtside_dynamics.envs import BallBalanceEnv

        vec_norm = self._build_vec_normalize()
        # Step a few times so obs_rms has a non-default running mean —
        # otherwise a "passed" test could mean we saved the SB3 default.
        vec_norm.reset()
        for _ in range(5):
            vec_norm.step(np.zeros((1, 6), dtype=np.float32))

        model = _FakeSavableModel(action_dim=6)
        model.get_vec_normalize_env = lambda: vec_norm  # type: ignore[attr-defined]

        model_path = tmp_path / "model" / "best_model.zip"
        save_path = tmp_path / "model" / "best_vec_normalize.pkl"
        meta_path = tmp_path / "model" / "best_model_meta.json"
        cb = self._callback(model_path, save_path, meta_path)
        cb.init_callback(model)  # type: ignore[arg-type]
        assert cb._on_step() is True
        assert model_path.read_bytes() == b"fake-model"
        assert save_path.exists()
        assert sorted(path.name for path in model_path.parent.iterdir()) == [
            "best_model.zip",
            "best_model_meta.json",
            "best_vec_normalize.pkl",
        ]
        from courtside_dynamics.experiments.records import (
            REWARD_RULE_VERSION,
            best_model_meta_unbound,
            sha256_file,
        )

        meta = json.loads(meta_path.read_text())
        assert meta == {
            "selected_by": "reward",
            "selection_rule_version": REWARD_RULE_VERSION,
            "timestep": 0,
            "selection_keys": ["mean_reward"],
            "selection_values": {"mean_reward": 2.5},
            "artifacts": {
                "best_model.zip": {"sha256": sha256_file(model_path)},
                "best_vec_normalize.pkl": {"sha256": sha256_file(save_path)},
            },
        }
        assert best_model_meta_unbound(meta, model_path.parent) is None

        # Loading should reconstruct an equivalent VecNormalize. obs_rms
        # mean must match the one we just trained, not the default zeros.
        dummy = DummyVecEnv([lambda: BallBalanceEnv()])
        loaded = VecNormalize.load(str(save_path), dummy)
        np.testing.assert_allclose(loaded.obs_rms.mean, vec_norm.obs_rms.mean)
        np.testing.assert_allclose(loaded.obs_rms.var, vec_norm.obs_rms.var)
        dummy.close()
        vec_norm.close()

    @pytest.mark.parametrize("reward", [float("nan"), float("inf"), -float("inf")])
    def test_nonfinite_reward_cannot_publish_a_best(self, tmp_path, reward):
        cb = self._callback(
            tmp_path / "model.zip", tmp_path / "norm.pkl", tmp_path / "meta.json"
        )
        cb.parent.best_mean_reward = reward
        with pytest.raises(ValueError, match="nonfinite"):
            cb._on_step()
        assert not list(tmp_path.iterdir())

    def test_no_normalizer_when_model_has_no_vec_normalize(self, tmp_path):
        """A model trained without VecNormalize saves the model alone."""
        from courtside_dynamics.training.train import _SaveBestOnNewBest

        model = _FakeSavableModel(action_dim=6)
        model.get_vec_normalize_env = lambda: None  # type: ignore[attr-defined]

        save_path = tmp_path / "best_vec_normalize.pkl"
        meta_path = tmp_path / "best_model_meta.json"
        cb = self._callback(tmp_path / "best_model.zip", save_path, meta_path)
        cb.init_callback(model)  # type: ignore[arg-type]
        assert cb._on_step() is True
        assert not save_path.exists()
        assert sorted(path.name for path in tmp_path.iterdir()) == [
            "best_model.zip",
            "best_model_meta.json",
        ]
        assert list(json.loads(meta_path.read_text())["artifacts"]) == [
            "best_model.zip"
        ]
        # Outside an EvalCallback there is no reward to record: refused.
        orphan = _SaveBestOnNewBest(
            str(tmp_path / "best_model.zip"), None, meta_path=str(meta_path)
        )
        orphan.init_callback(model)  # type: ignore[arg-type]
        with pytest.raises(RuntimeError, match="callback_on_new_best"):
            orphan._on_step()

    @pytest.mark.parametrize("torn", ["model", "normalizer", "meta"])
    def test_an_interrupted_write_leaves_the_previous_pair_whole(
        self, tmp_path, torn, monkeypatch
    ):
        """A KeyboardInterrupt inside any write (half the bytes
        written) leaves the previous best triple untouched and no
        temporary file behind."""

        class TearingModel(_FakeSavableModel):
            tear = False

            def save(self, path) -> None:
                if self.tear and torn == "model":
                    with open(path, "wb") as handle:
                        handle.write(b"fake-")
                    raise KeyboardInterrupt
                super().save(path)

        class TearingNormalizer:
            tear = False

            def save(self, path) -> None:
                with open(path, "wb") as handle:
                    if self.tear and torn == "normalizer":
                        handle.write(b"new-")
                        raise KeyboardInterrupt
                    handle.write(b"normalizer-1")

        model = TearingModel(action_dim=6)
        normalizer = TearingNormalizer()
        model.get_vec_normalize_env = lambda: normalizer  # type: ignore[attr-defined]
        model_path = tmp_path / "best_model.zip"
        save_path = tmp_path / "best_vec_normalize.pkl"
        meta_path = tmp_path / "best_model_meta.json"
        cb = self._callback(model_path, save_path, meta_path)
        cb.init_callback(model)  # type: ignore[arg-type]
        assert cb._on_step() is True
        first_meta = meta_path.read_bytes()
        model.tear = normalizer.tear = True
        if torn == "meta":
            real_dump = json.dump

            def dump(payload, stream, *args, **kwargs):
                stream.write('{"selected_by": ')
                raise KeyboardInterrupt

            monkeypatch.setattr(json, "dump", dump)
            model.tear = normalizer.tear = False
        with pytest.raises(KeyboardInterrupt):
            cb._on_step()
        if torn == "meta":
            monkeypatch.setattr(json, "dump", real_dump)
        assert model_path.read_bytes() == b"fake-model"
        assert save_path.read_bytes() == b"normalizer-1"
        assert meta_path.read_bytes() == first_meta
        assert sorted(path.name for path in tmp_path.iterdir()) == [
            "best_model.zip",
            "best_model_meta.json",
            "best_vec_normalize.pkl",
        ]


def test_info_dict_eval_callback_aggregates(tmp_path):
    """End-to-end: eval callback records per-episode hit/bounce metrics.

    We don't train a real model — ``_FakeModel`` returns a fixed action,
    so we just need to verify the aggregation pipeline produces the
    expected TB tags with sane values for an env without a phase key.
    """
    from stable_baselines3.common.env_util import make_vec_env

    from courtside_dynamics.callbacks.info_dict_eval import InfoDictEvalCallback
    from courtside_dynamics.envs import WallBallEnv

    eval_env = make_vec_env(lambda: WallBallEnv(episode_len=30), n_envs=1)
    cb = InfoDictEvalCallback(
        eval_env=eval_env,
        n_eval_episodes=2,
        eval_freq=1,
        log_prefix="eval_info",
    )
    cb.model = _FakeModel(action_dim=3)
    cb.n_calls = cb.eval_freq
    cb.num_timesteps = cb.eval_freq
    cb._on_step()
    eval_env.close()

    tb = cb.model.logger.records
    # Per-episode aggregates: final + max for counter-style keys.
    assert "eval_info/bounce_count_final" in tb
    assert "eval_info/bounce_count_max" in tb
    assert "eval_info/paddle_hit_count_final" in tb
    assert "eval_info/wall_contact_count_final" in tb
    # Mean metrics for continuous values.
    assert "eval_info/paddle_touch_mean" in tb
    assert "eval_info/wall_touch_mean" in tb
    assert "eval_info/sensor_data_mean" in tb
    assert "eval_info/episode_length" in tb
    # No phase key configured -> no phase fractions.
    assert not any(k.startswith("eval_info/phase_frac") for k in tb)


def test_info_dict_eval_success_rate_and_ep_mean(tmp_path):
    """With a ``success_key`` set, the callback logs a success rate plus
    per-episode terminal means (``<key>_ep_mean``)."""
    from stable_baselines3.common.env_util import make_vec_env

    from courtside_dynamics.callbacks.info_dict_eval import InfoDictEvalCallback
    from courtside_dynamics.envs import WallBallEnv

    eval_env = make_vec_env(lambda: WallBallEnv(episode_len=30), n_envs=1)
    cb = InfoDictEvalCallback(
        eval_env=eval_env,
        n_eval_episodes=2,
        eval_freq=1,
        log_prefix="eval_info",
        success_key="bounce_count",
        success_threshold=1.0,
    )
    cb.model = _FakeModel(action_dim=3)
    cb.n_calls = cb.eval_freq
    cb.num_timesteps = cb.eval_freq
    cb._on_step()
    eval_env.close()

    tb = cb.model.logger.records
    assert "eval_info/success_rate" in tb
    assert 0.0 <= tb["eval_info/success_rate"] <= 1.0
    # Per-episode terminal mean of a counter key.
    assert "eval_info/bounce_count_ep_mean" in tb
    # The no-op fake policy never completes a rally, so success rate is 0.
    assert tb["eval_info/success_rate"] == 0.0


def test_info_dict_eval_success_rate_omitted_when_key_absent(tmp_path):
    """A success_key that the env never emits must omit success_rate
    entirely (a visible gap) rather than report a confident 0.0."""
    from stable_baselines3.common.env_util import make_vec_env

    from courtside_dynamics.callbacks.info_dict_eval import InfoDictEvalCallback
    from courtside_dynamics.envs import WallBallEnv

    eval_env = make_vec_env(lambda: WallBallEnv(episode_len=30), n_envs=1)
    cb = InfoDictEvalCallback(
        eval_env=eval_env,
        n_eval_episodes=1,
        eval_freq=1,
        log_prefix="eval_info",
        success_key="not_a_real_key",  # WallBall never emits this
        success_threshold=1.0,
    )
    cb.model = _FakeModel(action_dim=3)
    cb.n_calls = cb.eval_freq
    cb.num_timesteps = cb.eval_freq
    cb._on_step()
    eval_env.close()

    assert "eval_info/success_rate" not in cb.model.logger.records


def test_info_dict_eval_compact_schema_and_episode_distribution(tmp_path):
    """Allowlisted metrics stay compact and report rally distributions."""
    import gymnasium as gym
    from gymnasium import spaces
    from stable_baselines3.common.env_util import make_vec_env

    from courtside_dynamics.callbacks.info_dict_eval import InfoDictEvalCallback

    class _OneStepMetricEnv(gym.Env):
        metadata: ClassVar[dict[str, Any]] = {"render_modes": []}

        def __init__(self) -> None:
            self.action_space = spaces.Box(-1.0, 1.0, (1,), dtype=np.float32)
            self.observation_space = spaces.Box(
                -1.0, 1.0, (1,), dtype=np.float32
            )
            self.episode_index = -1

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            self.episode_index = (self.episode_index + 1) % 4
            return np.zeros(1, dtype=np.float32), {}

        def step(self, action):
            del action
            rally_count = (0, 1, 3, 4)[self.episode_index]
            info = {
                "rally_count": rally_count,
                "term_ball_net": self.episode_index in {0, 2},
                "debug_contact_peak": 999.0,
            }
            return np.zeros(1, dtype=np.float32), 0.0, True, False, info

    eval_env = make_vec_env(_OneStepMetricEnv, n_envs=1)
    cb = InfoDictEvalCallback(
        eval_env=eval_env,
        n_eval_episodes=4,
        eval_freq=1,
        info_keys=("rally_count",),
        terminal_info_keys=("term_ball_net",),
        episode_distribution_keys=("rally_count",),
        episode_survival_thresholds={"rally_count": (2, 3, 5)},
        csv_path=str(tmp_path / "eval_info.csv"),
    )
    cb.model = _FakeModel(action_dim=1)
    cb.n_calls = cb.eval_freq
    cb.num_timesteps = cb.eval_freq
    cb._on_step()
    eval_env.close()

    tb = cb.model.logger.records
    assert tb["eval_info/term_ball_net_ep_mean"] == pytest.approx(0.5)
    assert tb["eval_info/rally_count_ep_min"] == 0.0
    assert tb["eval_info/rally_count_ep_p50"] == pytest.approx(2.0)
    assert tb["eval_info/rally_count_ep_p90"] == pytest.approx(3.7)
    assert tb["eval_info/rally_count_ep_max"] == 4.0
    assert tb["eval_info/rally_count_ep_ge_2_rate"] == pytest.approx(0.5)
    assert tb["eval_info/rally_count_ep_ge_3_rate"] == pytest.approx(0.5)
    assert tb["eval_info/rally_count_ep_ge_5_rate"] == 0.0
    assert not any("debug_contact_peak" in key for key in tb)
    assert "eval_info/term_ball_net_mean" not in tb
    assert "eval_info/term_ball_net_max" not in tb
    assert "eval_info/term_ball_net_final" not in tb

    with open(tmp_path / "eval_info.csv") as f:
        rows = list(csv.DictReader(f))
    metric_names = {row["metric"] for row in rows}
    assert "rally_count_ep_p50" in metric_names
    assert "rally_count_ep_ge_2_rate" in metric_names
    assert "rally_count_ep_ge_5_rate" in metric_names
    assert "term_ball_net_ep_mean" in metric_names
    assert not any("debug_contact_peak" in name for name in metric_names)


def _make_reward_decomposition_env():
    """Two-episode env double emitting per-step ``rew_*`` increments.

    Episode 0 delivers ``rew_bonus`` increments (0.25, 0.0, -0.25) — a
    zero total — and episode 1 (0.25, 0.25) — total 0.5. The step count
    differs between episodes on purpose: it separates the mean of
    per-episode sums (0.25) from the step-weighted mean (0.1), the
    terminal-step ``_ep_mean`` (0.0), and the grand total (0.5), so a
    wrong aggregation cannot pass by coincidence. ``energy`` mirrors the
    increments without the ``rew_`` prefix and ``rally_count`` is a
    cumulative counter, covering the explicit/None designation modes.
    """
    import gymnasium as gym
    from gymnasium import spaces

    episodes = ((0.25, 0.0, -0.25), (0.25, 0.25))

    class _Env(gym.Env):
        metadata: ClassVar[dict[str, Any]] = {"render_modes": []}

        def __init__(self) -> None:
            self.action_space = spaces.Box(-1.0, 1.0, (1,), dtype=np.float32)
            self.observation_space = spaces.Box(
                -1.0, 1.0, (1,), dtype=np.float32
            )
            self.episode_index = -1
            self.step_index = 0

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            self.episode_index = (self.episode_index + 1) % len(episodes)
            self.step_index = 0
            return np.zeros(1, dtype=np.float32), {}

        def step(self, action):
            del action
            increments = episodes[self.episode_index]
            value = increments[self.step_index]
            self.step_index += 1
            done = self.step_index >= len(increments)
            info = {
                "rew_bonus": value,
                "energy": value,
                "rally_count": self.step_index,
            }
            return np.zeros(1, dtype=np.float32), value, done, False, info

    return _Env()


def _run_reward_decomposition_eval(**callback_kwargs):
    """Roll both scripted episodes of ``_make_reward_decomposition_env``."""
    from stable_baselines3.common.env_util import make_vec_env

    from courtside_dynamics.callbacks.info_dict_eval import InfoDictEvalCallback

    eval_env = make_vec_env(_make_reward_decomposition_env, n_envs=1)
    cb = InfoDictEvalCallback(
        eval_env=eval_env,
        n_eval_episodes=2,
        eval_freq=1,
        **callback_kwargs,
    )
    cb.model = _FakeModel(action_dim=1)
    cb.n_calls = cb.eval_freq
    cb.num_timesteps = cb.eval_freq
    cb._on_step()
    eval_env.close()
    return cb.model.logger.records


def test_info_dict_eval_episode_sum_records_episode_totals(tmp_path):
    """``rew_*`` step keys land as ``<key>_ep_sum_mean`` — the mean of
    per-episode totals — while every pre-existing aggregate keeps its
    semantics and non-``rew_`` keys stay unsummed by default."""
    csv_path = tmp_path / "eval_info.csv"
    tb = _run_reward_decomposition_eval(
        info_keys=("rew_bonus", "rally_count"),
        csv_path=str(csv_path),
    )

    # Episode totals 0.0 and 0.5 -> mean 0.25.
    assert tb["eval_info/rew_bonus_ep_sum_mean"] == pytest.approx(0.25)
    # Existing aggregates unchanged: step-weighted mean over 5 steps,
    # peak increment, and the terminal-step episode mean.
    assert tb["eval_info/rew_bonus_mean"] == pytest.approx(0.1)
    assert tb["eval_info/rew_bonus_max"] == pytest.approx(0.25)
    assert tb["eval_info/rew_bonus_ep_mean"] == pytest.approx(0.0)
    assert tb["eval_info/rally_count_ep_mean"] == pytest.approx(2.5)
    # A cumulative counter must not gain a nonsense per-step sum.
    assert "eval_info/rally_count_ep_sum_mean" not in tb

    with open(csv_path) as f:
        rows = list(csv.DictReader(f))
    by_metric = {row["metric"]: float(row["value"]) for row in rows}
    assert by_metric["rew_bonus_ep_sum_mean"] == pytest.approx(0.25)


def test_info_dict_eval_episode_sum_explicit_keys_override_prefix():
    """An explicit ``episode_sum_keys`` pins the summed set exactly:
    the listed non-``rew_`` key is summed and the ``rew_`` key is not;
    ``()`` disables episode sums entirely."""
    tb = _run_reward_decomposition_eval(
        info_keys=("rew_bonus", "energy"),
        episode_sum_keys=("energy",),
    )
    assert tb["eval_info/energy_ep_sum_mean"] == pytest.approx(0.25)
    assert "eval_info/rew_bonus_ep_sum_mean" not in tb

    tb = _run_reward_decomposition_eval(
        info_keys=("rew_bonus",),
        episode_sum_keys=(),
    )
    assert not any(key.endswith("_ep_sum_mean") for key in tb)


def test_info_dict_eval_episode_sum_key_missing_from_allowlist_rejected():
    """An explicit sum key absent from the ``info_keys`` allowlist would
    never be collected — a silent no-op — so construction fails loudly."""
    from courtside_dynamics.callbacks.info_dict_eval import InfoDictEvalCallback

    with pytest.raises(ValueError, match="rew_typo"):
        InfoDictEvalCallback(
            eval_env=None,
            info_keys=("rew_bonus",),
            episode_sum_keys=("rew_typo",),
        )


def test_info_dict_eval_episode_sum_matches_hand_summed_paddle_tennis():
    """End-to-end on the real env: each ``rew_*`` component's
    ``_ep_sum_mean`` equals the hand-summed per-episode totals recorded
    from the very same rollout by a tapping wrapper."""
    from collections import defaultdict

    import gymnasium as gym
    from stable_baselines3.common.env_util import make_vec_env

    from courtside_dynamics.callbacks.info_dict_eval import InfoDictEvalCallback
    from courtside_dynamics.envs import PaddleTennisEnv
    from courtside_dynamics.recipes import _PADDLE_TENNIS_REWARD_COMPONENT_KEYS

    recorded_episode_sums: list[dict[str, float]] = []

    class _InfoTap(gym.Wrapper):
        """Record each episode's hand-summed ``rew_*`` totals."""

        def __init__(self, env):
            super().__init__(env)
            self._current: defaultdict[str, float] = defaultdict(float)

        def reset(self, **kwargs):
            self._current = defaultdict(float)
            return self.env.reset(**kwargs)

        def step(self, action):
            obs, reward, terminated, truncated, info = self.env.step(action)
            for key in _PADDLE_TENNIS_REWARD_COMPONENT_KEYS:
                self._current[key] += float(info[key])
            if terminated or truncated:
                recorded_episode_sums.append(dict(self._current))
                self._current = defaultdict(float)
            return obs, reward, terminated, truncated, info

    # The recipe's shaping kwargs with a short truncation cap keep the
    # rollout fast while the statue policy still reaches a point end
    # (a fault pays rew_fault / rew_return, so at least one component
    # is nonzero and the equality below is not 0 == 0 across the board).
    eval_env = make_vec_env(
        lambda: _InfoTap(
            PaddleTennisEnv(
                contact_shaping=0.25, reach_shaping=0.25, episode_len=250
            )
        ),
        n_envs=1,
        seed=0,
    )
    cb = InfoDictEvalCallback(
        eval_env=eval_env,
        n_eval_episodes=2,
        eval_freq=1,
        info_keys=_PADDLE_TENNIS_REWARD_COMPONENT_KEYS,
    )
    cb.model = _FakeModel(action_dim=eval_env.action_space.shape[0])
    cb.n_calls = cb.eval_freq
    cb.num_timesteps = cb.eval_freq
    cb._on_step()
    eval_env.close()

    assert len(recorded_episode_sums) == 2
    tb = cb.model.logger.records
    for key in _PADDLE_TENNIS_REWARD_COMPONENT_KEYS:
        expected = sum(ep[key] for ep in recorded_episode_sums) / len(
            recorded_episode_sums
        )
        assert tb[f"eval_info/{key}_ep_sum_mean"] == pytest.approx(expected)
    # The deterministic statue rollout ends at least one point, so the
    # decomposition carries real signal (guards against a vacuous test).
    assert any(
        abs(value) > 0
        for episode in recorded_episode_sums
        for value in episode.values()
    )


class _FakeSavableModel(_FakeModel):
    """_FakeModel plus SB3's ``save`` contract (appends ``.zip`` to a
    path without a suffix, ``save_util.open_path_pathlib``)."""

    def __init__(self, action_dim: int = 1) -> None:
        super().__init__(action_dim)
        self.save_calls: list[str] = []

    def save(self, path) -> None:
        path = str(path)
        if not os.path.splitext(path)[1]:
            path += ".zip"
        with open(path, "wb") as f:
            f.write(b"fake-model")
        self.save_calls.append(path)


def test_info_dict_eval_task_metric_selection_and_early_stop(tmp_path):
    """Selection compares metrics lexicographically; patience stops training.

    Regression scope: run 20260712_190054's best_model.zip was chosen by
    mean eval reward and completed zero rallies. Selection must follow
    the task metric, with reward only breaking ties, and the early stop
    must count evaluations without improvement of that same score.
    """
    import hashlib
    import json

    from courtside_dynamics.callbacks.info_dict_eval import InfoDictEvalCallback

    cb = InfoDictEvalCallback(
        eval_env=object(),  # never touched by the selection logic
        best_metric_keys=("bounce_count_ep_mean", "episode_reward_mean"),
        best_model_save_path=str(tmp_path),
        early_stop_patience=2,
        early_stop_min_evals=0,
    )
    cb.model = _FakeSavableModel(action_dim=3)

    class FakeNormalizer:
        @staticmethod
        def save(path) -> None:
            with open(path, "wb") as handle:
                handle.write(b"fake-normalizer")

    cb.model.get_vec_normalize_env = lambda: FakeNormalizer()  # type: ignore[attr-defined]

    def meta():
        with open(tmp_path / "best_model_meta.json") as f:
            return json.load(f)

    # First eval: always a new best.
    cb.num_timesteps = 100
    assert cb._update_best_and_maybe_stop(
        {"bounce_count_ep_mean": 1.0, "episode_reward_mean": 5.0}
    )
    assert (tmp_path / "best_model.zip").exists()
    assert meta()["timestep"] == 100
    assert meta()["artifacts"]["best_model.zip"]["sha256"] == hashlib.sha256(
        b"fake-model"
    ).hexdigest()
    assert meta()["artifacts"]["best_vec_normalize.pkl"][
        "sha256"
    ] == hashlib.sha256(b"fake-normalizer").hexdigest()

    # Tied primary metric, better reward tie-break: an improvement.
    cb.num_timesteps = 200
    assert cb._update_best_and_maybe_stop(
        {"bounce_count_ep_mean": 1.0, "episode_reward_mean": 6.0}
    )
    assert meta()["timestep"] == 200
    assert meta()["selection_values"]["episode_reward_mean"] == 6.0

    # Higher reward must NOT outrank a lower task metric.
    cb.num_timesteps = 300
    assert cb._update_best_and_maybe_stop(
        {"bounce_count_ep_mean": 0.5, "episode_reward_mean": 99.0}
    )
    assert meta()["timestep"] == 200, "reward overrode the task metric"

    # Second consecutive non-improvement hits patience=2: stop.
    cb.num_timesteps = 400
    assert not cb._update_best_and_maybe_stop(
        {"bounce_count_ep_mean": 0.5, "episode_reward_mean": 99.0}
    )
    assert meta()["timestep"] == 200
    # The stop records its reason for the run summary.
    assert cb.stop_reason is not None
    assert cb.stop_reason.startswith("early_stop_patience")


def test_info_dict_eval_min_delta_ignores_noise_improvements(tmp_path):
    """Sub-delta differences neither crown a best nor reset the patience.

    Regression scope: run 20260714_211111's best_model.zip was selected
    by a ~1e-8 ``episode_reward_mean`` difference while every task
    metric was 0.0, and that noise event reset the early-stop patience,
    extending a provably dead run by 225k steps.
    """
    import json

    from courtside_dynamics.callbacks.info_dict_eval import InfoDictEvalCallback

    cb = InfoDictEvalCallback(
        eval_env=object(),  # never touched by the selection logic
        best_metric_keys=("bounce_count_ep_mean", "episode_reward_mean"),
        best_model_save_path=str(tmp_path),
        early_stop_patience=2,
        early_stop_min_evals=0,
        # Half the granularity of a 30-episode mean: one real episode
        # (1/30 ~= 0.033) clears it, float noise never does.
        best_metric_min_delta=0.5 / 30,
    )
    cb.model = _FakeSavableModel(action_dim=3)
    cb.model.get_vec_normalize_env = lambda: None  # type: ignore[attr-defined]

    def best_timestep() -> int:
        with open(tmp_path / "best_model_meta.json") as f:
            return json.load(f)["timestep"]

    cb.num_timesteps = 100
    assert cb._update_best_and_maybe_stop(
        {"bounce_count_ep_mean": 0.0, "episode_reward_mean": -1.0}
    )
    assert best_timestep() == 100

    # Float-noise "improvement" on the reward tie-break: not a new best.
    cb.num_timesteps = 200
    assert cb._update_best_and_maybe_stop(
        {"bounce_count_ep_mean": 0.0, "episode_reward_mean": -1.0 + 1e-8}
    )
    assert best_timestep() == 100

    # A real one-episode change (1/30) clears the threshold.
    cb.num_timesteps = 300
    assert cb._update_best_and_maybe_stop(
        {"bounce_count_ep_mean": 1.0 / 30, "episode_reward_mean": -1.0}
    )
    assert best_timestep() == 300

    # Two flat evaluations exhaust patience=2: noise can no longer
    # keep the run alive.
    cb.num_timesteps = 400
    assert cb._update_best_and_maybe_stop(
        {"bounce_count_ep_mean": 1.0 / 30, "episode_reward_mean": -1.0 + 1e-8}
    )
    cb.num_timesteps = 500
    assert not cb._update_best_and_maybe_stop(
        {"bounce_count_ep_mean": 1.0 / 30, "episode_reward_mean": -1.0 - 1e-9}
    )
    assert best_timestep() == 300


def test_info_dict_eval_warmup_does_not_count_against_patience():
    """Earliest stop is eval ``min_evals + patience``.

    Regression scope: the documented "at least 2N evaluations" contract
    was violated because evaluations during the warm-up accrued
    ``_evals_since_best``, allowing a stop at eval ``min_evals + 1``.
    """
    from courtside_dynamics.callbacks.info_dict_eval import InfoDictEvalCallback

    cb = InfoDictEvalCallback(
        eval_env=object(),
        best_metric_keys=("bounce_count_ep_mean",),
        early_stop_patience=2,
        early_stop_min_evals=3,
    )
    cb.model = _FakeSavableModel(action_dim=3)

    flat = {"bounce_count_ep_mean": 0.0}
    # Eval 1 sets the first best; evals 2-3 are warm-up and must not
    # count toward the patience.
    for step in (1, 2, 3, 4):
        cb.num_timesteps = step
        assert cb._update_best_and_maybe_stop(flat) is True, f"eval {step}"
    # Eval 5 = min_evals (3) + patience (2): the stop may now fire.
    cb.num_timesteps = 5
    assert cb._update_best_and_maybe_stop(flat) is False


def test_info_dict_eval_degenerate_signal_stops_dead_runs():
    """Flat selection score + zero ball contact ends the run at the guard
    window, long before patience.

    Regression scope: run 20260714_211111 was provably dead (reward
    exactly -1.0, zero paddle contact) from its second evaluation yet
    burned 750k steps before the patience fired.
    """
    from courtside_dynamics.callbacks.info_dict_eval import InfoDictEvalCallback

    cb = InfoDictEvalCallback(
        eval_env=object(),
        best_metric_keys=("bounce_count_ep_mean",),
        early_stop_patience=20,
        degenerate_stop_evals=3,
        degenerate_guard_keys=("paddle_hit_count_ep_mean",),
    )
    cb.model = _FakeSavableModel(action_dim=3)

    dead = {"bounce_count_ep_mean": 0.0, "paddle_hit_count_ep_mean": 0.0}
    cb.num_timesteps = 1
    assert cb._update_best_and_maybe_stop(dead) is True
    assert cb.stop_reason is None
    cb.num_timesteps = 2
    assert cb._update_best_and_maybe_stop(dead) is True
    cb.num_timesteps = 3
    assert cb._update_best_and_maybe_stop(dead) is False
    # The durable record of WHY the run ended -- the console print
    # vanishes with the Colab runtime; train() persists this into
    # stage_summary.txt.
    assert cb.stop_reason is not None
    assert cb.stop_reason.startswith("degenerate_signal")


def test_info_dict_eval_degenerate_guard_needs_zero_contact():
    """A flat score with nonzero guard metrics (the policy touches the
    ball) or a missing guard key must NOT trip the degenerate stop."""
    from courtside_dynamics.callbacks.info_dict_eval import InfoDictEvalCallback

    for metrics in (
        # Flat score, but the policy interacts with the ball.
        {"bounce_count_ep_mean": 0.0, "paddle_hit_count_ep_mean": 0.5},
        # Flat score, guard key absent: cannot conclude the run is dead.
        {"bounce_count_ep_mean": 0.0},
    ):
        cb = InfoDictEvalCallback(
            eval_env=object(),
            best_metric_keys=("bounce_count_ep_mean",),
            degenerate_stop_evals=3,
            degenerate_guard_keys=("paddle_hit_count_ep_mean",),
        )
        cb.model = _FakeSavableModel(action_dim=3)
        for step in (1, 2, 3, 4, 5):
            cb.num_timesteps = step
            assert cb._update_best_and_maybe_stop(metrics) is True, metrics


def test_info_dict_eval_degenerate_guard_tolerates_float_noise():
    """A float-noise selection key must not disarm the degenerate stop.

    Regression scope: run 20260714_211111's episode_reward_mean jittered
    by ~1e-8 between evaluations of a dead policy; a guard requiring
    bitwise-identical scores would never fire on any key set that keeps
    a continuous reward tie-break.
    """
    from courtside_dynamics.callbacks.info_dict_eval import InfoDictEvalCallback

    cb = InfoDictEvalCallback(
        eval_env=object(),
        best_metric_keys=("bounce_count_ep_mean", "episode_reward_mean"),
        best_metric_min_delta=0.5 / 30,
        degenerate_stop_evals=3,
        degenerate_guard_keys=("paddle_hit_count_ep_mean",),
    )
    cb.model = _FakeSavableModel(action_dim=3)

    outcomes = []
    for step, reward in enumerate((-1.0, -1.0 + 1e-8, -1.0 - 2e-8), 1):
        cb.num_timesteps = step
        outcomes.append(
            cb._update_best_and_maybe_stop(
                {
                    "bounce_count_ep_mean": 0.0,
                    "episode_reward_mean": reward,
                    "paddle_hit_count_ep_mean": 0.0,
                }
            )
        )
    assert outcomes == [True, True, False]


def test_info_dict_eval_degenerate_guard_warmup():
    """Evaluations inside ``degenerate_min_evals`` never enter the guard
    window, so a curriculum run cannot be killed while its schedule still
    holds the start distribution (where a dead full-difficulty eval is
    expected by design)."""
    from courtside_dynamics.callbacks.info_dict_eval import InfoDictEvalCallback

    cb = InfoDictEvalCallback(
        eval_env=object(),
        best_metric_keys=("bounce_count_ep_mean",),
        degenerate_stop_evals=2,
        degenerate_guard_keys=("paddle_hit_count_ep_mean",),
        degenerate_min_evals=3,
    )
    cb.model = _FakeSavableModel(action_dim=3)

    dead = {"bounce_count_ep_mean": 0.0, "paddle_hit_count_ep_mean": 0.0}
    # Evals 1-3 are warm-up; evals 4-5 fill the window; stop at eval 5
    # = degenerate_min_evals + degenerate_stop_evals.
    for step in (1, 2, 3, 4):
        cb.num_timesteps = step
        assert cb._update_best_and_maybe_stop(dead) is True, f"eval {step}"
    cb.num_timesteps = 5
    assert cb._update_best_and_maybe_stop(dead) is False


def test_info_dict_eval_confirm_best_banks_weaker_by_delta_order(
    monkeypatch,
):
    """The banked best uses the same delta-tolerant ordering as
    ``_improves``: when the first key ties within delta and the tie-break
    key decides, the sample with the lower tie-break is the weaker one --
    even if its first key is numerically larger, where a raw tuple
    ``min`` would bank the stronger sample and ratchet the best up to a
    lucky high-water mark."""
    from courtside_dynamics.callbacks.info_dict_eval import InfoDictEvalCallback

    cb = InfoDictEvalCallback(
        eval_env=object(),
        best_metric_keys=(
            "bounce_count_ep_mean",
            "bounce_count_ep_ge_2_rate",
        ),
        confirm_best=True,
        best_metric_min_delta=1.0 / 60,
    )
    cb.model = _FakeSavableModel(action_dim=3)

    cb.num_timesteps = 100
    assert cb._update_best_and_maybe_stop(
        {"bounce_count_ep_mean": 1.0, "bounce_count_ep_ge_2_rate": 0.2}
    )

    # Primary (1.010, 0.90) vs confirmation (1.001, 0.95): key 0 ties
    # within delta, key 1 says the confirmation is stronger, so the
    # primary must be banked. Raw tuple min would pick (1.001, 0.95).
    monkeypatch.setattr(
        cb,
        "_collect_metrics",
        lambda: {
            "bounce_count_ep_mean": 1.001,
            "bounce_count_ep_ge_2_rate": 0.95,
        },
    )
    cb.num_timesteps = 200
    assert cb._update_best_and_maybe_stop(
        {"bounce_count_ep_mean": 1.010, "bounce_count_ep_ge_2_rate": 0.90}
    )
    assert cb._best_score == (1.010, 0.90)


def test_paired_confirm_best_compares_each_seed_block_with_itself():
    """Paired evaluation replays one fixed seed block for the standard
    batch and another for the confirmation batch. Banking the weaker
    sample stored a confirmation-block best that every later standard
    batch was measured against, so an unchanged policy reading higher
    on its standard block passed the first test and re-rolled (and lost)
    a confirmation at every evaluation: 19 extra 30-episode batches in
    20 evaluations. Each block is now compared only with itself."""
    from courtside_dynamics.callbacks.info_dict_eval import InfoDictEvalCallback

    cb = InfoDictEvalCallback(
        eval_env=object(),
        best_metric_keys=_PADDLE_SELECTION_KEYS,
        best_metric_min_delta={
            "crossings_ep_mean": 0.5 / 30,
            "success_rate": 0.5 / 30,
            "episode_reward_mean": 0.25,
        },
        confirm_best=True,
        eval_seed=7,
    )
    cb.model = _FakeSavableModel(action_dim=3)
    # policy -> (standard-block reading, confirmation-block reading); a
    # deterministic policy reads the same on a block at every evaluation.
    policy = {"blocks": None}
    confirmations: list[int] = []

    def reading(crossings, success, reward):
        return {
            "crossings_ep_mean": crossings,
            "success_rate": success,
            "episode_reward_mean": reward,
        }

    def collect():
        standard, confirmation = policy["blocks"]
        if cb._confirmation_pass:
            confirmations.append(cb.num_timesteps)
            return dict(confirmation)
        return dict(standard)

    cb._collect_metrics = collect  # type: ignore[method-assign]

    def evaluate(step, standard, confirmation):
        policy["blocks"] = (standard, confirmation)
        cb.num_timesteps = step
        assert cb._update_best_and_maybe_stop(cb._collect_metrics())

    evaluate(1, reading(0.0, 0.0, 0.0), reading(0.0, 0.0, -0.5))
    assert confirmations == [1]
    assert cb._best_score == (0.0, 0.0, 0.0)
    assert cb._best_confirm_score == (0.0, 0.0, -0.5)
    # An improved policy: +1.6 reward on the standard block, +1.3 on the
    # confirmation block. Accepted on its confirmation.
    unchanged = (reading(0.0, 0.0, 1.6), reading(0.0, 0.0, 1.3))
    for step in range(2, 21):
        evaluate(step, *unchanged)
    assert confirmations == [1, 2]
    assert cb._best_score == (0.0, 0.0, 1.6)
    assert cb._best_confirm_score == (0.0, 0.0, 1.3)

    # One more conversion on both blocks: accepted, both blocks banked.
    one = 1.0 / 30
    evaluate(21, reading(one, one, 1.6), reading(one, one, 1.3))
    assert confirmations == [1, 2, 21]
    assert cb._best_score == (one, one, 1.6)
    assert cb._best_confirm_score == (one, one, 1.3)
    # Better on the standard block only: its confirmation block ties its
    # own best, so it is rejected and the best is unchanged.
    evaluate(22, reading(2 * one, 2 * one, 1.6), reading(one, one, 1.3))
    assert confirmations == [1, 2, 21, 22]
    assert cb._best_score == (one, one, 1.6)
    # A stage reset forgets both blocks' bests.
    cb.reset_selection_state()
    assert cb._best_score is None and cb._best_confirm_score is None


def test_info_dict_eval_confirm_best_requires_second_batch(
    tmp_path, monkeypatch
):
    """A candidate best must also win an independent confirmation batch.

    Regression scope: run 20260714_050506's best checkpoint (600k) beat
    its plateau by exactly one lucky 2-bounce episode in 30 -- a
    single-batch fluke that a second sample would have rejected.
    """
    import json

    from courtside_dynamics.callbacks.info_dict_eval import InfoDictEvalCallback

    cb = InfoDictEvalCallback(
        eval_env=object(),
        best_metric_keys=("bounce_count_ep_mean",),
        best_model_save_path=str(tmp_path),
        confirm_best=True,
        best_metric_min_delta=0.5 / 30,
    )
    cb.model = _FakeSavableModel(action_dim=3)
    cb.model.get_vec_normalize_env = lambda: None  # type: ignore[attr-defined]

    def meta() -> dict:
        with open(tmp_path / "best_model_meta.json") as f:
            return json.load(f)

    # The first evaluation is accepted without a confirmation pass:
    # there is no best to defend yet.
    cb.num_timesteps = 100
    assert cb._update_best_and_maybe_stop({"bounce_count_ep_mean": 1.0})
    assert meta()["timestep"] == 100
    assert "confirmation_values" not in meta()

    # Candidate improvement whose confirmation batch ties the old best:
    # rejected, the fluke does not become best_model.zip.
    monkeypatch.setattr(
        cb, "_collect_metrics", lambda: {"bounce_count_ep_mean": 1.0}
    )
    cb.num_timesteps = 200
    assert cb._update_best_and_maybe_stop({"bounce_count_ep_mean": 1.1})
    assert meta()["timestep"] == 100

    # Confirmed improvement: accepted, both batches recorded, and the
    # stored best score is the weaker of the two samples.
    monkeypatch.setattr(
        cb, "_collect_metrics", lambda: {"bounce_count_ep_mean": 1.2}
    )
    cb.num_timesteps = 300
    assert cb._update_best_and_maybe_stop({"bounce_count_ep_mean": 1.3})
    assert meta()["timestep"] == 300
    assert meta()["selection_values"] == {"bounce_count_ep_mean": 1.3}
    assert meta()["confirmation_values"] == {"bounce_count_ep_mean": 1.2}
    assert cb._best_score == (1.2,)


def test_info_dict_eval_selection_writes_artifacts_end_to_end(tmp_path):
    """A live eval pass under ``best_metric_keys`` writes model + meta and
    logs ``episode_reward_mean`` alongside the info aggregates."""
    import json

    from stable_baselines3.common.env_util import make_vec_env

    from courtside_dynamics.callbacks.info_dict_eval import InfoDictEvalCallback
    from courtside_dynamics.envs import WallBallEnv

    eval_env = make_vec_env(lambda: WallBallEnv(episode_len=30), n_envs=1)
    cb = InfoDictEvalCallback(
        eval_env=eval_env,
        n_eval_episodes=2,
        eval_freq=1,
        success_key="bounce_count",
        best_metric_keys=(
            "bounce_count_ep_mean",
            "success_rate",
            "episode_reward_mean",
        ),
        best_model_save_path=str(tmp_path),
    )
    cb.model = _FakeSavableModel(action_dim=3)
    cb.n_calls = cb.eval_freq
    cb.num_timesteps = 12345
    cb._on_step()
    eval_env.close()

    assert "eval_info/episode_reward_mean" in cb.model.logger.records
    assert (tmp_path / "best_model.zip").exists()
    with open(tmp_path / "best_model_meta.json") as f:
        meta = json.load(f)
    assert meta["timestep"] == 12345
    assert meta["selection_rule_version"] == "courtside-selection/2"
    assert meta["selection_keys"] == [
        "bounce_count_ep_mean",
        "success_rate",
        "episode_reward_mean",
    ]
    assert set(meta["selection_values"]) == set(meta["selection_keys"])
    assert set(meta["artifacts"]) == {"best_model.zip"}


def test_info_dict_eval_archive_best_copies_the_best_triple(tmp_path):
    """``archive_best`` snapshots whatever ``_save_best`` wrote -- the
    stage-gated curriculum calls it just before ``reset_selection_state``
    would let the next stage's first eval overwrite the champion."""
    import json

    from gymnasium.envs.classic_control import PendulumEnv
    from stable_baselines3.common.env_util import make_vec_env

    from courtside_dynamics.callbacks.info_dict_eval import (
        InfoDictEvalCallback,
    )

    eval_env = make_vec_env(PendulumEnv, n_envs=1)
    try:
        save_dir = tmp_path / "model"
        save_dir.mkdir()
        callback = InfoDictEvalCallback(
            eval_env, best_model_save_path=str(save_dir)
        )

        # Nothing saved yet: archiving is a clean no-op.
        empty_dest = tmp_path / "stage_bests" / "stage_00"
        assert callback.archive_best(str(empty_dest)) is None
        assert not empty_dest.exists()

        # Simulate a saved best triple (contents are opaque bytes to the
        # archive; only the meta json is parsed).
        (save_dir / "best_model.zip").write_bytes(b"model-bytes")
        (save_dir / "best_vec_normalize.pkl").write_bytes(b"norm-bytes")
        meta = {"timestep": 123, "context": {"curriculum_stage_index": 1.0}}
        (save_dir / "best_model_meta.json").write_text(
            json.dumps(meta) + "\n"
        )

        dest = tmp_path / "stage_bests" / "stage_01"
        returned = callback.archive_best(str(dest))
        assert returned == meta
        assert (dest / "best_model.zip").read_bytes() == b"model-bytes"
        assert (dest / "best_vec_normalize.pkl").read_bytes() == b"norm-bytes"
        assert json.loads((dest / "best_model_meta.json").read_text()) == meta
        # Originals stay in place: the archive is a copy, not a move.
        assert (save_dir / "best_model.zip").exists()

        # Without a normalizer file (non-VecNormalize runs), the model
        # and meta still archive.
        (save_dir / "best_vec_normalize.pkl").unlink()
        dest2 = tmp_path / "stage_bests" / "stage_02"
        assert callback.archive_best(str(dest2)) == meta
        assert (dest2 / "best_model.zip").exists()
        assert not (dest2 / "best_vec_normalize.pkl").exists()

        # No save path configured: always a no-op.
        callback_no_path = InfoDictEvalCallback(eval_env)
        assert callback_no_path.archive_best(str(tmp_path / "x")) is None
    finally:
        eval_env.close()


def test_confirmation_batch_is_published_for_pooling(tmp_path, monkeypatch):
    """``last_confirmation_metrics`` exposes the second batch.

    It is a full ``n_eval_episodes`` rollout on the same distribution that
    the run already paid for; the performance gate can pool it into the
    promotion window instead of discarding it.
    """
    import json

    from courtside_dynamics.callbacks.info_dict_eval import InfoDictEvalCallback

    cb = InfoDictEvalCallback(
        eval_env=object(),
        best_metric_keys=("bounce_count_ep_mean",),
        best_model_save_path=str(tmp_path),
        confirm_best=True,
        best_metric_min_delta=0.5 / 30,
    )
    cb.model = _FakeSavableModel(action_dim=3)
    cb.model.get_vec_normalize_env = lambda: None  # type: ignore[attr-defined]

    # First evaluation: accepted unconfirmed, so there is no second batch.
    cb.num_timesteps = 100
    assert cb._update_best_and_maybe_stop({"bounce_count_ep_mean": 1.0})
    assert cb.last_confirmation_metrics is None

    # A confirmed improvement publishes the confirmation batch.
    monkeypatch.setattr(
        cb, "_collect_metrics", lambda: {"bounce_count_ep_mean": 1.2}
    )
    cb.num_timesteps = 200
    assert cb._update_best_and_maybe_stop({"bounce_count_ep_mean": 1.3})
    assert cb.last_confirmation_metrics == {"bounce_count_ep_mean": 1.2}
    with open(tmp_path / "best_model_meta.json") as stream:
        assert json.load(stream)["timestep"] == 200

    # A *rejected* candidate still publishes its batch: as evidence about
    # the policy it is valid either way, and a pooling gate must not see a
    # sample set that depends on the selection outcome.
    monkeypatch.setattr(
        cb, "_collect_metrics", lambda: {"bounce_count_ep_mean": 0.2}
    )
    cb.num_timesteps = 300
    assert cb._update_best_and_maybe_stop({"bounce_count_ep_mean": 1.9})
    assert cb.last_confirmation_metrics == {"bounce_count_ep_mean": 0.2}
    with open(tmp_path / "best_model_meta.json") as stream:
        assert json.load(stream)["timestep"] == 200


def test_confirmation_slot_is_cleared_on_every_evaluation():
    """A stale confirmation must never be pooled into a later decision."""
    from stable_baselines3.common.env_util import make_vec_env

    from courtside_dynamics.callbacks.info_dict_eval import InfoDictEvalCallback
    from courtside_dynamics.envs import WallBallEnv

    eval_env = make_vec_env(lambda: WallBallEnv(episode_len=30), n_envs=1)
    try:
        cb = InfoDictEvalCallback(
            eval_env=eval_env,
            n_eval_episodes=1,
            eval_freq=1,
            success_key="bounce_count",
        )
        cb.model = _FakeSavableModel(action_dim=3)
        cb.model.get_vec_normalize_env = lambda: None  # type: ignore[attr-defined]
        cb.n_calls = 1
        cb.last_confirmation_metrics = {"stale": 1.0}

        assert cb._on_step() is True
        assert cb.completed_evals == 1
        assert cb.last_confirmation_metrics is None
    finally:
        eval_env.close()


def test_info_dict_eval_multiple_workers_require_a_paired_seed():
    """Validate the callback and direct collector before the first reset."""
    from stable_baselines3.common.env_util import make_vec_env

    from courtside_dynamics.callbacks.info_dict_eval import (
        InfoDictEvalCallback,
        collect_episode_metrics,
    )

    class _ZeroWorkerEnv:
        num_envs = 0

    with pytest.raises(ValueError, match="positive integer"):
        InfoDictEvalCallback(eval_env=_ZeroWorkerEnv(), n_eval_episodes=1)

    eval_env = make_vec_env(_VariableLengthSeedEnv, n_envs=4)
    try:
        with pytest.raises(ValueError, match="unpaired"):
            InfoDictEvalCallback(eval_env=eval_env, n_eval_episodes=2)
        with pytest.raises(ValueError, match="unpaired"):
            collect_episode_metrics(object(), eval_env, n_eval_episodes=2)
        assert eval_env.get_attr("reset_calls") == [0] * 4
        cb = InfoDictEvalCallback(eval_env=eval_env, eval_seed=0, n_eval_episodes=2)
        assert cb.eval_env is eval_env
    finally:
        eval_env.close()


def test_info_dict_eval_accepts_a_single_worker_eval_env():
    from stable_baselines3.common.env_util import make_vec_env

    from courtside_dynamics.callbacks.info_dict_eval import InfoDictEvalCallback
    from courtside_dynamics.envs import WallBallEnv

    eval_env = make_vec_env(lambda: WallBallEnv(episode_len=20), n_envs=1)
    try:
        cb = InfoDictEvalCallback(eval_env=eval_env, n_eval_episodes=1)
        assert cb.eval_env is eval_env
    finally:
        eval_env.close()


def test_evaluations_npz_records_the_primary_batch_not_the_confirmation(
    tmp_path, monkeypatch
):
    """Ordering guard: the npz row must be the evaluation's own batch.

    ``confirm_best`` reruns ``_collect_metrics``, which overwrites the
    per-episode sample buffer the npz writer reads. The writer therefore
    has to run BEFORE selection; if the two are ever reordered the reward
    curve would silently start plotting confirmation batches -- a
    conditionally-sampled subset drawn only when a candidate beat the
    running best.
    """
    import numpy as np
    from stable_baselines3.common.env_util import make_vec_env

    from courtside_dynamics.callbacks.info_dict_eval import InfoDictEvalCallback
    from courtside_dynamics.envs import WallBallEnv

    npz_path = tmp_path / "evaluations.npz"
    eval_env = make_vec_env(lambda: WallBallEnv(episode_len=30), n_envs=1)
    try:
        cb = InfoDictEvalCallback(
            eval_env=eval_env,
            n_eval_episodes=1,
            eval_freq=1,
            success_key="bounce_count",
            evaluations_npz_path=str(npz_path),
            best_metric_keys=("bounce_count_ep_mean",),
            best_model_save_path=str(tmp_path),
            confirm_best=True,
        )
        cb.model = _FakeSavableModel(action_dim=3)
        cb.model.get_vec_normalize_env = lambda: None  # type: ignore[attr-defined]

        # First evaluation: real rollout, no confirmation possible.
        cb.n_calls = 1
        assert cb._on_step() is True
        first = np.load(npz_path)["results"][0].copy()

        # Second evaluation: force a candidate improvement so the
        # confirmation batch runs, and make its samples unmistakable.
        sentinel = 12345.0

        def _confirmation_batch():
            cb._last_episode_samples = ([sentinel], [7])
            return {"bounce_count_ep_mean": 99.0}

        monkeypatch.setattr(cb, "_collect_metrics", _confirmation_batch)
        cb.n_calls = 2
        assert cb._on_step() is True

        payload = np.load(npz_path)
        # Row 0 is untouched, and the sentinel from the confirmation-shaped
        # rollout is the only thing row 1 could contain if ordering broke.
        assert payload["results"][0] == pytest.approx(first)
        assert payload["results"].shape[0] == 2
        assert sentinel in payload["results"][1]
        # The confirmation ran (it is what produced the sentinel row), but
        # it did not add a row of its own.
        assert cb.last_confirmation_metrics is not None
    finally:
        eval_env.close()


def test_info_dict_eval_csv_append_failure_logs_and_continues(tmp_path, capsys):
    """Review §2.2: an I/O error appending eval_info.csv (a Drive FUSE
    hiccup) propagated out of ``model.learn()`` and killed the run. It
    is a diagnostic artifact, so it must log and continue like the npz
    writer -- with TensorBoard and ``last_metrics`` still populated."""
    from stable_baselines3.common.env_util import make_vec_env

    from courtside_dynamics.callbacks.info_dict_eval import InfoDictEvalCallback

    unwritable = tmp_path / "eval_info.csv"
    unwritable.mkdir()  # opening a directory for append raises OSError
    eval_env = make_vec_env(_make_reward_decomposition_env, n_envs=1)
    cb = InfoDictEvalCallback(
        eval_env=eval_env,
        n_eval_episodes=2,
        eval_freq=1,
        csv_path=str(unwritable),
    )
    cb.model = _FakeModel(action_dim=1)
    cb.n_calls = cb.eval_freq
    cb.num_timesteps = cb.eval_freq
    try:
        assert cb._on_step() is True
    finally:
        eval_env.close()

    assert cb.last_metrics is not None
    assert "eval_info/rew_bonus_ep_sum_mean" in cb.model.logger.records
    out = capsys.readouterr().out
    assert "could not append" in out
    assert str(unwritable) in out


def _make_schema_env():
    """Two-step episodes emitting every aggregate family's raw material."""
    import gymnasium as gym
    from gymnasium import spaces

    class _Env(gym.Env):
        metadata: ClassVar[dict[str, Any]] = {"render_modes": []}

        def __init__(self) -> None:
            self.action_space = spaces.Box(-1.0, 1.0, (1,), dtype=np.float32)
            self.observation_space = spaces.Box(
                -1.0, 1.0, (1,), dtype=np.float32
            )
            self.step_index = 0

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            self.step_index = 0
            return np.zeros(1, dtype=np.float32), {}

        def step(self, action):
            del action
            self.step_index += 1
            done = self.step_index >= 2
            info = {
                "hits": self.step_index,
                "phase": self.step_index % 2,
                "rew_bonus": 0.5,
                "term_fault": done,
                "rally": 3,
                "debug": 1.0,
                "vector": np.zeros(3),
            }
            return np.zeros(1, dtype=np.float32), 1.0, done, False, info

    return _Env()


@pytest.mark.parametrize(
    "callback_kwargs",
    [
        pytest.param(
            {
                "info_keys": ("hits", "rew_bonus"),
                "terminal_info_keys": ("term_fault",),
                "episode_distribution_keys": ("rally",),
                "episode_survival_thresholds": {"rally": (2, 5)},
                "success_key": "hits",
                "phase_key": "phase",
                "phase_labels": {0: "serve", 1: "rally"},
            },
            id="compact-schema",
        ),
        pytest.param({}, id="all-scalars"),
    ],
)
def test_producible_metric_names_mirror_collected_metrics(callback_kwargs):
    """The resolver train() validates selection keys against must name
    exactly what an evaluation emits -- if the two drift, a valid key
    gets rejected or a typo slips through (review §2.1)."""
    from stable_baselines3.common.env_util import make_vec_env

    from courtside_dynamics.callbacks._info import _scalar_info_keys
    from courtside_dynamics.callbacks.info_dict_eval import InfoDictEvalCallback

    probe = _make_schema_env()
    _, reset_info = probe.reset()
    step_info = probe.step(probe.action_space.sample())[-1]
    info_keys = {*_scalar_info_keys(reset_info), *_scalar_info_keys(step_info)}

    eval_env = make_vec_env(_make_schema_env, n_envs=1)
    cb = InfoDictEvalCallback(
        eval_env=eval_env, n_eval_episodes=3, eval_freq=1, **callback_kwargs
    )
    cb.model = _FakeModel(action_dim=1)
    try:
        collected = cb._collect_metrics()
    finally:
        eval_env.close()

    assert set(collected) == cb.producible_metric_names(info_keys)
    assert cb.unresolvable_metrics(collected, info_keys) == []


def test_unresolvable_metrics_flags_typos_only():
    from courtside_dynamics.callbacks.info_dict_eval import InfoDictEvalCallback

    cb = InfoDictEvalCallback(
        eval_env=object(), phase_key="phase", info_keys=("crossings",)
    )
    info_keys = {"crossings", "phase", "debug"}
    names = [
        "corssings_ep_mean",  # typo
        "crossings_ep_mean",
        "debug_mean",  # emitted by the env, filtered by info_keys
        "phase_frac_7",  # an undeclared integer phase label
        "phase_frac_serve",  # a label that was never declared
        "curriculum_stage_index",  # a context metric set later
        "success_rate",  # no success_key configured
    ]
    assert cb.unresolvable_metrics(
        names, info_keys, context_names=("curriculum_stage_index",)
    ) == ["corssings_ep_mean", "debug_mean", "phase_frac_serve", "success_rate"]


def test_missing_selection_key_is_reported_every_evaluation(capsys):
    """Report every incomplete evaluation and keep the last valid best."""
    from courtside_dynamics.callbacks.info_dict_eval import InfoDictEvalCallback

    cb = InfoDictEvalCallback(
        eval_env=object(),
        best_metric_keys=("crossings_ep_mean", "episode_reward_mean"),
        degenerate_stop_evals=3,
        degenerate_guard_keys=("hits_ep_mean",),
    )
    cb.model = _FakeSavableModel(action_dim=1)

    cb._update_best_and_maybe_stop(
        {"crossings_ep_mean": 1.0, "episode_reward_mean": 1.0, "hits_ep_mean": 0.0}
    )
    assert capsys.readouterr().out == ""

    for step in (2, 3):
        cb.num_timesteps = step
        cb._update_best_and_maybe_stop({"episode_reward_mean": 5.0})
        out = capsys.readouterr().out
        assert "has no selection key 'crossings_ep_mean'" in out
        assert f"at step {step}" in out
        assert "degenerate guard key(s) ['hits_ep_mean'] absent" in out
    # A reward jump cannot win on an incomplete score.
    assert cb._best_score == (1.0, 1.0)


# ---------------------------------------------------------------------------
# 2026-10-05 fix batch (docs/repo_review_20261005.md §5b, §7.2)
# ---------------------------------------------------------------------------


def test_scalar_info_keys_accepts_numpy_scalars():
    """numpy registers its integer/floating scalars with ``numbers`` but
    not ``np.bool_``, so a flag computed as ``np.abs(x) > y`` vanished
    from every aggregate -- including terminal and success keys."""
    info = {
        "flag": np.bool_(True),
        "count": np.int64(3),
        "small": np.uint8(2),
        "ratio": np.float32(0.5),
        "zero_d_bool": np.array(False),
    }
    assert _scalar_info_keys(info) == sorted(info)


def test_info_dict_eval_aggregates_numpy_bool_terminal_flags():
    """End-to-end: an ``np.bool_`` fault flag reaches ``<key>_ep_mean``."""
    import gymnasium as gym
    from gymnasium import spaces
    from stable_baselines3.common.env_util import make_vec_env

    from courtside_dynamics.callbacks.info_dict_eval import InfoDictEvalCallback

    class _Env(gym.Env):
        metadata: ClassVar[dict[str, Any]] = {"render_modes": []}

        def __init__(self) -> None:
            self.action_space = spaces.Box(-1.0, 1.0, (1,), dtype=np.float32)
            self.observation_space = spaces.Box(
                -1.0, 1.0, (1,), dtype=np.float32
            )
            self.episode_index = -1

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            self.episode_index += 1
            return np.zeros(1, dtype=np.float32), {}

        def step(self, action):
            del action
            info = {"term_net": np.bool_(self.episode_index % 2 == 0)}
            return np.zeros(1, dtype=np.float32), 0.0, True, False, info

    eval_env = make_vec_env(_Env, n_envs=1)
    cb = InfoDictEvalCallback(
        eval_env=eval_env,
        n_eval_episodes=4,
        eval_freq=1,
        info_keys=(),
        terminal_info_keys=("term_net",),
        success_key="term_net",
    )
    cb.model = _FakeModel(action_dim=1)
    try:
        metrics = cb._collect_metrics()
    finally:
        eval_env.close()
    assert metrics["term_net_ep_mean"] == pytest.approx(0.5)
    assert metrics["success_rate"] == pytest.approx(0.5)


_PADDLE_SELECTION_KEYS = (
    "crossings_ep_mean",
    "success_rate",
    "episode_reward_mean",
)


def test_per_key_min_delta_lets_a_rate_tie_break_register():
    """Review §5b #8 (*confirmed*): one 0.25 delta sized for crossings
    made a +20 pp success_rate gain at tied crossings a non-improvement.
    A per-key mapping scales each key's threshold to its own noise."""
    from courtside_dynamics.callbacks.info_dict_eval import InfoDictEvalCallback

    best = (5.0, 0.50, 3.0)
    candidate = (5.1, 0.70, 3.1)

    scalar = InfoDictEvalCallback(
        eval_env=object(),
        best_metric_keys=_PADDLE_SELECTION_KEYS,
        best_metric_min_delta=0.25,
    )
    assert not scalar._improves(candidate, best)

    per_key = InfoDictEvalCallback(
        eval_env=object(),
        best_metric_keys=_PADDLE_SELECTION_KEYS,
        best_metric_min_delta={
            "crossings_ep_mean": 0.25,
            "success_rate": 0.05,
            "episode_reward_mean": 0.25,
        },
    )
    assert per_key._improves(candidate, best)
    # The crossings key still absorbs its own noise: a crossings-only
    # wobble inside 0.25 at tied rates is no improvement.
    assert not per_key._improves((5.2, 0.50, 3.0), best)
    # The configured mapping stays inspectable.
    assert per_key.best_metric_min_delta == {
        "crossings_ep_mean": 0.25,
        "success_rate": 0.05,
        "episode_reward_mean": 0.25,
    }


def test_min_delta_mapping_validation():
    from courtside_dynamics.callbacks.info_dict_eval import InfoDictEvalCallback

    def build(delta):
        return InfoDictEvalCallback(
            eval_env=object(),
            best_metric_keys=_PADDLE_SELECTION_KEYS,
            best_metric_min_delta=delta,
        )

    # Missing keys mean 0.0 (strict comparison on that key).
    partial = build({"crossings_ep_mean": 0.25})
    assert partial._min_deltas == (0.25, 0.0, 0.0)
    assert build(0.1)._min_deltas == (0.1, 0.1, 0.1)
    with pytest.raises(ValueError, match=r"\['crossings'\].*not selection"):
        build({"crossings": 0.25})
    with pytest.raises(TypeError, match="must be a number"):
        build({"success_rate": True})
    with pytest.raises(TypeError, match="must be a number"):
        build({"success_rate": "0.05"})
    with pytest.raises(TypeError, match="must be a number"):
        build(True)
    for bad in (-0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="finite and nonnegative"):
            build({"success_rate": bad})
        with pytest.raises(ValueError, match="finite and nonnegative"):
            build(bad)
    # No selection keys: any named key is unknown.
    with pytest.raises(ValueError, match="not selection keys"):
        InfoDictEvalCallback(
            eval_env=object(), best_metric_min_delta={"success_rate": 0.05}
        )


def _statue_stream(evaluations: int):
    """A dead PaddleTennis run's evaluations: zero side-A contact, the
    opponent's crossings flat within noise, and an episode reward that
    wanders by ~0.3 per evaluation (escrow clawbacks, opponent faults)."""
    for index in range(evaluations):
        yield {
            "crossings_ep_mean": 3.0 + (0.1 if index % 3 == 1 else 0.0),
            "success_rate": 0.0,
            "episode_reward_mean": -1.0 + (0.3 if index % 2 else 0.0),
            "legal_hit_count_a_ep_mean": 0.0,
        }


def _run_guard(degenerate_flat_keys, evaluations: int = 12, stream=None):
    from courtside_dynamics.callbacks.info_dict_eval import InfoDictEvalCallback

    cb = InfoDictEvalCallback(
        eval_env=object(),
        best_metric_keys=_PADDLE_SELECTION_KEYS,
        best_metric_min_delta={
            "crossings_ep_mean": 0.25,
            "success_rate": 0.05,
            "episode_reward_mean": 0.25,
        },
        degenerate_stop_evals=5,
        degenerate_guard_keys=("legal_hit_count_a_ep_mean",),
        degenerate_flat_keys=degenerate_flat_keys,
    )
    cb.model = _FakeSavableModel(action_dim=3)
    if stream is None:
        stream = _statue_stream(evaluations)
    for step, metrics in enumerate(stream, 1):
        cb.num_timesteps = step
        if not cb._update_best_and_maybe_stop(metrics):
            return step, cb.stop_reason
    return None, cb.stop_reason


def test_degenerate_guard_fires_on_statue_when_flat_keys_exclude_reward():
    """Review §7.2 (*confirmed*): a dead statue run was stopped at eval
    9-26 instead of the designed 5, because its wandering reward broke
    the all-keys flatness test. Judging flatness on the count/rate keys
    fires at the designed window."""
    stopped_at, reason = _run_guard(("crossings_ep_mean", "success_rate"))
    assert stopped_at == 5
    assert reason is not None
    assert reason.startswith(
        "degenerate_signal: crossings_ep_mean/success_rate flat"
    )
    # Legacy None (every selection key must be flat): the wandering
    # reward keeps this very stream alive, exactly as before.
    stopped_at, reason = _run_guard(None)
    assert stopped_at is None
    assert reason is None


def _success_swing_stream(evaluations: int, swing: float):
    """A no-contact stream whose crossings are constant and whose
    success_rate alternates by ``swing`` -- between success_rate's own
    0.05 delta and crossings' 0.25 when ``swing`` is 0.1."""
    for index in range(evaluations):
        yield {
            "crossings_ep_mean": 3.0,
            "success_rate": swing if index % 2 else 0.0,
            "episode_reward_mean": -1.0,
            "legal_hit_count_a_ep_mean": 0.0,
        }


def test_degenerate_guard_judges_each_flat_key_by_its_own_delta():
    """The per-key deltas define flatness key by key. A success_rate
    swinging by 0.1 is moving by its own 0.05 delta, so the signal is not
    flat and the guard must not stop the run, even though 0.1 sits
    inside the largest configured delta (0.25). A 0.04 swing is within
    its delta: flat, and the guard fires at the designed window."""
    flat_keys = ("crossings_ep_mean", "success_rate")
    stopped_at, reason = _run_guard(
        flat_keys, stream=_success_swing_stream(12, 0.1)
    )
    assert stopped_at is None
    assert reason is None
    stopped_at, reason = _run_guard(
        flat_keys, stream=_success_swing_stream(12, 0.04)
    )
    assert stopped_at == 5
    assert reason is not None and reason.startswith("degenerate_signal")


def test_degenerate_flat_keys_validation():
    from courtside_dynamics.callbacks.info_dict_eval import InfoDictEvalCallback

    def build(flat_keys):
        return InfoDictEvalCallback(
            eval_env=object(),
            best_metric_keys=_PADDLE_SELECTION_KEYS,
            degenerate_flat_keys=flat_keys,
        )

    assert build(None).degenerate_flat_keys is None
    assert build(["success_rate"])._flat_indices == (1,)
    with pytest.raises(ValueError, match=r"\['crossings'\] are not selection"):
        build(("crossings",))
    with pytest.raises(ValueError, match="at least one"):
        build(())
    with pytest.raises(TypeError, match="sequence of strings"):
        build("success_rate")


def _make_seed_echo_env():
    """Two-step episodes whose content is a pure function of the reset
    seed and options: ``draw`` comes from the seeded ``np_random`` and
    ``serve_a`` reports the ``serve_side`` option. Every non-None reset
    seed and every options dict lands in the class-level logs."""
    import gymnasium as gym
    from gymnasium import spaces

    class _SeedEchoEnv(gym.Env):
        metadata: ClassVar[dict[str, Any]] = {"render_modes": []}
        seeds: ClassVar[list[int]] = []
        options_seen: ClassVar[list[dict]] = []

        def __init__(self) -> None:
            self.action_space = spaces.Box(-1.0, 1.0, (1,), dtype=np.float32)
            self.observation_space = spaces.Box(
                -10.0, 10.0, (2,), dtype=np.float32
            )
            self.draw = 0.0
            self.serve_a = 0.0
            self.step_index = 0

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            if seed is not None:
                type(self).seeds.append(int(seed))
            if options:
                type(self).options_seen.append(dict(options))
            self.draw = float(self.np_random.uniform(-1.0, 1.0))
            self.serve_a = float((options or {}).get("serve_side") == "a")
            self.step_index = 0
            return self._obs(), {}

        def _obs(self):
            return np.array([self.draw, self.serve_a], dtype=np.float32)

        def step(self, action):
            del action
            self.step_index += 1
            done = self.step_index >= 2
            info = {"draw": self.draw, "serve_a": self.serve_a}
            return self._obs(), self.draw, done, False, info

    return _SeedEchoEnv


def _paired_callback(env_cls, *, normalize: bool, **kwargs):
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.vec_env import VecNormalize

    from courtside_dynamics.callbacks.info_dict_eval import InfoDictEvalCallback

    eval_env = make_vec_env(env_cls, n_envs=1, seed=123)
    if normalize:
        # train()'s eval wrapper: frozen statistics, true reward.
        eval_env = VecNormalize(
            eval_env, norm_obs=True, norm_reward=False, training=False
        )
    cb = InfoDictEvalCallback(
        eval_env=eval_env,
        n_eval_episodes=4,
        eval_freq=1,
        info_keys=("draw", "serve_a"),
        **kwargs,
    )
    cb.model = _FakeModel(action_dim=1)
    return cb, eval_env


@pytest.mark.parametrize("normalize", [False, True], ids=["raw", "vecnormalize"])
def test_paired_evaluation_replays_identical_feeds(normalize):
    """Contract C3: with ``eval_seed`` every evaluation replays the same
    per-episode seeds (and options), so two consecutive evaluations of a
    fixed deterministic policy measure exactly the same thing -- also
    through train()'s ``VecNormalize(training=False)`` eval wrapper."""
    from courtside_dynamics.callbacks.info_dict_eval import (
        CONFIRMATION_SEED_OFFSET,
    )

    env_cls = _make_seed_echo_env()
    cb, eval_env = _paired_callback(
        env_cls,
        normalize=normalize,
        eval_seed=500,
        eval_reset_options=({"serve_side": "a"}, {"serve_side": "b"}),
    )
    try:
        first = cb._collect_metrics()
        first_samples = cb._last_episode_samples
        second = cb._collect_metrics()
        assert second == first
        assert cb._last_episode_samples == first_samples
        assert env_cls.seeds == [500, 501, 502, 503] * 2
        # Options cycle i % len: episodes 0 and 2 serve from side a.
        assert first["serve_a_ep_mean"] == pytest.approx(0.5)
        assert env_cls.options_seen == [
            {"serve_side": "a"},
            {"serve_side": "b"},
        ] * 4

        # The confirm_best batch rolls its own block: an independent
        # sample, itself identical at every evaluation.
        env_cls.seeds.clear()
        confirmation = cb._collect_confirmation_metrics()
        assert env_cls.seeds == [
            500 + CONFIRMATION_SEED_OFFSET + index for index in range(4)
        ]
        assert confirmation["draw_ep_mean"] != first["draw_ep_mean"]
        assert cb._collect_confirmation_metrics() == confirmation
        # ...and the standard batch is untouched by it.
        assert cb._collect_metrics() == first
    finally:
        eval_env.close()


def test_unpaired_evaluation_keeps_the_legacy_stream():
    """``eval_seed=None``: one reset opens each batch and the eval env's
    RNG continues across evaluations, exactly as before."""
    env_cls = _make_seed_echo_env()
    cb, eval_env = _paired_callback(env_cls, normalize=False)
    try:
        first = cb._collect_metrics()
        second = cb._collect_metrics()
    finally:
        eval_env.close()
    # Only make_vec_env's construction seed ever reached reset().
    assert env_cls.seeds == [123]
    assert env_cls.options_seen == []
    assert first["draw_ep_mean"] != second["draw_ep_mean"]


def test_paired_evaluation_validation():
    from courtside_dynamics.callbacks.info_dict_eval import InfoDictEvalCallback

    with pytest.raises(TypeError, match="eval_seed must be an integer"):
        InfoDictEvalCallback(eval_env=object(), eval_seed=True)
    with pytest.raises(ValueError, match="nonnegative"):
        InfoDictEvalCallback(eval_env=object(), eval_seed=-1)
    with pytest.raises(ValueError, match="requires eval_seed"):
        InfoDictEvalCallback(
            eval_env=object(), eval_reset_options=({"serve_side": "a"},)
        )
    with pytest.raises(TypeError, match="sequence of option mappings"):
        InfoDictEvalCallback(
            eval_env=object(), eval_seed=0, eval_reset_options={"a": 1}
        )
    with pytest.raises(TypeError, match="string keys"):
        InfoDictEvalCallback(
            eval_env=object(), eval_seed=0, eval_reset_options=({1: "a"},)
        )
    with pytest.raises(ValueError, match="at least one"):
        InfoDictEvalCallback(
            eval_env=object(), eval_seed=0, eval_reset_options=()
        )


def test_best_model_meta_records_the_selecting_batch(tmp_path):
    """stage_summary's best-checkpoint block reads the batch that won
    selection from best_model_meta.json (``metrics``), not another
    stream's reward or one episode's ``_final`` counters."""
    import json

    env_cls = _make_seed_echo_env()
    cb, eval_env = _paired_callback(
        env_cls,
        normalize=False,
        eval_seed=7,
        best_metric_keys=("draw_ep_mean",),
        best_model_save_path=str(tmp_path),
    )
    cb.model = _FakeSavableModel(action_dim=1)
    cb.model.get_vec_normalize_env = lambda: None  # type: ignore[attr-defined]
    cb.n_calls = 1
    cb.num_timesteps = 100
    try:
        assert cb._on_step() is True
    finally:
        eval_env.close()
    with open(tmp_path / "best_model_meta.json") as stream:
        meta = json.load(stream)
    assert cb.last_metrics is not None
    assert meta["metrics"] == pytest.approx(cb.last_metrics)
    assert "episode_reward_mean" in meta["metrics"]
    assert meta["eval_seed"] == 7


def test_degenerate_signal_does_not_treat_nan_as_flat():
    from courtside_dynamics.callbacks.info_dict_eval import InfoDictEvalCallback

    cb = InfoDictEvalCallback(
        eval_env=object(),
        best_metric_keys=("crossings_ep_mean",),
        best_metric_min_delta=0.05,
        degenerate_stop_evals=2,
        degenerate_guard_keys=("success_rate",),
    )
    nan = float("nan")
    assert cb._update_best_and_maybe_stop(
        {"crossings_ep_mean": nan, "success_rate": 0.0}
    )
    assert cb._best_score is None
    assert cb._update_best_and_maybe_stop(
        {"crossings_ep_mean": nan, "success_rate": 0.0}
    )
    assert cb.stop_reason is None


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -float("inf"), None])
@pytest.mark.parametrize("block", ["metrics", "confirm_metrics"])
def test_invalid_live_selection_never_publishes_or_replaces_a_best(
    tmp_path, monkeypatch, capsys, invalid, block
):
    from courtside_dynamics.callbacks.info_dict_eval import InfoDictEvalCallback

    cb = InfoDictEvalCallback(
        eval_env=object(), best_metric_keys=("headline", "reward"), eval_seed=10,
        confirm_best=True, best_model_save_path=str(tmp_path), early_stop_patience=1,
    )
    cb.model = _FakeSavableModel(action_dim=1)
    cb.model.get_vec_normalize_env = lambda: None
    path = tmp_path / "best_model_meta.json"

    def evaluate(step, *, broken):
        cb.num_timesteps = step
        primary = {"headline": step, "reward": 1.0}
        confirm = {"headline": step / 2, "reward": 1.0}
        if broken:
            target = primary if block == "metrics" else confirm
            if invalid is None:
                del target["reward"]
            else:
                target["reward"] = invalid
        monkeypatch.setattr(cb, "_collect_metrics", lambda: confirm)
        assert cb._update_best_and_maybe_stop(primary)

    evaluate(1, broken=True)
    assert not path.exists()
    assert cb._best_score is cb._best_confirm_score is None
    assert f"step 1 {block}" in capsys.readouterr().out
    evaluate(2, broken=False)
    saved = path.read_bytes()
    assert json.loads(saved)["selection_rule_version"] == "courtside-selection/2"
    evaluate(3, broken=True)
    assert path.read_bytes() == saved
    assert cb._best_score == (2, 1)
    assert cb._best_confirm_score == (1, 1)
    assert cb._evals_since_best == 0
    evaluate(4, broken=False)
    assert json.loads(path.read_bytes())["timestep"] == 4


def test_paired_confirm_best_first_best_eliminates_cross_block_bias():
    """callbacks-1: eval 1 rolls confirmation so eval 2's confirmation
    block is compared against eval 1's confirmation block (0.2 -> 0.5),
    never cross-block against eval 1's standard block (0.8)."""
    from courtside_dynamics.callbacks.info_dict_eval import InfoDictEvalCallback

    cb = InfoDictEvalCallback(
        eval_env=object(),
        best_metric_keys=("score",),
        best_metric_min_delta=0.0,
        confirm_best=True,
        eval_seed=11,
    )
    cb.model = _FakeSavableModel(action_dim=1)
    samples = [
        {"score": 0.8},  # eval 1 standard
        {"score": 0.2},  # eval 1 confirm (banked as _best_confirm_score)
        {"score": 0.9},  # eval 2 standard (> 0.8)
        {"score": 0.5},  # eval 2 confirm (> 0.2, though < 0.8!)
    ]
    cb._collect_metrics = lambda: samples.pop(0)  # type: ignore[method-assign]
    cb.num_timesteps = 100
    assert cb._update_best_and_maybe_stop(cb._collect_metrics())
    assert cb._best_score == (0.8,)
    assert cb._best_confirm_score == (0.2,)

    cb.num_timesteps = 200
    assert cb._update_best_and_maybe_stop(cb._collect_metrics())
    assert cb._best_score == (0.9,)
    assert cb._best_confirm_score == (0.5,)
    assert samples == []


def test_unpaired_confirm_best_within_delta_tie_is_symmetric_and_keeps_score_intact():
    """Unpaired within-delta ties bank min(score, confirm_score)
    regardless of order and do not mutate ``score`` before
    ``_degenerate_signal`` sees it."""
    from courtside_dynamics.callbacks.info_dict_eval import InfoDictEvalCallback

    banked: list[tuple[float, ...] | None] = []
    seen_by_degenerate: list[tuple[float, ...]] = []
    for pair in ((1.0, 1.01), (1.01, 1.0)):
        cb = InfoDictEvalCallback(
            eval_env=object(),
            best_metric_keys=("score",),
            best_metric_min_delta=0.05,
            confirm_best=True,
            eval_seed=None,
        )
        cb.model = _FakeSavableModel(action_dim=1)
        seen_this: list[tuple[float, ...]] = []
        orig_deg = cb._degenerate_signal

        def spy_deg(score, metrics, _orig=orig_deg, _seen=seen_this):
            _seen.append(score)
            return _orig(score, metrics)

        cb._degenerate_signal = spy_deg  # type: ignore[method-assign]
        cb._collect_metrics = lambda _val=pair[1]: {"score": _val}  # type: ignore[method-assign]
        assert cb._update_best_and_maybe_stop({"score": 0.0})
        assert cb._update_best_and_maybe_stop({"score": pair[0]})
        banked.append(cb._best_score)
        seen_by_degenerate.append(seen_this[-1])
    assert banked == [(1.0,), (1.0,)]
    assert seen_by_degenerate == [(1.0,), (1.01,)]


def test_video_record_rejects_info_row_fn_without_csv_header(tmp_path):
    from courtside_dynamics.callbacks.video_record import VideoRecordCallback

    with pytest.raises(ValueError, match="info_row_fn without csv_header"):
        VideoRecordCallback(
            env_fn=lambda: None,
            save_path=str(tmp_path),
            video_length=5,
            info_row_fn=lambda info, r, tr, d: [r],
        )


def test_video_record_note_rendered_requires_captured_frames_and_honest_sync_warning(
    tmp_path, monkeypatch, capsys
):
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.vec_env import VecNormalize

    from courtside_dynamics.callbacks import video_record
    from courtside_dynamics.callbacks.video_record import VideoRecordCallback
    from courtside_dynamics.envs import BallBalanceEnv

    def env_fn():
        return BallBalanceEnv(episode_len=8)

    class _FramesStub(_PassthroughVideoRecorder):
        frames: ClassVar[list[object]] = []

        def reset(self):
            self.recorded_frames = list(self.frames)
            return super().reset()

    monkeypatch.setattr(video_record, "VecVideoRecorder", _FramesStub)
    # 1. No captured frame -> _rendered_in_process remains False.
    _FramesStub.frames = []
    cb = VideoRecordCallback(
        env_fn=env_fn, save_path=str(tmp_path / "a"), video_length=2, save_freq=1
    )
    cb.model = _FakeModel(action_dim=6)
    cb.model.get_vec_normalize_env = lambda: None  # type: ignore[attr-defined]
    cb.n_calls = 1
    cb.num_timesteps = 1
    cb._on_step()
    assert video_record._rendered_in_process is False

    # 2. Captured frame -> note_rendered() flips _rendered_in_process True.
    _FramesStub.frames = [np.zeros((2, 2, 3), dtype=np.uint8)]
    cb2 = VideoRecordCallback(
        env_fn=env_fn, save_path=str(tmp_path / "b"), video_length=2, save_freq=1
    )
    cb2.model = _FakeModel(action_dim=6)
    cb2.model.get_vec_normalize_env = lambda: None  # type: ignore[attr-defined]
    cb2.n_calls = 1
    cb2.num_timesteps = 1
    cb2._on_step()
    assert video_record._rendered_in_process is True

    # 3. Sync failure warning reports fresh (identity) stats, not "last-synced".
    train_vn = VecNormalize(make_vec_env(env_fn, n_envs=1))
    try:
        cb3 = VideoRecordCallback(
            env_fn=env_fn,
            save_path=str(tmp_path / "c"),
            video_length=2,
            save_freq=1,
        )
        cb3.model = _FakeModel(action_dim=6)
        cb3.model.get_vec_normalize_env = lambda: train_vn  # type: ignore[attr-defined]
        cb3.model.get_env = lambda: (_ for _ in ()).throw(AttributeError("no env"))  # type: ignore[attr-defined]
        cb3.n_calls = 1
        cb3.num_timesteps = 1
        cb3._on_step()
    finally:
        train_vn.close()
    out = capsys.readouterr().out
    assert "fresh (identity)" in out
    assert "last-synced" not in out


# -- Track 2.1: vectorized evaluation & double-reset elimination --------------


class _ResetCountWrapper(gym.Wrapper):
    def __init__(self, env: gym.Env) -> None:
        super().__init__(env)
        self.reset_calls = 0

    def reset(self, **kwargs):
        self.reset_calls += 1
        return self.env.reset(**kwargs)


class _VariableLengthSeedEnv(gym.Env):
    """Deterministic variable-length env to test out-of-order worker completion.

    Episode ``seed`` runs for ``2 + (seed % 5)`` steps with float64 non-trivial
    per-step increments so floating-point addition order is strictly tested.
    """

    metadata: ClassVar[dict[str, Any]] = {"render_modes": []}

    def __init__(self) -> None:
        super().__init__()
        self.observation_space = gym.spaces.Box(
            low=-10.0, high=10.0, shape=(3,), dtype=np.float32
        )
        self.action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(1,), dtype=np.float32
        )
        self._seed = 0
        self._step = 0
        self._max_steps = 3
        self._serve = 0.0
        self.reset_calls = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.reset_calls += 1
        self._seed = 0 if seed is None else int(seed)
        self._step = 0
        # Varying lengths so worker 1 finishes before worker 0 and vice versa.
        self._max_steps = 2 + ((self._seed * 3 + 1) % 5)
        self._serve = 1.0 if (options or {}).get("serve_side") == "a" else 0.0
        obs = np.array(
            [self._seed * 0.01, self._serve, 0.0], dtype=np.float32
        )
        return obs, {}

    def step(self, action):
        self._step += 1
        done = self._step >= self._max_steps
        val = (self._seed + 0.123456789) / (self._step + 1.7)
        obs = np.array(
            [self._seed * 0.01, self._serve, float(self._step)],
            dtype=np.float32,
        )
        info = {
            "counter": self._step,
            "noisy_float": val,
            "rew_part": val * 0.3,
            "serve_a": self._serve,
            "phase": self._step % 2,
            "term_flag": float(done and self._seed % 2 == 0),
        }
        return obs, float(val), done, False, info


def test_eval_vec_env_eliminates_paired_double_reset():
    """DummyEvalVecEnv resets each paired episode exactly once (no wasted auto-reset)."""
    from stable_baselines3.common.env_util import make_vec_env

    from courtside_dynamics.callbacks.eval_vec_env import DummyEvalVecEnv
    from courtside_dynamics.callbacks.info_dict_eval import (
        collect_episode_metrics,
    )

    for n_envs in (1, 3):
        ev = make_vec_env(
            lambda: _ResetCountWrapper(_VariableLengthSeedEnv()),
            n_envs=n_envs,
            seed=99,
            vec_env_cls=DummyEvalVecEnv,
        )
        try:
            batch = collect_episode_metrics(
                _FakeModel(action_dim=1),
                ev,
                n_eval_episodes=5,
                seed_base=100,
                reset_options=({"serve_side": "a"}, {"serve_side": "b"}),
                info_keys=("counter", "noisy_float", "rew_part", "serve_a"),
                terminal_info_keys=("term_flag",),
                phase_key="phase",
            )
            total_resets = sum(e.env.reset_calls for e in ev.envs)
            assert total_resets == 5
            assert batch.total_episodes == 5
        finally:
            ev.close()


def test_collect_episode_metrics_out_of_order_workers_match_single_worker_bit_for_bit():
    """Variable-length episodes finishing out of order flush in strict 0..N-1 order."""
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.vec_env import DummyVecEnv

    from courtside_dynamics.callbacks.eval_vec_env import DummyEvalVecEnv
    from courtside_dynamics.callbacks.info_dict_eval import (
        collect_episode_metrics,
    )

    kwargs = dict(
        n_eval_episodes=9,
        seed_base=500,
        reset_options=({"serve_side": "a"}, {"serve_side": "b"}),
        info_keys=("counter", "noisy_float", "rew_part", "serve_a"),
        terminal_info_keys=("term_flag",),
        episode_distribution_keys=("counter",),
        episode_survival_thresholds={"counter": (3, 5)},
        success_key="counter",
        success_threshold=4.0,
        phase_key="phase",
        phase_labels={0: "even", 1: "odd"},
    )
    model = _FakeModel(action_dim=1)
    ref_env = make_vec_env(_VariableLengthSeedEnv, n_envs=1, seed=0)
    try:
        ref = collect_episode_metrics(model, ref_env, **kwargs)
    finally:
        ref_env.close()

    for cls, n_envs in (
        (DummyEvalVecEnv, 1),
        (DummyEvalVecEnv, 4),
        (DummyVecEnv, 4),
    ):
        ev = make_vec_env(_VariableLengthSeedEnv, n_envs=n_envs, seed=0, vec_env_cls=cls)
        try:
            got = collect_episode_metrics(model, ev, **kwargs)
        finally:
            ev.close()
        assert got.metrics == ref.metrics
        assert got.episode_rewards == ref.episode_rewards
        assert got.episode_lengths == ref.episode_lengths
        assert got.total_steps == ref.total_steps
        assert got.total_episodes == ref.total_episodes


def test_unpaired_worker_count_is_one_even_when_paired_evaluation_is_parallel():
    from courtside_dynamics.training.train import TrainConfig, _resolved_eval_n_envs

    for requested in (None, 1, 4):
        cfg = TrainConfig(
            env_fn=_VariableLengthSeedEnv, n_envs=2, vec_env="subproc",
            eval_n_envs=requested,
        )
        assert _resolved_eval_n_envs(cfg, paired=False, n_episodes=3) == 1
        assert _resolved_eval_n_envs(cfg, paired=True, n_episodes=3) == min(
            requested or 2, 3
        )


@pytest.mark.parametrize("backend", ["dummy", "subproc", "eval_dummy", "eval_subproc"])
def test_paired_vector_batch_handles_idle_workers_and_reused_slots(backend):
    """One and three episodes on two workers match a serial batch exactly."""
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

    from courtside_dynamics.callbacks.eval_vec_env import (
        DummyEvalVecEnv,
        SubprocEvalVecEnv,
    )
    from courtside_dynamics.callbacks.info_dict_eval import collect_episode_metrics

    cls = {
        "dummy": DummyVecEnv,
        "subproc": SubprocVecEnv,
        "eval_dummy": DummyEvalVecEnv,
        "eval_subproc": SubprocEvalVecEnv,
    }[backend]
    model = _FakeModel(action_dim=1)
    serial = make_vec_env(_VariableLengthSeedEnv, n_envs=1, vec_env_cls=cls)
    parallel = make_vec_env(_VariableLengthSeedEnv, n_envs=2, vec_env_cls=cls)
    try:
        for episodes in (1, 3):
            if episodes == 3:
                # A full SB3 reset can leave reset_infos as a tuple.
                parallel.reset()
            before = sum(parallel.get_attr("reset_calls"))
            kwargs = dict(
                n_eval_episodes=episodes,
                seed_base=500,
                reset_options=({"serve_side": "a"}, {"serve_side": "b"}),
                info_keys=("counter", "noisy_float", "serve_a"),
            )
            expected = collect_episode_metrics(model, serial, **kwargs)
            assert collect_episode_metrics(model, parallel, **kwargs) == expected
            assert sum(parallel.get_attr("reset_calls")) == before + episodes
    finally:
        parallel.close()
        serial.close()


def test_stochastic_paired_eval_rejects_interleaved_draws_before_reset(tmp_path):
    from stable_baselines3.common.env_util import make_vec_env

    from courtside_dynamics.callbacks.info_dict_eval import (
        InfoDictEvalCallback,
        collect_episode_metrics,
    )
    from courtside_dynamics.experiments import harness
    from courtside_dynamics.experiments.protocols import EvalProtocol

    protocol = EvalProtocol(
        id="stochastic@v1",
        recipe=None,
        env_cls=_VariableLengthSeedEnv,
        env_kwargs={},
        paired=True,
        seed_start=500,
        deterministic=False,
        n_episodes=3,
    )
    with pytest.raises(ValueError, match="deterministic=False"):
        harness.evaluate(tmp_path / "missing.zip", None, protocol, n_envs=2)
    assert harness._resolve_eval_n_envs(protocol, 1) == 1
    one = protocol.derive("one@v1", n_episodes=1)
    assert harness._resolve_eval_n_envs(one, 2) == 1

    env = make_vec_env(_VariableLengthSeedEnv, n_envs=2)
    try:
        with pytest.raises(ValueError, match="deterministic=False"):
            InfoDictEvalCallback(
                eval_env=env, eval_seed=500, n_eval_episodes=3, deterministic=False
            )
        with pytest.raises(ValueError, match="deterministic=False"):
            collect_episode_metrics(
                object(), env, seed_base=500, **protocol.measurement_kwargs()
            )
        assert env.get_attr("reset_calls") == [0, 0]
        batch = collect_episode_metrics(
            _FakeModel(), env, seed_base=500, **one.measurement_kwargs()
        )
        assert batch.total_episodes == 1
        assert env.get_attr("reset_calls") == [1, 0]
    finally:
        env.close()


def test_serial_stochastic_callback_keeps_sampling_actions():
    class SamplingModel(_FakeModel):
        def predict(self, obs, deterministic=True):
            assert deterministic is False
            return super().predict(obs, deterministic=deterministic)

    cb, env = _paired_callback(
        _make_seed_echo_env(), normalize=False, eval_seed=500, deterministic=False
    )
    try:
        cb.model = SamplingModel()
        assert cb._collect_metrics()["episode_length"] == 2.0
    finally:
        env.close()


def test_paired_eval_rejects_stateful_multi_worker_wrapper_before_reset():
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.vec_env import VecNormalize

    from courtside_dynamics.callbacks.info_dict_eval import (
        InfoDictEvalCallback,
        collect_episode_metrics,
    )

    env = VecNormalize(make_vec_env(_VariableLengthSeedEnv, n_envs=2), training=True)
    try:
        with pytest.raises(TypeError, match="frozen VecNormalize"):
            InfoDictEvalCallback(eval_env=env, n_eval_episodes=1, eval_seed=7)
        with pytest.raises(TypeError, match="frozen VecNormalize"):
            collect_episode_metrics(object(), env, n_eval_episodes=1, seed_base=7)
        assert env.get_attr("reset_calls") == [0, 0]
    finally:
        env.close()


def test_paired_eval_checks_every_seed_before_collecting(monkeypatch):
    from courtside_dynamics.callbacks import info_dict_eval
    from courtside_dynamics.seed_ledger import ReservedSeedError

    with pytest.raises(ReservedSeedError, match="3000-3099"):
        info_dict_eval.reset_eval_episode(object(), 2999, 1, None)
    with pytest.raises(ReservedSeedError, match="3000-3099"):
        info_dict_eval.collect_episode_metrics(
            object(), object(), n_eval_episodes=2, seed_base=2999
        )
    with pytest.raises(ReservedSeedError, match="3000-3099"):
        info_dict_eval.InfoDictEvalCallback(
            eval_env=object(), n_eval_episodes=2, eval_seed=2999
        )
    monkeypatch.setattr(info_dict_eval, "CONFIRMATION_SEED_OFFSET", 2998)
    with pytest.raises(ReservedSeedError, match="3000-3099"):
        info_dict_eval.InfoDictEvalCallback(
            eval_env=object(), n_eval_episodes=2, eval_seed=1, confirm_best=True
        )


def _short_paddle_tennis():
    from courtside_dynamics.envs.paddle_tennis import PaddleTennisEnv

    return PaddleTennisEnv(episode_len=80)


@pytest.mark.parametrize("algo_name", ["PPO", "SAC"])
def test_vectorized_subproc_eval_matches_single_worker_bit_for_bit_on_paddle_tennis(
    algo_name,
):
    """Real PPO and SAC+gSDE policies on PaddleTennis with SelectiveVecNormalize:
    SubprocEvalVecEnv(n_envs=2) matches DummyVecEnv(n_envs=1) bit for bit."""
    from stable_baselines3 import PPO, SAC
    from stable_baselines3.common.env_util import make_vec_env

    from courtside_dynamics.callbacks.eval_vec_env import (
        DummyEvalVecEnv,
        SubprocEvalVecEnv,
    )
    from courtside_dynamics.callbacks.info_dict_eval import (
        collect_episode_metrics,
    )
    from courtside_dynamics.training.train import SelectiveVecNormalize

    ref_base = make_vec_env(_short_paddle_tennis, n_envs=1, seed=42)
    ref_vn = SelectiveVecNormalize(
        ref_base,
        norm_obs=True,
        norm_reward=False,
        normalize_obs_excluded_indices=(0, 1),
    )
    try:
        obs = ref_vn.reset()
        for _ in range(10):
            obs, _, _, _ = ref_vn.step(
                np.zeros((1, ref_vn.action_space.shape[0]), dtype=np.float32)
            )
        ref_vn.training = False

        if algo_name == "PPO":
            model = PPO("MlpPolicy", ref_vn, seed=0, device="cpu", verbose=0)
        else:
            model = SAC(
                "MlpPolicy",
                ref_vn,
                seed=0,
                device="cpu",
                use_sde=True,
                verbose=0,
            )

        eval_kwargs = dict(
            n_eval_episodes=4,
            deterministic=True,
            seed_base=1_000_000,
            reset_options=({"serve_side": "a"}, {"serve_side": "b"}),
            info_keys=("crossings", "legal_hit_count_a", "episode_rally_returns_a"),
            terminal_info_keys=("term_out_of_bounds", "term_timeout"),
            success_key="episode_rally_returns_a",
            phase_key="rally_phase",
        )
        ref = collect_episode_metrics(model, ref_vn, **eval_kwargs)

        for cls, n_envs in ((DummyEvalVecEnv, 1), (SubprocEvalVecEnv, 2)):
            base = make_vec_env(
                _short_paddle_tennis, n_envs=n_envs, seed=42, vec_env_cls=cls
            )
            vn = SelectiveVecNormalize(
                base,
                norm_obs=True,
                norm_reward=False,
                training=False,
                normalize_obs_excluded_indices=(0, 1),
            )
            vn.obs_rms = ref_vn.obs_rms
            vn.ret_rms = ref_vn.ret_rms
            try:
                got = collect_episode_metrics(model, vn, **eval_kwargs)
            finally:
                vn.close()
            assert got.metrics == ref.metrics
            assert got.episode_rewards == ref.episode_rewards
            assert got.episode_lengths == ref.episode_lengths
    finally:
        ref_vn.close()

