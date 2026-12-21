"""Curriculum checks before training or recording a promotion."""

import pytest

from courtside_dynamics.callbacks.env_attr_schedule import LinearEnvAttrScheduleCallback
from courtside_dynamics.envs import BallBalanceEnv, PaddleTennisEnv, WallBallEnv
from courtside_dynamics.recipes import RECIPES, build_train_config
from courtside_dynamics.training.ladder_certification import apply_stage
from courtside_dynamics.training.train import (
    TrainConfig,
    _validate_live_settings,
    train,
)


def _gate(*stages, metric_key="episode_reward_mean"):
    return {
        "metric_key": metric_key,
        "stages": stages,
        "threshold": 0,
        "sustain_evals": 1,
    }


@pytest.mark.parametrize("headline", [None, "episode_rally_returns_a"])
def test_gate_metric_is_checked_even_without_headline_selection(tmp_path, headline):
    metric = "episode_rally_returns_a_ep_maen"
    cfg = TrainConfig(
        env_fn=lambda: PaddleTennisEnv(episode_len=10),
        log_dir=str(tmp_path),
        seed=42,
        n_envs=1,
        total_timesteps=4,
        eval_freq=2,
        n_eval_episodes=1,
        record_video=False,
        headline_key=headline,
        performance_gate=_gate(
            {"episode_len": 10}, {"episode_len": 12}, metric_key=metric
        ),
    )
    with pytest.raises(
        ValueError, match=rf"performance_gate\.metric_key '{metric}'.*did you mean"
    ):
        train(cfg)
    assert not (tmp_path / "metrics" / "eval_info.csv").exists()
    assert not (tmp_path / "reports" / "curriculum_stages.json").exists()


def test_gate_rejects_constructor_only_setting_on_a_future_stage(tmp_path):
    run_dir = tmp_path / "run"
    cfg = TrainConfig(
        env_fn=PaddleTennisEnv,
        log_dir=str(run_dir),
        performance_gate=_gate({"episode_len": 10}, {"volley_rule": "legal"}),
    )
    with pytest.raises(ValueError, match="stage 1.*training.*volley_rule"):
        train(cfg)
    assert not run_dir.exists()


def test_gate_checks_the_distinct_evaluation_factory(tmp_path):
    cfg = TrainConfig(
        env_fn=WallBallEnv,
        eval_env_fn=BallBalanceEnv,
        log_dir=str(tmp_path / "run"),
        performance_gate=_gate({"serve_speed": 4.0}),
    )
    with pytest.raises(ValueError, match="stage 0.*evaluation.*serve_speed"):
        train(cfg)


@pytest.mark.parametrize(
    "key,value",
    [
        ("serve_vy_max", 0.5),
        ("serve_speed_jitter", -0.1),
        ("serve_speed", -1.0),
        ("serve_lob", float("nan")),
        ("serve_start_x", float("inf")),
        ("paddle_start_x", -30.0),
        ("recovery_reset_probability", 1.0),
        ("post_bounce_reset_fraction", 1.0),
    ],
)
def test_invalid_wall_ball_future_stages_fail_before_worker_start(tmp_path, key, value):
    run_dir = tmp_path / "run"
    cfg = TrainConfig(
        env_fn=WallBallEnv,
        log_dir=str(run_dir),
        performance_gate=_gate({"serve_speed": 5.2}, {key: value}),
    )
    with pytest.raises(ValueError, match=key):
        train(cfg)
    assert not run_dir.exists()


def test_wall_ball_rechecks_fence_after_all_stage_settings(tmp_path):
    # Each stage sets the start before the fence. The new start is outside
    # the old fence and must be checked against the new one.
    first = {"paddle_start_x": -1.6, "paddle_x_fence": (-2.3, -0.2)}
    second = {"paddle_start_x": -3.9, "paddle_x_fence": (-4.7, -2.6)}
    cfg = TrainConfig(
        env_fn=WallBallEnv, log_dir=str(tmp_path), performance_gate=_gate(first, second)
    )
    _validate_live_settings(cfg, ())
    cfg.performance_gate = _gate(first, {"paddle_x_fence": (-4.7, -2.6)})
    with pytest.raises(ValueError, match="paddle_start_x.*clipped"):
        _validate_live_settings(cfg, ())


def test_schedule_cannot_change_constructor_only_settings(tmp_path):
    cfg = TrainConfig(
        env_fn=WallBallEnv,
        log_dir=str(tmp_path / "run"),
        env_attr_schedules=(
            {
                "attr_name": "paddle_x_target_range",
                "start_value": -4,
                "end_value": -2,
                "hold_until_timesteps": 0,
                "end_timesteps": 100,
            },
        ),
    )
    with pytest.raises(ValueError, match="env_attr_schedules.*paddle_x_target_range"):
        train(cfg)


def test_paddle_live_settings_preserve_the_effective_rules():
    env = PaddleTennisEnv()
    try:
        assert not env.set_wrapper_attr("volley_rule", "legal", force=False)
        with pytest.raises(AttributeError, match="volley_rule"):
            env.volley_rule = "legal"
        applied, failures = apply_stage(env, {"volley_rule": "legal"})
        assert not applied and "volley_rule" in failures[0]
        env.reset(seed=23)
        assert env.volley_rule == "fault"
        assert env._rules.rules.require_bounce_before_return
        assert env.set_wrapper_attr("points_per_episode", 2, force=False)
        assert env.points_per_episode == 2
        with pytest.raises(ValueError, match="points_per_episode"):
            env.set_wrapper_attr("points_per_episode", 0, force=False)
        with pytest.raises(ValueError, match="episode_len"):
            env.set_wrapper_attr("episode_len", 0, force=False)
    finally:
        env.close()


@pytest.mark.parametrize(
    "name",
    [
        name
        for name, recipe in RECIPES.items()
        if recipe.extra_cfg.get("performance_gate")
        or recipe.extra_cfg.get("env_attr_schedules")
    ],
)
def test_shipped_curricula_support_all_live_settings(tmp_path, name):
    cfg = build_train_config(name, seed=42, log_dir=str(tmp_path))
    schedules = [
        LinearEnvAttrScheduleCallback(**spec) for spec in cfg.env_attr_schedules
    ]
    _validate_live_settings(cfg, schedules)
