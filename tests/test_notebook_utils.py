"""Tests for the notebook-facing run-report and artifact-audit helpers.

``print_stage_summary`` and ``check_run_artifacts`` are the notebook's
post-training troubleshooting surface: the first replays the end-of-run
report inline, the second audits the run directory against the shared
``EXPECTED_ARTIFACTS`` registry and explains what a missing artifact
usually means. Both must degrade gracefully on partial/crashed runs.
"""

from __future__ import annotations

import csv
import hashlib
import json
import zipfile
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytest
from gymnasium import Env
from gymnasium.spaces import Box

from courtside_dynamics.notebook_utils import (
    RunConfigPlanMismatch,
    _rollout_wall_ball_seed,
    _summarize_wall_ball_episodes,
    _wall_ball_constructor_kwargs_match,
    check_run_artifacts,
    evaluate_best_wall_ball,
    load_campaign_manifest,
    next_stage_attempt_dir,
    paddle_campaign_metrics,
    print_stage_summary,
    require_campaign_fingerprint,
    resolve_warm_start_branch,
    score_campaign_bars,
    score_paddle_stage,
    validate_run_config_against_plan,
    write_campaign_manifest,
)
from courtside_dynamics.training.artifacts import EXPECTED_ARTIFACTS, RUN_LAYOUT


def test_print_stage_summary_prints_report(tmp_path, capsys):
    (tmp_path / "stage_summary.txt").write_text("Final eval: 1.23\n")
    print_stage_summary(tmp_path)
    assert "Final eval: 1.23" in capsys.readouterr().out


def test_print_stage_summary_missing_file_explains(tmp_path, capsys):
    print_stage_summary(tmp_path)
    out = capsys.readouterr().out
    assert "no stage_summary.txt" in out
    assert "crashed" in out


def test_check_run_artifacts_empty_dir_reports_all_missing(tmp_path, capsys):
    missing = check_run_artifacts(tmp_path)
    assert set(missing) == {rel for _, rel in EXPECTED_ARTIFACTS}
    out = capsys.readouterr().out
    assert out.count("MISSING") == len(EXPECTED_ARTIFACTS)
    # Missing artifacts come with troubleshooting hints.
    assert "moviepy" in out
    assert "EvalCallback" in out


def test_check_run_artifacts_detects_files_and_dirs(tmp_path, capsys):
    # A legacy flat-layout run: best_model.zip and monitor/ at the run
    # root. The audit must resolve them through the locate_artifact
    # fallback while reporting missing entries at their new locations.
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "best_model.zip").write_bytes(b"x" * 2048)
    monitor = tmp_path / "monitor"
    monitor.mkdir()
    (monitor / "0.monitor.csv").write_text("#header\n")

    missing = check_run_artifacts(tmp_path)
    assert RUN_LAYOUT["config"] not in missing
    assert RUN_LAYOUT["best_model"] not in missing
    assert RUN_LAYOUT["monitor_dir"] not in missing
    assert RUN_LAYOUT["final_model"] in missing

    out = capsys.readouterr().out
    assert "2.0 KB" in out  # file size rendered human-readably
    assert "1 file(s)" in out  # directories report their file count


def test_check_run_artifacts_all_present(tmp_path, capsys):
    for _, rel in EXPECTED_ARTIFACTS:
        full = tmp_path / rel
        # RUN_LAYOUT entries without a file extension are directories,
        # present once they hold a file.
        if not full.suffix:
            full.mkdir(parents=True)
            (full / "0.dat").write_text("x")
        else:
            full.parent.mkdir(parents=True, exist_ok=True)
            full.write_text("x")
    assert check_run_artifacts(tmp_path) == []
    assert "All expected artifacts present." in capsys.readouterr().out


def test_check_run_artifacts_counts_an_empty_directory_as_missing(
    tmp_path, capsys
):
    """repo_review_20261016 training-data-5: the 1M LT1 run lost all four
    periodic videos behind an empty ``media/videos/`` that audited as
    present. Every directory artifact exists before anything is written
    into it, so an empty one is missing, and the audit says why."""
    for _, rel in EXPECTED_ARTIFACTS:
        full = tmp_path / rel
        if not full.suffix:
            full.mkdir(parents=True)
            if rel != RUN_LAYOUT["videos_dir"]:
                (full / "0.dat").write_text("x")
        else:
            full.parent.mkdir(parents=True, exist_ok=True)
            full.write_text("x")
    assert check_run_artifacts(tmp_path) == [RUN_LAYOUT["videos_dir"]]
    out = capsys.readouterr().out
    videos_line = next(line for line in out.splitlines() if "videos_dir" in line)
    assert "MISSING  (empty directory)" in videos_line
    assert "moviepy" in videos_line
    assert "All expected artifacts present." not in out


def test_run_summary_marks_an_empty_videos_directory(tmp_path):
    """The summary's Artifacts section says the same as the audit."""
    from courtside_dynamics.envs import BallBalanceEnv
    from courtside_dynamics.training import TrainConfig
    from courtside_dynamics.training.artifacts import write_run_summary

    (tmp_path / RUN_LAYOUT["videos_dir"]).mkdir(parents=True)
    (tmp_path / RUN_LAYOUT["monitor_dir"]).mkdir(parents=True)
    (tmp_path / RUN_LAYOUT["monitor_dir"] / "0.monitor.csv").write_text("#\n")
    cfg = TrainConfig(env_fn=lambda: BallBalanceEnv(), log_dir=str(tmp_path))
    text = Path(
        write_run_summary(
            cfg,
            str(tmp_path),
            final_mean_reward=1.0,
            final_std_reward=0.0,
            duration_seconds=10.0,
        )
    ).read_text(encoding="utf-8")
    lines = text.split("Artifacts", 1)[1].splitlines()
    (videos,) = [line for line in lines if "videos_dir" in line]
    assert "EMPTY: no file was written (missing)" in videos
    (monitor,) = [line for line in lines if "monitor_dir" in line]
    assert "EMPTY" not in monitor


def _fake_colab(monkeypatch, *, flush_error: Exception | None = None) -> list[str]:
    """Install a fake ``google.colab`` (drive + runtime); return its call log."""
    import sys
    import types

    from courtside_dynamics import notebook_utils

    calls: list[str] = []

    def flush_and_unmount() -> None:
        calls.append("flush_and_unmount")
        if flush_error is not None:
            raise flush_error

    drive = types.ModuleType("google.colab.drive")
    drive.flush_and_unmount = flush_and_unmount
    runtime = types.ModuleType("google.colab.runtime")
    runtime.unassign = lambda: calls.append("unassign")
    colab = types.ModuleType("google.colab")
    colab.drive = drive
    colab.runtime = runtime
    google = types.ModuleType("google")
    google.colab = colab
    for name, module in (
        ("google", google),
        ("google.colab", colab),
        ("google.colab.drive", drive),
        ("google.colab.runtime", runtime),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(notebook_utils, "_in_colab", lambda: True)
    monkeypatch.setattr(notebook_utils.time, "sleep", lambda seconds: None)
    return calls


def test_disconnect_runtime_flushes_drive_before_tearing_down(monkeypatch):
    """repo_review_20261016 critic-4: the VM was torn down under an
    unflushed Drive mount, which can lose the last writes (the campaign
    record and report, the final leg's artifacts)."""
    from courtside_dynamics.notebook_utils import disconnect_runtime

    calls = _fake_colab(monkeypatch)
    disconnect_runtime(delay_seconds=0)
    assert calls == ["flush_and_unmount", "unassign"]


def test_disconnect_runtime_keeps_the_runtime_when_the_flush_fails(
    monkeypatch, capsys
):
    """A failed flush leaves the VM up (and says so): an idle GPU costs
    less than the run whose last writes would die with it."""
    from courtside_dynamics.notebook_utils import disconnect_runtime

    calls = _fake_colab(monkeypatch, flush_error=ValueError("flush timed out"))
    disconnect_runtime(delay_seconds=0)
    assert calls == ["flush_and_unmount"]
    out = capsys.readouterr().out
    assert "flush_and_unmount() failed" in out
    assert "NOT disconnecting" in out


def test_disconnect_runtime_is_a_no_op_outside_colab(monkeypatch):
    from courtside_dynamics import notebook_utils

    monkeypatch.setattr(notebook_utils, "_in_colab", lambda: False)
    notebook_utils.disconnect_runtime(delay_seconds=0)


def test_check_run_artifacts_accepts_conditional_post_training_outputs(
    tmp_path, capsys
):
    extras = (("long_eval", "best_model_long_horizon_eval.json"),)
    missing = check_run_artifacts(tmp_path, extra_artifacts=extras)
    assert "best_model_long_horizon_eval.json" in missing
    assert "long_eval:" in capsys.readouterr().out


def _write_synthetic_evaluations(tmp_path, best_mean=6.0, tail_mean=-1.0):
    """An evaluations.npz whose curve peaks mid-run then collapses."""
    import numpy as np

    timesteps = np.arange(1, 11) * 100_000
    means = np.full(10, tail_mean, dtype=float)
    means[3] = best_mean  # best checkpoint at 400k
    results = means[:, None] + np.array([[-0.1, 0.0, 0.1]])
    np.savez(
        tmp_path / "evaluations.npz",
        timesteps=timesteps,
        results=results,
        ep_lengths=np.full_like(results, 100),
    )
    return 400_000


def test_write_run_summary_flags_post_best_regression(tmp_path):
    """A final eval far below the best must be called out explicitly --
    the operator shouldn't have to diff two report lines to notice a
    collapse (as with the first WallBall run, final 7 points below best)."""
    from courtside_dynamics.envs import BallBalanceEnv
    from courtside_dynamics.training import TrainConfig
    from courtside_dynamics.training.artifacts import write_run_summary

    _write_synthetic_evaluations(tmp_path, best_mean=6.0, tail_mean=-1.0)
    cfg = TrainConfig(
        env_fn=lambda: BallBalanceEnv(),
        log_dir=str(tmp_path),
        total_timesteps=1_000_000,
    )
    out = write_run_summary(
        cfg,
        str(tmp_path),
        final_mean_reward=-1.0,
        final_std_reward=0.1,
        duration_seconds=100.0,
        actual_timesteps=650_000,
    )
    text = Path(out).read_text(encoding="utf-8")
    assert "Final vs best" in text
    assert "-7.000" in text
    assert "regressed after best" in text
    # Early-stopped runs report actual vs budgeted steps, and
    # throughput is computed from steps actually trained.
    assert "650,000 of 1,000,000 budget" in text
    assert "6500 FPS" in text


def test_write_run_summary_suggests_no_deploy_of_an_unbound_best(tmp_path):
    """Verifier r3: for an unbound best the regression line still said
    "deploy best_model.zip", one line above "do not deploy" it."""
    from courtside_dynamics.envs import BallBalanceEnv
    from courtside_dynamics.training import TrainConfig
    from courtside_dynamics.training.artifacts import write_run_summary

    _write_synthetic_evaluations(tmp_path, best_mean=6.0, tail_mean=-1.0)
    cfg = TrainConfig(env_fn=lambda: BallBalanceEnv(), log_dir=str(tmp_path))
    out = write_run_summary(
        cfg,
        str(tmp_path),
        final_mean_reward=-1.0,
        final_std_reward=0.1,
        duration_seconds=100.0,
        best_unbound="the best-model files are not one save of this run: x",
    )
    text = Path(out).read_text(encoding="utf-8")
    assert (
        "<-- policy regressed after best; best_model.zip is unbound (below)"
        in text
    )
    assert "deploy best_model.zip" not in text.replace("do not deploy", "")
    assert (
        "Best model:     unbound: the best-model files are not one save of "
        "this run: x  <-- WARNING: do not deploy best_model.zip"
    ) in text


def test_write_run_summary_no_regression_flag_when_final_matches_best(tmp_path):
    """A healthy run (final ~ best) must not carry the scary flag."""
    from courtside_dynamics.envs import BallBalanceEnv
    from courtside_dynamics.training import TrainConfig
    from courtside_dynamics.training.artifacts import write_run_summary

    _write_synthetic_evaluations(tmp_path, best_mean=6.0, tail_mean=5.8)
    cfg = TrainConfig(env_fn=lambda: BallBalanceEnv(), log_dir=str(tmp_path))
    out = write_run_summary(
        cfg,
        str(tmp_path),
        final_mean_reward=5.9,
        final_std_reward=0.1,
        duration_seconds=100.0,
    )
    text = Path(out).read_text(encoding="utf-8")
    assert "Final vs best" in text
    assert "regressed after best" not in text
    assert "stopped early" not in text
    assert "Stop reason" not in text


def test_write_run_summary_records_the_stop_reason(tmp_path):
    """A stopped-early summary must say WHICH guard fired: the stopping
    callback printed it, but the console vanishes with the Colab
    runtime, and a bare "(stopped early)" sends the run review back to
    the curves to reconstruct why."""
    from courtside_dynamics.envs import BallBalanceEnv
    from courtside_dynamics.training import TrainConfig
    from courtside_dynamics.training.artifacts import write_run_summary

    _write_synthetic_evaluations(tmp_path, best_mean=6.0, tail_mean=5.8)
    cfg = TrainConfig(
        env_fn=lambda: BallBalanceEnv(),
        log_dir=str(tmp_path),
        total_timesteps=1_000_000,
    )
    out = write_run_summary(
        cfg,
        str(tmp_path),
        final_mean_reward=5.9,
        final_std_reward=0.1,
        duration_seconds=100.0,
        actual_timesteps=650_000,
        stop_reason=(
            "early_stop_patience: no improvement in bounce_count_ep_mean "
            "for the last 20 evaluations"
        ),
    )
    text = Path(out).read_text(encoding="utf-8")
    assert "Stop reason" in text
    assert "early_stop_patience" in text


@pytest.mark.parametrize(
    "contents",
    ["", "train/loss\n", "time/total_timesteps,train/loss\n128,\n"],
)
def test_health_plot_skips_logs_without_training_data(tmp_path, capsys, contents):
    from courtside_dynamics.notebook_utils import plot_training_health

    path = tmp_path / "metrics/progress.csv"
    path.parent.mkdir()
    path.write_text(contents)
    target = tmp_path / "health.png"
    assert plot_training_health(tmp_path, show=False, save_path=str(target)) is None
    assert not target.exists()
    assert "progress.csv" in capsys.readouterr().out


def test_plot_learning_curve_never_marks_a_series_peak_as_a_save(tmp_path):
    """Even a clear peak in evaluations.npz cannot prove that a save landed."""
    import matplotlib

    matplotlib.use("Agg")

    from courtside_dynamics.notebook_utils import plot_learning_curve

    _write_synthetic_evaluations(tmp_path)
    fig = plot_learning_curve(tmp_path, show=False)
    try:
        assert _best_marker_lines(fig) == []
    finally:
        import matplotlib.pyplot as plt

        plt.close(fig)


def _best_marker_lines(fig):
    """``(label, x)`` of every best-checkpoint marker on both eval panels."""
    return [
        (line.get_label(), line.get_xdata()[0])
        for ax in fig.axes[2:]
        for line in ax.get_lines()
        if str(line.get_label()).startswith("best checkpoint")
    ]


def test_plot_learning_curve_marks_the_headline_selected_checkpoint(tmp_path):
    """Under headline selection best_model.zip is the task-metric best
    (best_model_meta.json's timestep), not the reward argmax -- the
    2026-10-05 review's 5b #9: the marker pointed at a model nobody
    saved."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from courtside_dynamics.notebook_utils import plot_learning_curve

    reward_best = _write_synthetic_evaluations(tmp_path)
    _write_wall_ball_best_artifacts(tmp_path, timestep=900_000)
    path = tmp_path / "best_model_meta.json"
    meta = json.loads(path.read_text())
    fig = plot_learning_curve(tmp_path, show=False)
    try:
        markers = _best_marker_lines(fig)
        assert markers == [
            ("best checkpoint (bounce_count_ep_mean)", 900_000),
        ] * 2
        assert all(x != reward_best for _, x in markers)
    finally:
        plt.close(fig)

    # A record without a usable timestep marks nothing rather than fall
    # back to the reward argmax it is known not to be.
    meta["timestep"] = -1
    path.write_text(json.dumps(meta))
    fig = plot_learning_curve(tmp_path, show=False)
    try:
        assert _best_marker_lines(fig) == []
    finally:
        plt.close(fig)


def test_check_run_artifacts_explains_a_missing_selection_record(
    tmp_path, capsys
):
    check_run_artifacts(tmp_path)
    out = capsys.readouterr().out
    meta_line = next(
        line for line in out.splitlines() if line.startswith("best_model_meta:")
    )
    # Both selection paths write it now; only older reward runs lack it.
    assert "with every best save" in meta_line
    assert "reward-selected runs from before" in meta_line
    best_line = next(
        line for line in out.splitlines() if line.startswith("best_model:")
    )
    assert "InfoDictEvalCallback" in best_line
    assert "headline metric" in best_line


def test_learning_curve_reads_monitor_csvs_with_info_columns(tmp_path):
    """Training-worker Monitors may record ``info_keywords``
    (``TrainConfig.monitor_info_keywords``): extra per-episode columns
    after ``r,l,t``, numeric or string. The readers select columns by
    name, so the series and the plot are unchanged by them. Files are
    written by SB3's own ``ResultsWriter`` to pin the real format."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from stable_baselines3.common.monitor import ResultsWriter

    from courtside_dynamics.notebook_utils import (
        _read_monitor_logs,
        plot_learning_curve,
    )

    monitor_dir = tmp_path / RUN_LAYOUT["monitor_dir"]
    monitor_dir.mkdir(parents=True)
    keys = ("episode_legal_hit_count_a", "termination_reason_name")
    episodes_by_worker = {
        0: [(1.0, 10, 1.0, 2, "out_of_bounds"), (3.0, 30, 5.0, 4, "none")],
        1: [(2.0, 20, 2.0, 0, "ball_net")],
    }
    for worker, episodes in episodes_by_worker.items():
        writer = ResultsWriter(
            str(monitor_dir / str(worker)),
            header={"t_start": 100.0, "env_id": "PaddleTennis"},
            extra_keys=keys,
        )
        for reward, length, elapsed, hits, reason in episodes:
            writer.write_row(
                {"r": reward, "l": length, "t": elapsed, keys[0]: hits, keys[1]: reason}
            )
        writer.close()
    header = (monitor_dir / "0.monitor.csv").read_text().splitlines()[1]
    assert header == "r,l,t," + ",".join(keys)

    rewards, lengths = _read_monitor_logs(str(monitor_dir))
    # Wall-clock order across workers, reward/length columns only.
    assert rewards.tolist() == [1.0, 2.0, 3.0]
    assert lengths.tolist() == [10, 20, 30]
    fig = plot_learning_curve(tmp_path, show=False, smoothing=1)
    try:
        reward_line = fig.axes[0].get_lines()[0]
        assert reward_line.get_ydata().tolist() == [1.0, 2.0, 3.0]
    finally:
        plt.close(fig)


def test_write_run_summary_lists_artifacts_from_shared_registry(tmp_path):
    """The report's Artifacts section iterates ``EXPECTED_ARTIFACTS`` (minus
    the report itself), so it and ``check_run_artifacts`` can't drift."""
    from courtside_dynamics.envs import BallBalanceEnv
    from courtside_dynamics.training import TrainConfig
    from courtside_dynamics.training.artifacts import write_run_summary

    (tmp_path / "monitor").mkdir()
    (tmp_path / "videos").mkdir()
    (tmp_path / "best_model.zip").write_text("x")

    cfg = TrainConfig(env_fn=lambda: BallBalanceEnv(), log_dir=str(tmp_path))
    out_path = write_run_summary(
        cfg,
        str(tmp_path),
        final_mean_reward=1.0,
        final_std_reward=0.0,
        duration_seconds=10.0,
    )
    text = Path(out_path).read_text(encoding="utf-8")
    assert "monitor_dir" in text
    assert "videos_dir" in text
    assert "best_model" in text
    # The report never lists itself as an artifact.
    assert "stage_summary:" not in text


def test_wall_ball_constructor_comparison_accepts_only_omitted_new_defaults():
    legacy_training = {
        "episode_len": 750,
        "min_force": 20.0,
        "nested": {"range": [-3.2, -2.2]},
    }
    evaluated_defaults = {
        "episode_len": 5_000,
        "min_force": 20.0,
        "nested": {"range": (-3.2, -2.2)},
        "style_violation_penalty": 1.0,
        "rally_style": "open",
        "paddle_home_x": -1.7,
        "paddle_x_target_range": None,
        "recovery_reset_probability": 0.0,
        "post_bounce_reset_fraction": 0.5,
        "recoverable_bounce_bonus": 0.0,
        "recoverable_bounce_lateral_limit": 0.0,
    }

    assert _wall_ball_constructor_kwargs_match(
        legacy_training, evaluated_defaults
    )
    assert not _wall_ball_constructor_kwargs_match(
        legacy_training,
        {**evaluated_defaults, "rally_style": "one_bounce"},
    )
    assert not _wall_ball_constructor_kwargs_match(
        legacy_training,
        {**evaluated_defaults, "unrelated_new_setting": 1},
    )
    assert _wall_ball_constructor_kwargs_match(
        {**legacy_training, "rally_style": "one_bounce"},
        {**evaluated_defaults, "rally_style": "one_bounce"},
    )


def _wall_ball_row(
    *,
    reward: float,
    length: int,
    returns: int,
    floor_total: int,
    terminal_floor: int,
    reason: str,
    legal_paddle_hits: int | None = None,
    pre_bounce_legal_hits: int = 0,
    post_bounce_legal_hits: int | None = None,
    opening_volleys: int = 0,
    post_bounce_completed_returns: int = 0,
    one_bounce_recoveries: int = 0,
    one_bounce_returns: int = 0,
    style_violation_reason: str | None = None,
) -> dict[str, object]:
    resolved_legal_hits = (
        returns + 1 if legal_paddle_hits is None else legal_paddle_hits
    )
    resolved_post_bounce_hits = (
        resolved_legal_hits - pre_bounce_legal_hits
        if post_bounce_legal_hits is None
        else post_bounce_legal_hits
    )
    row: dict[str, object] = {
        "episode_reward": reward,
        "episode_length": length,
        "completed_returns": returns,
        "paddle_hit_count": returns + 1,
        "legal_paddle_hit_count": resolved_legal_hits,
        "pre_bounce_legal_paddle_hit_count": pre_bounce_legal_hits,
        "post_bounce_legal_paddle_hit_count": resolved_post_bounce_hits,
        "opening_volley_count": opening_volleys,
        "post_bounce_completed_return_count": (
            post_bounce_completed_returns
        ),
        "wall_contact_count": returns,
        "floor_bounce_total": floor_total,
        "terminal_floor_bounce_count": terminal_floor,
        "one_bounce_recovery_count": one_bounce_recoveries,
        "one_bounce_return_count": one_bounce_returns,
        "post_floor_bounce_paddle_recoveries": 0,
        "post_floor_bounce_completed_returns": 0,
        "unrecovered_floor_bounces": floor_total,
        "termination_reason": reason,
        "term_style_violation": reason == "style_violation",
        "style_violation_reason": style_violation_reason,
    }
    for key in (
        "rew_wall",
        "rew_paddle",
        "rew_shaping",
        "rew_oob",
        "rew_double_bounce",
        "rew_stall",
        "rew_style_violation",
        "rew_recoverable_bounce",
        "rew_early_touch",
        "rew_weak_return",
        "rew_first_hit",
    ):
        row[f"{key}_total"] = reward if key == "rew_wall" else 0.0
    return row


def test_summarize_wall_ball_episodes_survival_and_floor_proxy():
    rows = [
        _wall_ball_row(
            reward=10.0,
            length=5_000,
            returns=20,
            floor_total=2,
            terminal_floor=0,
            reason="timeout",
        ),
        _wall_ball_row(
            reward=4.0,
            length=1_200,
            returns=5,
            floor_total=2,
            terminal_floor=2,
            reason="double_bounce",
        ),
    ]

    summary = _summarize_wall_ball_episodes(
        rows, survival_steps=(750, 1_500, 3_000, 5_000)
    )

    assert summary["metrics"]["completed_returns"]["mean"] == 12.5
    assert summary["step_survival"]["750"] == {"count": 2, "rate": 1.0}
    assert summary["step_survival"]["1500"] == {"count": 1, "rate": 0.5}
    assert summary["step_survival"]["5000"] == {"count": 1, "rate": 0.5}
    assert summary["return_survival_curve"]["5"]["rate"] == 1.0
    assert summary["return_survival_curve"]["6"]["rate"] == 0.5
    assert summary["terminations"]["timeout"] == {"count": 1, "rate": 0.5}
    assert summary["terminations"]["out_of_bounds"] == {"count": 0, "rate": 0.0}
    assert summary["terminations"]["style_violation"] == {
        "count": 0,
        "rate": 0.0,
    }
    assert summary["style_violation_reasons"] == {}
    assert summary["floor_bounce_diagnostics"] == {
        "total_contacts": 4,
        "episodes_with_any": 2,
        "episodes_with_any_rate": 1.0,
        "post_floor_bounce_paddle_recoveries": 0,
        "episodes_with_paddle_recovery": 0,
        "episodes_with_paddle_recovery_rate": 0.0,
        "post_floor_bounce_completed_returns": 0,
        "episodes_with_completed_return": 0,
        "episodes_with_completed_return_rate": 0.0,
        "contacts_reset_before_terminal_upper_bound": 2,
    }


def test_summarize_wall_ball_episodes_reports_strict_style_metrics():
    rows = [
        _wall_ball_row(
            reward=-1.0,
            length=100,
            returns=0,
            floor_total=0,
            terminal_floor=0,
            reason="style_violation",
            legal_paddle_hits=0,
            style_violation_reason="premature_volley",
        ),
        _wall_ball_row(
            reward=3.0,
            length=500,
            returns=2,
            floor_total=2,
            terminal_floor=0,
            reason="timeout",
            legal_paddle_hits=2,
            post_bounce_completed_returns=2,
            one_bounce_recoveries=2,
            one_bounce_returns=2,
        ),
    ]

    summary = _summarize_wall_ball_episodes(rows, survival_steps=(100, 500))

    assert summary["metrics"]["legal_paddle_hit_count"]["mean"] == 1.0
    assert summary["metrics"]["one_bounce_recovery_count"]["mean"] == 1.0
    assert summary["metrics"]["one_bounce_return_count"]["mean"] == 1.0
    assert summary["contact_sequence_diagnostics"][
        "post_bounce_completed_return_rate"
    ] == 1.0
    assert summary["terminations"]["style_violation"] == {
        "count": 1,
        "rate": 0.5,
    }
    assert summary["style_violation_reasons"] == {
        "premature_volley": {"count": 1, "rate": 0.5}
    }
    assert "rew_style_violation" in summary["reward_components"]
    assert summary["return_survival_curve"]["3"] == {
        "count": 0,
        "rate": 0.0,
    }
    assert summary["return_survival_curve"]["5"] == {
        "count": 0,
        "rate": 0.0,
    }


class _FakeWallBallEnv(Env):
    metadata: ClassVar[dict[str, Any]] = {"render_modes": []}

    def __init__(self, episode_len: int, instances: list[_FakeWallBallEnv]):
        self.episode_len = episode_len
        self._ezpickle_kwargs = {
            "episode_len": episode_len,
            "min_force": 20.0,
            "paddle_x_target_range": (-3.2, -2.2),
        }
        self.observation_space = Box(-100.0, 100.0, shape=(2,), dtype=np.float32)
        self.action_space = Box(-1.0, 1.0, shape=(1,), dtype=np.float32)
        self.reset_seeds: list[int | None] = []
        self.closed = False
        self._step = 0
        instances.append(self)

    def reset(self, *, seed=None, options=None):
        del options
        self.reset_seeds.append(seed)
        self._step = 0
        return np.zeros(2, dtype=np.float32), {}

    def step(self, action):
        assert np.asarray(action).shape == (1,)
        self._step += 1
        truncated = self._step >= self.episode_len
        info = {
            "bounce_count": self._step,
            "paddle_hit_count": self._step,
            "wall_contact_count": self._step,
            "floor_bounce_total": 0,
            "floor_bounce_count": 0,
            "legal_paddle_hit_count": self._step,
            "pre_bounce_legal_paddle_hit_count": self._step,
            "post_bounce_legal_paddle_hit_count": 0,
            "opening_volley_count": 1,
            "post_bounce_completed_return_count": 0,
            "one_bounce_recovery_count": 0,
            "one_bounce_return_count": 0,
            "style_violation_reason": None,
            "rew_wall": 1.0,
            "rew_paddle": 0.0,
            "rew_shaping": 0.0,
            "rew_oob": 0.0,
            "rew_double_bounce": 0.0,
            "rew_stall": 0.0,
            "rew_style_violation": 0.0,
            "rew_recoverable_bounce": 0.0,
            "rew_early_touch": 0.0,
            "rew_weak_return": 0.0,
            "rew_first_hit": 0.0,
            "term_oob": False,
            "term_double_bounce": False,
            "term_stall": False,
            "term_style_violation": False,
            "term_timeout": truncated,
            "term_nonfinite": False,
        }
        obs = np.full(2, self._step, dtype=np.float32)
        return obs, 1.0, False, truncated, info

    def close(self):
        self.closed = True


class _FakeModel:
    observation_space = Box(-100.0, 100.0, shape=(2,), dtype=np.float32)
    action_space = Box(-1.0, 1.0, shape=(1,), dtype=np.float32)

    def __init__(self):
        self.num_timesteps = 123
        self.deterministic_values: list[bool] = []
        self.observations: list[np.ndarray] = []

    def predict(self, observation, *, deterministic):
        obs = np.asarray(observation)
        assert bool((obs >= 10.0).all()), "paired normalizer was not applied"
        self.observations.append(obs.copy())
        self.deterministic_values.append(deterministic)
        return np.zeros(1, dtype=np.float32), None


def test_rollout_counts_post_floor_bounce_recovery_and_return():
    instances: list[_FakeWallBallEnv] = []

    class ScriptedEnv(_FakeWallBallEnv):
        def step(self, action):
            assert np.asarray(action).shape == (1,)
            self._step += 1
            snapshots = (
                (0, 0, 0, 1),  # floor bounce
                (0, 1, 0, 1),  # paddle recovers it
                (1, 1, 1, 1),  # gated wall return completes the cycle
            )
            returns, paddle_hits, wall_contacts, floor_total = snapshots[
                self._step - 1
            ]
            truncated = self._step == len(snapshots)
            info = {
                "bounce_count": returns,
                "paddle_hit_count": paddle_hits,
                "wall_contact_count": wall_contacts,
                "floor_bounce_total": floor_total,
                "floor_bounce_count": 0,
                "legal_paddle_hit_count": paddle_hits,
                "pre_bounce_legal_paddle_hit_count": 0,
                "post_bounce_legal_paddle_hit_count": paddle_hits,
                "opening_volley_count": 0,
                "post_bounce_completed_return_count": returns,
                "one_bounce_recovery_count": int(self._step >= 2),
                "one_bounce_return_count": int(self._step >= 3),
                "style_violation_reason": None,
                "rew_wall": float(returns),
                "rew_paddle": 0.0,
                "rew_shaping": 0.0,
                "rew_oob": 0.0,
                "rew_double_bounce": 0.0,
                "rew_stall": 0.0,
                "rew_style_violation": 0.0,
                "rew_recoverable_bounce": 0.0,
                "rew_early_touch": 0.0,
                "rew_weak_return": 0.0,
                "rew_first_hit": 0.0,
                "term_oob": False,
                "term_double_bounce": False,
                "term_stall": False,
                "term_style_violation": False,
                "term_timeout": truncated,
                "term_nonfinite": False,
            }
            return np.zeros(2, dtype=np.float32), float(returns), False, truncated, info

    class ZeroModel:
        @staticmethod
        def predict(_observation, *, deterministic):
            assert deterministic is True
            return np.zeros(1, dtype=np.float32), None

    env = ScriptedEnv(3, instances)
    try:
        row = _rollout_wall_ball_seed(
            env,
            ZeroModel(),
            lambda obs: obs,
            seed=9,
            episode_len=3,
            deterministic=True,
        )
    finally:
        env.close()

    assert row["floor_bounce_total"] == 1
    assert row["post_floor_bounce_paddle_recoveries"] == 1
    assert row["post_floor_bounce_completed_returns"] == 1
    assert row["unrecovered_floor_bounces"] == 0
    assert row["legal_paddle_hit_count"] == 1
    assert row["pre_bounce_legal_paddle_hit_count"] == 0
    assert row["post_bounce_legal_paddle_hit_count"] == 1
    assert row["opening_volley_count"] == 0
    assert row["post_bounce_completed_return_count"] == 1
    assert row["one_bounce_recovery_count"] == 1
    assert row["one_bounce_return_count"] == 1


def _write_wall_ball_best_artifacts(tmp_path, *, timestep=123):
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "env": {
                    "class": "WallBallEnv",
                    "constructor_kwargs": {
                        "episode_len": 750,
                        "min_force": 20.0,
                        "paddle_x_target_range": [-3.2, -2.2],
                    },
                },
                "seed_plan": {
                    "trainer": 0,
                    "train_workers": [0],
                    "reward_and_closing_worker": 1,
                    "info_workers": [2],
                    "final_info_worker": None,
                    "video": None,
                    "info_episodes": 30,
                    "streams": {"eval_info": None, "closing_eval": None},
                },
                "train_config": {
                    "algo": "SAC",
                    "headline_key": "bounce_count",
                    "normalize_obs": True,
                    "clip_obs": 10.0,
                    "normalize_obs_excluded_indices": [],
                },
            }
        )
    )
    model = tmp_path / "best_model.zip"
    with zipfile.ZipFile(model, "w") as archive:
        archive.writestr("data", json.dumps({"num_timesteps": timestep}))
    model_bytes = model.read_bytes()
    normalizer_bytes = b"normalizer"
    (tmp_path / "best_vec_normalize.pkl").write_bytes(normalizer_bytes)
    (tmp_path / "best_model_meta.json").write_text(
        json.dumps(
            {
                "timestep": timestep,
                "selection_keys": [
                    "bounce_count_ep_mean",
                    "success_rate",
                    "episode_reward_mean",
                ],
                "artifacts": {
                    "best_model.zip": {
                        "sha256": hashlib.sha256(model_bytes).hexdigest(),
                    },
                    "best_vec_normalize.pkl": {
                        "sha256": hashlib.sha256(normalizer_bytes).hexdigest(),
                    },
                },
            }
        )
    )


def test_evaluate_best_wall_ball_writes_drive_ready_metrics(tmp_path, monkeypatch):
    from stable_baselines3.common.vec_env import VecNormalize

    from courtside_dynamics.training import algos

    _write_wall_ball_best_artifacts(tmp_path)
    instances: list[_FakeWallBallEnv] = []
    model = _FakeModel()

    class WallBallEnv(_FakeWallBallEnv):
        """Retain the recorded task name in this lightweight test double."""

    class FakeAlgo:
        @staticmethod
        def load(path, *, device):
            assert path.endswith("best_model.zip")
            assert device == "cpu"
            return model

    class FakeNormalizer:
        observation_space = model.observation_space
        training = True
        norm_reward = True
        norm_obs = True
        clip_obs = 10.0
        normalize_obs_excluded_indices = ()

        @staticmethod
        def normalize_obs(obs):
            return np.asarray(obs) + 10.0

    monkeypatch.setattr(algos, "resolve_algo", lambda _name: FakeAlgo)
    monkeypatch.setattr(
        VecNormalize,
        "load",
        staticmethod(lambda _path, _venv: FakeNormalizer()),
    )

    payload = evaluate_best_wall_ball(
        tmp_path,
        lambda: WallBallEnv(3, instances),
        episode_len=3,
        seeds=(101, 102),
    )

    assert payload["policy"]["best_model_meta"]["timestep"] == 123
    assert payload["policy"]["pair_verification"] == (
        "verified_by_best_model_meta_sha256"
    )
    assert payload["environment"]["verification"] == (
        "verified_against_training_constructor"
    )
    assert payload["metrics"]["completed_returns"]["mean"] == 3.0
    assert payload["schema_version"] == 3
    assert payload["contact_sequence_diagnostics"] == {
        "legal_hit_total": 6,
        "pre_bounce_legal_hit_total": 6,
        "post_bounce_legal_hit_total": 0,
        "post_bounce_legal_hit_rate": 0.0,
        "opening_volley_total": 2,
        "episodes_with_opening_volley": 2,
        "opening_volley_episode_rate": 1.0,
        "completed_return_total": 6,
        "post_bounce_completed_return_total": 0,
        "post_bounce_completed_return_rate": 0.0,
    }
    assert payload["evaluation"]["return_survival_thresholds"] == [1, 2, 3, 5]
    assert payload["return_survival_curve"]["5"] == {
        "count": 0,
        "rate": 0.0,
    }
    assert payload["terminations"]["timeout"] == {"count": 2, "rate": 1.0}
    assert payload["terminations"]["double_bounce"] == {
        "count": 0,
        "rate": 0.0,
    }
    assert payload["step_survival"]["3"] == {"count": 2, "rate": 1.0}
    assert model.deterministic_values == [True] * 6
    assert any(instance.reset_seeds == [101, 102] for instance in instances)
    assert all(instance.closed for instance in instances)

    # The registry places the long-horizon outputs under reports/.
    summary_path = tmp_path / RUN_LAYOUT["best_long_eval"]
    episodes_path = tmp_path / RUN_LAYOUT["best_long_eval_episodes"]
    assert json.loads(summary_path.read_text()) == payload
    with episodes_path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert {row["evaluation_id"] for row in rows} == {payload["evaluation_id"]}
    assert payload["outputs"]["episodes_csv"]["sha256"]
    assert [int(row["seed"]) for row in rows] == [101, 102]
    assert [int(row["completed_returns"]) for row in rows] == [3, 3]


def test_evaluate_best_wall_ball_requires_task_selected_artifacts(tmp_path):
    _write_wall_ball_best_artifacts(tmp_path)
    (tmp_path / "best_vec_normalize.pkl").unlink()

    try:
        evaluate_best_wall_ball(
            tmp_path,
            lambda: None,
            episode_len=3,
            seeds=(1,),
        )
    except (FileNotFoundError, ValueError) as exc:
        assert "best_vec_normalize.pkl" in str(exc)
    else:
        raise AssertionError("missing paired normalizer did not fail")


def test_evaluate_best_wall_ball_rejects_hash_mismatched_pair(tmp_path):
    _write_wall_ball_best_artifacts(tmp_path)
    (tmp_path / "best_vec_normalize.pkl").write_bytes(b"stale-normalizer")

    try:
        evaluate_best_wall_ball(
            tmp_path,
            lambda: None,
            episode_len=3,
            seeds=(1,),
        )
    except ValueError as exc:
        assert "best_vec_normalize.pkl" in str(exc)
    else:
        raise AssertionError("hash-mismatched model/normalizer pair did not fail")


@pytest.mark.parametrize(
    ("offset", "source"),
    [
        (0, "train_workers"), (1, "train_workers"), (2, "reward_and_closing_worker"),
        (3, "info_workers"), (4, "video"), (5, "final_info_worker"),
    ],
)
def test_wall_ball_audit_refuses_a_worker_seed(tmp_path, offset, source):
    from dataclasses import asdict

    from courtside_dynamics.training.train import TrainConfig, resolve_seed_plan

    _write_wall_ball_best_artifacts(tmp_path)
    path = tmp_path / "config.json"
    config = json.loads(path.read_text())
    cfg = TrainConfig(
        env_fn=lambda: None, seed=10_000 - offset, n_envs=2, headline_key="bounce_count",
        record_video=True, video_freq=10, final_info_eval=True,
    )
    config["seed_plan"] = asdict(resolve_seed_plan(cfg))
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match=source):
        evaluate_best_wall_ball(tmp_path, lambda: None, seeds=(10_000,))


def test_evaluate_best_wall_ball_refuses_seeds_the_paired_selection_replayed(
    tmp_path,
):
    """The audit checks the actual selection and confirmation batches."""
    from courtside_dynamics.notebook_utils import (
        _audit_seed_overlap,
    )

    _write_wall_ball_best_artifacts(tmp_path)
    config = json.loads((tmp_path / "config.json").read_text())
    config["train_config"]["final_eval_episodes"] = 1000
    plan = config["seed_plan"]
    plan["info_episodes"] = 60
    plan["streams"].update(eval_info=10_000, eval_info_confirmation=110_000)
    (tmp_path / "config.json").write_text(json.dumps(config))

    with pytest.raises(ValueError, match="not held out"):
        evaluate_best_wall_ball(tmp_path, lambda: None, episode_len=3)
    with pytest.raises(ValueError, match="eval_info_confirmation"):
        evaluate_best_wall_ball(
            tmp_path, lambda: None, episode_len=3, seeds=(110_059,)
        )
    # Seeds past every block, and any unpaired run, pass the guard.
    assert _audit_seed_overlap(config, range(20_000, 20_050)) == []
    assert _audit_seed_overlap(config, (10_060, 110_060)) == []
    plan["streams"].update(eval_info=None, eval_info_confirmation=None)
    assert _audit_seed_overlap(config, range(10_000, 10_050)) == []
    del config["seed_plan"]
    with pytest.raises(ValueError, match="seed_plan"):
        _audit_seed_overlap(config, range(10_000, 10_050))


class TestResolveRunConfigFile:
    def test_creates_from_starter_then_reuses_edits(self, tmp_path, capsys):
        from courtside_dynamics.notebook_utils import resolve_run_config_file

        root = tmp_path / "configs"
        path = resolve_run_config_file(
            "WallBallBaseline", local_root=str(root)
        )
        assert path == root / "wall_ball_baseline.toml"
        assert path.exists()
        assert "created from packaged starter" in capsys.readouterr().out

        # A second resolution returns the same file untouched -- even
        # after the user edits it (their experiment file wins).
        path.write_text("[train]\nn_envs = 2\n", encoding="utf-8")
        again = resolve_run_config_file(
            "WallBallBaseline", local_root=str(root)
        )
        assert again == path
        assert path.read_text(encoding="utf-8") == "[train]\nn_envs = 2\n"
        out = capsys.readouterr().out
        assert "reusing existing copy" in out
        assert "sha256" in out

    def test_reused_copy_identical_to_the_starter_says_so(self, tmp_path, capsys):
        from courtside_dynamics.notebook_utils import resolve_run_config_file

        root = tmp_path / "configs"
        resolve_run_config_file("PaddleTennis", local_root=str(root))
        capsys.readouterr()
        resolve_run_config_file("PaddleTennis", local_root=str(root))
        out = capsys.readouterr().out
        assert "matches the packaged starter byte-for-byte" in out
        assert "WARNING" not in out

    def test_reused_copy_with_drifted_settings_warns_loudly(
        self, tmp_path, capsys
    ):
        """2026-08-28 review section 3: a stale Drive copy pinning an
        old era's budget was reused with the same quiet "reusing
        existing copy" line as a fresh one, and silently beat the
        recipe. Drift from the packaged starter is now named setting
        by setting -- and the user's file is still never touched."""
        import re

        from courtside_dynamics.notebook_utils import resolve_run_config_file

        root = tmp_path / "configs"
        path = resolve_run_config_file("PaddleTennis", local_root=str(root))
        text = path.read_text(encoding="utf-8")
        stale = re.sub(
            r"(?m)^total_timesteps = .*$",
            "total_timesteps = 123_456",
            text,
            count=1,
        )
        assert stale != text
        path.write_text(stale, encoding="utf-8")
        capsys.readouterr()

        again = resolve_run_config_file("PaddleTennis", local_root=str(root))
        out = capsys.readouterr().out
        assert again == path
        assert path.read_text(encoding="utf-8") == stale
        assert "reusing existing copy" in out
        assert "WARNING" in out and "DIFFERS from the packaged starter" in out
        assert "train.total_timesteps: copy 123456, starter" in out
        assert "1 setting(s)" in out

        # A comment-only edit is drift too, but says it changes nothing.
        path.write_text(text + "# my note\n", encoding="utf-8")
        resolve_run_config_file("PaddleTennis", local_root=str(root))
        out = capsys.readouterr().out
        assert "DIFFERS" in out
        assert "comments/layout only" in out

    def test_reused_copy_that_does_not_parse_still_warns(self, tmp_path, capsys):
        from courtside_dynamics.notebook_utils import resolve_run_config_file

        root = tmp_path / "configs"
        path = resolve_run_config_file("PaddleTennis", local_root=str(root))
        path.write_text("[train\n", encoding="utf-8")
        capsys.readouterr()
        resolve_run_config_file("PaddleTennis", local_root=str(root))
        out = capsys.readouterr().out
        assert "DIFFERS" in out
        assert "does not parse as TOML" in out

    def test_unknown_recipe_returns_none_with_reason(self, tmp_path, capsys):
        from courtside_dynamics.notebook_utils import resolve_run_config_file

        assert (
            resolve_run_config_file("NoSuchEnv", local_root=str(tmp_path))
            is None
        )
        assert "no packaged starter" in capsys.readouterr().out

    def test_drive_requested_but_unmounted_falls_back(self, tmp_path, capsys):
        from courtside_dynamics.notebook_utils import resolve_run_config_file

        # No /content/drive in test environments: must fall back loudly.
        path = resolve_run_config_file(
            "WallBallBaseline",
            use_drive=True,
            local_root=str(tmp_path / "cfg"),
        )
        assert path is not None and path.exists()
        assert "not mounted" in capsys.readouterr().out


def _write_synthetic_eval_info(csv_path, stems, timesteps=(25_000, 50_000, 75_000)):
    """Long-format eval_info.csv with a ``_mean`` series per stem."""
    lines = ["timestep,metric,value"]
    for step_index, timestep in enumerate(timesteps):
        for stem_index, stem in enumerate(stems):
            lines.append(f"{timestep},{stem}_mean,{stem_index + 0.1 * step_index}")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.write_text("\n".join(lines) + "\n")


def test_split_eval_metric_knows_every_variant_suffix():
    """``_ep_sum_mean`` splits ahead of its own ``_mean`` suffix, so
    ``rew_hold_ep_sum_mean`` overlays on the ``rew_hold`` panel instead
    of spawning a phantom ``rew_hold_ep_sum`` stem."""
    from courtside_dynamics.notebook_utils import _split_eval_metric

    assert _split_eval_metric("rew_hold_mean") == ("rew_hold", "mean")
    assert _split_eval_metric("rew_hold_ep_sum_mean") == (
        "rew_hold",
        "ep_sum_mean",
    )
    assert _split_eval_metric("rally_count_ep_mean") == (
        "rally_count",
        "ep_mean",
    )
    assert _split_eval_metric("phase_frac_rally") == ("phase_frac", "rally")
    assert _split_eval_metric("episode_length") == ("episode_length", "")


def test_plot_eval_info_overlays_ep_sum_mean_on_the_stem_panel(tmp_path):
    """The per-episode reward sum renders as a labeled variant line on
    its stem's panel, not as a separate panel."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from courtside_dynamics.notebook_utils import plot_eval_info

    csv_path = tmp_path / "metrics" / "eval_info.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.write_text(
        "timestep,metric,value\n"
        "25000,rew_hold_mean,0.1\n"
        "25000,rew_hold_ep_sum_mean,12.5\n"
        "50000,rew_hold_mean,0.2\n"
        "50000,rew_hold_ep_sum_mean,25.0\n"
    )
    figures = plot_eval_info(tmp_path, show=False)
    assert figures is not None
    try:
        rewards_page = figures[2]
        titled = [axis for axis in rewards_page.axes if axis.get_title()]
        assert [axis.get_title() for axis in titled] == ["rew_hold"]
        labels = {line.get_label() for line in titled[0].get_lines()}
        assert labels == {"mean", "ep_sum_mean"}
    finally:
        for figure in figures:
            plt.close(figure)


def test_plot_eval_info_writes_four_bounded_pages(tmp_path):
    """The mega-plot is split into four themed pages, each capped at 24
    panels with numbered continuation pages, and every file stays small
    enough to casually download (the old single grid weighed 1.6-2.4 MB)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from courtside_dynamics.notebook_utils import plot_eval_info

    stems = [
        # eval_headline: task counters + reward/length context.
        "bounce_count",
        "bounce_count_ep_ge_2_rate",
        "episode_reward",
        "episode_length_hist",
        "paddle_hit_count",
        "legal_paddle_hit_count",
        "return_count",
        # eval_terminations: term_* rates and the shared phase panel.
        "term_oob",
        "term_double_bounce",
        "term_stall",
        "phase_frac_rally",
        "phase_frac_serve",
        # eval_rewards: reward components.
        "rew_wall",
        "rew_paddle",
        "rew_shaping",
        # eval_diagnostics: everything else -- enough stems to spill
        # past the 24-panel cap onto a continuation page.
        *(f"sensor_{index:02d}" for index in range(30)),
    ]
    # Legacy flat location on purpose: the reader must resolve it via
    # the locate_artifact fallback.
    _write_synthetic_eval_info(tmp_path / "eval_info.csv", stems)

    figures = plot_eval_info(
        tmp_path,
        save_path=str(tmp_path / "reports" / "eval_headline.png"),
        show=False,
    )
    assert figures is not None
    try:
        # 24-panel cap on every page (axes include blank grid slots).
        assert all(len(figure.axes) <= 24 for figure in figures)
        # headline + terminations + rewards + diagnostics x2.
        assert len(figures) == 5
    finally:
        for figure in figures:
            plt.close(figure)

    reports = tmp_path / "reports"
    for page in (
        "eval_headline",
        "eval_terminations",
        "eval_rewards",
        "eval_diagnostics",
    ):
        assert (reports / f"{page}.png").is_file(), page
    # 30 diagnostics stems -> 24 on the first page, 6 spill over.
    assert (reports / "eval_diagnostics_2.png").is_file()
    assert not (reports / "eval_diagnostics_3.png").exists()
    assert not (reports / "eval_info.png").exists()
    for png in reports.glob("*.png"):
        assert png.stat().st_size < 600_000, (
            f"{png.name} is {png.stat().st_size} bytes -- pages must stay "
            "casually downloadable"
        )


def test_plot_eval_info_groups_phase_and_term_metrics_together(tmp_path):
    """``term_*`` and ``phase_frac_*`` land on the terminations page and
    the ``phase_frac_<label>`` series still share one panel."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from courtside_dynamics.notebook_utils import plot_eval_info

    _write_synthetic_eval_info(
        tmp_path / "metrics" / "eval_info.csv",
        ["bounce_count", "term_oob", "phase_frac_rally", "phase_frac_serve"],
    )
    figures = plot_eval_info(tmp_path, save_path=str(tmp_path / "reports"), show=False)
    assert figures is not None
    try:
        # Always the four-page contract; empty groups render placeholders.
        assert len(figures) == 4
        terminations = figures[1]
        titles = {
            axis.get_title()
            for axis in terminations.axes
            if axis.get_title()
        }
        assert titles == {"term_oob", "phase_frac"}
    finally:
        for figure in figures:
            plt.close(figure)
    for page in (
        "eval_headline",
        "eval_terminations",
        "eval_rewards",
        "eval_diagnostics",
    ):
        assert (tmp_path / "reports" / f"{page}.png").is_file(), page


# ---------------------------------------------------------------------------
# PaddleTennis staged-campaign helpers
# ---------------------------------------------------------------------------


def _trace(
    *,
    serving: bool,
    hits: int,
    touched=(),
    ready=(),
    recovery=(),
    termination: str = "opponent_fault",
):
    """A lightweight EpisodeTrace stand-in for the aggregation tests."""
    from courtside_dynamics.training.paddle_diagnosis import EpisodeTrace

    return EpisodeTrace(
        serve_side_is_policy=serving,
        shots=[],
        policy_hits=hits,
        crossings=hits,
        termination=termination,
        ender="opponent",
        recovery_travel=list(recovery),
        ready_errors=list(ready),
        touched_after_bounce=list(touched),
    )


def test_paddle_campaign_metrics_mirrors_the_instrument():
    traces = [
        _trace(serving=False, hits=2, touched=[True, True], ready=[1.0, 3.0]),
        _trace(serving=False, hits=0, touched=[False], ready=[2.0]),
        _trace(serving=True, hits=1),
        _trace(serving=True, hits=3, termination="nonfinite_state"),
    ]
    metrics = paddle_campaign_metrics(traces, [4.0, 6.0])
    assert metrics["points"] == 4
    assert metrics["receiving_points"] == 2
    assert metrics["serving_points"] == 2
    assert metrics["k1_receiving_survival"] == 0.5
    assert metrics["k2_receiving_survival"] == 0.5
    assert metrics["k3_receiving_survival"] == 0.0
    assert metrics["k1_serving_survival"] == 1.0
    assert metrics["k2_serving_survival"] == 0.5
    assert metrics["k3_serving_survival"] == 0.5
    # RK1/RK2 read "either parity": the better split wins.
    assert metrics["k2_either_survival"] == 0.5
    assert metrics["k3_either_survival"] == 0.5
    assert metrics["touched_after_bounce_rate"] == pytest.approx(2 / 3)
    assert metrics["touched_after_bounce_samples"] == 3
    assert metrics["ready_error_mean"] == pytest.approx(2.0)
    assert metrics["ready_error_samples"] == 3
    assert metrics["unsafe_terminations"] == 1
    assert metrics["interpoint_travel_mean"] == pytest.approx(5.0)
    assert metrics["interpoint_boundaries"] == 2


def test_paddle_campaign_metrics_empty_split_reads_none_not_zero():
    traces = [_trace(serving=False, hits=1)]
    metrics = paddle_campaign_metrics(traces, [])
    assert metrics["k1_serving_survival"] is None
    assert metrics["k2_either_survival"] == 0.0  # from receiving alone
    assert metrics["touched_after_bounce_rate"] is None
    assert metrics["ready_error_mean"] is None
    assert metrics["interpoint_travel_mean"] is None
    with pytest.raises(ValueError, match="at least one diagnosis trace"):
        paddle_campaign_metrics([], [])


def test_paddle_campaign_metrics_recovery_hold_mirrors_the_report():
    # Pooled hold-window travels: [1, 2] + [3, 10] = [1, 2, 3, 10].
    traces = [
        _trace(serving=False, hits=2, recovery=[1.0, 2.0]),
        _trace(serving=True, hits=2, recovery=[3.0, 10.0]),
    ]
    metrics = paddle_campaign_metrics(traces, [])
    pooled = [1.0, 2.0, 3.0, 10.0]
    # Hand-computed: mean 4.0; linear-interpolated p90 sits 0.7 of the
    # way from 3 to 10 (rank (4-1)*0.9 = 2.7), i.e. 7.9.
    assert metrics["recovery_hold_travel_mean"] == pytest.approx(4.0)
    assert metrics["recovery_hold_travel_p90"] == pytest.approx(7.9)
    # Same formula as paddle_diagnosis.report's "recovery hold" line
    # (numpy's default linear percentile), bit-for-bit.
    assert metrics["recovery_hold_travel_mean"] == float(np.mean(pooled))
    assert metrics["recovery_hold_travel_p90"] == float(
        np.percentile(pooled, 90)
    )
    assert metrics["recovery_hold_samples"] == 4


def test_paddle_campaign_metrics_absent_travels_read_none():
    traces = [_trace(serving=False, hits=1)]
    # No travels list at all (e.g. a caller that only has traces): the
    # inter-point metrics read None, never a fabricated zero.
    metrics = paddle_campaign_metrics(traces)
    assert metrics["interpoint_travel_mean"] is None
    assert metrics["interpoint_boundaries"] is None
    # A measured-but-empty travels list keeps its existing reading.
    metrics = paddle_campaign_metrics(traces, [])
    assert metrics["interpoint_travel_mean"] is None
    assert metrics["interpoint_boundaries"] == 0
    # No hold windows observed (zero policy hits recorded): None too.
    assert metrics["recovery_hold_travel_mean"] is None
    assert metrics["recovery_hold_travel_p90"] is None
    assert metrics["recovery_hold_samples"] == 0


def test_score_campaign_bars_gates_on_recovery_hold_travel():
    # Lower-is-better gating on the post-swing wander, the same
    # mechanism LS-G uses for ready_error_mean.
    bars = {
        "H1_hold": {
            "metric": "recovery_hold_travel_mean",
            "pass_at": 0.5,
            "fail_at": 2.0,
            "higher_is_better": False,
            "gating": True,
        }
    }
    still = [_trace(serving=False, hits=2, recovery=[0.2, 0.4])]
    scored = score_campaign_bars(paddle_campaign_metrics(still), bars)
    assert scored["bars"]["H1_hold"]["verdict"] == "PASS"
    assert scored["verdict"] == "PASS"

    wandering = [_trace(serving=False, hits=2, recovery=[3.0, 5.0])]
    scored = score_campaign_bars(paddle_campaign_metrics(wandering), bars)
    assert scored["bars"]["H1_hold"]["verdict"] == "FAIL"
    assert scored["verdict"] == "FAIL"

    # No hold windows observed: NO_DATA, which is never a PASS.
    no_windows = [_trace(serving=False, hits=0)]
    scored = score_campaign_bars(paddle_campaign_metrics(no_windows), bars)
    assert scored["bars"]["H1_hold"]["verdict"] == "NO_DATA"
    assert scored["verdict"] == "MIDDLE"


def test_score_campaign_bars_three_valued_with_no_data():
    metrics = {"a": 0.12, "b": 0.03, "c": 2.2, "d": None}
    bars = {
        "A": {
            "metric": "a",
            "pass_at": 0.10,
            "fail_at": 0.05,
            "higher_is_better": True,
            "gating": True,
        },
        "B": {
            "metric": "b",
            "pass_at": 0.10,
            "fail_at": 0.02,
            "higher_is_better": True,
            "gating": True,
        },
        "C": {
            "metric": "c",
            "pass_at": 2.0,
            "fail_at": 2.4,
            "higher_is_better": False,
            "gating": False,
        },
        "D": {
            "metric": "d",
            "pass_at": 0.5,
            "fail_at": 0.1,
            "higher_is_better": True,
            "gating": False,
        },
    }
    scored = score_campaign_bars(metrics, bars)
    assert scored["bars"]["A"]["verdict"] == "PASS"
    assert scored["bars"]["B"]["verdict"] == "MIDDLE"
    assert scored["bars"]["C"]["verdict"] == "MIDDLE"
    assert scored["bars"]["D"]["verdict"] == "NO_DATA"
    assert scored["verdict"] == "MIDDLE"  # over gating bars only

    scored = score_campaign_bars({**metrics, "b": 0.01}, bars)
    assert scored["bars"]["B"]["verdict"] == "FAIL"
    assert scored["verdict"] == "FAIL"

    scored = score_campaign_bars({**metrics, "b": 0.5}, bars)
    assert scored["verdict"] == "PASS"

    record_only = {
        name: {**spec, "gating": False} for name, spec in bars.items()
    }
    assert score_campaign_bars(metrics, record_only)["verdict"] == "RECORDED"


def test_score_campaign_bars_edge_readings_land_middle():
    higher = {
        "H": {
            "metric": "m",
            "pass_at": 0.10,
            "fail_at": 0.05,
            "higher_is_better": True,
            "gating": True,
        }
    }
    lower = {
        "L": {
            "metric": "m",
            "pass_at": 2.0,
            "fail_at": 2.4,
            "higher_is_better": False,
            "gating": True,
        }
    }
    # PASS wins its inclusive edge; a reading exactly on the fail line
    # lands MIDDLE (prereg edge ambiguity routes to the maintainer).
    assert score_campaign_bars({"m": 0.10}, higher)["verdict"] == "PASS"
    assert score_campaign_bars({"m": 0.05}, higher)["verdict"] == "MIDDLE"
    assert score_campaign_bars({"m": 2.0}, lower)["verdict"] == "PASS"
    assert score_campaign_bars({"m": 2.4}, lower)["verdict"] == "MIDDLE"
    assert score_campaign_bars({"m": 2.41}, lower)["verdict"] == "FAIL"


def test_score_campaign_bars_rejects_bad_specs():
    spec = {
        "metric": "m",
        "pass_at": 0.1,
        "fail_at": 0.05,
        "higher_is_better": True,
        "gating": True,
    }
    with pytest.raises(ValueError, match="at least one bar"):
        score_campaign_bars({"m": 1.0}, {})
    with pytest.raises(KeyError, match="unknown metric"):
        score_campaign_bars({"other": 1.0}, {"X": spec})
    with pytest.raises(ValueError, match="spec keys mismatch"):
        score_campaign_bars({"m": 1.0}, {"X": {**spec, "extra": 1}})
    with pytest.raises(ValueError, match="spec keys mismatch"):
        missing = {k: v for k, v in spec.items() if k != "gating"}
        score_campaign_bars({"m": 1.0}, {"X": missing})
    with pytest.raises(ValueError, match="fail_at <= pass_at"):
        score_campaign_bars({"m": 1.0}, {"X": {**spec, "fail_at": 0.2}})
    with pytest.raises(ValueError, match="pass_at <= fail_at"):
        flipped = {**spec, "higher_is_better": False, "fail_at": 0.05}
        score_campaign_bars({"m": 1.0}, {"X": flipped})


def test_resolve_warm_start_branch_matrix():
    kwargs = {"stage_run_dir": "/runs/gate", "fallback_run_dir": "/runs/ref"}
    assert resolve_warm_start_branch("PASS", **kwargs) == (
        "continue",
        "/runs/gate",
    )
    assert resolve_warm_start_branch("FAIL", **kwargs) == (
        "fallback",
        "/runs/ref",
    )
    assert resolve_warm_start_branch(
        "FAIL", stage_run_dir="/runs/gate", fallback_run_dir=None
    ) == ("stop", None)
    for undecided in ("MIDDLE", "REVIEW"):
        assert resolve_warm_start_branch(undecided, **kwargs) == ("stop", None)
    with pytest.raises(ValueError, match="unknown gate verdict"):
        resolve_warm_start_branch("RECORDED", **kwargs)


def test_campaign_manifest_roundtrip_and_fingerprint(tmp_path):
    assert load_campaign_manifest(tmp_path) is None
    fingerprint = {"seed": 0, "gate_bars": {"LS-C": (0.10, 0.05)}}
    manifest = {"status": "running", "fingerprint": fingerprint, "stages": {}}
    path = write_campaign_manifest(tmp_path, manifest)
    assert path == str(tmp_path / "campaign_manifest.json")
    loaded = load_campaign_manifest(tmp_path)
    assert loaded is not None
    assert loaded["status"] == "running"

    # Tuples JSON-normalize to lists; an identical protocol must match.
    require_campaign_fingerprint(loaded, fingerprint)
    with pytest.raises(ValueError, match="seed"):
        require_campaign_fingerprint(loaded, {**fingerprint, "seed": 1})
    with pytest.raises(ValueError, match="no fingerprint"):
        require_campaign_fingerprint({"status": "running"}, fingerprint)


def test_campaign_fingerprint_adopts_late_keys_only_where_unrecorded():
    """Settings fingerprinted after campaigns were in flight: a manifest
    that never recorded one adopts the current value (returned for the
    caller to persist); once recorded, a change is refused."""
    recorded = {"seed": 0}
    current = {"seed": 0, "gate_middle_action": "stop"}
    late = ("gate_middle_action",)
    adopted = require_campaign_fingerprint(
        {"fingerprint": recorded}, current, late_keys=late
    )
    assert adopted == {"gate_middle_action": "stop"}
    # Without the late-key declaration the grown fingerprint refuses.
    with pytest.raises(ValueError, match="gate_middle_action"):
        require_campaign_fingerprint({"fingerprint": recorded}, current)
    # Recorded (adopted or born with it): a flip is refused.
    with pytest.raises(ValueError, match="gate_middle_action"):
        require_campaign_fingerprint(
            {"fingerprint": {**recorded, **adopted}},
            {**current, "gate_middle_action": "continue"},
            late_keys=late,
        )
    # A late key never excuses a change to any other setting.
    with pytest.raises(ValueError, match="seed"):
        require_campaign_fingerprint(
            {"fingerprint": recorded}, {**current, "seed": 1}, late_keys=late
        )
    assert (
        require_campaign_fingerprint(
            {"fingerprint": current}, current, late_keys=late
        )
        == {}
    )


def _finished_leg(run_dir, *, status="completed", pair=True):
    """A leg attempt dir as train() leaves it: with ``pair``, the
    protected best pair, the selection record binding it, and
    config.json -- everything score_paddle_stage checks before a load."""
    if pair:
        _write_paddle_best_pair(run_dir)
    else:
        (run_dir / "model").mkdir(parents=True)
    if status is not None:
        (run_dir / "stage_summary.txt").write_text(
            f"Algorithm:      SAC\nStatus:         {status}\nGit SHA:        x\n"
        )
    return str(run_dir)


def test_stage_summary_status_reads_the_status_line(tmp_path):
    from courtside_dynamics.notebook_utils import stage_summary_status

    assert stage_summary_status(tmp_path) is None
    _finished_leg(tmp_path / "a", status="interrupted")
    assert stage_summary_status(tmp_path / "a") == "interrupted"
    (tmp_path / "b").mkdir()
    (tmp_path / "b" / "stage_summary.txt").write_text("no status here\n")
    assert stage_summary_status(tmp_path / "b") is None


def test_campaign_leg_resume_point(tmp_path, capsys):
    """The 2026-08-28 review's resume finding: a 'trained' leg was
    retrained (1M-3M steps) when re-scoring takes minutes. A validated,
    finished attempt re-enters at scoring; anything less retrains."""
    from courtside_dynamics.notebook_utils import campaign_leg_resume_point

    ok = {"verdict": "ok"}
    finished = _finished_leg(tmp_path / "finished")
    assert campaign_leg_resume_point(None) == ("train", None)
    assert campaign_leg_resume_point(
        {"status": "complete", "run_dir": finished}
    ) == ("done", finished)
    assert campaign_leg_resume_point(
        {"status": "trained", "run_dir": finished, "config_validation": ok}
    ) == ("score", finished)
    assert "re-entering at scoring" in capsys.readouterr().out

    retrain_cases = {
        "config mismatch": {
            "status": "config_mismatch",
            "run_dir": finished,
            "config_validation": {"verdict": "mismatch", "error": "x"},
        },
        "interrupted (booked honestly)": {
            "status": "interrupted",
            "run_dir": finished,
            "config_validation": ok,
        },
        # Notebooks before the helper booked 'trained' ahead of their
        # interruption check.
        "interrupted (booked trained)": {
            "status": "trained",
            "run_dir": _finished_leg(tmp_path / "cut", status="interrupted"),
            "config_validation": ok,
        },
        "no summary": {
            "status": "trained",
            "run_dir": _finished_leg(tmp_path / "hard_death", status=None),
            "config_validation": ok,
        },
        "no best pair": {
            "status": "trained",
            "run_dir": _finished_leg(tmp_path / "no_pair", pair=False),
            "config_validation": ok,
        },
        "no validation verdict": {"status": "trained", "run_dir": finished},
        "vanished run dir": {
            "status": "trained",
            "run_dir": str(tmp_path / "gone"),
            "config_validation": ok,
        },
    }
    for name, record in retrain_cases.items():
        assert campaign_leg_resume_point(record) == ("train", None), name
    assert "training a fresh attempt" in capsys.readouterr().out


class _ReachedPolicyLoader(Exception):
    """score_paddle_stage got past every precondition to the load."""


def test_campaign_leg_resume_point_scores_only_what_the_scorer_accepts(
    tmp_path, capsys, monkeypatch
):
    """The 2026-10-05 follow-up review's ops F2: the resume point sent a
    'trained' leg to scoring on the pair's presence alone, but
    score_paddle_stage also requires best_model_meta.json and a pair it
    verifies -- a leg failing either stayed 'trained' and every resume
    re-raised, wedging the campaign. Resume now runs the scorer's own
    precondition check: it re-enters at scoring exactly when the scorer
    reaches the policy load, and otherwise retrains with the reason
    printed, leaving the unscoreable attempt on disk as evidence."""
    from courtside_dynamics.notebook_utils import campaign_leg_resume_point
    from courtside_dynamics.training import algos

    def reached_loader(*args, **kwargs):
        raise _ReachedPolicyLoader

    monkeypatch.setattr(algos, "CheckpointPolicy", reached_loader)

    def leg(name, *, normalizer_bytes=b"pkl", meta=True, meta_text=None, config=None):
        """A finished, validated leg, then one artifact broken."""
        run_dir = tmp_path / name
        _finished_leg(run_dir)
        model_dir = run_dir / "model"
        (model_dir / "best_vec_normalize.pkl").write_bytes(normalizer_bytes)
        if not meta:
            (model_dir / "best_model_meta.json").unlink()
        if meta_text is not None:
            (model_dir / "best_model_meta.json").write_text(meta_text)
        if config == "missing":
            (run_dir / "config.json").unlink()
        elif config is not None:
            (run_dir / "config.json").write_text(json.dumps(config))
        return run_dir

    cases = {
        # (run dir, expected action, reason the retrain prints)
        "verified": (leg("verified"), "score", None),
        # A pre-digest selection requires explicit legacy mode.
        "legacy meta": (
            leg("legacy", meta_text=json.dumps({"timestep": 750_000})),
            "train",
            "allow_legacy",
        ),
        "no meta": (leg("no_meta", meta=False), "train", "allow_legacy"),
        "swapped normalizer": (
            leg("swapped", normalizer_bytes=b"stale-normalizer"),
            "train",
            "best_vec_normalize.pkl (sha256 differs)",
        ),
        "malformed meta": (leg("malformed", meta_text="[]"), "train", "JSON object"),
        "unparseable meta": (leg("truncated", meta_text="{"), "train", "Expecting"),
        "wrong env": (
            leg(
                "wrong_env",
                config={
                    "train_config": {"algo": "SAC", "normalize_obs": True},
                    "evaluation_env": {"class": "WallBallEnv"},
                },
            ),
            "train",
            "PaddleTennisEnv",
        ),
        "no config": (leg("no_config", config="missing"), "train", "outside any run"),
        "config not an object": (
            leg("list_config", config=[]),
            "train",
            "JSON object",
        ),
    }
    for name, (run_dir, action, reason) in cases.items():
        before = {
            path: path.read_bytes() for path in run_dir.rglob("*") if path.is_file()
        }
        record = {
            "status": "trained",
            "run_dir": str(run_dir),
            "config_validation": {"verdict": "ok"},
        }
        result = campaign_leg_resume_point(record)
        out = capsys.readouterr().out
        # The attempt is evidence: resume never touches it.
        after = {
            path: path.read_bytes() for path in run_dir.rglob("*") if path.is_file()
        }
        assert after == before, name
        if action == "score":
            assert result == ("score", str(run_dir)), name
            assert "re-entering at scoring" in out, name
            with pytest.raises(_ReachedPolicyLoader):
                score_paddle_stage(run_dir, bars=_LS_C_BARS, episodes=1)
        else:
            assert result == ("train", None), name
            assert "cannot be scored" in out, name
            assert reason in out, (name, out)
            with pytest.raises((FileNotFoundError, ValueError)):
                score_paddle_stage(run_dir, bars=_LS_C_BARS, episodes=1)
        assert not (run_dir / "reports").exists(), name


def test_campaign_leg_resume_point_propagates_other_io_errors(
    tmp_path, monkeypatch
):
    """Only the scorer's refusals (FileNotFoundError, ValueError) send a
    leg back to training; any other I/O failure -- a flaky Drive mount
    -- propagates instead of silently costing a 1M-3M-step retrain."""
    import builtins

    import courtside_dynamics.notebook_utils as notebook_utils

    run_dir = _finished_leg(tmp_path / "leg")
    real_open = builtins.open

    def flaky_mount(path, *args, **kwargs):
        if str(path) == str(Path(run_dir) / "config.json"):
            raise PermissionError("transport endpoint is not connected")
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", flaky_mount)
    record = {
        "status": "trained",
        "run_dir": run_dir,
        "config_validation": {"verdict": "ok"},
    }
    with pytest.raises(PermissionError):
        notebook_utils.campaign_leg_resume_point(record)


def _sealed_leg(run_dir, **kwargs):
    """A finished leg sealed as train() seals it: a terminal run record
    and the sync manifest that lists every file."""
    from courtside_dynamics.experiments.records import (
        build_run_record,
        write_run_record,
        write_sync_manifest,
    )

    _finished_leg(run_dir, **kwargs)
    write_run_record(
        run_dir,
        build_run_record(
            json.loads((run_dir / "config.json").read_text()),
            run_id=run_dir.name,
            created_at="t",
            status="completed",
            best_model_dir=run_dir / "model",
            best_model_meta=json.loads(
                (run_dir / "model" / "best_model_meta.json").read_text()
            ),
        ),
    )
    write_sync_manifest(run_dir)
    return str(run_dir)


@pytest.mark.parametrize(
    "damage, reason",
    [
        ("first_save", "unbound"),
        ("unbound", "unbound"),
        ("swapped", "sha256 differs"),
        ("step", "timestep"),
        ("unlisted", "does not bind best_vec_normalize.pkl"),
    ],
)
def test_notebook_consumers_refuse_the_same_broken_save(
    tmp_path, monkeypatch, capsys, damage, reason
):
    """Exercise the record writer and reject a broken pair before any load."""
    from courtside_dynamics import notebook_utils as nu
    from courtside_dynamics.callbacks import video_record
    from courtside_dynamics.experiments import records
    from courtside_dynamics.training import algos

    _sealed_leg(tmp_path)
    assert nu._best_checkpoint_marker(str(tmp_path), None)[0] == 750_000
    meta_path = tmp_path / "model" / "best_model_meta.json"
    meta = json.loads(meta_path.read_text())
    if damage in ("first_save", "unbound"):
        if damage == "first_save":
            meta_path.unlink()
        records.write_run_record(
            tmp_path,
            records.build_run_record(
                json.loads((tmp_path / "config.json").read_text()),
                run_id=tmp_path.name,
                created_at="t",
                status=records.INTERRUPTED,
                best_model_meta=meta if meta_path.exists() else None,
                best_model_dir=meta_path.parent,
                best_unbound="interrupted save",
            ),
        )
        records.write_sync_manifest(tmp_path)
    elif damage == "swapped":
        (meta_path.parent / "best_vec_normalize.pkl").write_bytes(b"other run")
    else:
        if damage == "step":
            meta["timestep"] += 1
        else:
            del meta["artifacts"]["best_vec_normalize.pkl"]
        meta_path.write_text(json.dumps(meta))

    def must_not_load(*args, **kwargs):
        pytest.fail("invalid checkpoint reached a policy loader")

    monkeypatch.setattr(video_record, "rendering_unavailable_reason", lambda: None)
    monkeypatch.setattr(algos, "load_run_model", must_not_load)
    monkeypatch.setattr(algos, "CheckpointPolicy", must_not_load)
    with pytest.raises(ValueError, match=reason):
        nu.record_best_model_video(tmp_path, must_not_load, allow_legacy=True)
    with pytest.raises(ValueError, match=reason):
        nu.score_paddle_stage(tmp_path, bars=_LS_C_BARS, allow_legacy=True)
    with pytest.raises(ValueError, match=reason):
        nu.verify_best_checkpoint_pair(tmp_path, allow_legacy=True)
    assert nu._best_checkpoint_marker(str(tmp_path), None) == (None, "")
    assert reason in capsys.readouterr().out


def test_finish_leg_mirror_retries_until_the_drive_copy_verifies(
    tmp_path, monkeypatch, capsys
):
    """Review 2026-11-27, N3: a full or remounting Drive often recovers
    within minutes, so the campaign keeps mirroring a sealed leg before
    it gives up on this session."""
    from courtside_dynamics.experiments import sync
    from courtside_dynamics.experiments.records import verify_run_dir
    from courtside_dynamics.notebook_utils import finish_leg_mirror

    local = _sealed_leg(tmp_path / "local" / "attempt_01")
    (tmp_path / "drive").mkdir()
    drive = tmp_path / "drive" / "attempt_01"
    real_sync = sync.sync_run_dir
    calls = []

    def full_then_freed(source, destination, **kwargs):
        calls.append(str(destination))
        if len(calls) < 3:
            raise OSError(28, "No space left on device")
        return real_sync(source, destination, **kwargs)

    monkeypatch.setattr(sync, "sync_run_dir", full_then_freed)
    pauses = []
    assert finish_leg_mirror(
        local, drive, retry_seconds=(1.0, 2.0, 3.0), sleep=pauses.append
    )
    assert pauses == [1.0, 2.0]  # the third attempt verified; no fourth
    assert calls == [str(drive)] * 3
    assert verify_run_dir(drive, strict=True).complete
    out = capsys.readouterr().out
    assert "(attempt 1 of 4): OSError(28, 'No space left on device')" in out
    assert "the leg's Drive copy is complete" in out

    # Every attempt failing: False, after every pause.
    def always_full(source, destination, **kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(sync, "sync_run_dir", always_full)
    pauses.clear()
    assert not finish_leg_mirror(
        local, tmp_path / "drive" / "attempt_02", retry_seconds=(5.0,),
        sleep=pauses.append,
    )
    assert pauses == [5.0]
    assert "(attempt 2 of 2)" in capsys.readouterr().out

    # A pass that "succeeds" but leaves a copy that does not verify is
    # not a finished mirror.
    monkeypatch.setattr(sync, "sync_run_dir", lambda source, destination: None)
    assert not finish_leg_mirror(
        local, tmp_path / "drive" / "attempt_03", retry_seconds=()
    )
    assert "does not verify (attempt 1 of 1)" in capsys.readouterr().out


def test_finish_leg_mirror_never_mirrors_an_unsealed_local_dir(
    tmp_path, monkeypatch, capsys
):
    from courtside_dynamics.experiments import sync
    from courtside_dynamics.notebook_utils import finish_leg_mirror

    def must_not_sync(source, destination, **kwargs):
        raise AssertionError("mirrored an unsealed run")

    monkeypatch.setattr(sync, "sync_run_dir", must_not_sync)
    unsealed = _finished_leg(tmp_path / "local" / "attempt_01")
    (tmp_path / "drive").mkdir()
    assert not finish_leg_mirror(
        unsealed, tmp_path / "drive" / "attempt_01", sleep=pytest.fail
    )
    assert "does not verify complete" in capsys.readouterr().out
    assert not (tmp_path / "drive" / "attempt_01").exists()


def test_an_unsynced_leg_is_mirrored_and_scored_never_retrained(
    tmp_path, monkeypatch, capsys
):
    """Review 2026-11-27, N3: a LOCAL_THEN_SYNC leg whose final mirror
    failed was never booked, so a resume retrained it (1M-3M steps) as
    attempt_02 although its sealed local copy was complete. The notebook
    now books it 'unsynced' with its local dir; the resume point
    finishes the mirror and re-enters at scoring. A Drive that still
    refuses the mirror stops the resume instead of retraining into the
    same Drive."""
    import shutil

    from courtside_dynamics.experiments import sync
    from courtside_dynamics.experiments.records import verify_run_dir
    from courtside_dynamics.notebook_utils import campaign_leg_resume_point

    local = _sealed_leg(tmp_path / "local" / "leg1" / "attempt_01")
    (tmp_path / "drive" / "leg1").mkdir(parents=True)
    drive = tmp_path / "drive" / "leg1" / "attempt_01"
    record = {
        "status": "unsynced",
        "run_dir": str(drive),
        "local_dir": local,
        "config_validation": {"verdict": "ok"},
    }
    real_sync = sync.sync_run_dir

    def full(source, destination, **kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(sync, "sync_run_dir", full)
    with pytest.raises(RuntimeError, match="it does not retrain it"):
        campaign_leg_resume_point(record)
    capsys.readouterr()

    monkeypatch.setattr(sync, "sync_run_dir", real_sync)
    assert campaign_leg_resume_point(record) == ("score", str(drive))
    out = capsys.readouterr().out
    assert f"finishing the Drive mirror of {local}" in out
    assert "re-entering at scoring" in out
    assert verify_run_dir(drive, strict=True).complete

    # A new runtime: the local copy is gone, but the Drive copy verifies.
    shutil.rmtree(local)
    assert campaign_leg_resume_point(record) == ("score", str(drive))
    assert "Drive copy verifies now" in capsys.readouterr().out

    # Neither copy complete: nothing to score, so the leg retrains.
    orphan = {**record, "run_dir": str(tmp_path / "drive" / "leg1" / "attempt_02")}
    assert campaign_leg_resume_point(orphan) == ("train", None)
    assert "its local copy" in capsys.readouterr().out
    # An unsynced record still takes the 'trained' checks once mirrored.
    unvalidated = {**record, "config_validation": {"verdict": "mismatch"}}
    assert campaign_leg_resume_point(unvalidated) == ("train", None)
    assert "no 'ok' config validation verdict" in capsys.readouterr().out

    # Review wf r1: a local copy changed after its seal is never mirrored,
    # and no free Drive space would help: the leg retrains, said so,
    # instead of raising the Drive guidance on every Run-All.
    changed = _sealed_leg(tmp_path / "local" / "leg2" / "attempt_01")
    (Path(changed) / "config.json").write_text('{"edited": true}\n')
    damaged = {
        **record,
        "run_dir": str(tmp_path / "drive" / "leg2" / "attempt_01"),
        "local_dir": changed,
    }
    assert campaign_leg_resume_point(damaged) == ("train", None)
    assert "no longer verifies" in capsys.readouterr().out


def test_local_leg_bookings_rejoin_the_manifest_only_when_newer(tmp_path, capsys):
    """Review 2026-11-27, N3 follow-up: a Drive that refuses the mirror
    usually refuses the manifest too, so a leg booked from its local
    copy is also booked on local disk; the next Run-All adopts it unless
    the Drive manifest already holds a later word on that leg."""
    from courtside_dynamics.notebook_utils import (
        adopt_local_leg_bookings,
        forget_local_leg_booking,
        save_local_leg_booking,
    )

    root = tmp_path / "local" / "campaign"
    drive = tmp_path / "drive" / "campaign"

    def booking(stage, attempt, status="unsynced"):
        return {
            "status": status,
            "run_dir": str(drive / stage / f"attempt_{attempt:02d}"),
            "local_dir": str(root / stage / f"attempt_{attempt:02d}"),
        }

    fingerprint = {"campaign_id": "c1", "seed": 0}
    assert adopt_local_leg_bookings({"stages": {}}, root) == []  # none yet
    for stage, attempt in (("new", 1), ("same", 1), ("newer", 2), ("older", 1), ("done", 2)):
        # next_stage_attempt_dir made the Drive attempt dir before training.
        Path(booking(stage, attempt)["run_dir"]).mkdir(parents=True)
        save_local_leg_booking(root, stage, booking(stage, attempt), fingerprint=fingerprint)
    manifest = {
        "fingerprint": fingerprint,
        "stages": {
            "same": booking("same", 1, status="trained"),
            "newer": booking("newer", 1, status="interrupted"),
            "older": booking("older", 2, status="trained"),
            "done": booking("done", 1, status="complete"),
        }
    }
    assert sorted(adopt_local_leg_bookings(manifest, root)) == ["new", "newer"]
    assert manifest["stages"]["new"] == booking("new", 1)
    assert manifest["stages"]["newer"] == booking("newer", 2)
    assert manifest["stages"]["same"]["status"] == "trained"
    assert manifest["stages"]["older"]["run_dir"].endswith("attempt_02")
    assert manifest["stages"]["done"]["status"] == "complete"
    assert "adopting the local booking 'unsynced'" in capsys.readouterr().out
    forget_local_leg_booking(root, "new")
    forget_local_leg_booking(root, "never-booked")
    fresh = {"fingerprint": dict(fingerprint), "stages": {}}
    assert sorted(adopt_local_leg_bookings(fresh, root)) == [
        "done", "newer", "older", "same"
    ]
    assert all("campaign_fingerprint" not in entry for entry in fresh["stages"].values())

    # Review wf r1 (N3): never adopted into another campaign. Under other
    # settings (a fingerprint that differs, or a manifest without one) ...
    for other in ({"fingerprint": {"campaign_id": "c1", "seed": 1}}, {}):
        assert adopt_local_leg_bookings({**other, "stages": {}}, root) == []
        assert "booked under other campaign settings" in capsys.readouterr().out
    # ... or once its Drive attempt dir is gone (the campaign folder was
    # deleted, then re-created under the same ID and settings).
    for stage, attempt in (("same", 1), ("newer", 2)):
        Path(booking(stage, attempt)["run_dir"]).rmdir()
    assert sorted(adopt_local_leg_bookings({"fingerprint": fingerprint}, root)) == [
        "done", "older"
    ]
    assert "that Drive attempt dir is gone" in capsys.readouterr().out
    # A booking saved without a fingerprint is judged by its dir alone.
    save_local_leg_booking(root, "bare", booking("done", 2))
    assert "bare" in adopt_local_leg_bookings({"stages": {}}, root)
    (root / "local_leg_bookings.json").write_text("[]")
    with pytest.raises(ValueError, match="JSON object of leg bookings"):
        adopt_local_leg_bookings({"stages": {}}, root)


def test_next_stage_attempt_dir_numbers_attempts(tmp_path):
    first = next_stage_attempt_dir(tmp_path, "leg1_scratch_gate")
    assert first == str(tmp_path / "leg1_scratch_gate" / "attempt_01")
    (tmp_path / "leg1_scratch_gate" / "notes.txt").write_text("x")
    (tmp_path / "leg1_scratch_gate" / "attempt_xx").mkdir()
    second = next_stage_attempt_dir(tmp_path, "leg1_scratch_gate")
    assert second == str(tmp_path / "leg1_scratch_gate" / "attempt_02")
    with pytest.raises(ValueError, match="bare directory name"):
        next_stage_attempt_dir(tmp_path, "nested/name")


def test_score_paddle_stage_requires_finished_paddle_run(tmp_path):
    bars = {
        "LS-C": {
            "metric": "touched_after_bounce_rate",
            "pass_at": 0.10,
            "fail_at": 0.05,
            "higher_is_better": True,
            "gating": True,
        }
    }
    with pytest.raises(FileNotFoundError, match="best model"):
        score_paddle_stage(tmp_path, bars=bars)

    _write_wall_ball_best_artifacts(tmp_path)
    with pytest.raises(ValueError, match="PaddleTennisEnv"):
        score_paddle_stage(tmp_path, bars=bars)
    config_file = tmp_path / "config.json"
    config = json.loads(config_file.read_text())
    config["env"] = {"class": "PaddleTennisEnv"}
    config_file.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="constructor kwargs"):
        score_paddle_stage(tmp_path, bars=bars)
    (tmp_path / "best_model_meta.json").unlink()
    with pytest.raises(FileNotFoundError, match="best_model_meta.json"):
        score_paddle_stage(tmp_path, bars=bars, allow_legacy=True)

    with pytest.raises(ValueError, match="episodes"):
        score_paddle_stage(tmp_path, bars=bars, episodes=0)


_LS_C_BARS = {
    "LS-C": {
        "metric": "touched_after_bounce_rate",
        "pass_at": 0.10,
        "fail_at": 0.05,
        "higher_is_better": True,
        "gating": True,
    }
}


def _write_paddle_best_pair(run_dir, *, normalizer_bytes=b"pkl", meta=True):
    """A PaddleTennis run's protected best checkpoint: the pair as saved,
    and a selection record binding the as-saved digests. A different
    ``normalizer_bytes`` models a normalizer swapped in after the save."""
    model_dir = run_dir / "model"
    model_dir.mkdir(parents=True)
    model = model_dir / "best_model.zip"
    with zipfile.ZipFile(model, "w") as archive:
        archive.writestr("data", json.dumps({"num_timesteps": 750_000}))
    (model_dir / "best_vec_normalize.pkl").write_bytes(normalizer_bytes)
    if meta:
        (model_dir / "best_model_meta.json").write_text(
            json.dumps(
                {
                    "timestep": 750_000,
                    "selection_keys": ["crossings_ep_mean"],
                    "artifacts": {
                        "best_model.zip": {
                            "sha256": hashlib.sha256(model.read_bytes()).hexdigest()
                        },
                        "best_vec_normalize.pkl": {
                            "sha256": hashlib.sha256(b"pkl").hexdigest()
                        },
                    },
                }
            )
        )
    (run_dir / "config.json").write_text(
        json.dumps(
            {
                "train_config": {"algo": "SAC", "normalize_obs": True},
                "env": {
                    "class": "PaddleTennisEnv",
                    "task_id": "paddle-tennis-ground/3",
                    "observation_id": "paddle-world-spin/2",
                },
                "evaluation_env": {
                    "class": "PaddleTennisEnv",
                    "task_id": "paddle-tennis-ground/3",
                    "observation_id": "paddle-world-spin/2",
                    "constructor_kwargs": {"episode_len": 1500},
                },
            }
        )
    )


def test_score_paddle_stage_refuses_a_mismatched_pair(tmp_path, monkeypatch):
    """The 2026-10-05 review's 5b #10: the gate loaded model + normalizer
    without the sha256 pairing check evaluate_best_wall_ball performs.
    A normalizer the selection record does not vouch for is refused
    before any policy loads or any report is written."""
    from courtside_dynamics.training import algos

    def must_not_load(*args, **kwargs):
        raise AssertionError("a mismatched pair reached the policy loader")

    monkeypatch.setattr(algos, "CheckpointPolicy", must_not_load)
    _write_paddle_best_pair(tmp_path, normalizer_bytes=b"stale-normalizer")
    with pytest.raises(ValueError, match="best_vec_normalize.pkl.*sha256 differs"):
        score_paddle_stage(tmp_path, bars=_LS_C_BARS, episodes=1)
    assert not (tmp_path / "reports").exists()


def test_score_paddle_stage_records_the_verified_pair(tmp_path, monkeypatch):
    from courtside_dynamics.training import algos, paddle_diagnosis

    loaded = []

    def fake_policy(checkpoint, env_class):
        assert env_class.__name__ == "PaddleTennisEnv"
        assert checkpoint.verified
        loaded.append((str(checkpoint.model), str(checkpoint.normalizer)))
        return "policy"

    def fake_run_player(policy, *, episodes, seed_start, env_fn):
        assert policy == "policy"
        return [_trace(serving=False, hits=1, touched=[True])], [2.0]

    monkeypatch.setattr(algos, "CheckpointPolicy", fake_policy)
    monkeypatch.setattr(paddle_diagnosis, "run_player", fake_run_player)
    _write_paddle_best_pair(tmp_path)
    payload = score_paddle_stage(tmp_path, bars=_LS_C_BARS, episodes=1)
    assert loaded == [
        (
            str(tmp_path / "model" / "best_model.zip"),
            str(tmp_path / "model" / "best_vec_normalize.pkl"),
        )
    ]
    assert payload["policy"]["pair_verification"] == (
        "verified_by_best_model_meta_sha256"
    )
    assert payload["policy"]["algo"] == "SAC"
    # A config.json from before the comparability key records none.
    assert payload["comparability_key"] is None
    assert payload["policy"]["selected_timestep"] == 750_000
    model_bytes = (tmp_path / "model" / "best_model.zip").read_bytes()
    assert payload["policy"]["sha256"] == hashlib.sha256(model_bytes).hexdigest()
    assert payload["normalization"]["sha256"] == hashlib.sha256(b"pkl").hexdigest()
    assert payload["checkpoint_reading"]["verdict"] == "PASS"
    assert payload["campaign"]["verdict"] == "REVIEW"
    assert "verified run ID" in str(payload["campaign"]["issues"])
    report = json.loads((tmp_path / "reports" / "campaign_gate.json").read_text())
    assert report == payload


def test_score_paddle_stage_scores_a_real_ppo_checkpoint(tmp_path):
    """PPO plan Step 10: the campaign scorer used to load every leg with
    ``SAC.load``, which cannot read a PPO checkpoint. A tiny PPO
    PaddleTennis run trained by train() (the recipe's PPO profile on
    short rollouts and 40-step episodes) is scored end to end: the
    model loads through PPO.load, behind its own normalizer, on the
    environment its config.json records, and the report names the
    algorithm and the run's comparability key."""
    from courtside_dynamics.recipes import (
        build_train_config,
        make_env_fn,
        make_eval_env_fn,
    )
    from courtside_dynamics.training import train

    short = {"episode_len": 40}
    profile = build_train_config(
        "PaddleTennis", algo="PPO", log_dir=str(tmp_path / "unused"), seed=0
    ).model_kwargs
    cfg = build_train_config(
        "PaddleTennis",
        algo="PPO",
        log_dir=str(tmp_path / "leg"),
        seed=0,
        n_envs=2,
        total_timesteps=128,
        eval_freq=64,
        checkpoint_freq=128,
        checkpoint_diagnosis={"episodes": 1, "seed_start": 5200},
        video_freq=0,
        record_video=False,
        n_eval_episodes=1,
        env_fn=make_env_fn("PaddleTennis", env_overrides=short),
        eval_env_fn=make_eval_env_fn("PaddleTennis", env_overrides=short),
        model_kwargs={**profile, "n_steps": 32, "batch_size": 32, "n_epochs": 1},
    )
    train(cfg)
    payload = score_paddle_stage(
        tmp_path / "leg", bars=_LS_C_BARS, episodes=1, report_name="gate.json"
    )
    assert payload["policy"]["algo"] == "PPO"
    assert payload["policy"]["pair_verification"] == (
        "verified_by_best_model_meta_sha256"
    )
    from courtside_dynamics.experiments.protocols import protocol_for_run

    # A 40-step evaluation of one episode is no registered protocol: its
    # fingerprint, the one a rescore of the leg rebuilds, names it, beside
    # the registered protocol it is nearest to.
    assert payload["comparability_key"] == {
        "task_id": "paddle-tennis-ground/3",
        "observation_id": "paddle-world-spin/2",
        "task": "PaddleTennis",
        "eval_protocol": {
            "id": None,
            "fingerprint": protocol_for_run(tmp_path / "leg").fingerprint,
            "device": "cpu",
            "nearest": "paddle-npoint@v5",
            "differs": ["env_kwargs", "n_episodes"],
        },
        "algo_family": "PPO",
    }
    assert payload["environment"]["constructor_kwargs"]["episode_len"] == 40
    assert payload["evaluation"]["episodes"] == 1
    assert payload["checkpoint_reading"]["verdict"] in ("PASS", "MIDDLE", "FAIL", "NO_DATA")
    assert payload["campaign"]["verdict"] == "REVIEW"
    assert "PaddleTennis SAC" in str(payload["campaign"]["issues"])
    assert any("diagnosis_probe_128.json" in path for path in payload["campaign"]["evidence_sha256"])
    assert (tmp_path / "leg" / "reports" / "gate.json").is_file()
    # The in-run checkpoint diagnosis replayed the live PPO model too.
    assert list((tmp_path / "leg" / "reports" / "diagnosis").glob("*128*"))


def test_verify_best_checkpoint_pair_outcomes(tmp_path):
    from courtside_dynamics.notebook_utils import verify_best_checkpoint_pair

    verified = tmp_path / "verified"
    _write_paddle_best_pair(verified)
    assert verify_best_checkpoint_pair(verified)["pair_verification"] == (
        "verified_by_best_model_meta_sha256"
    )

    # A selection record from before the digests were bound.
    legacy = tmp_path / "legacy"
    _write_paddle_best_pair(legacy)
    (legacy / "model" / "best_model_meta.json").write_text(
        json.dumps({"timestep": 1})
    )
    with pytest.raises(ValueError, match="allow_legacy"):
        verify_best_checkpoint_pair(legacy)
    with pytest.raises(ValueError, match="num_timesteps"):
        verify_best_checkpoint_pair(legacy, allow_legacy=True)
    (legacy / "model" / "best_model_meta.json").write_text(
        json.dumps({"timestep": 750_000})
    )
    result = verify_best_checkpoint_pair(legacy, allow_legacy=True)
    assert result["pair_verification"] == "same_run_directory_legacy_metadata"

    # Pre-metadata reward-selected runs also require an explicit opt-in.
    unrecorded = tmp_path / "unrecorded"
    _write_paddle_best_pair(unrecorded, meta=False)
    with pytest.raises(ValueError, match="allow_legacy"):
        verify_best_checkpoint_pair(unrecorded)
    result = verify_best_checkpoint_pair(unrecorded, allow_legacy=True)
    assert result["pair_verification"] == "unverified_no_best_model_meta"
    assert result["best_model_meta"] is None

    swapped = tmp_path / "swapped"
    _write_paddle_best_pair(swapped, normalizer_bytes=b"other")
    with pytest.raises(ValueError, match="sha256 differs"):
        verify_best_checkpoint_pair(swapped, allow_legacy=True)

    (verified / "model" / "best_model_meta.json").write_text("[]")
    with pytest.raises(ValueError, match="JSON object"):
        verify_best_checkpoint_pair(verified)

    (unrecorded / "model" / "best_vec_normalize.pkl").unlink()
    with pytest.raises(FileNotFoundError, match="normalize_obs=True"):
        verify_best_checkpoint_pair(unrecorded, allow_legacy=True)


def _plan_run_config(*, transfer_log_ent_coef=False, algo="sac"):
    """A recorded config.json in the LT1 shape (warm-started leg).

    ``algo="ppo"`` models the no-temperature warm start ``train()``
    records: the flag verbatim, ``log_ent_coef`` in neither
    ``transferred`` nor ``reset``, and no ``transferred_ent_coef``
    (the flag was a documented no-op there; since PPO plan Step 9
    ``train()`` refuses ``False`` for PPO, so only older runs record
    it, and the validator must still read them).
    """
    transferred = ["policy.state_dict", "vec_normalize.obs_rms"]
    reset = [
        "policy.optimizer_state",
        "replay_buffer" if algo == "sac" else "rollout_buffer",
    ]
    temperature_evidence = {}
    if algo == "sac":
        if transfer_log_ent_coef:
            transferred.append("log_ent_coef")
            # train() records the moved temperature's value.
            temperature_evidence["transferred_ent_coef"] = 0.014
        else:
            reset.append("log_ent_coef")
    return {
        "train_config": {
            "seed": 0,
            "total_timesteps": 1_000_000,
            "n_envs": 4,
            "eval_freq": 25_000,
            "checkpoint_freq": 100_000,
            "warm_start": {
                "source_run_dir": "/drive/PaddleTennis/sac/20260816_235141",
            },
        },
        "env": {
            "class": "PaddleTennisEnv",
            "constructor_kwargs": {
                "render_mode": "rgb_array",
                "contact_reward_scale": 0.25,
                "paddle_x_target_range": [-8.2, 0.3],
            },
        },
        "initialization": {
            "source_run_dir": "/drive/PaddleTennis/sac/20260816_235141",
            "transfer_log_ent_coef": transfer_log_ent_coef,
            **temperature_evidence,
            "transferred": transferred,
            "reset": reset,
            "source_artifacts": {
                "best_model.zip": {
                    "path": "model/best_model.zip",
                    "sha256": "838997fb" + "0" * 56,
                },
                "best_vec_normalize.pkl": {
                    "path": "model/best_vec_normalize.pkl",
                    "sha256": "d0502c14" + "1" * 56,
                },
                "config.json": {
                    "path": "config.json",
                    "sha256": "ab" * 32,
                },
            },
        },
    }


def _write_plan_config(tmp_path, config):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    return path


def test_validate_run_config_against_plan_accepts_the_lt1_shape(tmp_path):
    path = _write_plan_config(tmp_path, _plan_run_config())
    validate_run_config_against_plan(
        path,
        {
            "seed": 0,
            "total_timesteps": 1_000_000,
            "n_envs": 4,
            "eval_freq": 25_000,
            "checkpoint_freq": 100_000,
            "env_class": "PaddleTennisEnv",
            # Subset match, and a planned tuple equals its recorded
            # JSON-list form.
            "env_kwargs": {
                "contact_reward_scale": 0.25,
                "paddle_x_target_range": (-8.2, 0.3),
            },
            "warm_start": {
                "source_run_dir_suffix": "sac/20260816_235141",
                "transfer_log_ent_coef": False,
                # Prefix and full-digest pins both match; None skips.
                "expected_artifact_sha256": {
                    "best_model.zip": "838997fb",
                    "best_vec_normalize.pkl": "d0502c14" + "1" * 56,
                },
            },
        },
    )


def test_validate_run_config_against_plan_eval_env_and_drill_sha_pins(
    tmp_path,
):
    """The k=2 drill design's D6 eval-side pin and consumed-library
    digest: ``eval_env_kwargs`` subset-matches the recorded
    ``evaluation_env`` block (the [eval_env] table layers above the
    recipe's eval overrides, so the frozen plan must be able to
    assert the drill is off there), and ``drill_library_sha256``
    matches what the training env actually loaded — by full digest
    or prefix — not what the file at the path contains at audit
    time."""
    config = _plan_run_config()
    config["env"]["drill_library_sha256"] = "43975265" + "e" * 56
    config["evaluation_env"] = {
        "class": "PaddleTennisEnv",
        "constructor_kwargs": {
            "render_mode": "rgb_array",
            "drill_library": None,
            "drill_fraction": 0.0,
        },
    }
    path = _write_plan_config(tmp_path, config)
    validate_run_config_against_plan(
        path,
        {
            "eval_env_kwargs": {"drill_library": None, "drill_fraction": 0.0},
            "drill_library_sha256": "43975265",
        },
    )
    validate_run_config_against_plan(
        path, {"drill_library_sha256": "43975265" + "e" * 56}
    )
    with pytest.raises(RunConfigPlanMismatch) as excinfo:
        validate_run_config_against_plan(
            path,
            {
                "eval_env_kwargs": {"drill_fraction": 0.5},
                "drill_library_sha256": "deadbeef",
            },
        )
    message = str(excinfo.value)
    assert "evaluation_env kwarg 'drill_fraction': expected 0.5" in message
    assert "env.drill_library_sha256: expected 'deadbeef'" in message

    # An absent evaluation_env block or consumed digest is a
    # mismatch, never a silent pass.
    bare = _plan_run_config()
    bare_path = tmp_path / "bare.json"
    bare_path.write_text(json.dumps(bare))
    with pytest.raises(RunConfigPlanMismatch) as excinfo:
        validate_run_config_against_plan(
            bare_path,
            {
                "eval_env_kwargs": {"drill_library": None},
                "drill_library_sha256": "43975265",
            },
        )
    message = str(excinfo.value)
    assert "evaluation_env.constructor_kwargs" in message
    assert "env.drill_library_sha256" in message
    assert "records no consumed library digest" in message

    # A malformed pin is a bad plan, not a mismatch.
    with pytest.raises(ValueError, match="lowercase hex"):
        validate_run_config_against_plan(
            path, {"drill_library_sha256": "NOT-HEX"}
        )

    # The LD1-prime demo library pins the model-side digest the same way.
    config["resolved_model"] = {"demo_library_sha256": "ab" * 32}
    demo_path = tmp_path / "demo.json"
    demo_path.write_text(json.dumps(config))
    validate_run_config_against_plan(demo_path, {"demo_library_sha256": "abababab"})
    with pytest.raises(RunConfigPlanMismatch) as excinfo:
        validate_run_config_against_plan(demo_path, {"demo_library_sha256": "cdcdcdcd"})
    assert "resolved_model.demo_library_sha256: expected 'cdcdcdcd'" in str(excinfo.value)
    with pytest.raises(RunConfigPlanMismatch, match="no consumed library digest"):
        validate_run_config_against_plan(bare_path, {"demo_library_sha256": "abababab"})


def test_validate_run_config_against_plan_pins_algo_and_model_kwargs(tmp_path):
    """The campaign notebook's plan-level ALGO and per-leg model kwargs
    (the LD1′ DemoSAC surface): ``algo`` matches the recorded
    ``train_config.algo`` case-insensitively (the registry's rule),
    ``model_kwargs`` is a subset match like ``env_kwargs``, and a plan
    that pins neither leaves a run recorded without them unchecked."""
    config = _plan_run_config()
    config["train_config"]["algo"] = "DemoSAC"
    config["train_config"]["model_kwargs"] = {
        "use_sde": True,
        "train_freq": [64, "step"],
        "learning_starts": 25_000,
        "demo_library": "/drive/k2_demo_library.pkl",
        "demo_library_sha256": "abababab",
        "demo_fraction": 0.1,
        "demo_bc_coef": 0.0,
        "demo_bc_filter": "none",
        "demo_window": "point",
    }
    config["resolved_model"] = {"demo_library_sha256": "ab" * 32}
    path = _write_plan_config(tmp_path, config)
    leg_kwargs = {
        "demo_library": "/drive/k2_demo_library.pkl",
        "demo_library_sha256": "abababab",
        "demo_fraction": 0.1,
        "demo_bc_coef": 0.0,
        "demo_bc_filter": "none",
        "demo_window": "point",
    }
    for algo in ("DemoSAC", "DEMOSAC", "demosac"):
        validate_run_config_against_plan(
            path,
            {
                "algo": algo,
                "model_kwargs": leg_kwargs,
                "demo_library_sha256": "abababab",
            },
        )
    # A planned tuple equals its recorded JSON-list form here too.
    validate_run_config_against_plan(
        path, {"model_kwargs": {"train_freq": (64, "step")}}
    )

    with pytest.raises(RunConfigPlanMismatch) as excinfo:
        validate_run_config_against_plan(
            path,
            {
                "algo": "SAC",
                "model_kwargs": {
                    **leg_kwargs,
                    "demo_fraction": 0.25,
                    "demo_windw": "point",
                },
            },
        )
    message = str(excinfo.value)
    assert "3 place(s)" in message
    assert "train_config.algo: expected 'SAC', config.json records 'DemoSAC'" in message
    assert (
        "train_config.model_kwargs kwarg 'demo_fraction': expected 0.25, "
        "config.json records 0.1"
    ) in message
    assert (
        "train_config.model_kwargs kwarg 'demo_windw': expected 'point', "
        "config.json records no such kwarg"
    ) in message

    # A run that recorded no algo / no model kwargs cannot satisfy pins
    # on them (the pre-DemoSAC fixture records neither).
    bare_path = tmp_path / "bare.json"
    bare_path.write_text(json.dumps(_plan_run_config()))
    with pytest.raises(RunConfigPlanMismatch) as excinfo:
        validate_run_config_against_plan(
            bare_path, {"algo": "SAC", "model_kwargs": {"demo_fraction": 0.1}}
        )
    message = str(excinfo.value)
    assert "train_config.algo: expected 'SAC', config.json records None" in message
    assert (
        "train_config.model_kwargs: expected ['demo_fraction'], "
        "config.json records no model kwargs"
    ) in message
    # An empty model_kwargs pin demands nothing.
    validate_run_config_against_plan(bare_path, {"model_kwargs": {}})


def test_validate_run_config_against_plan_accepts_from_scratch(tmp_path):
    config = _plan_run_config()
    del config["initialization"]
    config["train_config"]["warm_start"] = None
    path = _write_plan_config(tmp_path, config)
    validate_run_config_against_plan(
        path, {"seed": 0, "n_envs": 4, "warm_start": None}
    )
    # An empty warm-start expectation only demands the run WAS
    # warm-started, so it fails on the from-scratch record.
    with pytest.raises(RunConfigPlanMismatch, match="no initialization block"):
        validate_run_config_against_plan(path, {"warm_start": {}})


def test_validate_run_config_against_plan_lists_every_mismatch(tmp_path):
    path = _write_plan_config(tmp_path, _plan_run_config())
    with pytest.raises(RunConfigPlanMismatch) as excinfo:
        validate_run_config_against_plan(
            path,
            {
                "seed": 1,
                "total_timesteps": 3_000_000,
                "n_envs": 4,  # matches: not reported
                "env_class": "WallBallEnv",
                "env_kwargs": {
                    "contact_reward_scale": 0.5,
                    "hold_reward_scale": 0.25,
                },
                "warm_start": None,
            },
        )
    message = str(excinfo.value)
    # EVERY divergence in one message, not just the first.
    assert "7 place(s)" in message
    assert "train_config.seed: expected 1" in message
    assert "config.json records 0" in message
    assert "train_config.total_timesteps: expected 3000000" in message
    assert "env.class: expected 'WallBallEnv'" in message
    assert "env kwarg 'contact_reward_scale': expected 0.5" in message
    assert (
        "env kwarg 'hold_reward_scale': expected 0.25, config.json records "
        "no such kwarg"
    ) in message
    assert "expected a from-scratch run" in message
    assert "train_config.warm_start: expected None" in message
    assert "n_envs" not in message


def test_validate_run_config_against_plan_reports_absent_fields(tmp_path):
    path = _write_plan_config(tmp_path, {"train_config": {"seed": 0}})
    with pytest.raises(RunConfigPlanMismatch) as excinfo:
        validate_run_config_against_plan(
            path,
            {
                "seed": 0,
                "checkpoint_freq": 100_000,
                "env_class": "PaddleTennisEnv",
                "env_kwargs": {"contact_reward_scale": 0.25},
            },
        )
    message = str(excinfo.value)
    assert "train_config.checkpoint_freq: expected 100000" in message
    assert "config.json records nothing" in message
    assert "records no constructor kwargs" in message
    # env_kwargs pinning nothing has nothing to mismatch against.
    validate_run_config_against_plan(
        path, {"seed": 0, "env_kwargs": {}}
    )


def test_a_plan_does_not_accept_a_warm_start_from_a_snapshot(tmp_path):
    config = _plan_run_config()
    plan = {"warm_start": {"transfer_log_ent_coef": False}}
    config["initialization"]["snapshot_step"] = None
    validate_run_config_against_plan(_write_plan_config(tmp_path, config), plan)
    config["initialization"]["snapshot_step"] = 64
    path = _write_plan_config(tmp_path, config)
    with pytest.raises(RunConfigPlanMismatch, match="expected the source's best save"):
        validate_run_config_against_plan(path, plan)


def test_validate_run_config_against_plan_temperature_skip_both_ways(
    tmp_path,
):
    # The run transferred the temperature (SAC auto -> auto; the moved
    # temperature leaves ``transferred_ent_coef`` behind); the plan
    # expected the skip.
    path = _write_plan_config(
        tmp_path, _plan_run_config(transfer_log_ent_coef=True)
    )
    with pytest.raises(RunConfigPlanMismatch) as excinfo:
        validate_run_config_against_plan(
            path, {"warm_start": {"transfer_log_ent_coef": False}}
        )
    message = str(excinfo.value)
    assert "3 place(s)" in message
    assert (
        "initialization.transfer_log_ent_coef: expected False, "
        "config.json records True"
    ) in message
    assert "config.json records it transferred" in message
    assert "initialization.transferred_ent_coef: expected no moved" in message

    # And the reverse: the run skipped, the plan expected a transfer.
    # Reset membership is evidence, not a requirement -- but a recorded
    # reset must not coexist with an expected transfer.
    path = _write_plan_config(
        tmp_path, _plan_run_config(transfer_log_ent_coef=False)
    )
    with pytest.raises(RunConfigPlanMismatch) as excinfo:
        validate_run_config_against_plan(
            path, {"warm_start": {"transfer_log_ent_coef": True}}
        )
    message = str(excinfo.value)
    assert "2 place(s)" in message
    assert (
        "initialization.transfer_log_ent_coef: expected True, "
        "config.json records False"
    ) in message
    assert "config.json records it reset" in message

    # Matching expectations pass on the same records, both ways.
    validate_run_config_against_plan(
        path, {"warm_start": {"transfer_log_ent_coef": False}}
    )
    path = _write_plan_config(
        tmp_path, _plan_run_config(transfer_log_ent_coef=True)
    )
    validate_run_config_against_plan(
        path, {"warm_start": {"transfer_log_ent_coef": True}}
    )


def test_validate_run_config_against_plan_ppo_flag_is_verbatim_only(tmp_path):
    """A PPO warm start records ``transfer_log_ent_coef`` verbatim but
    files ``log_ent_coef`` in neither ``transferred`` nor ``reset`` and
    never records ``transferred_ent_coef`` (no temperature on either
    side -- the documented no-op). Agreeing flags must pass in both
    directions; disagreeing flags must fail only via the verbatim flag
    comparison."""
    for recorded_flag in (True, False):
        path = _write_plan_config(
            tmp_path,
            _plan_run_config(
                transfer_log_ent_coef=recorded_flag, algo="ppo"
            ),
        )
        validate_run_config_against_plan(
            path, {"warm_start": {"transfer_log_ent_coef": recorded_flag}}
        )
        with pytest.raises(RunConfigPlanMismatch) as excinfo:
            validate_run_config_against_plan(
                path,
                {"warm_start": {"transfer_log_ent_coef": not recorded_flag}},
            )
        message = str(excinfo.value)
        assert "1 place(s)" in message
        assert (
            f"initialization.transfer_log_ent_coef: expected "
            f"{not recorded_flag}, config.json records {recorded_flag}"
        ) in message


def test_validate_run_config_against_plan_pins_suffix_and_shas(tmp_path):
    path = _write_plan_config(tmp_path, _plan_run_config())
    with pytest.raises(RunConfigPlanMismatch) as excinfo:
        validate_run_config_against_plan(
            path,
            {
                "warm_start": {
                    "source_run_dir_suffix": "sac/20260809_211147",
                    "expected_artifact_sha256": {
                        "best_model.zip": "deadbeef",
                        "config.json": "ab" * 32,  # matches: not reported
                    },
                }
            },
        )
    message = str(excinfo.value)
    assert "2 place(s)" in message
    assert (
        "initialization.source_run_dir: expected a path ending with "
        "'sac/20260809_211147'"
    ) in message
    assert (
        "initialization.source_artifacts['best_model.zip']: expected "
        "sha256 starting 'deadbeef'"
    ) in message

    # A pinned artifact the provenance never recorded is a mismatch.
    config = _plan_run_config()
    del config["initialization"]["source_artifacts"]["best_model.zip"]
    path = _write_plan_config(tmp_path, config)
    with pytest.raises(
        RunConfigPlanMismatch, match="config.json\\s+records none"
    ):
        validate_run_config_against_plan(
            path,
            {
                "warm_start": {
                    "expected_artifact_sha256": {"best_model.zip": "838997fb"}
                }
            },
        )
    # None pins skip the digest check entirely (the WarmStartConfig
    # default), and a trailing slash on the suffix is tolerated.
    validate_run_config_against_plan(
        path,
        {
            "warm_start": {
                "source_run_dir_suffix": "sac/20260816_235141/",
                "expected_artifact_sha256": None,
            }
        },
    )


def test_validate_run_config_against_plan_suffix_matches_whole_components(
    tmp_path,
):
    """The suffix pin binds whole path components: 'sac/<leaf>' must not
    match an evil sibling like '.../evilsac/<leaf>'."""
    config = _plan_run_config()
    config["initialization"]["source_run_dir"] = (
        "/drive/PaddleTennis/evilsac/20260816_235141"
    )
    path = _write_plan_config(tmp_path, config)
    with pytest.raises(RunConfigPlanMismatch, match="expected a path ending"):
        validate_run_config_against_plan(
            path,
            {"warm_start": {"source_run_dir_suffix": "sac/20260816_235141"}},
        )
    # Exact equality matches, and a leading slash on the pin is
    # normalized away rather than demanding an absolute record.
    config = _plan_run_config()
    path = _write_plan_config(tmp_path, config)
    validate_run_config_against_plan(
        path,
        {
            "warm_start": {
                "source_run_dir_suffix": (
                    "/drive/PaddleTennis/sac/20260816_235141"
                )
            }
        },
    )
    config["initialization"]["source_run_dir"] = "sac/20260816_235141"
    path = _write_plan_config(tmp_path, config)
    validate_run_config_against_plan(
        path,
        {"warm_start": {"source_run_dir_suffix": "sac/20260816_235141"}},
    )


def test_validate_run_config_against_plan_validates_sha_pin_values(tmp_path):
    """Plan-side pins obey the WarmStartConfig rule (lowercase hex, 8 to
    64 chars): an empty pin would prefix-match every digest, and short
    or uppercase pins silently weaken the check. A bad pin is a bad
    plan -- plain ValueError, never a mismatch entry."""
    path = _write_plan_config(tmp_path, _plan_run_config())
    for bad_pin in ("", "838997f", "838997FB"):
        with pytest.raises(
            ValueError, match="lowercase\\s+hex, 8 to 64 chars"
        ) as excinfo:
            validate_run_config_against_plan(
                path,
                {
                    "warm_start": {
                        "expected_artifact_sha256": {
                            "best_model.zip": bad_pin
                        }
                    }
                },
            )
        assert type(excinfo.value) is ValueError, bad_pin
    # A valid 8-char lowercase prefix still matches the recorded digest.
    validate_run_config_against_plan(
        path,
        {
            "warm_start": {
                "expected_artifact_sha256": {"best_model.zip": "838997fb"}
            }
        },
    )


def test_validate_run_config_against_plan_rejects_bad_plans(tmp_path):
    path = _write_plan_config(tmp_path, _plan_run_config())

    def expect_bad_plan(match, config_path, expected):
        # Bad plans and malformed configs are instrument errors: plain
        # ValueError, never the RunConfigPlanMismatch subclass the
        # campaign notebook books as config drift.
        with pytest.raises(ValueError, match=match) as excinfo:
            validate_run_config_against_plan(config_path, expected)
        assert not isinstance(excinfo.value, RunConfigPlanMismatch)

    expect_bad_plan("at least one key", path, {})
    expect_bad_plan("unknown expected-plan keys", path, {"sedd": 0})
    expect_bad_plan(
        "unknown expected warm_start keys",
        path,
        {"warm_start": {"source_dir": "x"}},
    )
    expect_bad_plan(
        "must be a bool", path, {"warm_start": {"transfer_log_ent_coef": "no"}}
    )
    expect_bad_plan("env_kwargs must be a mapping", path, {"env_kwargs": [1]})
    expect_bad_plan("model_kwargs must be a mapping", path, {"model_kwargs": [1]})
    expect_bad_plan("algo must be a non-empty string", path, {"algo": ""})
    expect_bad_plan("algo must be a non-empty string", path, {"algo": None})
    expect_bad_plan(
        "mapping of\\s+artifact name",
        path,
        {"warm_start": {"expected_artifact_sha256": {"a": 1}}},
    )
    expect_bad_plan("mapping or None", path, {"warm_start": "scratch"})
    # Plan validation precedes comparison: a bad pin is a bad plan even
    # when the recorded config would also mismatch (a from-scratch run).
    scratch = _plan_run_config()
    del scratch["initialization"]
    scratch_path = tmp_path / "scratch_config.json"
    scratch_path.write_text(json.dumps(scratch))
    expect_bad_plan(
        "lowercase\\s+hex, 8 to 64 chars",
        scratch_path,
        {"warm_start": {"expected_artifact_sha256": {"best_model.zip": ""}}},
    )
    (tmp_path / "list.json").write_text("[]")
    expect_bad_plan("JSON object", tmp_path / "list.json", {"seed": 0})


def test_validate_run_config_against_plan_missing_train_config_is_not_drift(
    tmp_path,
):
    """2026-08-28 review section 3: a config.json without a train_config
    block was booked as drift against the run (every pinned key "records
    nothing"). train() always writes the block, so its absence is an
    instrument error -- plain ValueError, never RunConfigPlanMismatch."""
    for index, config in enumerate(
        (
            {"env": {"class": "PaddleTennisEnv"}},
            {"train_config": None},
            {"train_config": [0]},
        )
    ):
        path = tmp_path / f"config_{index}.json"
        path.write_text(json.dumps(config))
        for plan in ({"seed": 0}, {"env_class": "PaddleTennisEnv"}):
            with pytest.raises(ValueError, match="no train_config block") as excinfo:
                validate_run_config_against_plan(path, plan)
            assert not isinstance(excinfo.value, RunConfigPlanMismatch)


def test_validate_run_config_against_plan_validates_pin_names(tmp_path):
    """2026-08-28 review section 3: a typo'd pin name ("best_model.pkl")
    can never be recorded, so it booked drift against a healthy run.
    Names outside WarmStartConfig's allowlist are a bad plan."""
    from courtside_dynamics.notebook_utils import _PLAN_PINNABLE_ARTIFACTS
    from courtside_dynamics.training import WarmStartConfig

    path = _write_plan_config(tmp_path, _plan_run_config())
    for name in ("best_model.pkl", "best_model_meta.json"):
        with pytest.raises(ValueError, match="unknown artifacts") as excinfo:
            validate_run_config_against_plan(
                path,
                {"warm_start": {"expected_artifact_sha256": {name: "838997fb"}}},
            )
        assert not isinstance(excinfo.value, RunConfigPlanMismatch)
        # The mirrored allowlist agrees with WarmStartConfig's own.
        with pytest.raises(ValueError, match="unknown artifact"):
            WarmStartConfig(
                source_run_dir="x", expected_artifact_sha256={name: "838997fb"}
            )
    pins = {name: "0" * 8 for name in _PLAN_PINNABLE_ARTIFACTS}
    WarmStartConfig(source_run_dir="x", expected_artifact_sha256=pins)
    # Every allowed name is compared (none is skipped as unknown).
    with pytest.raises(RunConfigPlanMismatch) as excinfo:
        validate_run_config_against_plan(
            path, {"warm_start": {"expected_artifact_sha256": pins}}
        )
    for name in _PLAN_PINNABLE_ARTIFACTS:
        assert f"source_artifacts[{name!r}]" in str(excinfo.value)


# --- _load_obs_normalizer: no silent identity fallback (review §2.6) ------


def _ball_balance_env():
    from courtside_dynamics.envs import BallBalanceEnv

    return BallBalanceEnv(episode_len=8)


def _bind_replay_model(run_dir, *, normalize_obs):
    """A pre-record save binding the model and any paired snapshot."""
    model_dir = run_dir / "model"
    model_dir.mkdir(exist_ok=True)
    model = model_dir / "best_model.zip"
    with zipfile.ZipFile(model, "w") as archive:
        archive.writestr("data", json.dumps({"num_timesteps": 50}))
    (run_dir / "config.json").write_text(
        json.dumps({"train_config": {"algo": "SAC", "normalize_obs": normalize_obs}})
    )
    artifacts = {
        path.name: {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        for path in (model, model_dir / "best_vec_normalize.pkl")
        if path.is_file()
    }
    (model_dir / "best_model_meta.json").write_text(
        json.dumps({"timestep": 50, "artifacts": artifacts})
    )


def test_obs_normalizer_is_identity_only_when_none_was_expected(tmp_path):
    from courtside_dynamics.notebook_utils import (
        _load_obs_normalizer,
        verify_best_checkpoint_pair,
    )

    obs = np.arange(3, dtype=np.float32)
    with pytest.raises(FileNotFoundError, match="best_model.zip"):
        _load_obs_normalizer(str(tmp_path), _ball_balance_env)
    _bind_replay_model(tmp_path, normalize_obs=False)
    (tmp_path / "model" / "vec_normalize.pkl").write_bytes(b"unused final stats")
    assert _load_obs_normalizer(str(tmp_path), _ball_balance_env)(obs) is obs
    result = verify_best_checkpoint_pair(tmp_path)
    assert result["normalizer_path"] is None
    assert result["normalizer_sha256"] is None


def test_obs_normalizer_refuses_a_snapshot_that_fails_to_load(tmp_path):
    """A snapshot that exists but cannot load (truncated pickle, shape or
    SB3 version skew) used to become the identity with zero output --
    feeding raw observations to a policy trained on normalized ones."""
    from courtside_dynamics.notebook_utils import _load_obs_normalizer

    snapshot = tmp_path / "model" / "best_vec_normalize.pkl"
    snapshot.parent.mkdir()
    snapshot.write_bytes(b"truncated pickle")
    _bind_replay_model(tmp_path, normalize_obs=True)
    with pytest.raises(RuntimeError, match="could not load the observation"):
        _load_obs_normalizer(str(tmp_path), _ball_balance_env)


def test_obs_normalizer_refuses_unlisted_stats_and_final_fallback(tmp_path):
    from courtside_dynamics.notebook_utils import _load_obs_normalizer

    _bind_replay_model(tmp_path, normalize_obs=True)
    model_dir = tmp_path / "model"
    (model_dir / "vec_normalize.pkl").write_bytes(b"final stats")
    for adjacent in (False, True):
        if adjacent:
            (model_dir / "best_vec_normalize.pkl").write_bytes(b"unlisted stats")
        with pytest.raises(ValueError, match="does not bind best_vec_normalize.pkl"):
            _load_obs_normalizer(str(tmp_path), _ball_balance_env, allow_legacy=True)


def test_obs_normalizer_loads_a_valid_snapshot(tmp_path):
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.vec_env import VecNormalize

    from courtside_dynamics.notebook_utils import _load_obs_normalizer

    venv = VecNormalize(make_vec_env(_ball_balance_env, n_envs=1))
    venv.obs_rms.mean[:] = 5.0
    snapshot = tmp_path / "model" / "best_vec_normalize.pkl"
    snapshot.parent.mkdir()
    venv.save(str(snapshot))
    venv.close()
    _bind_replay_model(tmp_path, normalize_obs=True)
    normalize = _load_obs_normalizer(str(tmp_path), _ball_balance_env)
    obs = np.full(venv.observation_space.shape, 5.0, dtype=np.float32)
    assert np.allclose(normalize(obs), 0.0, atol=1e-3)


def test_best_model_video_refuses_after_a_render_failure_in_the_process(
    tmp_path, monkeypatch
):
    """After a MuJoCo render failure in this process, the next
    render-context attempt would abort the interpreter (and the notebook
    kernel with it), so the replay must refuse with a Python error
    before it loads anything or builds an env."""
    import mujoco

    from courtside_dynamics.callbacks import video_record
    from courtside_dynamics.notebook_utils import record_best_model_video

    monkeypatch.setattr(
        video_record, "_rendering_failure", mujoco.FatalError("no GL platform")
    )

    def env_fn():
        raise AssertionError("an env was built after a render failure")

    with pytest.raises(RuntimeError, match="already failed in this process"):
        record_best_model_video(tmp_path, env_fn)


def test_plot_eval_info_routes_any_headline_key_to_eval_headline_first(tmp_path):
    """consolidation-1 / notebook-utils-2: a recipe's headline_key always
    lands first on eval_headline regardless of _EVAL_HEADLINE_STEM_PREFIXES."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from courtside_dynamics.notebook_utils import plot_eval_info

    (tmp_path / "config.json").write_text(
        json.dumps({"train_config": {"headline_key": "custom_task_metric"}})
    )
    metrics_dir = tmp_path / "metrics"
    metrics_dir.mkdir()
    (metrics_dir / "eval_info.csv").write_text(
        "timestep,metric,value\n"
        "100,custom_task_metric_ep_mean,1.5\n"
        "100,success_rate,0.5\n"
        "100,episode_reward_mean,2.0\n"
        "100,some_other_diag,0.3\n"
    )
    figs = plot_eval_info(tmp_path, save_path=str(tmp_path / "reports"), show=False)
    try:
        assert figs is not None and len(figs) == 4
        headline_titles = [ax.get_title() for ax in figs[0].axes if ax.get_visible()]
        diag_titles = [ax.get_title() for ax in figs[3].axes if ax.get_visible()]
        assert headline_titles[0] == "custom_task_metric (headline)"
        assert "success_rate" in headline_titles
        assert all("custom_task_metric" not in t for t in diag_titles)
    finally:
        plt.close("all")


def test_paddle_campaign_metrics_counts_unsafe_physics_terminations():
    """notebook-utils-1: both nonfinite_state and unsafe_physics count as
    unsafe_terminations."""
    def trace(termination: str):
        return _trace(serving=False, hits=1, touched=[True], termination=termination)

    metrics = paddle_campaign_metrics(
        [trace("out_of_bounds"), trace("nonfinite_state"), trace("unsafe_physics")]
    )
    assert metrics["unsafe_terminations"] == 2


def test_local_leg_bookings_recovers_from_corrupt_json(tmp_path, capsys):
    """N3: truncated/corrupt local_leg_bookings.json warns and falls back
    to empty instead of wedging future bookings or adoption."""
    from courtside_dynamics.notebook_utils import (
        LOCAL_LEG_BOOKINGS_NAME,
        adopt_local_leg_bookings,
        save_local_leg_booking,
    )

    (tmp_path / LOCAL_LEG_BOOKINGS_NAME).write_text("{corrupt")
    assert adopt_local_leg_bookings({"stages": {}}, tmp_path) == []
    assert "ignoring corrupt local leg bookings" in capsys.readouterr().out

    drive_dir = tmp_path / "drive" / "leg1" / "attempt_01"
    drive_dir.mkdir(parents=True)
    save_local_leg_booking(
        tmp_path, "leg1", {"status": "unsynced", "run_dir": str(drive_dir)}
    )
    manifest = {"stages": {}}
    assert adopt_local_leg_bookings(manifest, tmp_path) == ["leg1"]
    assert manifest["stages"]["leg1"]["status"] == "unsynced"


@pytest.mark.parametrize(
    ("option", "recorded", "planned", "matches"),
    [
        ("reach_mode", {}, "bounce", True),
        ("reach_mode", {}, "approach", False),
        ("reach_mode", {"reach_mode": "approach"}, "approach", True),
        ("reach_mode", {"reach_mode": "approach"}, "bounce", False),
        ("crossing_shaping", {}, 0.0, True),
        ("crossing_shaping", {}, 0.5, False),
        ("crossing_shaping", {"crossing_shaping": 0.5}, 0.5, True),
        ("crossing_shaping", {"crossing_shaping": 0.5}, 0.0, False),
    ],
)
def test_plan_reads_an_unrecorded_option_as_its_default(
    tmp_path, option, recorded, planned, matches
):
    """The env records these options only when they are changed."""
    config = _plan_run_config()
    config["env"]["constructor_kwargs"].update(recorded)
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    plan = {"env_kwargs": {option: planned}}
    if matches:
        validate_run_config_against_plan(path, plan)
    else:
        with pytest.raises(RunConfigPlanMismatch, match=option):
            validate_run_config_against_plan(path, plan)
