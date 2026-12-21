"""Static contracts for executable repository notebooks."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

REPOSITORY_ROOT = Path(__file__).parents[1]
SB3_NOTEBOOK = REPOSITORY_ROOT / "notebooks" / "sb3_training.ipynb"
HUMANOID_NOTEBOOK = (
    REPOSITORY_ROOT / "notebooks" / "humanoid_tennis_training.ipynb"
)
CAMPAIGN_NOTEBOOK = (
    REPOSITORY_ROOT / "notebooks" / "paddle_tennis_campaign.ipynb"
)


def _source(cell: dict[str, Any]) -> str:
    source = cell.get("source", "")
    return "".join(source) if isinstance(source, list) else str(source)


#: A full commit SHA or a dated tag (``name-YYYYMMDD``) -- never a branch.
_IMMUTABLE_REF = re.compile(r"[0-9a-f]{40}|[a-z0-9][a-z0-9.-]*-20[0-9]{6}")
_PACKAGE_URL = "git+https://github.com/kuds/courtside-dynamics"


def _load_humanoid_notebook() -> dict[str, Any]:
    return json.loads(HUMANOID_NOTEBOOK.read_text())


def _load_sb3_notebook() -> dict[str, Any]:
    return json.loads(SB3_NOTEBOOK.read_text())


def test_humanoid_notebook_is_clean_and_code_cells_compile() -> None:
    notebook = _load_humanoid_notebook()
    assert notebook["nbformat"] == 4
    assert notebook["nbformat_minor"] == 5
    cells = notebook["cells"]
    cell_ids = [cell["id"] for cell in cells]
    assert len(cell_ids) == len(set(cell_ids))

    for cell in cells:
        if cell["cell_type"] != "code":
            continue
        assert cell["execution_count"] is None
        assert cell["outputs"] == []
        source = _source(cell)
        if any(
            line.lstrip().startswith(("!", "%"))
            for line in source.splitlines()
        ):
            continue
        compile(source, f"{HUMANOID_NOTEBOOK}:{cell['id']}", "exec")


def test_humanoid_notebook_bootstraps_mujoco_before_environment_imports() -> None:
    code_cells = [
        _source(cell)
        for cell in _load_humanoid_notebook()["cells"]
        if cell["cell_type"] == "code"
    ]
    setup_index = next(
        index
        for index, source in enumerate(code_cells)
        if "setup_colab(require_gpu=False)" in source
    )
    recipe_index = next(
        index
        for index, source in enumerate(code_cells)
        if "from courtside_dynamics.recipes import" in source
    )
    assert setup_index < recipe_index
    full_source = "\n".join(code_cells)
    assert 'if COLAB_GPU is False and algo_family(RESOLVED_ALGO) != "PPO":' in full_source
    assert "rendering_unavailable_reason()" in full_source


def test_humanoid_notebook_preserves_curriculum_recipe_contracts() -> None:
    notebook_source = "\n".join(
        _source(cell) for cell in _load_humanoid_notebook()["cells"]
    )
    assert "STAGES = (0, 1, 2)" in notebook_source
    assert '0: "HumanoidTennisStage0Intercept"' in notebook_source
    assert '1: "HumanoidTennisStage1AnchoredReturn"' in notebook_source
    assert '2: "HumanoidTennisStage2RandomizedReturn"' in notebook_source
    assert "AUTO_ADVANCE = True" in notebook_source
    assert 'ALGO = None' in notebook_source
    assert 'TOTAL_TIMESTEPS = None' in notebook_source
    # None-sentinel knobs: an unconditional early_stop_patience=... or
    # model_kwargs={} override would replace the recipes' calibrated
    # per-stage patience (8/12/20) and exploration bundle wholesale.
    assert "EARLY_STOP_PATIENCE = None" in notebook_source
    assert "MODEL_KWARGS = None" in notebook_source
    assert "early_stop_patience=EARLY_STOP_PATIENCE" not in notebook_source
    assert "model_kwargs=MODEL_KWARGS" not in notebook_source
    assert 'overrides["early_stop_patience"] = EARLY_STOP_PATIENCE' in notebook_source
    assert 'overrides["model_kwargs"] = MODEL_KWARGS' in notebook_source
    assert 'recipe_n_envs = recipe.extra_cfg.get("n_envs")' in notebook_source
    assert "cfg.checkpoint_freq =" not in notebook_source
    assert "cfg.video_freq =" not in notebook_source
    assert "active={reset_info['active_action_count']}/58" in notebook_source
    assert "does not demonstrate two free-standing humanoids" in notebook_source
    assert "policy parameters and matching observation-normalization" in notebook_source
    assert "fresh optimizer" in notebook_source
    assert "QUICK_TEST and AUTO_ADVANCE" in notebook_source
    assert 'RESOLVED_ALGO != "PPO"' in notebook_source


def test_humanoid_notebook_warm_starts_only_after_canonical_promotion() -> None:
    from courtside_dynamics.experiments.records import is_post_training_path

    notebook_source = "\n".join(
        _source(cell) for cell in _load_humanoid_notebook()["cells"]
    )
    assert "for stage in STAGES_TO_RUN:" in notebook_source
    # Each stage must verify the saved pair before loading it for promotion.
    verify = notebook_source.index("pair = verify_best_checkpoint_pair(stage_dir, env_class=RECIPES[STAGE_RECIPES[stage]].env_cls)")
    load = notebook_source.index("best_policy = load_run_model(best_model_path, cfg.algo")
    assert verify < load
    assert 'pair["pair_verification"] != "verified_by_best_model_meta_sha256"' in (
        notebook_source[verify:load]
    )
    assert 'best_model_path = Path(pair["model_path"])' in notebook_source
    assert 'best_normalizer_path = Path(pair["normalizer_path"])' in notebook_source
    assert "for eval_stage in range(stage + 1)" in notebook_source
    assert "evaluate_curriculum_stage(" in notebook_source
    assert "policy_artifact_path=best_model_path" in notebook_source
    assert "normalization_artifact_path=best_normalizer_path" in notebook_source
    assert "make_env_fn(STAGE_RECIPES[eval_stage])" in notebook_source
    assert "suite=" not in notebook_source
    assert "assess_curriculum_promotion(" in notebook_source
    assert "report.to_dict()" in notebook_source
    # colab-4: promotion evidence is written under reports/ (post-training
    # location) so sealed stages pass verify_run_dir.
    assert 'reports_dir = stage_dir / "reports"' in notebook_source
    assert 'reports_dir / "promotion_report.json"' in notebook_source
    assert 'reports_dir / "automatic_promotion_decision.json"' in notebook_source
    assert 'stage_dir / "promotion_report.json"' not in notebook_source
    for rel in (
        "reports/promotion_report.json",
        "reports/automatic_promotion_decision.json",
        "reports/held_out_stage_0.json",
    ):
        assert is_post_training_path(rel)
    assert "report.eligible_for_manual_promotion and not extra_failures" in notebook_source
    assert "if not automatic_eligible:" in notebook_source
    # Each advance restarts exploration at the next stage's own
    # log_std_init (PPO plan Step 9), and a package without the option
    # is refused before any stage trains.
    assert (
        "warm_start = WarmStartConfig(source_run_dir=str(stage_dir), "
        "reset_log_std=True)" in notebook_source
    )
    assert (
        'if AUTO_ADVANCE and "reset_log_std" not in '
        "WarmStartConfig.__dataclass_fields__:" in notebook_source
    )
    assert "while " not in notebook_source
    assert "one_shot_canonical_evaluation" in notebook_source
    assert "Interrupted training was saved for recovery but cannot auto-promote" in (
        notebook_source
    )


def test_humanoid_notebook_reports_optional_metrics_and_disconnects() -> None:
    notebook_source = "\n".join(
        _source(cell) for cell in _load_humanoid_notebook()["cells"]
    )
    assert "EXTRA_STAGE_CRITERIA" in notebook_source
    for metric in (
        "mean_reward",
        "mean_episode_steps",
        "mean_valid_returns",
        "mean_rally_count",
    ):
        assert metric in notebook_source
    assert "stage_success" in notebook_source
    assert "per_side_success_rate" in notebook_source
    assert "curriculum_manifest.json" in notebook_source
    assert "DISCONNECT_WHEN_DONE = True" in notebook_source
    assert "disconnect_runtime(delay_seconds=30)" in notebook_source


def test_sb3_notebook_runs_long_horizon_eval_after_training() -> None:
    notebook = _load_sb3_notebook()
    source = "\n".join(_source(cell) for cell in notebook["cells"])

    train_index = source.index("model = train(cfg)")
    long_eval_index = source.index("evaluate_best_wall_ball(")
    video_index = source.index("record_best_model_video(")
    audit_index = source.index("missing = check_run_artifacts(")
    assert train_index < long_eval_index < video_index < audit_index

    assert "RUN_LONG_HORIZON_EVAL = True" in source
    assert "LONG_HORIZON_EPISODE_LEN = 5_000" in source
    assert "LONG_HORIZON_N_EPISODES = 50" in source
    assert "LONG_HORIZON_SEED_START = 10_000" in source
    assert "WallBallVolley" in source
    assert "WallBallBaseline" in source
    assert "issubclass(RECIPES[ENV].env_cls, WallBallEnv)" in source
    assert "if is_wall_ball_recipe and RUN_LONG_HORIZON_EVAL:" in source
    assert 'if ENV == "WallBall" and RUN_LONG_HORIZON_EVAL:' not in source
    # The audit env layers the run config's [env]/[eval_env] tables so
    # an edited Drive TOML does not make the recorded-vs-audited
    # constructor-profile check raise on the default workflow.
    assert "base_env_overrides=(file_cfg.env if file_cfg else None)" in source
    assert "**(file_cfg.eval_env if file_cfg else {})," in source
    assert '"episode_len": long_episode_len,' in source
    assert "make_eval_env_fn(" in source
    assert '"return_survival_curve": long_eval["return_survival_curve"]' in source
    assert "cfg.eval_env_fn or cfg.env_fn" in source
    assert "WALL_BALL_LONG_HORIZON_ARTIFACTS" in source
    artifacts_index = source.index(
        "long_horizon_artifacts = WALL_BALL_LONG_HORIZON_ARTIFACTS"
    )
    assert artifacts_index < long_eval_index
    assert "best_model_long_horizon_eval.json" in source
    assert "best_model_long_horizon_episodes.csv" in source
    assert "cfg.env_fn =" not in source
    assert "RECIPES[ENV].env_kwargs[" not in source


def test_sb3_notebook_is_clean_and_code_cells_compile() -> None:
    notebook = _load_sb3_notebook()
    assert notebook["nbformat"] == 4
    assert notebook["nbformat_minor"] == 5
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        assert cell["execution_count"] is None
        assert cell["outputs"] == []
        source = _source(cell)
        if any(line.lstrip().startswith(("!", "%")) for line in source.splitlines()):
            continue
        compile(source, f"{SB3_NOTEBOOK}:{cell.get('id', 'unknown')}", "exec")


def test_sb3_notebook_uses_run_config_files_not_pinned_model_kwargs() -> None:
    source = "\n".join(
        _source(cell) for cell in _load_sb3_notebook()["cells"]
    )
    # The 20260717 A/B (run 025611 vs 165358) showed the old pinned
    # bundle prevents WallBall from learning at all; the notebook must
    # default to recipe/SB3 behavior and route tweaks through TOML files.
    assert "MODEL_KWARGS = None" in source
    assert 'MODEL_KWARGS = {"ent_coef": 0.02' not in source
    # CONFIG_FILE is a mode switch: "auto" resolves the recipe's TOML
    # (created from the packaged starter on first use) after the Drive
    # mount; None and explicit paths remain available.
    assert 'CONFIG_FILE = "auto"' in source
    assert 'if CONFIG_FILE == "auto":' in source
    assert "resolve_run_config_file(ENV, use_drive=USE_DRIVE)" in source
    assert "config_file=CONFIG_FILE" in source
    # Notebook variables are layered: only explicitly-set values are
    # passed, so a TOML's [train] table is not silently overridden.
    assert 'if MODEL_KWARGS is not None:' in source
    assert 'if N_ENVS is not None:' in source
    assert 'if EARLY_STOP_PATIENCE is not None:' in source
    # Recipes carry the calibrated patience; the notebook defers.
    assert "EARLY_STOP_PATIENCE = None" in source
    assert "EARLY_STOP_PATIENCE = 20" not in source
    # Overriding a recipe's default algorithm family re-applies the
    # per-family worker-count suggestion (a recipe's n_envs is
    # calibrated for its default algo's family only); see
    # test_sb3_notebook_worker_count_follows_the_algorithm_family.
    assert "in OFF_POLICY_ALGOS) != (" in source
    assert 'ALGO.upper() == "SAC"' not in source
    assert "model_kwargs=MODEL_KWARGS" not in source
    # Discovery cell: recipes and packaged starters are listable, and
    # starters are copied (never edited in site-packages).
    assert "available_run_configs" in source
    assert "copy_starter_config" in source
    assert "WallBallBootstrap" in source
    assert "cfg.run_config_file" in source


def _sb3_worker_override(algo: str, env: str) -> dict[str, Any]:
    """Run the training cell's ``n_envs`` override block for ALGO/ENV."""
    from courtside_dynamics.recipes import RECIPES
    from courtside_dynamics.training.algos import OFF_POLICY_ALGOS

    source = next(
        _source(cell)
        for cell in _load_sb3_notebook()["cells"]
        if "overrides = {}" in _source(cell)
    )
    start = source.index("overrides = {}")
    end = source.index("if EARLY_STOP_PATIENCE is not None:")
    namespace: dict[str, Any] = {
        "ALGO": algo,
        "ENV": env,
        "N_ENVS": None,
        "RECIPES": RECIPES,
        "OFF_POLICY_ALGOS": OFF_POLICY_ALGOS,
    }
    exec(compile(source[start:end], f"{SB3_NOTEBOOK}:overrides", "exec"), namespace)
    return namespace["overrides"]


def test_sb3_notebook_worker_count_follows_the_algorithm_family() -> None:
    """DemoSAC is SAC family: it keeps the SAC worker count, not PPO's 16.

    The cell used to test ``ALGO.upper() == "SAC"``, so DemoSAC on a
    PPO-default recipe got 16 workers, and on a SAC-default recipe the
    "algo differs" branch fired and handed it 16 as well.
    """
    # Same family as the recipe default: the recipe's calibrated count.
    assert _sb3_worker_override("SAC", "PaddleTennis") == {}
    assert _sb3_worker_override("DemoSAC", "PaddleTennis") == {}
    assert _sb3_worker_override("PPO", "HumanoidTennisStage0Intercept") == {}
    # Switching to a family the recipe has a block for keeps the block's
    # geometry (PPO plan Step 14): the PPO profiles size n_envs with
    # n_steps, so the table's 16 no longer overrides them (it used to
    # train BallBalance's measured 8 x 512 profile at 16 x 512).
    assert _sb3_worker_override("PPO", "PaddleTennis") == {}
    assert _sb3_worker_override("PPO", "BallBalance") == {}
    assert _sb3_worker_override("PPO", "HumanoidTennisCoopSmoke") == {}
    # A family without a block applies the section-2 table.
    assert _sb3_worker_override("SAC", "HumanoidTennisStage0Intercept") == {
        "n_envs": 8
    }
    assert _sb3_worker_override(
        "DemoSAC", "HumanoidTennisStage0Intercept"
    ) == {"n_envs": 8}


def test_sb3_notebook_worker_table_falls_back_on_a_package_without_blocks(
    monkeypatch,
) -> None:
    """On a package from before per-family blocks (no ``algo_family``,
    no ``algo_cfg``), a family switch still takes the section-2 table."""
    from courtside_dynamics.training import algos

    monkeypatch.delattr(algos, "algo_family")
    assert _sb3_worker_override("PPO", "PaddleTennis") == {"n_envs": 16}
    assert _sb3_worker_override("PPO", "BallBalance") == {"n_envs": 16}


def test_sb3_notebook_ppo_guidance_matches_the_profiles() -> None:
    """The section-2 worker table names the recipe's PPO profile, not a
    flat 16, and the health section names the summary's PPO flags."""
    source = "\n".join(_source(cell) for cell in _load_sb3_notebook()["cells"])
    assert "| PPO  | **16**" not in source
    assert "**the recipe's PPO profile**" in source
    assert "whole rollouts" in source
    assert 'vec_env = "subproc"' in source
    assert "max(2 × `target_kl`, 0.05)" in source
    assert "SAC | DemoSAC | PPO" in source


def test_sb3_notebook_replay_uses_tennis_court_style() -> None:
    source = "\n".join(
        _source(cell) for cell in _load_sb3_notebook()["cells"]
    )
    assert 'REPLAY_COURT_STYLE = "tennis"' in source
    # The replay env derives from the run's own factory (so a TOML's
    # [env]/[eval_env] overrides survive), with only the render-only
    # style applied on top -- on every court that supports styles
    # (WallBall and PaddleTennis both expose ``court_style``; envs
    # without it pass through untouched).
    assert "base_replay_env_fn = cfg.eval_env_fn or cfg.env_fn" in source
    assert 'if hasattr(env, "court_style"):' in source
    assert "env.court_style = REPLAY_COURT_STYLE" in source
    # Metrics paths must not restyle their envs.
    assert "court_style" not in source.split("REPLAY_COURT_STYLE")[0]


def test_sb3_notebook_lists_every_recipe() -> None:
    """The notebook's inline recipe menus (the ENV cell comment and the
    intro markdown) went two releases stale exactly like the README's
    list -- 0.24.0's WallBallGoalRally and 0.25.0's WallBallTrueBaseline
    appeared nowhere in the generic driver notebook. Pin every recipe
    name into the notebook source so the next recipe cannot drift."""
    from courtside_dynamics.recipes import RECIPES

    source = "\n".join(
        _source(cell) for cell in _load_sb3_notebook()["cells"]
    )
    missing = [name for name in RECIPES if name not in source]
    assert not missing, (
        f"recipes missing from the sb3 notebook's menus: {missing}"
    )


def _load_campaign_notebook() -> dict[str, Any]:
    return json.loads(CAMPAIGN_NOTEBOOK.read_text())


def test_campaign_notebook_is_clean_and_code_cells_compile() -> None:
    notebook = _load_campaign_notebook()
    assert notebook["nbformat"] == 4
    assert notebook["nbformat_minor"] == 5
    cells = notebook["cells"]
    cell_ids = [cell["id"] for cell in cells]
    assert len(cell_ids) == len(set(cell_ids))
    for cell in cells:
        if cell["cell_type"] != "code":
            continue
        assert cell["execution_count"] is None
        assert cell["outputs"] == []
        source = _source(cell)
        if any(
            line.lstrip().startswith(("!", "%"))
            for line in source.splitlines()
        ):
            continue
        compile(source, f"{CAMPAIGN_NOTEBOOK}:{cell['id']}", "exec")


def test_campaign_notebook_bootstraps_mujoco_before_environment_imports() -> None:
    code_cells = [
        _source(cell)
        for cell in _load_campaign_notebook()["cells"]
        if cell["cell_type"] == "code"
    ]
    setup_index = next(
        index
        for index, source in enumerate(code_cells)
        if "setup_colab(" in source
    )
    recipe_index = next(
        index
        for index, source in enumerate(code_cells)
        if "from courtside_dynamics.recipes import" in source
    )
    assert setup_index < recipe_index


def test_campaign_notebook_freezes_the_preregistered_plan() -> None:
    """The settings cell is the campaign's frozen protocol: every number
    ships pinned to the pre-registration
    (docs/paddle_tennis_registered_run_prereg_20260816.md §1a/§1b/§2),
    and the manifest fingerprint refuses a silent mid-campaign edit."""
    source = "\n".join(
        _source(cell) for cell in _load_campaign_notebook()["cells"]
    )
    # The LS1 gate-leg shape and both branch budgets.
    assert "GATE_TIMESTEPS = 1_000_000" in source
    assert "MAIN_TIMESTEPS_ON_PASS = 2_000_000" in source
    assert "MAIN_TIMESTEPS_ON_FALLBACK = 3_000_000" in source
    assert "N_ENVS = 4" in source
    assert "EVAL_FREQ = 25_000" in source
    assert "CHECKPOINT_FREQ = 100_000" in source
    assert "WARM_START_LEARNING_STARTS = 25_000" in source
    # The warm-start and env-override knobs ship at the
    # backward-compatible defaults: leg 1 from scratch, temperatures
    # transferred, no sha pins, recipe task exactly.
    assert "LEG1_WARM_START_RUN_DIR = None" in source
    assert "LEG1_TRANSFER_LOG_ENT_COEF = True" in source
    assert "LEG1_EXPECTED_ARTIFACT_SHA256 = None" in source
    assert "LEG2_TRANSFER_LOG_ENT_COEF = True" in source
    assert "LEG2_EXPECTED_ARTIFACT_SHA256 = None" in source
    assert "ENV_KWARGS = {}" in source
    # The algorithm knobs ship at the recipe's own algorithm with no
    # extra model kwargs: the historical plan, byte-for-byte.
    assert "ALGO = None" in source
    assert "LEG1_MODEL_KWARGS = {}" in source
    assert "LEG2_MODEL_KWARGS = {}" in source
    # The compatibility and scope decisions are stated where the knobs
    # live: pre-knob campaigns cannot resume under the grown
    # fingerprint, and the campaign template deliberately has no
    # CONFIG_FILE/TOML knob (ENV_KWARGS is its [env] table).
    assert "cannot resume under the updated notebook" in source
    assert "deliberately out of scope for the campaign template" in source
    # The gate reads the recipe's own diagnosis instrument settings.
    assert "GATE_EPISODES = 30" in source
    assert "GATE_SEED_START = 5200" in source
    # LS1 bars: LS-C and LS-K1 gate; LS-G is informational.
    assert '"LS-C"' in source
    assert '"LS-K1"' in source
    assert '"LS-G"' in source
    assert '"metric": "touched_after_bounce_rate"' in source
    assert '"metric": "k1_receiving_survival"' in source
    assert '"metric": "ready_error_mean"' in source
    # The frozen fallback lineage both pilots warm-started from.
    assert "20260809_211147" in source
    # Registered §3 bands appear as record-only readings.
    for band in ('"RK1"', '"RE1"', '"RE3"', '"RS2"'):
        assert band in source
    assert '"metric": "k2_either_survival"' in source
    # Decision knobs are validated, and QUICK_TEST cannot silently
    # auto-branch on non-evidence gate numbers.
    assert "QUICK_TEST and FORCE_BRANCH is None" in source
    assert "GATE_MIDDLE_ACTION" not in source
    assert "FORCE_BRANCH = None" in source


def test_campaign_notebook_requires_a_cuda_device() -> None:
    """Review §2.3: two LT1 launches trained on a CPU-only runtime that
    passed setup_colab's nvidia-smi check. Every leg opts into train()'s
    device assertion, and the knob stays out of the fingerprint -- an
    operational guard, not protocol -- so existing campaigns resume."""
    source = "\n".join(
        _source(cell) for cell in _load_campaign_notebook()["cells"]
    )
    assert 'REQUIRE_DEVICE = "cuda"' in source
    assert (
        'overrides = {"eval_verbose": 1, "require_device": REQUIRE_DEVICE}'
        in source
    )
    assert "require_device={cfg.require_device}" in source
    start = source.index("FINGERPRINT = {")
    fingerprint = source[start : source.index("\n}\n", start)]
    assert "REQUIRE_DEVICE" not in fingerprint
    assert "deliberately NOT\n# fingerprinted" in source


def test_campaign_notebook_admits_a_cpu_runtime_for_ppo_only() -> None:
    """The pc-gpu cell runs before ALGO is read, so it must not demand a
    GPU (a PPO campaign trains on CPU by design). It records what
    nvidia-smi found as COLAB_GPU, and the settings cell refuses the SAC
    plan's REQUIRE_DEVICE = "cuda" on a runtime without a GPU, before
    any leg setup. train()'s require_device stays the binding check."""
    cells = {
        cell.get("id"): _source(cell)
        for cell in _load_campaign_notebook()["cells"]
    }
    assert "COLAB_GPU = setup_colab(require_gpu=False)" in cells["pc-gpu"]
    with pytest.raises(RuntimeError, match="without a GPU"):
        _exec_campaign_plan(colab_gpu=False)
    # Off Colab, on a GPU runtime, or re-entered after a restart without
    # pc-gpu (train()'s require_device still checks the device then).
    for colab_gpu in (None, True, _SKIP_PC_GPU):
        assert _exec_campaign_plan(colab_gpu=colab_gpu)["REQUIRE_DEVICE"] == "cuda"
    ppo = _exec_campaign_plan(
        (
            ('ALGO = None', 'ALGO = "PPO"'),
            ('REQUIRE_DEVICE = "cuda"', "REQUIRE_DEVICE = None"),
        ),
        colab_gpu=False,
    )
    assert ppo["REQUIRE_DEVICE"] is None


@pytest.mark.parametrize(
    "algo, require_gpu", [("SAC", True), ("DemoSAC", True), ("PPO", False), ("ppo", False)]
)
def test_sb3_notebook_demands_a_gpu_for_the_sac_family_only(
    monkeypatch, algo, require_gpu
) -> None:
    """The SAC family needs a GPU runtime; PPO trains on CPU by design, so
    its Colab setup must not refuse a CPU runtime."""
    from courtside_dynamics import colab_setup

    calls: list[bool] = []
    monkeypatch.setattr(
        colab_setup, "setup_colab", lambda require_gpu=True: calls.append(require_gpu)
    )
    (cell,) = [
        _source(cell)
        for cell in _load_sb3_notebook()["cells"]
        if cell.get("id") == "_MADj-GJKjTN"
    ]
    exec(compile(cell, f"{SB3_NOTEBOOK}:colab", "exec"), {"ALGO": algo})
    assert calls == [require_gpu]


@pytest.mark.parametrize("case", ["rendering_unavailable", "recording_fails"])
def test_sb3_replay_cell_never_stops_the_notebook(monkeypatch, capsys, case) -> None:
    """9b is optional evidence. Where rendering is unavailable (a Colab CPU
    runtime has no display) or the recording raises (a codec), it says why
    and returns, so the artifact audit (9c), the Drive mirror (9d) and the
    disconnect (10) still run under Run-All."""
    from courtside_dynamics import notebook_utils
    from courtside_dynamics.callbacks import video_record

    calls: list[tuple] = []

    def failing_record(*args, **kwargs):
        calls.append(args)
        raise RuntimeError("no libx264")

    monkeypatch.setattr(notebook_utils, "record_best_model_video", failing_record)
    reason = "no display: test" if case == "rendering_unavailable" else None
    monkeypatch.setattr(video_record, "rendering_unavailable_reason", lambda: reason)
    (cell,) = [
        _source(cell)
        for cell in _load_sb3_notebook()["cells"]
        if cell.get("id") == "Xf-H9xWtKjTO"
    ]

    class _Cfg:
        eval_env_fn = None
        env_fn = staticmethod(lambda: None)

    namespace = {"cfg": _Cfg(), "LOG_DIR": "/nowhere", "ALGO": "PPO"}
    exec(compile(cell, f"{SB3_NOTEBOOK}:replay", "exec"), namespace)
    out = capsys.readouterr().out
    if case == "rendering_unavailable":
        assert calls == []
        assert "Replay video skipped: no display: test." in out
    else:
        assert len(calls) == 1
        assert "Replay video failed and was skipped" in out
        assert "no libx264" in out


def test_campaign_notebook_resumes_and_branches_via_helpers() -> None:
    source = "\n".join(
        _source(cell) for cell in _load_campaign_notebook()["cells"]
    )
    # Manifest-driven resume on a stable (non-timestamped) root, one
    # folder per algorithm family.
    assert (
        '    "PaddleTennisCampaign",\n'
        '    "ppo" if PPO_PLAN else "sac",\n'
        "    use_drive=USE_DRIVE,\n"
        "    timestamp=False,"
    ) in source
    assert "load_campaign_manifest" in source
    assert "write_campaign_manifest" in source
    assert "require_campaign_fingerprint(manifest, FINGERPRINT)" in source
    assert "next_stage_attempt_dir(CAMPAIGN_ROOT, stage_name)" in source
    # Each leg re-enters through the tested resume helper: a validated,
    # finished attempt that was never scored is re-scored, not retrained.
    assert "campaign_leg_resume_point(" in source
    assert 'if gate_resume == "train":' in source
    assert 'if main_resume == "train":' in source
    # A warm-start source must be a verified best-model/normalizer pair.
    assert (
        "pair = verify_best_checkpoint_pair(warm_start.source_run_dir)"
        in source
    )
    assert '"forced": FORCE_BRANCH is not None,' in source
    # The gate and final report use the shared scorer.
    assert "score_paddle_stage(" in source
    assert "bars=GATE_BARS" in source
    assert "bars=FINAL_REPORT_BARS" in source
    assert 'report_name="campaign_final_report.json"' in source
    # Branching goes through the tested helper, and the main leg
    # warm-starts from the decided lineage with the frozen transfer
    # flags and sha pins.
    assert "resolve_warm_start_branch(" in source
    assert "source_run_dir=str(source)," in source
    assert "transfer_log_ent_coef=LEG2_TRANSFER_LOG_ENT_COEF," in source
    # The leg-2 sha pins bind the fallback lineage only: the continue
    # branch's source is the gate leg's own best, whose digests are
    # unknowable at fingerprint time -- a pin applied there would wedge
    # every passing campaign.
    assert "expected_artifact_sha256=leg2_expected_sha256," in source
    assert "LEG2_EXPECTED_ARTIFACT_SHA256\n" in source
    assert 'if decision["branch"] == "fallback"' in source
    assert "expected_artifact_sha256=LEG2_EXPECTED_ARTIFACT_SHA256," not in (
        source
    )
    assert "applies to the fallback lineage only" in source
    # Leg 1 stays from scratch unless the settings pin a lineage (the
    # warm-started leg-1 path, e.g. an LT1-shape pilot).
    assert "if LEG1_WARM_START_RUN_DIR is not None:" in source
    assert "source_run_dir=str(LEG1_WARM_START_RUN_DIR)," in source
    assert "transfer_log_ent_coef=LEG1_TRANSFER_LOG_ENT_COEF," in source
    assert "expected_artifact_sha256=LEG1_EXPECTED_ARTIFACT_SHA256," in source
    assert "warm_start=leg1_warm_start," in source
    assert 'seed=SEED + 10_000' in source
    # The warm-started legs merge learning_starts INTO the recipe's
    # calibrated SAC bundle -- a bare {"learning_starts": ...} override
    # would silently drop use_sde / auto-entropy / train_freq.
    assert "**recipe_model_kwargs," in source
    # ...read through the builder, wherever the recipe keeps the bundle.
    assert "recipe_model_kwargs = build_train_config(" in source
    assert 'extra_cfg["model_kwargs"]' not in source
    assert '"learning_starts": WARM_START_LEARNING_STARTS,' in source
    # Interrupted legs cannot gate; the retry lands in a fresh attempt.
    assert "cannot be gated or branched" in source
    assert "del model" in source
    # No post-build config mutation (the humanoid notebook's contract).
    assert "cfg.checkpoint_freq =" not in source
    assert "cfg.video_freq =" not in source
    assert "cfg.env_fn =" not in source


def test_campaign_notebook_validates_config_and_plumbs_env_kwargs() -> None:
    """The prereg §6 gap, closed: every leg's config.json is validated
    against the frozen plan right after train() returns, the verdict is
    recorded in the manifest before any gate scoring, and a mismatch
    stops the campaign. ENV_KWARGS rides the run-config [env]-table
    route so both legs' training and evaluation envs get the same
    overrides."""
    source = "\n".join(
        _source(cell) for cell in _load_campaign_notebook()["cells"]
    )
    # The expected mapping derives from the frozen settings; QUICK_TEST
    # hands budget/cadence to the quick-test presets.
    assert (
        "def leg_expected_plan(*, seed, total_timesteps, warm_start, "
        "model_kwargs=None):"
    ) in source
    assert '"env_class": "PaddleTennisEnv",' in source
    assert '"env_kwargs": dict(ENV_KWARGS),' in source
    assert '"source_run_dir_suffix": "/".join(parts).lstrip("/"),' in source
    assert '"transfer_log_ent_coef": warm_start.transfer_log_ent_coef,' in (
        source
    )
    assert (
        '"expected_artifact_sha256": warm_start.expected_artifact_sha256,'
        in source
    )
    # Validation runs after train() and before any scoring; the verdict
    # (ok or the full error text) lands in the manifest either way.
    # Only RunConfigPlanMismatch is booked as config drift -- a missing
    # config.json, a JSONDecodeError (a ValueError subclass), or the
    # validator's own bad-plan errors propagate as instrument failures.
    assert "validate_run_config_against_plan(config_path, expected)" in source
    assert '"config_validation": validation,' in source
    assert "RunConfigPlanMismatch," in source
    assert "except RunConfigPlanMismatch as err:" in source
    assert 'validation = {"verdict": "mismatch", "error": str(err)}' in source
    # book_leg validates, then records, then writes the manifest; run_leg
    # calls it after train() returns, and the gate scores after that.
    book_leg = source[source.index("def book_leg(") : source.index("def run_leg(")]
    run_leg = source[source.index("def run_leg(") : source.index("def record_stage(")]
    # Plotting can skip incomplete evidence. Booking must still propagate
    # unexpected read and validation errors in both training paths.
    assert "except ValueError" not in book_leg
    assert "except ValueError" not in run_leg
    assert (
        book_leg.index("validate_run_config_against_plan(")
        < book_leg.index('"config_validation": validation,')
        < book_leg.index("write_campaign_manifest(CAMPAIGN_ROOT, manifest)")
    )
    assert run_leg.index("model = train(cfg)") < run_leg.index(
        "validation, run_status, _ = book_leg("
    )
    assert source.index("validation, run_status, _ = book_leg(") < source.index(
        "gate_report = score_paddle_stage("
    )
    # Legs booked on local disk only rejoin the manifest before the first
    # leg's resume point reads it (review N3; wf r1: no test held this).
    assert (
        source.index("\nadopt_local_bookings()\n")
        < source.index("gate_resume, gate_dir = campaign_leg_resume_point(")
        < source.index("main_resume, main_dir = campaign_leg_resume_point(")
    )
    assert 'if validation["verdict"] != "ok":' in source
    assert "does not match the" in source
    # record_stage merges over run_leg's record instead of dropping the
    # recorded validation verdict.
    assert 'record = dict(manifest["stages"].get(stage_name) or {})' in source
    # ENV_KWARGS goes through the supported factory route ([env]-table
    # semantics: training env + below the recipe's eval overrides), and
    # an empty dict leaves the recipe factories untouched.
    assert "if ENV_KWARGS:" in source
    assert (
        'overrides["env_fn"] = make_env_fn(RECIPE, env_overrides=ENV_KWARGS)'
        in source
    )
    assert "base_env_overrides=ENV_KWARGS" in source
    # Every new knob is fingerprinted so a resumed campaign cannot
    # silently run under different warm-start/task settings.
    for fingerprint_entry in (
        '"leg1_warm_start_run_dir": LEG1_WARM_START_RUN_DIR,',
        '"leg1_transfer_log_ent_coef": LEG1_TRANSFER_LOG_ENT_COEF,',
        '"leg1_expected_artifact_sha256": LEG1_EXPECTED_ARTIFACT_SHA256,',
        '"leg2_transfer_log_ent_coef": LEG2_TRANSFER_LOG_ENT_COEF,',
        '"leg2_expected_artifact_sha256": LEG2_EXPECTED_ARTIFACT_SHA256,',
        '"env_kwargs": ENV_KWARGS,',
    ):
        assert fingerprint_entry in source


def test_campaign_notebook_plumbs_algo_and_model_kwargs() -> None:
    """The LD1′ launch path: run-config TOMLs reject ``algo`` by design,
    so the plan-level ALGO reaches build_train_config from the notebook,
    each leg's MODEL_KWARGS merge over the bundle the leg already
    carries, and both land in the leg's frozen plan (the demo library's
    sha pin included). The new knobs join the fingerprint only when set
    so a default-plan campaign created before them still resumes."""
    source = "\n".join(
        _source(cell) for cell in _load_campaign_notebook()["cells"]
    )
    assert (
        "RESOLVED_ALGO = RECIPES[RECIPE].default_algo if ALGO is None else ALGO"
        in source
    )
    assert "algo=RESOLVED_ALGO," in source
    assert '"algo": RESOLVED_ALGO,' in source
    # Leg kwargs merge over the warm-start bundle (else the recipe's),
    # never replace it wholesale.
    assert "if model_kwargs:" in source
    assert (
        '**overrides.get("model_kwargs", recipe_model_kwargs),\n'
        "            **model_kwargs,"
    ) in source
    assert 'expected["model_kwargs"] = dict(model_kwargs)' in source
    assert 'expected["demo_library_sha256"] = model_kwargs[' in source
    assert "model_kwargs=LEG1_MODEL_KWARGS," in source
    assert "model_kwargs=LEG2_MODEL_KWARGS," in source
    assert "model_kwargs=model_kwargs," in source
    # Settings-time validation, before the manifest freezes the plan.
    assert 'validate_model_kwargs(ALGO or "SAC", _kwargs)' in source
    assert "may not set" in source
    # Conditional fingerprint entries.
    assert 'if ALGO is not None:\n    FINGERPRINT["algo"] = ALGO' in source
    assert (
        'if LEG1_MODEL_KWARGS:\n    FINGERPRINT["leg1_model_kwargs"] = '
        "LEG1_MODEL_KWARGS"
    ) in source
    assert (
        'if LEG2_MODEL_KWARGS:\n    FINGERPRINT["leg2_model_kwargs"] = '
        "LEG2_MODEL_KWARGS"
    ) in source


# The fingerprint keys every campaign created before the algorithm knobs
# recorded; a default plan must still produce exactly these.
_PRE_ALGO_FINGERPRINT_KEYS = {
    "campaign_id",
    "seed",
    "quick_test",
    "gate_timesteps",
    "main_timesteps_on_pass",
    "main_timesteps_on_fallback",
    "n_envs",
    "eval_freq",
    "checkpoint_freq",
    "warm_start_learning_starts",
    "leg1_warm_start_run_dir",
    "leg1_transfer_log_ent_coef",
    "leg1_expected_artifact_sha256",
    "leg2_transfer_log_ent_coef",
    "leg2_expected_artifact_sha256",
    "env_kwargs",
    "gate_episodes",
    "gate_seed_start",
    "gate_bars",
    "fallback_warm_start_run_dir",
}
_RULE_FINGERPRINT_KEYS = {
    "final_report_bars",
    "campaign_rule_version", "selection_rule_version", "installed_sha",
}

_DEMO_LEG_KWARGS = {
    "demo_library": "/content/drive/MyDrive/k2_demo_library.pkl",
    "demo_library_sha256": "abababab",
    "demo_fraction": 0.1,
    "demo_bc_coef": 0.0,
    "demo_bc_filter": "none",
    "demo_window": "point",
}


_SKIP_PC_GPU = object()


def _exec_campaign_plan(
    substitutions: tuple[tuple[str, str], ...] = (),
    colab_gpu: Any = None,
):
    """Execute the campaign's settings cell (with whole-line setting
    substitutions), the fingerprint block of the root cell (no Drive
    mount, no manifest), and the leg-helper cell; return the namespace.

    ``colab_gpu`` stands in for the pc-gpu cell's ``COLAB_GPU`` (``None``:
    not on Colab); ``_SKIP_PC_GPU`` leaves it undefined, as re-entering
    at the settings cell after a session restart does."""
    code_cells = [
        _source(cell)
        for cell in _load_campaign_notebook()["cells"]
        if cell["cell_type"] == "code"
    ]
    settings = next(s for s in code_cells if 'CAMPAIGN_ID = "' in s)
    root = next(s for s in code_cells if "FINGERPRINT = {" in s)
    helpers = next(s for s in code_cells if "def make_leg_config(" in s)
    for old, new in substitutions:
        # Whole assignment lines only: the knobs' own comments quote
        # their defaults too.
        old_line, new_line = f"\n{old}\n", f"\n{new}\n"
        assert settings.count(old_line) == 1, old
        settings = settings.replace(old_line, new_line)
    fingerprint = root[
        root.index("FINGERPRINT = {") : root.index("manifest = load_campaign_manifest")
    ]
    namespace: dict[str, Any] = (
        {} if colab_gpu is _SKIP_PC_GPU else {"COLAB_GPU": colab_gpu}
    )
    exec(compile(settings, f"{CAMPAIGN_NOTEBOOK}:settings", "exec"), namespace)
    exec(compile(fingerprint, f"{CAMPAIGN_NOTEBOOK}:fingerprint", "exec"), namespace)
    exec(compile(helpers, f"{CAMPAIGN_NOTEBOOK}:helpers", "exec"), namespace)
    return namespace


def test_campaign_default_plan_is_unchanged_by_the_algo_knobs(tmp_path) -> None:
    """Preserve the SAC geometry but require the new rules on resume."""
    from courtside_dynamics.notebook_utils import require_campaign_fingerprint
    from courtside_dynamics.recipes import RECIPES
    from courtside_dynamics.training import WarmStartConfig

    ns = _exec_campaign_plan()
    fingerprint = ns["FINGERPRINT"]
    assert set(fingerprint) == _PRE_ALGO_FINGERPRINT_KEYS | _RULE_FINGERPRINT_KEYS
    assert fingerprint["fallback_warm_start_run_dir"] is None
    for name in ("campaign_rule_version", "selection_rule_version"):
        old = dict(fingerprint)
        del old[name]
        with pytest.raises(ValueError, match=name):
            require_campaign_fingerprint({"fingerprint": old}, fingerprint)
    assert ns["RESOLVED_ALGO"] == "SAC"
    recipe_bundle = RECIPES["PaddleTennis"].algo_cfg["SAC"]["model_kwargs"]

    scratch = ns["make_leg_config"](
        log_dir=tmp_path / "leg1",
        seed=0,
        total_timesteps=1_000_000,
        model_kwargs=ns["LEG1_MODEL_KWARGS"],
    )
    assert scratch.algo == "SAC"
    assert scratch.model_kwargs == recipe_bundle
    warm = ns["make_leg_config"](
        log_dir=tmp_path / "leg2",
        seed=10_000,
        total_timesteps=2_000_000,
        warm_start=WarmStartConfig(source_run_dir=str(tmp_path)),
        model_kwargs=ns["LEG2_MODEL_KWARGS"],
    )
    assert warm.algo == "SAC"
    assert warm.model_kwargs == {**recipe_bundle, "learning_starts": 25_000}

    plan = ns["leg_expected_plan"](
        seed=0,
        total_timesteps=1_000_000,
        warm_start=None,
        model_kwargs=ns["LEG1_MODEL_KWARGS"],
    )
    assert plan["algo"] == "SAC"
    assert "model_kwargs" not in plan
    assert "demo_library_sha256" not in plan


def test_campaign_demosac_plan_builds_and_validates(tmp_path) -> None:
    """ALGO = "DemoSAC" plus the demo_* leg kwargs: the leg config is
    built with the DemoSAC algorithm and the kwargs merged over the
    bundle; the leg plan pins algo, the kwargs and the library digest,
    and a config.json recorded from that config passes it; the new
    settings join the fingerprint."""
    from courtside_dynamics.notebook_utils import (
        RunConfigPlanMismatch,
        validate_run_config_against_plan,
    )
    from courtside_dynamics.recipes import RECIPES
    from courtside_dynamics.training import WarmStartConfig
    from courtside_dynamics.training.artifacts import write_run_config

    ns = _exec_campaign_plan(
        (
            ("ALGO = None", 'ALGO = "DemoSAC"'),
            ("LEG1_MODEL_KWARGS = {}", f"LEG1_MODEL_KWARGS = {_DEMO_LEG_KWARGS!r}"),
        )
    )
    assert ns["RESOLVED_ALGO"] == "DemoSAC"
    assert ns["FINGERPRINT"]["algo"] == "DemoSAC"
    assert ns["FINGERPRINT"]["leg1_model_kwargs"] == _DEMO_LEG_KWARGS
    assert "leg2_model_kwargs" not in ns["FINGERPRINT"]
    recipe_bundle = RECIPES["PaddleTennis"].algo_cfg["SAC"]["model_kwargs"]

    cfg = ns["make_leg_config"](
        log_dir=tmp_path / "leg1",
        seed=0,
        total_timesteps=1_000_000,
        model_kwargs=ns["LEG1_MODEL_KWARGS"],
    )
    assert cfg.algo == "DemoSAC"
    assert cfg.name_prefix.endswith("_demosac")
    assert cfg.model_kwargs == {**recipe_bundle, **_DEMO_LEG_KWARGS}
    # A warm-started leg keeps learning_starts under the demo kwargs.
    warm = ns["make_leg_config"](
        log_dir=tmp_path / "leg1_warm",
        seed=0,
        total_timesteps=1_000_000,
        warm_start=WarmStartConfig(source_run_dir=str(tmp_path)),
        model_kwargs=ns["LEG1_MODEL_KWARGS"],
    )
    assert warm.model_kwargs == {
        **recipe_bundle,
        "learning_starts": 25_000,
        **_DEMO_LEG_KWARGS,
    }

    plan = ns["leg_expected_plan"](
        seed=0,
        total_timesteps=1_000_000,
        warm_start=None,
        model_kwargs=ns["LEG1_MODEL_KWARGS"],
    )
    assert plan["algo"] == "DemoSAC"
    assert plan["model_kwargs"] == _DEMO_LEG_KWARGS
    assert plan["demo_library_sha256"] == "abababab"

    # The run's own train_config/env blocks as train() records them,
    # plus the digest DemoSAC banks into resolved_model.
    log_dir = tmp_path / "leg1"
    log_dir.mkdir()
    config_path = write_run_config(cfg, str(log_dir))
    with open(config_path) as handle:
        recorded = json.load(handle)
    recorded["resolved_model"] = {"demo_library_sha256": "ab" * 32}
    with open(config_path, "w") as handle:
        json.dump(recorded, handle)
    validate_run_config_against_plan(config_path, plan)
    # A run that consumed a different library fails its leg's plan.
    recorded["resolved_model"] = {"demo_library_sha256": "cd" * 32}
    with open(config_path, "w") as handle:
        json.dump(recorded, handle)
    try:
        validate_run_config_against_plan(config_path, plan)
    except RunConfigPlanMismatch as err:
        assert "resolved_model.demo_library_sha256" in str(err)
    else:
        raise AssertionError("a mismatched demo library digest passed the plan")


_PPO_PLAN = (
    ("ALGO = None", 'ALGO = "PPO"'),
    ('REQUIRE_DEVICE = "cuda"', "REQUIRE_DEVICE = None"),
)


def test_campaign_ppo_plan_builds_the_profile_legs(tmp_path) -> None:
    """ALGO = "PPO" (PPO plan Step 14's notebook item): both legs build
    with the recipe's PPO profile on the PPO_* whole-rollout geometry,
    no SAC key reaches either leg (no learning_starts on the warm-started
    one), the plan and fingerprint record that geometry, and a
    config.json recorded from the leg passes the leg's plan."""
    from courtside_dynamics.notebook_utils import validate_run_config_against_plan
    from courtside_dynamics.recipes import build_train_config
    from courtside_dynamics.training import WarmStartConfig
    from courtside_dynamics.training.artifacts import write_run_config

    ns = _exec_campaign_plan(_PPO_PLAN)
    assert ns["PPO_PLAN"] is True
    assert ns["RESOLVED_ALGO"] == "PPO"
    fingerprint = ns["FINGERPRINT"]
    assert fingerprint["algo"] == "PPO"
    assert (fingerprint["n_envs"], fingerprint["eval_freq"]) == (8, 24_576)
    assert fingerprint["checkpoint_freq"] == 98_304
    profile = build_train_config(
        "PaddleTennis", algo="PPO", log_dir=str(tmp_path / "unused"), seed=0
    ).model_kwargs
    assert profile["target_kl"] == 0.02 and profile["use_sde"] is True

    sac_only = {"learning_starts", "buffer_size", "train_freq", "target_entropy"}
    for name, warm_start in (
        ("leg1", None),
        ("leg2", WarmStartConfig(source_run_dir=str(tmp_path))),
    ):
        cfg = ns["make_leg_config"](
            log_dir=tmp_path / name,
            seed=0,
            total_timesteps=1_000_000,
            warm_start=warm_start,
        )
        assert cfg.algo == "PPO"
        assert cfg.model_kwargs == profile, name
        assert not sac_only & set(cfg.model_kwargs), name
        assert (cfg.n_envs, cfg.eval_freq, cfg.checkpoint_freq) == (
            8,
            24_576,
            98_304,
        )
        assert cfg.require_device is None
    # A leg's own kwargs merge over the profile.
    tuned = ns["make_leg_config"](
        log_dir=tmp_path / "tuned",
        seed=0,
        total_timesteps=1_000_000,
        model_kwargs={"target_kl": 0.01},
    )
    assert tuned.model_kwargs == {**profile, "target_kl": 0.01}

    plan = ns["leg_expected_plan"](
        seed=0, total_timesteps=1_000_000, warm_start=None
    )
    assert plan["algo"] == "PPO"
    assert (plan["n_envs"], plan["eval_freq"], plan["checkpoint_freq"]) == (
        8,
        24_576,
        98_304,
    )
    leg1 = ns["make_leg_config"](
        log_dir=tmp_path / "leg1", seed=0, total_timesteps=1_000_000
    )
    (tmp_path / "leg1").mkdir()
    validate_run_config_against_plan(
        write_run_config(leg1, str(tmp_path / "leg1")), plan
    )


def test_campaign_ppo_plan_refuses_a_non_ppo_lineage(tmp_path) -> None:
    """A PPO campaign checks every warm-start lineage's recorded
    algorithm after Drive mounts and before the manifest exists: the
    frozen SAC fallback would otherwise be refused by train() only when
    the main leg starts, a whole gate leg later."""
    import pytest

    root = next(
        _source(cell)
        for cell in _load_campaign_notebook()["cells"]
        if cell["cell_type"] == "code" and "FINGERPRINT = {" in _source(cell)
    )
    check = root[root.index("if PPO_PLAN:") : root.index("CAMPAIGN_ROOT.mkdir")]

    def lineage(name: str, algo: str | None) -> str:
        run_dir = tmp_path / name
        run_dir.mkdir()
        if algo is not None:
            (run_dir / "config.json").write_text(
                json.dumps({"train_config": {"algo": algo}})
            )
        return str(run_dir)

    def run(fallback, leg1=None, ppo_plan=True):
        namespace = {
            "PPO_PLAN": ppo_plan,
            "LEG1_WARM_START_RUN_DIR": leg1,
            "FALLBACK_WARM_START_RUN_DIR": fallback,
        }
        exec(compile(check, f"{CAMPAIGN_NOTEBOOK}:lineages", "exec"), namespace)

    ppo_run = lineage("ppo_run", "PPO")
    sac_run = lineage("sac_run", "SAC")
    run(ppo_run, leg1=ppo_run)
    run(None)
    with pytest.raises(ValueError, match="FALLBACK_WARM_START_RUN_DIR .* records SAC"):
        run(sac_run)
    with pytest.raises(ValueError, match="LEG1_WARM_START_RUN_DIR .* records DEMOSAC"):
        run(ppo_run, leg1=lineage("demo_run", "DemoSAC"))
    with pytest.raises(ValueError, match="records nothing"):
        run(lineage("bare", None))
    # The SAC family's campaigns never read a lineage here.
    run(sac_run, ppo_plan=False)


def test_campaign_settings_refuse_misconfigured_algo_knobs() -> None:
    """Each refusal fires in the settings cell -- before Drive is
    mounted and the manifest freezes a plan that could never launch."""
    import pytest

    demo = f"LEG1_MODEL_KWARGS = {_DEMO_LEG_KWARGS!r}"
    ppo = ("ALGO = None", 'ALGO = "PPO"')
    on_cpu = ('REQUIRE_DEVICE = "cuda"', "REQUIRE_DEVICE = None")
    cases = (
        # demo_* keys need ALGO = "DemoSAC".
        ((("LEG1_MODEL_KWARGS = {}", demo),), "not accepted by SAC"),
        ((("ALGO = None", 'ALGO = "TD3"'),), "Unknown algo 'TD3'"),
        # PPO trains on CPU (its profile pins the device) ...
        ((ppo,), r"set REQUIRE_DEVICE = None"),
        # ... has no temperature to skip ...
        (
            (ppo, on_cpu, ("LEG2_TRANSFER_LOG_ENT_COEF = True", "LEG2_TRANSFER_LOG_ENT_COEF = False")),
            "no entropy temperature to skip",
        ),
        # ... refuses SAC keys in its legs ...
        (
            (ppo, on_cpu, ("LEG1_MODEL_KWARGS = {}", 'LEG1_MODEL_KWARGS = {"buffer_size": 1}')),
            "not accepted by PPO",
        ),
        # ... and a cadence that is not a whole rollout (the on-policy
        # pre-flight, run before the manifest freezes the plan).
        (
            (ppo, on_cpu, ("PPO_EVAL_FREQ = 24_576", "PPO_EVAL_FREQ = 25_000")),
            "whole",
        ),
        (
            (("LEG1_MODEL_KWARGS = {}", 'LEG1_MODEL_KWARGS = {"seed": 1}'),),
            r"may not set \['seed'\]",
        ),
        # Leg 2 always warm-starts: WARM_START_LEARNING_STARTS owns it.
        (
            (
                (
                    "LEG2_MODEL_KWARGS = {}",
                    'LEG2_MODEL_KWARGS = {"learning_starts": 1}',
                ),
            ),
            r"may not set \['learning_starts'\]",
        ),
        (
            (("LEG2_MODEL_KWARGS = {}", "LEG2_MODEL_KWARGS = None"),),
            "must be a dict",
        ),
    )
    for substitutions, match in cases:
        with pytest.raises(ValueError, match=match):
            _exec_campaign_plan(substitutions)
    # A from-scratch leg 1 may tune learning_starts (the stack default
    # is not a frozen plan value there).
    _exec_campaign_plan(
        (("LEG1_MODEL_KWARGS = {}", 'LEG1_MODEL_KWARGS = {"learning_starts": 1}'),)
    )


def test_campaign_fingerprint_freezes_both_rules_and_final_bars() -> None:
    from courtside_dynamics.notebook_utils import require_campaign_fingerprint

    created = _exec_campaign_plan()
    manifest = {"fingerprint": created["FINGERPRINT"]}
    for key in ("campaign_rule_version", "selection_rule_version", "installed_sha"):
        assert created["FINGERPRINT"][key]
        with pytest.raises(ValueError, match=key):
            require_campaign_fingerprint(manifest, {**created["FINGERPRINT"], key: "old"})

    rebarred = _exec_campaign_plan()
    rebarred["FINAL_REPORT_BARS"]["RK1"]["pass_at"] = 0.5
    with pytest.raises(ValueError, match="final_report_bars"):
        require_campaign_fingerprint(manifest, rebarred["FINGERPRINT"])


def test_campaign_warm_start_comment_states_the_policy_warmup() -> None:
    """train() samples the pretrained gSDE policy during a warm start's
    learning_starts refill (use_sde_at_warmup); the frozen knob's
    comment must not describe the old uniform-random warmup as current."""
    settings = next(
        _source(cell)
        for cell in _load_campaign_notebook()["cells"]
        if cell["cell_type"] == "code" and 'CAMPAIGN_ID = "' in _source(cell)
    )
    comment = settings[: settings.index("WARM_START_LEARNING_STARTS = 25_000")]
    comment = comment[comment.rindex("# Warm-started legs only") :]
    assert "use_sde_at_warmup=True" in comment
    assert "sample the pretrained\n# policy" in comment


def _make_finished_attempt(attempt_dir: Path, status: str) -> Path:
    """A leg attempt as train() leaves it: the protected best pair, the
    selection record binding its digests, config.json, and the summary
    -- everything score_paddle_stage checks before a policy load (the
    resume point runs the same check)."""
    import hashlib
    import zipfile

    (attempt_dir / "model").mkdir(parents=True)
    model = attempt_dir / "model" / "best_model.zip"
    with zipfile.ZipFile(model, "w") as archive:
        archive.writestr("data", json.dumps({"num_timesteps": 1}))
    (attempt_dir / "model" / "best_vec_normalize.pkl").write_bytes(b"pkl")
    digests = {
        name: {"sha256": hashlib.sha256(payload).hexdigest()}
        for name, payload in (
            ("best_model.zip", model.read_bytes()),
            ("best_vec_normalize.pkl", b"pkl"),
        )
    }
    (attempt_dir / "model" / "best_model_meta.json").write_text(
        json.dumps({"timestep": 1, "artifacts": digests})
    )
    (attempt_dir / "config.json").write_text(
        json.dumps(
            {
                "train_config": {"algo": "SAC", "normalize_obs": True},
                "env": {
                    "class": "PaddleTennisEnv",
                    "task_id": "paddle-tennis-ground/2",
                    "observation_id": "paddle-world-spin/2",
                },
                "evaluation_env": {
                    "class": "PaddleTennisEnv",
                    "task_id": "paddle-tennis-ground/2",
                    "observation_id": "paddle-world-spin/2",
                    "constructor_kwargs": {},
                }
            }
        )
    )
    (attempt_dir / "stage_summary.txt").write_text(
        f"Algorithm:      SAC\nStatus:         {status}\n"
    )
    return attempt_dir


def _run_campaign_loop(
    tmp_path: Path, gate_record: dict[str, Any], *, history: str = "MIDDLE", branch=None
):
    """Execute the campaign's loop cell against a manifest holding
    ``gate_record``, with training and scoring stubbed out; the gate
    scores MIDDLE so the default "stop" rule ends the execution."""
    from courtside_dynamics.notebook_utils import write_campaign_manifest

    ns = _exec_campaign_plan()
    loop = next(
        _source(cell)
        for cell in _load_campaign_notebook()["cells"]
        if cell["cell_type"] == "code" and "# --- Leg 1:" in _source(cell)
    )
    manifest = {
        "campaign_id": "campaign_test",
        "branch": branch,
        "status": "running",
        "fingerprint": ns["FINGERPRINT"],
        "stages": {ns["GATE_STAGE"]: gate_record},
    }
    trained: list[str] = []
    scored: list[str] = []
    fresh_dir = _make_finished_attempt(tmp_path / "fresh_attempt", "completed")

    def run_leg(stage_name, **kwargs):
        if stage_name == ns["MAIN_STAGE"]:
            assert kwargs["warm_start"].expected_artifact_sha256 == {
                "best_model.zip": "a" * 64,
                "best_vec_normalize.pkl": "b" * 64,
            }
        trained.append(stage_name)
        return str(fresh_dir)

    def score_paddle_stage(run_dir, **kwargs):
        scored.append(str(run_dir))
        return {
            "campaign": {"run_id": "run", "verdict": history, "issues": []},
            "policy": {"selected_timestep": 900_000, "sha256": "a" * 64},
            "normalization": {"sha256": "b" * 64},
            "checkpoint_reading": {"verdict": "PASS"},
        }

    ns.update(
        manifest=manifest,
        CAMPAIGN_ROOT=tmp_path,
        Path=Path,
        write_campaign_manifest=write_campaign_manifest,
        run_leg=run_leg,
        score_paddle_stage=score_paddle_stage,
    )
    exec(compile(loop, f"{CAMPAIGN_NOTEBOOK}:loop", "exec"), ns)
    return ns, manifest, trained, scored, str(fresh_dir)


def test_campaign_resume_rescores_a_trained_leg_instead_of_retraining(
    tmp_path,
) -> None:
    """2026-08-28 review section 3: a disconnect between a leg's training
    and its scoring retrained the whole leg on resume (1M-3M steps),
    because only 'complete' counted as done. A validated, finished
    'trained' attempt now re-enters at scoring; nothing retrains."""
    gate_dir = _make_finished_attempt(tmp_path / "attempt_01", "completed")
    ns, manifest, trained, scored, _ = _run_campaign_loop(
        tmp_path,
        {
            "status": "trained",
            "run_dir": str(gate_dir),
            "config_validation": {"verdict": "ok"},
        },
    )
    assert trained == []
    assert scored == [str(gate_dir)]
    record = manifest["stages"][ns["GATE_STAGE"]]
    assert record["status"] == "complete"
    assert record["run_dir"] == str(gate_dir)
    assert record["config_validation"] == {"verdict": "ok"}
    # An intermediate result requires an explicit manual decision.
    assert manifest["branch"] == {
        "branch": "stop",
        "warm_start_source": None,
        "forced": False,
    }
    assert manifest["status"] == "stopped_at_gate"


def test_campaign_never_advances_a_passing_checkpoint_with_missing_history(tmp_path):
    gate = _make_finished_attempt(tmp_path / "attempt_01", "completed")
    ns, manifest, trained, _, _ = _run_campaign_loop(
        tmp_path,
        {"status": "trained", "run_dir": str(gate), "config_validation": {"verdict": "ok"}},
        history="REVIEW",
    )
    report = manifest["stages"][ns["GATE_STAGE"]]["report"]
    assert report["checkpoint"]["verdict"] == "PASS"
    assert report["campaign"]["verdict"] == "REVIEW"
    assert manifest["branch"]["branch"] == "stop"
    assert trained == []


@pytest.mark.parametrize("history", ["PASS", "FAIL", "REVIEW"])
def test_campaign_resume_rejects_an_inconsistent_automatic_branch(tmp_path, history):
    gate = _make_finished_attempt(tmp_path / "attempt_01", "completed")
    with pytest.raises(ValueError, match="recorded branch"):
        _run_campaign_loop(
            tmp_path,
            {"status": "trained", "run_dir": str(gate), "config_validation": {"verdict": "ok"}},
            history=history,
            branch={
                "forced": False,
                "branch": "continue",
                "warm_start_source": "different-run" if history == "PASS" else str(gate),
            },
        )


def test_campaign_continues_with_the_exact_scored_pair(tmp_path):
    gate = _make_finished_attempt(tmp_path / "attempt_01", "completed")
    ns, manifest, trained, _, _ = _run_campaign_loop(
        tmp_path,
        {"status": "trained", "run_dir": str(gate), "config_validation": {"verdict": "ok"}},
        history="PASS",
    )
    assert manifest["branch"]["warm_start_source"] == str(gate)
    assert trained == [ns["MAIN_STAGE"]]


def test_campaign_resume_rechecks_the_original_evidence(tmp_path):
    gate = _make_finished_attempt(tmp_path / "attempt_01", "completed")
    with pytest.raises(ValueError, match="Gate evidence changed"):
        _run_campaign_loop(
            tmp_path,
            {
                "status": "complete",
                "run_dir": str(gate),
                "report": {"campaign": {"verdict": "PASS", "run_id": "run"}},
            },
        )


def test_campaign_resume_retrains_an_interrupted_leg(tmp_path) -> None:
    """The pre-fix notebook booked an interrupted leg 'trained' before its
    interruption check; such an attempt can never be gated, so the
    resume trains a fresh attempt instead of scoring it."""
    gate_dir = _make_finished_attempt(tmp_path / "attempt_01", "interrupted")
    ns, manifest, trained, scored, fresh_dir = _run_campaign_loop(
        tmp_path,
        {
            "status": "trained",
            "run_dir": str(gate_dir),
            "config_validation": {"verdict": "ok"},
        },
    )
    assert trained == [ns["GATE_STAGE"]]
    assert scored == [fresh_dir]
    assert manifest["stages"][ns["GATE_STAGE"]]["run_dir"] == fresh_dir


def test_every_notebook_installs_a_pinned_immutable_ref() -> None:
    """A merge to ``main`` must never change what a Colab session trains.

    Each notebook installs the package from ``REPO_REF``, which must be a
    full commit SHA or a dated tag. Every install line goes through it.
    """
    pins = set()
    for path in (
        SB3_NOTEBOOK, CAMPAIGN_NOTEBOOK, HUMANOID_NOTEBOOK, RESCORE_NOTEBOOK
    ):
        notebook = json.loads(path.read_text())
        install_cells = [
            _source(cell)
            for cell in notebook["cells"]
            if cell["cell_type"] == "code" and _PACKAGE_URL in _source(cell)
        ]
        assert len(install_cells) == 1, path.name
        source = install_cells[0]
        refs = re.findall(r'^REPO_REF = "([^"]*)"$', source, flags=re.MULTILINE)
        assert len(refs) == 1, path.name
        assert _IMMUTABLE_REF.fullmatch(refs[0]), (path.name, refs[0])
        pins.add(refs[0])
        assert "notebook_release(REPO_REF)" in source
        installs = [
            line
            for line in source.splitlines()
            if line.lstrip().startswith("!pip install") and _PACKAGE_URL in line
        ]
        assert installs, path.name
        for line in installs:
            assert line.rstrip().endswith(f'{_PACKAGE_URL}@{{REPO_REF}}"'), (
                path.name,
                line,
            )
    assert len(pins) == 1


def test_imported_release_must_match_the_notebook_pin(monkeypatch):
    from courtside_dynamics.training import artifacts

    monkeypatch.setattr(artifacts, "_git_sha", lambda: "a" * 40)
    assert artifacts.notebook_release("a" * 40)["installed_sha"] == "a" * 40
    with pytest.raises(RuntimeError, match="restart"):
        artifacts.notebook_release("b" * 40)


# -- Local-then-sync knobs (design L1) ----------------------------------------


def test_sb3_notebook_local_then_sync_is_opt_in_and_mirrors_last() -> None:
    """LOCAL_THEN_SYNC ships off, reaches train() only when set, and the
    post-training plots, video and audits are mirrored after they are
    written and before the runtime disconnects."""
    source = "\n".join(_source(cell) for cell in _load_sb3_notebook()["cells"])
    assert "\nLOCAL_THEN_SYNC = False\n" in source
    assert 'if SYNC_DIR is not None:\n    overrides["sync_dir"] = SYNC_DIR\n' in source
    audit = source.index("missing = check_run_artifacts(")
    mirror = source.index("sync_run_dir(LOG_DIR, SYNC_DIR)")
    disconnect = source.index("disconnect_runtime(delay_seconds=30)")
    assert audit < mirror < disconnect
    assert "verify_run_dir(SYNC_DIR, strict=True)" in source


def test_sb3_notebook_local_then_sync_needs_drive(tmp_path, monkeypatch) -> None:
    import pytest

    run_dir_cell = next(
        _source(cell)
        for cell in _load_sb3_notebook()["cells"]
        if "SYNC_DIR = None" in _source(cell)
    )
    monkeypatch.chdir(tmp_path)

    def run(**settings: Any) -> dict[str, Any]:
        namespace: dict[str, Any] = {
            "ENV": "BallBalance",
            "ALGO": None,
            "USE_DRIVE": False,
            "CONFIG_FILE": None,
            **settings,
        }
        exec(compile(run_dir_cell, f"{SB3_NOTEBOOK}:run_dir", "exec"), namespace)
        return namespace

    with pytest.raises(ValueError, match="set USE_DRIVE = True"):
        run(LOCAL_THEN_SYNC=True)
    off = run(LOCAL_THEN_SYNC=False)
    assert off["SYNC_DIR"] is None
    assert Path(off["LOG_DIR"]).resolve().is_relative_to(
        (tmp_path / "logs" / "BallBalance").resolve()
    )


def test_campaign_local_then_sync_is_operational_not_fingerprinted(
    tmp_path,
) -> None:
    """The campaign knob ships off, never joins the fingerprint (a
    campaign may switch it between resumes, like REQUIRE_DEVICE), needs
    Drive, and hands each leg's Drive attempt dir to train() as its
    sync_dir while the leg trains on local disk."""
    import pytest

    off = _exec_campaign_plan()
    assert off["LOCAL_THEN_SYNC"] is False
    on = _exec_campaign_plan((("LOCAL_THEN_SYNC = False", "LOCAL_THEN_SYNC = True"),))
    assert on["FINGERPRINT"] == off["FINGERPRINT"]
    with pytest.raises(ValueError, match="set USE_DRIVE = True"):
        _exec_campaign_plan(
            (
                ("LOCAL_THEN_SYNC = False", "LOCAL_THEN_SYNC = True"),
                ("USE_DRIVE = True", "USE_DRIVE = False"),
            )
        )
    leg = on["make_leg_config"](
        log_dir=tmp_path / "local" / "attempt_01",
        seed=0,
        total_timesteps=1_000_000,
        sync_dir=tmp_path / "drive" / "attempt_01",
    )
    assert leg.sync_dir == str(tmp_path / "drive" / "attempt_01")
    assert leg.log_dir == str(tmp_path / "local" / "attempt_01")
    unsynced = off["make_leg_config"](
        log_dir=tmp_path / "leg", seed=0, total_timesteps=1_000_000
    )
    assert unsynced.sync_dir is None
    helpers = next(
        _source(cell)
        for cell in _load_campaign_notebook()["cells"]
        if "def run_leg(" in _source(cell)
    )
    run_leg = helpers[helpers.index("def run_leg(") :]
    assert "log_dir = local_twin(stage_dir)" in run_leg
    assert 'return os.path.join("/content/runs", drive_relative)' in helpers
    assert "sync_dir = stage_dir" in run_leg
    assert "sync_dir=sync_dir," in run_leg
    # Everything after train() reads the Drive attempt dir; only a leg
    # whose final mirror failed is booked from its sealed local copy
    # (test_campaign_books_a_leg_whose_final_mirror_failed).
    assert (
        "book_leg(\n        stage_name, stage_dir=stage_dir, expected=expected\n    )"
        in run_leg
    )
    assert "read_dir = stage_dir if local_dir is None else local_dir" in helpers
    assert 'locate_artifact(read_dir, "config")' in helpers
    assert "stage_summary_status(read_dir)" in helpers


def test_campaign_books_a_leg_whose_final_mirror_failed(tmp_path) -> None:
    """Review 2026-11-27, N3: under LOCAL_THEN_SYNC a leg whose final
    Drive mirror failed (or was interrupted) raised out of train() before
    run_leg booked it, so a resume retrained the finished leg as
    attempt_02. run_leg now books it 'unsynced' from its sealed local
    copy, keeps retrying the mirror in-session, and books it 'trained'
    from Drive once the mirror verifies. Review wf r1: an early stop is a
    finished leg too, a local copy changed after its seal is not, and a
    local booking never joins another campaign."""
    import pytest

    from courtside_dynamics.experiments.records import (
        build_run_record,
        verify_run_dir,
        write_run_record,
        write_sync_manifest,
    )
    from courtside_dynamics.experiments.sync import FinalMirrorError
    from courtside_dynamics.notebook_utils import (
        LOCAL_LEG_BOOKINGS_NAME,
        RunConfigPlanMismatch,
        finish_leg_mirror,
        load_campaign_manifest,
        write_campaign_manifest,
    )

    drive_mount, local_root = tmp_path / "MyDrive", tmp_path / "runs"
    namespace = _exec_campaign_plan(
        (("LOCAL_THEN_SYNC = False", "LOCAL_THEN_SYNC = True"),)
    )
    helpers = next(
        _source(cell)
        for cell in _load_campaign_notebook()["cells"]
        if "def make_leg_config(" in _source(cell)
    )
    for old, new in (
        ('"/content/drive/MyDrive"', repr(str(drive_mount))),
        ('"/content/runs"', repr(str(local_root))),
    ):
        assert helpers.count(old) == 1, old
        helpers = helpers.replace(old, new)
    exec(compile(helpers, f"{CAMPAIGN_NOTEBOOK}:helpers", "exec"), namespace)
    campaign_root = drive_mount / "campaigns" / "c1"
    campaign_root.mkdir(parents=True)
    validated = []
    drifted = set()

    def validate(path, expected):
        validated.append(str(path))
        if any(f"/{stage}/" in str(path) for stage in drifted):
            raise RunConfigPlanMismatch("seed: expected 0, recorded 1")

    namespace.update(
        CAMPAIGN_ROOT=str(campaign_root),
        manifest={
            "campaign_id": "c1",
            "status": "running",
            "fingerprint": {"campaign_id": "c1", "seed": 0},
            "stages": {},
        },
        write_campaign_manifest=write_campaign_manifest,
        validate_run_config_against_plan=validate,
        print_stage_summary=lambda run_dir: None,
    )
    local_bookings = local_root / "campaigns" / "c1" / LOCAL_LEG_BOOKINGS_NAME

    def seal(log_dir, status="completed", summary=None):
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True)
        (log_dir / "config.json").write_text("{}\n")
        (log_dir / "stage_summary.txt").write_text(
            f"Status:         {summary or status}\n"
        )
        write_run_record(
            log_dir,
            build_run_record({}, run_id="r", created_at="t", status=status),
        )
        write_sync_manifest(log_dir)

    def mirror_fails(cfg):
        seal(cfg.log_dir)
        raise FinalMirrorError(
            "mirror failed", local_dir=cfg.log_dir, sync_dir=cfg.sync_dir
        )

    def leg(stage_name):
        return namespace["run_leg"](stage_name, seed=0, total_timesteps=1_000_000)

    def booked(stage_name):
        on_disk = load_campaign_manifest(campaign_root)["stages"][stage_name]
        assert on_disk == namespace["manifest"]["stages"][stage_name]
        return on_disk

    # Drive keeps refusing: booked unsynced from the local copy, and the
    # error says the resume scores the leg rather than retraining it.
    namespace["train"] = mirror_fails
    namespace["finish_leg_mirror"] = lambda local_dir, drive_dir: False
    with pytest.raises(RuntimeError, match="instead of retraining it"):
        leg("leg_a")
    record = booked("leg_a")
    drive_a = campaign_root / "leg_a" / "attempt_01"
    local_a = local_root / drive_a.relative_to(drive_mount)
    assert record == {
        "status": "unsynced",
        "run_dir": str(drive_a),
        "config_validation": {"verdict": "ok"},
        "local_dir": str(local_a),
    }
    assert validated[-1] == str(local_a / "config.json")

    # Drive recovers within the session: the leg is booked trained from
    # its now-verified Drive copy, exactly as an unfailed leg is.
    namespace["finish_leg_mirror"] = finish_leg_mirror
    drive_b = campaign_root / "leg_b" / "attempt_01"
    assert leg("leg_b") == str(drive_b)
    assert booked("leg_b") == {
        "status": "trained",
        "run_dir": str(drive_b),
        "config_validation": {"verdict": "ok"},
    }
    assert validated[-1] == str(drive_b / "config.json")
    assert verify_run_dir(drive_b, strict=True).complete

    # Stopped inside the final mirror: booked unsynced, interrupt re-raised.
    def interrupted_in_the_mirror(cfg):
        seal(cfg.log_dir)
        raise KeyboardInterrupt

    namespace["train"] = interrupted_in_the_mirror
    with pytest.raises(KeyboardInterrupt):
        leg("leg_c")
    assert booked("leg_c")["status"] == "unsynced"

    # Stopped before the run was sealed: nothing complete to book.
    def interrupted_early(cfg):
        raise KeyboardInterrupt

    namespace["train"] = interrupted_early
    with pytest.raises(KeyboardInterrupt):
        leg("leg_d")
    assert "leg_d" not in namespace["manifest"]["stages"]

    # A crashed run stopped inside its final mirror is booked as what it
    # is, so a resume retrains it instead of blocking on its mirror.
    def crashed_then_interrupted(cfg):
        seal(cfg.log_dir, status="crashed")
        raise KeyboardInterrupt

    namespace["train"] = crashed_then_interrupted
    with pytest.raises(KeyboardInterrupt):
        leg("leg_e")
    assert booked("leg_e")["status"] == "crashed"

    # A drifted leg whose mirror fails is booked config_mismatch, and the
    # error says it is retried rather than scored.
    namespace["train"] = mirror_fails
    namespace["finish_leg_mirror"] = lambda local_dir, drive_dir: False
    drifted.add("leg_f")
    with pytest.raises(RuntimeError, match="booked 'config_mismatch'"):
        leg("leg_f")
    assert booked("leg_f")["status"] == "config_mismatch"

    # An early stop is a finished leg (stage_summary "completed", the run
    # record "early_stop"), booked unsynced exactly as the Drive path
    # books it trained: scored on resume, not retrained.
    def early_stop_mirror_fails(cfg):
        seal(cfg.log_dir, status="early_stop", summary="completed")
        raise FinalMirrorError(
            "mirror failed", local_dir=cfg.log_dir, sync_dir=cfg.sync_dir
        )

    namespace["train"] = early_stop_mirror_fails
    with pytest.raises(RuntimeError, match="instead of retraining it"):
        leg("leg_h")
    assert booked("leg_h")["status"] == "unsynced"

    # A local copy changed after its seal can never be mirrored: booked
    # incomplete (retrained), not promised a score it cannot get.
    def changed_after_the_seal(cfg):
        seal(cfg.log_dir)
        (Path(cfg.log_dir) / "config.json").write_text('{"edited": true}\n')
        raise FinalMirrorError(
            "mirror failed", local_dir=cfg.log_dir, sync_dir=cfg.sync_dir
        )

    namespace["train"] = changed_after_the_seal
    with pytest.raises(RuntimeError, match="booked 'incomplete'"):
        leg("leg_i")
    assert booked("leg_i")["status"] == "incomplete"
    namespace["train"] = mirror_fails

    # Drive refuses the manifest as well as the mirror (a full Drive):
    # the booking survives on local disk, the guidance error is not
    # masked by the manifest's OSError, and the next Run-All adopts it.
    def full_drive(campaign_root, manifest):
        raise OSError(28, "No space left on device")

    namespace["write_campaign_manifest"] = full_drive
    with pytest.raises(RuntimeError, match="instead of retraining it"):
        leg("leg_g")
    on_drive = load_campaign_manifest(campaign_root)
    assert "leg_g" not in on_drive["stages"]
    assert json.loads(local_bookings.read_text())["leg_g"]["status"] == "unsynced"
    namespace["write_campaign_manifest"] = write_campaign_manifest
    namespace["manifest"] = on_drive  # pc-root reloads it on the re-run
    namespace["adopt_local_bookings"]()
    adopted = load_campaign_manifest(campaign_root)["stages"]["leg_g"]
    assert adopted["status"] == "unsynced"
    assert adopted["run_dir"] == str(campaign_root / "leg_g" / "attempt_01")
    # The booking keeps its campaign's fingerprint; the manifest does not.
    assert "campaign_fingerprint" not in adopted
    assert json.loads(local_bookings.read_text())["leg_g"]["campaign_fingerprint"] == {
        "campaign_id": "c1",
        "seed": 0,
    }

    # A booking never joins another campaign: not one booked under other
    # settings, nor one whose Drive attempt dir is gone (the campaign
    # folder deleted and re-created under the same ID).
    bookings = json.loads(local_bookings.read_text())
    bookings["leg_x"] = {**bookings["leg_g"], "campaign_fingerprint": {"seed": 1}}
    bookings["leg_y"] = {
        **bookings["leg_g"],
        "run_dir": str(campaign_root / "leg_y" / "attempt_01"),
    }
    local_bookings.write_text(json.dumps(bookings))
    namespace["adopt_local_bookings"]()
    stages = load_campaign_manifest(campaign_root)["stages"]
    assert "leg_x" not in stages and "leg_y" not in stages
    # Booking a leg from Drive drops its local booking.
    assert "leg_b" not in json.loads(local_bookings.read_text())


# -- Rescore notebook (design L3) ---------------------------------------------

RESCORE_NOTEBOOK = REPOSITORY_ROOT / "notebooks" / "rescore_runs.ipynb"
_FIXTURE_RUNS = (
    REPOSITORY_ROOT / "tests" / "fixtures" / "run_index" / "training_runs"
    / "PaddleTennis" / "sac"
)
#: The notebook's code cells in execution order, the install cell aside.
_RESCORE_CELLS = (
    "rs-settings",
    "rs-protocol",
    "rs-paths",
    "rs-index",
    "rs-pick",
    "rs-rescore",
    "rs-read",
    "rs-plot",
    "rs-verdict",
)


def _rescore_cells() -> dict[str, str]:
    notebook = json.loads(RESCORE_NOTEBOOK.read_text())
    return {
        cell["id"]: _source(cell)
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    }


def test_rescore_notebook_is_clean_and_code_cells_compile() -> None:
    notebook = json.loads(RESCORE_NOTEBOOK.read_text())
    assert notebook["nbformat"] == 4
    assert notebook["nbformat_minor"] == 5
    cells = notebook["cells"]
    cell_ids = [cell["id"] for cell in cells]
    assert len(cell_ids) == len(set(cell_ids))
    code_ids = [cell["id"] for cell in cells if cell["cell_type"] == "code"]
    assert code_ids == ["rs-install", *_RESCORE_CELLS]
    for cell in cells:
        if cell["cell_type"] != "code":
            continue
        assert cell["execution_count"] is None
        assert cell["outputs"] == []
        source = _source(cell)
        if any(
            line.lstrip().startswith(("!", "%"))
            for line in source.splitlines()
        ):
            continue
        compile(source, f"{RESCORE_NOTEBOOK}:{cell['id']}", "exec")


def test_rescore_notebook_defaults_to_v4_beside_the_runs_folder() -> None:
    """Score every matching checkpoint on CPU, outside training_runs/."""
    cells = _rescore_cells()
    settings = cells["rs-settings"]
    for line in (
        'PROTOCOL_ID = "paddle-npoint@v4"',
        "RUN_IDS = None",
        'SERIES = "checkpoints"',
        "QUICK = False",
        "ALLOW_LEGACY = False",
        "QUICK_CHECKPOINTS = 3",
        "FORCE = False",
        "USE_DRIVE = True",
    ):
        assert f"\n{line}\n" in f"\n{settings}\n", line
    paths = cells["rs-paths"]
    assert 'OUT_ROOT = PROJECT_ROOT / "rescores" / RUNS_SUBDIR' in paths
    assert "OUT_ROOT.resolve().is_relative_to(TRAINING_RUNS.resolve())" in paths
    rescore = cells["rs-rescore"]
    assert "out_dir=out_dir" in rescore and 'device="cpu"' in rescore
    assert "OUT_ROOT / 'index' / 'runs.jsonl'" in cells["rs-index"]


def _august_layout_run(source: Path, run_dir: Path) -> list[int]:
    """A run directory in the August layout holding a tiny trained run's
    policies: the n-point pilot's ``config.json``, summary and run
    config with updated task profiles (SAC, seed 0, normalized, evaluated unpaired),
    its best pair replaced by the tiny run's and rebound by sha256 in
    the meta, and the tiny run's evaluation snapshots renamed to the
    August checkpoint names (``paddle_tennis_sac_<N>_steps.zip`` with
    ``paddle_tennis_sac_vecnormalize_<N>_steps.pkl``)."""
    import shutil

    from courtside_dynamics.experiments.records import sha256_file
    from courtside_dynamics.experiments.snapshots import read_snapshot_index

    shutil.copytree(_FIXTURE_RUNS / "20260810_211754", run_dir)
    # The layout is historical. The model and its task are current.
    config = json.loads((run_dir / "config.json").read_text())
    current = json.loads((source / "config.json").read_text())
    for key in ("env", "evaluation_env"):
        config[key] = current[key]
    (run_dir / "config.json").write_text(json.dumps(config))
    for name in (
        "best_model.zip",
        "best_vec_normalize.pkl",
        "final_model.zip",
        "vec_normalize.pkl",
    ):
        shutil.copyfile(source / "model" / name, run_dir / "model" / name)
    shutil.rmtree(run_dir / "checkpoints")
    (run_dir / "checkpoints").mkdir()
    steps = []
    for entry in read_snapshot_index(source / "snapshots").entries:
        assert entry.normalizer is not None
        shutil.copyfile(
            source / "snapshots" / entry.model,
            run_dir / "checkpoints" / f"paddle_tennis_sac_{entry.timestep}_steps.zip",
        )
        shutil.copyfile(
            source / "snapshots" / entry.normalizer,
            run_dir
            / "checkpoints"
            / f"paddle_tennis_sac_vecnormalize_{entry.timestep}_steps.pkl",
        )
        steps.append(entry.timestep)
    meta_path = run_dir / "model" / "best_model_meta.json"
    meta = json.loads(meta_path.read_text())
    tiny_meta = json.loads((source / "model" / "best_model_meta.json").read_text())
    meta["timestep"] = tiny_meta["timestep"]
    meta["artifacts"] = {
        name: {"sha256": sha256_file(run_dir / "model" / name)}
        for name in ("best_model.zip", "best_vec_normalize.pkl")
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    return steps


def _tree_digest(root: Path) -> dict[str, str]:
    from courtside_dynamics.experiments.records import sha256_file

    return {
        path.relative_to(root).as_posix(): sha256_file(path)
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _exec_rescore_notebook(
    namespace: dict[str, Any],
    cells: tuple[str, ...] = _RESCORE_CELLS,
    settings: tuple[tuple[str, str], ...] = (),
) -> dict[str, Any]:
    """Run the notebook's cells in ``namespace``: Drive off, and the
    protocol cell's protocol shortened to 2 episodes of 150 steps (a
    protocol derived from the registered one, all else equal)."""
    sources = _rescore_cells()
    for cell_id in cells:
        source = sources[cell_id]
        if cell_id == "rs-settings":
            source = f"\n{source}\n".replace("\nUSE_DRIVE = True\n", "\nUSE_DRIVE = False\n")
            # This fixture explicitly exercises unsealed August checkpoints.
            source = source.replace("ALLOW_LEGACY = False", "ALLOW_LEGACY = True")
            for old, new in settings:
                assert source.count(f"\n{old}\n") == 1, old
                source = source.replace(f"\n{old}\n", f"\n{new}\n")
        if cell_id == "rs-protocol":
            line = "PROTOCOL = get_protocol(PROTOCOL_ID)\n"
            assert source.count(line) == 1
            source = source.replace(
                line,
                "PROTOCOL = get_protocol(PROTOCOL_ID).derive("
                '"paddle-npoint-short@v4", env_overrides={"episode_len": 150}, '
                "n_episodes=2)\n",
            )
        exec(compile(source, f"{RESCORE_NOTEBOOK}:{cell_id}", "exec"), namespace)
    return namespace


def torch_has_mkl() -> bool:
    import torch

    return torch.backends.mkl.is_available()


def test_rescore_notebook_scores_august_layout_runs_outside_their_folders(
    tmp_path, monkeypatch, capsys
) -> None:
    """The notebook's whole code path, locally: a runs folder holding the
    phase-3 index fixture's PaddleTennis runs (placeholder model files,
    and a stub), a run in the August layout carrying a tiny trained
    run's policies under the registered run's id, and the tiny run
    itself (a run record, snapshots). Explicitly pick the 2026-08 runs,
    score the registered one, report the placeholders as refused,
    and write nothing inside the runs folder; re-running resumes (and
    re-scores a run whose normalizer changed); QUICK and an explicit
    snapshot series score into their own folders, and a later session's
    verdicts merge into ``verdicts.json`` instead of replacing it."""
    import shutil

    import matplotlib
    import pytest

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from courtside_dynamics.experiments.harness import read_scores
    from courtside_dynamics.experiments.protocols import get_protocol
    from courtside_dynamics.training.train import train
    from tests._helpers import tiny_paddle_config

    # Trained under a run directory: its record holds a launch-unique run_id
    # prefixed by the directory name (records-1), and rs-pick resolves both
    # the unique run_id and the directory name.
    tiny = tmp_path / "trained" / "20261017_101500"
    train(tiny_paddle_config("SAC", tiny))
    tiny_id = json.loads((tiny / "run_record.json").read_text())["run_id"]
    assert tiny_id.startswith("20261017_101500-")
    runs = tmp_path / "logs" / "PaddleTennis" / "sac"
    for name in ("20260810_211754", "20260815_180815", "20260828_114038"):
        shutil.copytree(_FIXTURE_RUNS / name, runs / name)
    registered = "20260816_235141"
    steps = _august_layout_run(tiny, runs / registered)
    assert steps == [256, 512, 768, 1024]
    shutil.copytree(tiny, runs / "20261017_101500")
    before = _tree_digest(runs)
    monkeypatch.chdir(tmp_path)

    defaults = _exec_rescore_notebook({}, cells=_RESCORE_CELLS[:5])
    assert defaults["PICKED"] == [registered, tiny_id]
    ids = ["20260810_211754", "20260815_180815", registered]
    ns = _exec_rescore_notebook({}, settings=(("RUN_IDS = None", f"RUN_IDS = {ids!r}"),))
    out = capsys.readouterr().out
    protocol = ns["PROTOCOL"]
    assert protocol.fingerprint == get_protocol("paddle-npoint@v4").derive(
        "x@v1", env_overrides={"episode_len": 150}, n_episodes=2
    ).fingerprint
    assert ns["PICKED"] == ["20260810_211754", "20260815_180815", registered]
    assert list(ns["SCORED"]) == [registered]
    assert sorted(ns["REFUSED"]) == ["20260810_211754", "20260815_180815"]
    assert "sha256 differs" in ns["REFUSED"]["20260810_211754"]
    assert "has no normalizer" in ns["REFUSED"]["20260815_180815"]
    assert "REFUSED" in out
    out_root = Path("rescores/PaddleTennis/sac/paddle-npoint-short@v4")
    assert ns["OUT_ROOT"] == out_root
    scores = (
        out_root / registered / "checkpoints" / "scores" / "paddle-npoint-short@v4.jsonl"
    )
    rows = read_scores(scores)
    best_step = json.loads(
        (runs / registered / "model" / "best_model_meta.json").read_text()
    )["timestep"]
    assert [(row["artifact"], row["step"]) for row in rows] == [
        ("best", best_step),
        *(("checkpoint", step) for step in steps),
    ]
    for row in rows:
        assert row["protocol_fingerprint"] == protocol.fingerprint
        assert row["device"] == "cpu" and row["algo"] == "SAC"
        # The August seeds: unpaired runs, seed 0, block seed + 1,000,000.
        assert (row["seed_start"], row["seed_source"]) == (1_000_000, "run_seed_offset")
        assert row["confirm_metrics"] is not None
    # Nothing was written inside the runs folder.
    assert _tree_digest(runs) == before
    index = [
        json.loads(line)
        for line in (out_root / "index" / "runs.jsonl").read_text().splitlines()
    ]
    assert {row["run_id"] for row in index} == {
        "20260810_211754",
        "20260815_180815",
        "20260828_114038",
        registered,
        tiny_id,
    }
    assert (out_root / "curves_checkpoints.png").stat().st_size > 0
    verdicts = json.loads((out_root / "verdicts.json").read_text())
    assert verdicts["protocol_fingerprint"] == protocol.fingerprint
    assert verdicts["refused"] == {
        run_id: {"checkpoints": reason} for run_id, reason in ns["REFUSED"].items()
    }
    assert list(verdicts["runs"]) == [registered]
    verdict = verdicts["runs"][registered]["checkpoints"]
    assert verdict["scored"] == 4 and verdict["series"] == "checkpoints"
    # ALLOW_LEGACY allows inspection but cannot make an unbound winner.
    assert verdict["select"] is None
    assert verdict["preview_reasons"] == ["unverified checkpoint bindings"]
    preview = verdict["preview"]
    assert preview["step"] in steps
    assert preview["accepted_steps"][-1] == preview["step"]
    assert verdict["best_model"]["step"] == best_step
    assert set(preview["metrics"]) == set(protocol.selection_keys)
    assert f"{registered}: Preview only over 4 checkpoints picks step" in out
    assert verdicts["selection_rule_version"] == verdict["selection_rule_version"]
    assert verdict["selection_rule_version"] == rows[0]["selection_rule_version"]
    assert verdict["installed_sha"] == rows[0]["versions"]["installed_sha"]
    assert verdict["seed_start"] == rows[0]["seed_start"]
    assert verdict["confirm_seed_start"] == rows[0]["confirm_seed_start"]

    # A later strict session must drop the prior verdict even when it
    # reads the historical run as a sibling rather than scoring it again.
    assert verdict["bindings_verified"] is False
    strict = dict(ns, ALLOW_LEGACY=False, SCORED={}, REFUSED={})
    _exec_rescore_notebook(strict, cells=("rs-read", "rs-verdict"))
    assert registered not in strict["ALL_SCORES"]
    assert registered not in json.loads((out_root / "verdicts.json").read_text())["runs"]
    (out_root / "verdicts.json").write_text(json.dumps(verdicts))

    # Re-running resumes: the scored run is not scored again.
    written = scores.read_bytes()
    _exec_rescore_notebook(ns, cells=("rs-rescore",))
    assert f"{registered}: already scored" in capsys.readouterr().out
    assert scores.read_bytes() == written
    # ... unless a file changed: a checkpoint's normalizer (no meta binds
    # it) is enough, and the run is scored again.
    checkpoints = tmp_path / "copy" / "checkpoints"
    shutil.copytree(runs / registered / "checkpoints", checkpoints)
    normalizer = runs / registered / "checkpoints" / (
        "paddle_tennis_sac_vecnormalize_256_steps.pkl"
    )
    shutil.copyfile(
        checkpoints / "paddle_tennis_sac_vecnormalize_512_steps.pkl", normalizer
    )
    _exec_rescore_notebook(ns, cells=("rs-rescore",))
    assert f"{registered}: already scored" not in capsys.readouterr().out
    assert scores.read_bytes() != written
    shutil.copyfile(
        checkpoints / "paddle_tennis_sac_vecnormalize_256_steps.pkl", normalizer
    )
    assert _tree_digest(runs) == before
    # The rows scored for these files are back: reused again.
    scores.write_bytes(written)
    _exec_rescore_notebook(ns, cells=("rs-rescore",))
    assert f"{registered}: already scored" in capsys.readouterr().out

    # Track 0 N2: corrupt, empty, or confirm-less cache files are never
    # treated as already_scored or valid verdicts.
    scores.write_text("")
    assert not ns["already_scored"](scores, runs / registered, None)
    scores.write_text("{corrupt json\n")
    _exec_rescore_notebook(ns, cells=("rs-rescore",))
    assert f"{registered}: already scored" not in capsys.readouterr().out
    assert registered in ns["SCORED"] and registered not in ns["REFUSED"]
    assert scores.read_bytes() == written
    # A confirm-less cache under a confirming rule must also be re-scored.
    no_confirm = "".join(
        json.dumps({**row, "confirm_metrics": None}) + "\n"
        for row in read_scores(scores)
    )
    scores.write_text(no_confirm)
    _exec_rescore_notebook(ns, cells=("rs-rescore",))
    assert f"{registered}: already scored" not in capsys.readouterr().out
    assert all(row["confirm_metrics"] is not None for row in read_scores(scores))

    # A single wrong seed invalidates the series and triggers a fresh score.
    wrong_seed = read_scores(scores)
    wrong_seed[-1]["seed_start"] = 777
    scores.write_text("".join(json.dumps(row) + "\n" for row in wrong_seed))
    sibling = dict(ns, SCORED={}, REFUSED={})
    _exec_rescore_notebook(sibling, cells=("rs-read", "rs-verdict"))
    assert registered not in sibling["ALL_SCORES"]
    stale = json.loads((out_root / "verdicts.json").read_text())
    assert registered not in stale["runs"]
    assert "seed_start" in stale["refused"][registered]["checkpoints"]
    _exec_rescore_notebook(ns, cells=("rs-rescore",))
    assert f"{registered}: already scored" not in capsys.readouterr().out
    assert scores.read_bytes() == written
    _exec_rescore_notebook(ns, cells=("rs-read", "rs-verdict"))
    assert registered not in json.loads((out_root / "verdicts.json").read_text())["refused"]

    # Review 2026-11-27, N2: rows an earlier session scored before MKL was
    # pinned hold one host's kernels. They are re-scored, not reused,
    # though they cover exactly the run's files ...
    def unpinned(rows):
        return "".join(
            json.dumps(
                {
                    **row,
                    "versions": {
                        key: value
                        for key, value in row["versions"].items()
                        if key != "cpu_numerics"
                    },
                }
            )
            + "\n"
            for row in rows
        )

    scores.write_text(unpinned(read_scores(scores)))
    _exec_rescore_notebook(ns, cells=("rs-rescore",))
    assert f"{registered}: already scored" not in capsys.readouterr().out
    assert all(
        row["versions"]["cpu_numerics"]["pinned"] is True or not torch_has_mkl()
        for row in read_scores(scores)
    )
    # ... and a run left with such rows stays out of the curves and the
    # verdicts, its earlier verdict dropped, until it is picked again.
    # A verdict of another series that records no numerics (before the
    # pin, every verdict) is dropped too, not kept beside this one.
    elsewhere = out_root / "20260701_000000" / "checkpoints" / "scores"
    elsewhere.mkdir(parents=True)
    (elsewhere / scores.name).write_text(unpinned(read_scores(scores)))
    # Corrupt and 0-byte sibling caches do not crash rs-read or enter ALL_SCORES.
    corrupt_dir = out_root / "20260702_000000" / "checkpoints" / "scores"
    corrupt_dir.mkdir(parents=True)
    (corrupt_dir / scores.name).write_text("{broken")
    empty_dir = out_root / "20260703_000000" / "checkpoints" / "scores"
    empty_dir.mkdir(parents=True)
    (empty_dir / scores.name).write_text("")
    seeded = json.loads((out_root / "verdicts.json").read_text())
    assert verdict["cpu_numerics"] == ns["NUMERICS"]
    seeded["runs"]["20260701_000000"] = {"checkpoints": verdict}
    pre_pin = {key: value for key, value in verdict.items() if key != "cpu_numerics"}
    seeded["runs"][registered]["snapshots"] = {**pre_pin, "series": "snapshots"}
    (out_root / "verdicts.json").write_text(json.dumps(seeded))
    _exec_rescore_notebook(ns, cells=("rs-read", "rs-verdict"))
    for missing in ("20260701_000000", "20260702_000000", "20260703_000000"):
        assert "No unique source run" in ns["refused"][missing]["checkpoints"]
    assert "20260701_000000" not in ns["ALL_SCORES"]
    assert "20260702_000000" not in ns["ALL_SCORES"]
    assert "20260703_000000" not in ns["ALL_SCORES"]
    out = capsys.readouterr().out
    assert "No unique source run" in out
    after = json.loads((out_root / "verdicts.json").read_text())
    assert "20260701_000000" not in after["runs"]
    assert list(after["runs"][registered]) == ["checkpoints"]
    for stale_dir in ("20260701_000000", "20260702_000000", "20260703_000000"):
        shutil.rmtree(out_root / stale_dir)

    # Review wf r1 (N2): a session whose MKL is not pinned -- or a non-MKL
    # host where pinned is False -- stops before it scores, refuses or
    # drops anything, instead of wiping verdicts.json.
    from courtside_dynamics import numerics

    kept = (scores.read_bytes(), (out_root / "verdicts.json").read_bytes())
    with monkeypatch.context() as patch:
        patch.setattr(
            numerics, "cpu_numerics_problem", lambda: "torch's MKL runs its AVX2 CNR branch"
        )
        with pytest.raises(
            RuntimeError, match="nothing was scored and verdicts.json is untouched"
        ):
            _exec_rescore_notebook(ns, cells=("rs-rescore",))
    with monkeypatch.context() as patch:
        patch.setattr(numerics, "cpu_numerics_problem", lambda: None)
        patch.setattr(
            numerics,
            "cpu_numerics",
            lambda: {"blas": "other", "mkl_cbwr": None, "pinned": False},
        )
        with pytest.raises(
            RuntimeError, match="nothing was scored and verdicts.json is untouched"
        ):
            _exec_rescore_notebook(ns, cells=("rs-rescore",))
    assert (scores.read_bytes(), (out_root / "verdicts.json").read_bytes()) == kept

    # With no run to plot, an earlier session's curves are removed, not
    # left showing runs ALL_SCORES (and the verdicts) leave out.
    curves = out_root / "curves_checkpoints.png"
    png, all_scores = curves.read_bytes(), ns["ALL_SCORES"]
    ns["ALL_SCORES"] = {}
    _exec_rescore_notebook(ns, cells=("rs-plot",))
    assert not curves.exists()
    assert "removed the earlier" in capsys.readouterr().out
    curves.write_bytes(png)
    ns["ALL_SCORES"] = all_scores

    # QUICK: the best model and 3 checkpoints, first to last, elsewhere.
    quick = _exec_rescore_notebook(
        {}, settings=(("QUICK = False", "QUICK = True"),)
    )
    quick_rows = read_scores(
        Path(f"{out_root}-quick")
        / registered
        / "checkpoints"
        / "scores"
        / "paddle-npoint-short@v4.jsonl"
    )
    assert [(row["artifact"], row["step"]) for row in quick_rows] == [
        ("best", best_step),
        ("checkpoint", 256),
        ("checkpoint", 768),
        ("checkpoint", 1024),
    ]
    assert quick["OUT_ROOT"] == Path(f"{out_root}-quick")
    assert quick["VERDICTS"][registered]["select"] is None
    assert "quick sample" in quick["VERDICTS"][registered]["preview_reasons"]
    assert quick["VERDICTS"][registered]["preview"]["step"] in (256, 768, 1024)
    capsys.readouterr()

    # An explicit run list: the tiny run's own snapshots (a run record).
    # Passing its directory name resolves to its launch-unique run_id.
    explicit = _exec_rescore_notebook(
        {},
        settings=(
            ("RUN_IDS = None", 'RUN_IDS = ["20261017_101500"]'),
            ('SERIES = "checkpoints"', 'SERIES = "snapshots"'),
        ),
    )
    assert list(explicit["SCORED"]) == [tiny_id]
    snapshot_rows = read_scores(explicit["SCORED"][tiny_id])
    assert [row["artifact"] for row in snapshot_rows] == ["best", *["snapshot"] * 4]
    assert _tree_digest(runs) == before
    # The snapshot session kept the checkpoint session's scores, curves,
    # verdicts and refusals, and added its own beside them.
    assert scores.is_file()
    assert (out_root / "curves_checkpoints.png").is_file()
    assert (out_root / "curves_snapshots.png").stat().st_size > 0
    merged = json.loads((out_root / "verdicts.json").read_text())
    assert merged["runs"][registered] == verdicts["runs"][registered]
    for run_id, reasons in verdicts["refused"].items():
        assert merged["refused"][run_id] == reasons
    snapshots = merged["runs"][tiny_id]["snapshots"]
    assert snapshots["scored"] == 4
    assert snapshots["bindings_verified"] is True
    assert snapshots["preview_reasons"] == []
    assert snapshots["select"]["step"] in steps and snapshots["preview"] is None

    # The other series belongs to a real indexed run. A missing confirmation,
    # foreign protocol, missing plot input or corrupt row must remove its prior
    # verdict without affecting the verified snapshot decision.
    for field, value in (
        ("confirm_metrics", None),
        ("protocol_fingerprint", get_protocol("paddle-shaped@v4").fingerprint),
        ("seed_start", 777),
        ("metrics", {key: 0.0 for key in protocol.selection_keys}),
    ):
        bad_rows = read_scores(scores)
        bad_rows[-1][field] = value
        scores.write_text("".join(json.dumps(row) + "\n" for row in bad_rows))
        # Start from the same prior report to test each independent defect.
        (out_root / "verdicts.json").write_text(json.dumps(merged))
        _exec_rescore_notebook(explicit, cells=("rs-read", "rs-verdict"))
        checked = json.loads((out_root / "verdicts.json").read_text())
        assert registered not in checked["runs"]
        assert checked["refused"][registered]["checkpoints"]
        assert checked["runs"][tiny_id]["snapshots"] == snapshots
        scores.write_bytes(written)

    # Repair a refused series by picking it, without losing its sibling.
    _exec_rescore_notebook(ns, cells=("rs-rescore", "rs-read", "rs-verdict"))
    repaired = json.loads((out_root / "verdicts.json").read_text())
    assert registered not in repaired["refused"]
    assert repaired["runs"][registered]["checkpoints"] == verdict
    assert repaired["runs"][tiny_id]["snapshots"] == snapshots

    # A run refused later (a snapshot replaced) loses its verdict for the
    # series, and a later session that does not pick it never revives it
    # from its now stale score file.
    snapshot = runs / "20261017_101500" / "snapshots" / "snapshot_512_steps.zip"
    original = snapshot.read_bytes()
    snapshot.write_bytes(b"replaced")
    snapshots_only = (('SERIES = "checkpoints"', 'SERIES = "snapshots"'),)
    refused = _exec_rescore_notebook(
        {},
        settings=(("RUN_IDS = None", 'RUN_IDS = ["20261017_101500"]'), *snapshots_only),
    )
    assert list(refused["REFUSED"]) == [tiny_id]
    later = _exec_rescore_notebook(
        {},
        settings=(("RUN_IDS = None", f'RUN_IDS = ["{registered}"]'), *snapshots_only),
    )
    assert tiny_id not in later["ALL_SCORES"]
    merged = json.loads((out_root / "verdicts.json").read_text())
    assert "snapshots" in merged["refused"][tiny_id]
    assert "snapshots" not in merged["runs"].get(tiny_id, {})
    assert merged["runs"][registered]["checkpoints"] == verdict
    snapshot.write_bytes(original)
    assert _tree_digest(runs) == before
    capsys.readouterr()
    plt.close("all")

    # Phase-4 verifier r2: an unreadable snapshot index (QUICK reads the
    # series' steps before scoring) refuses that run, not the cell, so
    # the run after it is still scored.
    index_path = runs / "20261017_101500" / "snapshots" / "index.json"
    index_bytes = index_path.read_bytes()
    index_path.write_text("{not json")
    quick_snapshots = _exec_rescore_notebook(
        {},
        settings=(
            ("RUN_IDS = None", f'RUN_IDS = ["20261017_101500", "{registered}"]'),
            ('SERIES = "checkpoints"', 'SERIES = "snapshots"'),
            ("QUICK = False", "QUICK = True"),
        ),
    )
    assert list(quick_snapshots["REFUSED"]) == [tiny_id]
    assert "snapshots/index.json is unreadable" in (
        quick_snapshots["REFUSED"][tiny_id]
    )
    # The August-layout run has no snapshots: its best model alone.
    assert list(quick_snapshots["SCORED"]) == [registered]
    assert quick_snapshots["VERDICTS"][registered]["gaps"] == []
    index_path.write_bytes(index_bytes)
    assert _tree_digest(runs) == before
    capsys.readouterr()

    # An unknown protocol is a session error. A missing run is local.
    with pytest.raises(ValueError, match="bump REPO_REF"):
        _exec_rescore_notebook(
            {},
            cells=("rs-settings", "rs-protocol"),
            settings=(
                ('PROTOCOL_ID = "paddle-npoint@v4"', 'PROTOCOL_ID = "paddle-npoint@v9"'),
            ),
        )
    shutil.rmtree(runs / registered)
    partial = _exec_rescore_notebook({}, cells=_RESCORE_CELLS[:5])
    assert registered not in partial["PICKED"]
    assert partial["PICKED"] == [tiny_id]
    assert "incompatible or missing task versions" in capsys.readouterr().out
    explicit_partial = _exec_rescore_notebook(
        {}, cells=_RESCORE_CELLS[:5],
        settings=(("RUN_IDS = None", f'RUN_IDS = ["{registered}", "{tiny_id}"]'),),
    )
    assert explicit_partial["PICKED"] == [tiny_id]


def test_sb3_training_catches_final_mirror_error_so_run_all_finishes(
    tmp_path, monkeypatch, capsys
) -> None:
    """N3: catching FinalMirrorError in sb3_training's train cell lets
    plots, the closing sync_run_dir pass, and disconnect_runtime still
    run instead of aborting and burning GPU quota."""
    from courtside_dynamics import training
    from courtside_dynamics.experiments.sync import FinalMirrorError

    train_cell = next(
        _source(cell)
        for cell in _load_sb3_notebook()["cells"]
        if cell.get("id") == "9X3hZUkYKjTO"
    )

    def failing_train(cfg):
        raise FinalMirrorError(
            "Drive full", local_dir=tmp_path / "local", sync_dir=tmp_path / "drive"
        )

    monkeypatch.setattr(training, "train", failing_train)
    ns = {"cfg": object()}
    exec(compile(train_cell, "sb3_training:9X3hZUkYKjTO", "exec"), ns)
    assert ns["model"] is None
    out = capsys.readouterr().out
    assert "sealed locally" in out
    assert "closing sync_run_dir" in out


def test_campaign_notebook_booking_retry_and_plots_edge_cases(
    tmp_path, capsys
) -> None:
    """N3 campaign edge cases: book_leg does not book crashed/missing
    Drive runs as 'trained'; run_leg skips finish_leg_mirror retry loops
    when book_leg did not book 'unsynced'; pc-plots skips unsynced or
    report-less stages without KeyError; record_stage clears local_dir."""
    import os

    import pytest

    from courtside_dynamics.experiments.records import (
        build_run_record,
        write_run_record,
        write_sync_manifest,
    )
    from courtside_dynamics.experiments.sync import FinalMirrorError
    from courtside_dynamics.notebook_utils import (
        LOCAL_LEG_BOOKINGS_NAME,
        load_campaign_manifest,
        write_campaign_manifest,
    )

    drive_mount, local_root = tmp_path / "MyDrive", tmp_path / "runs"
    ns = _exec_campaign_plan(
        (("LOCAL_THEN_SYNC = False", "LOCAL_THEN_SYNC = True"),)
    )
    cells = {
        cell.get("id"): _source(cell) for cell in _load_campaign_notebook()["cells"]
    }
    helpers = cells["pc-helpers"]
    for old, new in (
        ('"/content/drive/MyDrive"', repr(str(drive_mount))),
        ('"/content/runs"', repr(str(local_root))),
    ):
        helpers = helpers.replace(old, new)
    exec(compile(helpers, f"{CAMPAIGN_NOTEBOOK}:pc-helpers", "exec"), ns)
    campaign_root = drive_mount / "campaigns" / "c2"
    campaign_root.mkdir(parents=True)
    ns.update(
        CAMPAIGN_ROOT=str(campaign_root),
        manifest={
            "campaign_id": "c2",
            "status": "running",
            "fingerprint": {"campaign_id": "c2", "seed": 0},
            "stages": {},
        },
        write_campaign_manifest=write_campaign_manifest,
        validate_run_config_against_plan=lambda path, expected: None,
        print_stage_summary=lambda run_dir: None,
    )

    # 1. book_leg(..., local_dir=None) on a crashed Drive leg books "crashed",
    # not "trained".
    crashed_dir = campaign_root / "leg_crash" / "attempt_01"
    crashed_dir.mkdir(parents=True)
    (crashed_dir / "config.json").write_text("{}\n")
    (crashed_dir / "stage_summary.txt").write_text("Status:         crashed\n")
    _, _, leg_status = ns["book_leg"](
        "leg_crash", stage_dir=str(crashed_dir), expected={}
    )
    assert leg_status == "crashed"

    # 2. run_leg skips finish_leg_mirror when FinalMirrorError follows an
    # interrupted run (no 7.5-min retry loop for an interrupted leg).
    retries = {"n": 0}

    def interrupted_mirror_fail(cfg):
        d = Path(cfg.log_dir)
        d.mkdir(parents=True)
        (d / "config.json").write_text("{}\n")
        (d / "stage_summary.txt").write_text("Status:         interrupted\n")
        write_run_record(
            d, build_run_record({}, run_id="r", created_at="t", status="interrupted")
        )
        write_sync_manifest(d)
        raise FinalMirrorError("mirror failed", local_dir=d, sync_dir=cfg.sync_dir)

    def should_not_retry(local_dir, drive_dir):
        retries["n"] += 1
        return False

    ns["train"] = interrupted_mirror_fail
    ns["finish_leg_mirror"] = should_not_retry
    with pytest.raises(RuntimeError, match="booked 'interrupted'"):
        ns["run_leg"]("leg_int", seed=0, total_timesteps=1_000_000)
    assert retries["n"] == 0

    # 3. record_stage drops local_dir and clears any stale local booking.
    local_bookings = local_root / "campaigns" / "c2" / LOCAL_LEG_BOOKINGS_NAME
    ns["manifest"]["stages"]["leg_done"] = {
        "status": "unsynced",
        "run_dir": str(crashed_dir),
        "local_dir": str(local_root / "x"),
    }
    ns["save_local_leg_booking"](
        local_root / "campaigns" / "c2",
        "leg_done",
        ns["manifest"]["stages"]["leg_done"],
    )
    recorded = ns["record_stage"](
        "leg_done",
        run_dir=str(crashed_dir),
        report={
            "campaign": {"verdict": "REVIEW", "issues": ["missing history"]},
            "policy": {"selected_timestep": 25_000, "sha256": "a" * 64},
            "normalization": {"sha256": "b" * 64},
            "checkpoint_reading": {"verdict": "PASS"},
        },
    )
    assert recorded["report"]["campaign"]["verdict"] == "REVIEW"
    assert recorded["report"]["checkpoint"] == {
        "step": 25_000, "sha256": "a" * 64, "normalizer_sha256": "b" * 64,
        "verdict": "PASS",
    }
    assert "local_dir" not in recorded
    assert "leg_done" not in json.loads(local_bookings.read_text())

    # 4. pc-plots handles unsynced and report-less stages without KeyError.
    plots_ns = {
        "os": os,
        "manifest": {
            "stages": {
                "leg_unsynced": {
                    "status": "unsynced",
                    "run_dir": str(campaign_root / "absent"),
                },
                "leg_no_report": {
                    "status": "trained",
                    "run_dir": str(campaign_root / "also_absent"),
                },
            }
        },
    }
    exec(compile(cells["pc-plots"], f"{CAMPAIGN_NOTEBOOK}:pc-plots", "exec"), plots_ns)
    out = capsys.readouterr().out
    assert "skipping plots" in out
    assert load_campaign_manifest(campaign_root)["stages"]["leg_done"]["status"] == "complete"


def test_sb3_notebook_defaults_to_day0_ppo_reference_and_guards_sac_device(
    tmp_path, monkeypatch, capsys
) -> None:
    """sb3_training ships ready for the pre-registered Day-0 PPO reference
    on PaddleTennis (with gamma=0.99 control one line away), logs host vCPU
    + cpu_numerics, and automatically sets require_device='cuda' for SAC
    while keeping require_device=None for PPO."""
    monkeypatch.chdir(tmp_path)
    cells = {
        cell.get("id"): _source(cell) for cell in _load_sb3_notebook()["cells"]
    }

    def run_setup(replacements: tuple[tuple[str, str], ...] = ()) -> dict[str, Any]:
        settings_src = cells["Ivfl_PYpKjTN"].replace(
            "USE_DRIVE = True", "USE_DRIVE = False"
        )
        for old, new in replacements:
            assert old in settings_src, old
            settings_src = settings_src.replace(old, new, 1)
        ns: dict[str, Any] = {}
        exec(compile(settings_src, f"{SB3_NOTEBOOK}:settings", "exec"), ns)
        exec(compile(cells["R28oDRX0KjTN"], f"{SB3_NOTEBOOK}:paths", "exec"), ns)
        exec(compile(cells["mPzfRKcaKjTO"], f"{SB3_NOTEBOOK}:build", "exec"), ns)
        return ns

    # Default Run-All: pre-registered Day-0 PPO reference (gamma=0.995).
    default_ns = run_setup()
    cfg = default_ns["cfg"]
    out = capsys.readouterr().out
    assert default_ns["ENV"] == "PaddleTennis"
    assert default_ns["ALGO"] == "PPO"
    assert default_ns["EXPERIMENT_CONFIG"] == "paddle_tennis_ppo_reference"
    assert cfg.total_timesteps == 10_000_000
    assert cfg.n_envs == 8
    assert cfg.vec_env == "subproc"
    assert cfg.eval_n_envs == 8
    assert cfg.eval_freq == 245_760
    assert cfg.checkpoint_freq == 491_520
    assert cfg.early_stop_patience is None
    assert cfg.early_stop_degenerate_evals == 0
    assert cfg.record_video is False
    assert cfg.require_device is None
    assert cfg.model_kwargs["gamma"] == 0.995
    assert "host:" in out and "cpu_numerics=" in out

    # One-line switch to the gamma=0.99 control arm.
    ctrl_ns = run_setup(
        (
            (
                'EXPERIMENT_CONFIG = "paddle_tennis_ppo_reference"',
                'EXPERIMENT_CONFIG = "paddle_tennis_ppo_gamma099"',
            ),
        )
    )
    assert ctrl_ns["cfg"].model_kwargs["gamma"] == 0.99
    assert ctrl_ns["cfg"].require_device is None

    # Generic SAC run with EXPERIMENT_CONFIG = None enforces CUDA automatically.
    sac_ns = run_setup(
        (
            ('ALGO = "PPO"', 'ALGO = "SAC"'),
            (
                'EXPERIMENT_CONFIG = "paddle_tennis_ppo_reference"',
                "EXPERIMENT_CONFIG = None",
            ),
            ('CONFIG_FILE = "auto"', "CONFIG_FILE = None"),
        )
    )
    assert sac_ns["cfg"].algo == "SAC"
    assert sac_ns["cfg"].require_device == "cuda"

