"""Tests for TOML run-configuration files (docs/run_config_file_spec.md)."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

import courtside_dynamics
from courtside_dynamics.recipes import RECIPES, build_train_config
from courtside_dynamics.run_config import load_run_config


def _write(tmp_path, text, name="run.toml"):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


class TestLoader:
    def test_parses_tables_sentinels_and_provenance(self, tmp_path):
        text = (
            "[train]\n"
            'normalize_reward = "none"\n'
            "early_stop_patience = 20\n"
            "[train.model_kwargs]\n"
            'ent_coef = "auto_0.05"\n'
            "[train.phase_labels]\n"
            '0 = "await_bounce"\n'
            "[env]\n"
            "serve_vy_max = 1.4\n"
            'early_touch_penalty = "NONE"\n'
            "[eval_env]\n"
            "episode_len = 5000\n"
        )
        path = _write(tmp_path, text)
        config = load_run_config(path)
        assert config.train["normalize_reward"] is None
        assert config.train["early_stop_patience"] == 20
        assert config.train["model_kwargs"] == {"ent_coef": "auto_0.05"}
        # TOML keys are strings; the env's phase ids are ints.
        assert config.train["phase_labels"] == {0: "await_bounce"}
        assert config.env == {
            "serve_vy_max": 1.4,
            "early_touch_penalty": None,
        }
        assert config.eval_env == {"episode_len": 5000}
        assert config.text == text
        assert len(config.sha256) == 64
        assert config.raw["train"]["normalize_reward"] == "none"

    def test_unknown_table_is_rejected(self, tmp_path):
        path = _write(tmp_path, "[model]\nent_coef = 0.2\n")
        with pytest.raises(ValueError, match=r"unknown table.*model"):
            load_run_config(path)

    def test_unknown_train_key_suggests_the_real_field(self, tmp_path):
        path = _write(tmp_path, "[train]\nearly_stop_patence = 20\n")
        with pytest.raises(
            ValueError, match=r"early_stop_patence.*early_stop_patience"
        ):
            load_run_config(path)

    def test_code_only_train_keys_are_rejected(self, tmp_path):
        for key in ("env_fn", "extra_callbacks", "warm_start", "seed"):
            path = _write(tmp_path, f"[train]\n{key} = 1\n", f"{key}.toml")
            with pytest.raises(ValueError, match=key):
                load_run_config(path)

    @pytest.mark.parametrize("table", ["train", "train.algo.sac", "train.algo.ppo"])
    @pytest.mark.parametrize("value", ["777", '"none"'])
    def test_model_kwargs_seed_is_rejected_at_load(self, tmp_path, table, value):
        path = _write(tmp_path, f"[{table}.model_kwargs]\nseed = {value}\n")
        with pytest.raises(ValueError, match="seed") as exc:
            load_run_config(path)
        assert f"[{table}.model_kwargs]" in str(exc.value)

    def test_builder_owned_train_keys_are_rejected(self, tmp_path):
        # These are written into the kwargs before the file merges, so a
        # file value would silently beat the explicit argument and
        # falsify provenance (an algo="SAC" run recorded as PPO,
        # artifacts redirected away from the mandatory log_dir).
        for key, value in (
            ("algo", '"PPO"'),
            ("log_dir", '"/elsewhere"'),
            ("recipe_name", '"WallBall"'),
        ):
            path = _write(
                tmp_path, f"[train]\n{key} = {value}\n", f"{key}.toml"
            )
            with pytest.raises(ValueError, match=key):
                load_run_config(path)

    def test_algo_family_tables_load_like_train(self, tmp_path):
        path = _write(
            tmp_path,
            "[train]\n"
            "n_envs = 8\n"
            "[train.algo.ppo]\n"
            "eval_freq = 32_768\n"
            'normalize_reward = "none"\n'
            "[train.algo.ppo.model_kwargs]\n"
            "n_steps = 1024\n"
            "[train.algo.ppo.phase_labels]\n"
            '0 = "serve"\n'
            "[train.algo.sac.model_kwargs]\n"
            'ent_coef = "auto_0.05"\n',
        )
        config = load_run_config(path)
        # The family tables leave [train]; algo stays builder-owned.
        assert config.train == {"n_envs": 8}
        assert config.train_algo == {
            "PPO": {
                "eval_freq": 32_768,
                "normalize_reward": None,
                "model_kwargs": {"n_steps": 1024},
                "phase_labels": {0: "serve"},
            },
            "SAC": {"model_kwargs": {"ent_coef": "auto_0.05"}},
        }
        assert config.raw["train"]["algo"]["ppo"]["eval_freq"] == 32_768

    @pytest.mark.parametrize(
        "text, message",
        [
            ("[train.algo.demosac]\nn_envs = 4\n", r"\[train.algo.sac\]"),
            ("[train.algo.td3]\nn_envs = 4\n", r"unknown algorithm family"),
            ("[train.algo.PPO]\nn_envs = 4\n", r"did you mean 'ppo'"),
            ("[train.algo]\nppo = 3\n", r"\[train.algo.ppo\] must be a table"),
            ('[train]\nalgo = "PPO"\n', r"per-family settings go in"),
            ("[train.algo.ppo]\nseed = 1\n", r"\[train.algo.ppo\] key 'seed'"),
            ("[train.algo.ppo]\nn_env = 4\n", r"unknown \[train.algo.ppo\] key"),
            ('[train.algo.ppo]\nn_envs = "none"\n', r"\[train.algo.ppo\] n_envs"),
            (
                '[train.algo.sac.model_kwargs]\nuse_sde = "true"\n',
                r"\[train.algo.sac.model_kwargs\] key 'use_sde'",
            ),
            (
                "[train.algo.ppo.performance_gate]\nthreshold = 1.0\n",
                r"\[train.algo.ppo\]: \[train.performance_gate\]",
            ),
        ],
    )
    def test_algo_family_tables_fail_loudly(self, tmp_path, text, message):
        with pytest.raises(ValueError, match=message):
            load_run_config(_write(tmp_path, text))

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_run_config(tmp_path / "absent.toml")

    def test_malformed_toml_names_the_file(self, tmp_path):
        path = _write(tmp_path, "[train\n")
        with pytest.raises(ValueError, match="run.toml"):
            load_run_config(path)

    def test_non_utf8_file_names_the_file(self, tmp_path):
        path = tmp_path / "run.toml"
        path.write_bytes(b"[train]\nn_envs = \xff\n")
        with pytest.raises(ValueError, match=r"run\.toml.*UTF-8"):
            load_run_config(path)

    def test_quoted_boolean_strings_are_rejected(self, tmp_path):
        # 'normalize_reward = "false"' is a truthy Python string that
        # would silently enable the feature the file tried to disable.
        cases = {
            "train": '[train]\nnormalize_reward = "false"\n',
            "model_kwargs": '[train.model_kwargs]\nuse_sde = "true"\n',
            "env": '[env]\nfragment_resets = "False"\n',
            "eval_env": '[eval_env]\nfragment_resets = "TRUE"\n',
            "gate_stage": (
                "[train.performance_gate]\n"
                'metric_key = "bounce_count_ep_mean"\n'
                "threshold = 1.0\n"
                "sustain_evals = 2\n"
                "[[train.performance_gate.stages]]\n"
                'fragment_resets = "false"\n'
            ),
        }
        for name, text in cases.items():
            path = _write(tmp_path, text, f"{name}.toml")
            with pytest.raises(ValueError, match="bare TOML boolean"):
                load_run_config(path)

    def test_phase_labels_bad_key_and_collision_fail_loudly(self, tmp_path):
        # int() alone would accept "1_0" (-> 10), "+2", " 3 " -- silently
        # attaching the label to a different phase id.
        for index, bad in enumerate(
            ('"await"', '"1_0"', '"+2"', '" 3"', '"1.0"', '"١"')
        ):
            path = _write(
                tmp_path,
                f"[train.phase_labels]\n{bad} = \"serve\"\n",
                f"bad_{index}.toml",
            )
            with pytest.raises(ValueError, match="integer phase id"):
                load_run_config(path)
        path = _write(
            tmp_path,
            '[train.phase_labels]\n"1" = "a"\n"01" = "b"\n',
            "collide.toml",
        )
        with pytest.raises(ValueError, match=r"collide at phase id 1"):
            load_run_config(path)

    def test_phase_label_values_are_exempt_from_the_none_sentinel(
        self, tmp_path
    ):
        # A label is display text; phases legitimately named "none" or
        # "false" must stay strings, unlike every other table value.
        path = _write(
            tmp_path, '[train.phase_labels]\n0 = "none"\n1 = "false"\n'
        )
        assert load_run_config(path).train["phase_labels"] == {
            0: "none",
            1: "false",
        }

    def test_phase_labels_none_sentinel_disables(self, tmp_path):
        # phase_labels is Optional in TrainConfig, so wholesale disable
        # via the sentinel is supported (unlike model_kwargs below).
        # Any-case, like every other sentinel site.
        path = _write(tmp_path, '[train]\nphase_labels = "NONE"\n')
        config = load_run_config(path)
        assert "phase_labels" in config.train
        assert config.train["phase_labels"] is None

    def test_phase_labels_scalar_and_bad_values_fail_loudly(self, tmp_path):
        path = _write(tmp_path, "[train]\nphase_labels = 5\n")
        with pytest.raises(ValueError, match="must be a table"):
            load_run_config(path)
        # A mistyped dotted key ([train.phase_labels."0"] foo = "bar")
        # makes the value a sub-table; it must not reach TensorBoard tag
        # interpolation as a dict repr.
        path = _write(
            tmp_path,
            '[train.phase_labels."0"]\nfoo = "bar"\n',
            "subtable.toml",
        )
        with pytest.raises(ValueError, match="must be a string label"):
            load_run_config(path)

    def test_non_optional_train_keys_reject_the_none_sentinel(
        self, tmp_path
    ):
        # A None smuggled into a non-Optional TrainConfig field either
        # crashes mid-train() with the file unnamed (n_envs,
        # model_kwargs) or -- worse -- silently disables a falsy-checked
        # feature while config.json records null (record_video,
        # info_dict_eval, normalize_obs).
        for key in (
            "model_kwargs",
            "info_eval_survival_thresholds",
            "n_envs",
            "record_video",
            "info_dict_eval",
            "normalize_obs",
            "total_timesteps",
        ):
            path = _write(
                tmp_path, f'[train]\n{key} = "none"\n', f"{key}.toml"
            )
            with pytest.raises(ValueError, match=f"{key}.*not supported"):
                load_run_config(path)

    def test_optional_train_keys_accept_the_none_sentinel(self, tmp_path):
        # Optional fields are the sentinel's legitimate use.
        path = _write(
            tmp_path,
            "[train]\n"
            'early_stop_patience = "none"\n'
            'headline_key = "none"\n',
        )
        config = load_run_config(path)
        assert config.train["early_stop_patience"] is None
        assert config.train["headline_key"] is None

    def test_nested_survival_threshold_none_is_rejected(self, tmp_path):
        # Deep-merge cannot remove a recipe threshold via None; it would
        # only fail inside train() after everything spun up.
        path = _write(
            tmp_path,
            "[train.info_eval_survival_thresholds]\n"
            'bounce_count = "none"\n',
        )
        with pytest.raises(ValueError, match="bounce_count.*not supported"):
            load_run_config(path)

    def test_nested_tables_get_sentinels_and_boolean_rejection(
        self, tmp_path
    ):
        # One level down is where SB3's real knobs live
        # (policy_kwargs.ortho_init): conversion and rejection recurse.
        path = _write(
            tmp_path,
            "[train.model_kwargs.policy_kwargs]\n"
            'activation_fn = "none"\n',
        )
        config = load_run_config(path)
        assert config.train["model_kwargs"]["policy_kwargs"] == {
            "activation_fn": None
        }
        # raw keeps the file verbatim even below the top level: the
        # recursive conversion must build fresh containers, not mutate
        # the nested dicts train shares with raw.
        assert config.raw["train"]["model_kwargs"]["policy_kwargs"] == {
            "activation_fn": "none"
        }

    def test_scalar_array_elements_are_exempt_from_the_sentinel(
        self, tmp_path
    ):
        # A tuple-valued env kwarg has no meaningful None element; only
        # tables nested in arrays (gate stages) recurse.
        path = _write(tmp_path, '[env]\nphases = ["none", "a"]\n')
        assert load_run_config(path).env == {"phases": ["none", "a"]}
        for name, text in (
            (
                "nested_train",
                '[train.model_kwargs.policy_kwargs]\northo_init = "false"\n',
            ),
            ("nested_env", '[env.reward_weights]\nenable_bonus = "false"\n'),
        ):
            path = _write(tmp_path, text, f"{name}.toml")
            with pytest.raises(ValueError, match="bare TOML boolean"):
                load_run_config(path)

    def test_incomplete_performance_gate_fails_at_load(self, tmp_path):
        # Wholesale replacement means a partial gate is a broken gate;
        # it must fail here, not as a KeyError mid-train().
        path = _write(
            tmp_path,
            '[train.performance_gate]\nmetric_key = "bounce_count"\n',
        )
        with pytest.raises(ValueError, match=r"must define.*threshold"):
            load_run_config(path)
        path = _write(
            tmp_path,
            "[train.performance_gate]\n"
            'metric_key = "m"\n'
            "threshold = 1.0\n"
            "sustain_evals = 2\n"
            "stages = []\n",
            "empty_stages.toml",
        )
        with pytest.raises(ValueError, match="non-empty"):
            load_run_config(path)
        path = _write(
            tmp_path, "[train]\nperformance_gate = 5\n", "not_table.toml"
        )
        with pytest.raises(ValueError, match="must be a table"):
            load_run_config(path)

    def test_performance_gate_none_sentinel_disables(self, tmp_path):
        path = _write(tmp_path, '[train]\nperformance_gate = "none"\n')
        assert load_run_config(path).train["performance_gate"] is None

    def test_performance_gate_optional_keys_load_and_type_check(
        self, tmp_path
    ):
        # The 0.15.1 gate options (window-mean promotion + warm-up
        # package) are file-configurable with per-key type validation.
        base = (
            "[train.performance_gate]\n"
            'metric_key = "bounce_count_ep_mean"\n'
            "threshold = 3.0\n"
            "sustain_evals = 2\n"
            'promotion_rule = "window_mean"\n'
            "advance_update_pause_steps = 50_000\n"
            "clear_replay_buffer_on_advance = true\n"
            "[[train.performance_gate.stages]]\n"
            "serve_vy_max = 1.2\n"
        )
        gate = load_run_config(_write(tmp_path, base)).train[
            "performance_gate"
        ]
        assert gate["promotion_rule"] == "window_mean"
        assert gate["advance_update_pause_steps"] == 50_000
        assert gate["clear_replay_buffer_on_advance"] is True

        for broken, match in (
            (
                base.replace(
                    'promotion_rule = "window_mean"\n',
                    "promotion_rule = 3\n",
                ),
                "promotion_rule must be a string",
            ),
            (
                base.replace(
                    "advance_update_pause_steps = 50_000\n",
                    'advance_update_pause_steps = "lots"\n',
                ),
                "advance_update_pause_steps must be an integer",
            ),
            (
                base.replace(
                    "clear_replay_buffer_on_advance = true\n",
                    "clear_replay_buffer_on_advance = 1\n",
                ),
                "clear_replay_buffer_on_advance must be a boolean",
            ),
        ):
            path = _write(tmp_path, broken, "broken_gate.toml")
            with pytest.raises(ValueError, match=match):
                load_run_config(path)

    def test_gate_unknown_keys_and_bad_scalar_types_fail_at_load(
        self, tmp_path
    ):
        # train() reads exactly four gate keys; anything else would be a
        # silent no-op recorded in config.json as applied.
        base = (
            "[train.performance_gate]\n"
            'metric_key = "bounce_count_ep_mean"\n'
            "threshold = 1.0\n"
            "sustain_evals = 2\n"
            "[[train.performance_gate.stages]]\n"
            "serve_vy_max = 1.2\n"
        )
        # The unknown key must sit in the gate table itself, before the
        # [[stages]] header, or TOML files it under the stage.
        path = _write(
            tmp_path,
            base.replace(
                "sustain_evals = 2\n",
                "sustain_evals = 2\nmetric_window = 5\n",
            ),
        )
        with pytest.raises(ValueError, match="metric_window"):
            load_run_config(path)
        # A near-miss typo also gets a did-you-mean hint.
        path = _write(
            tmp_path,
            base.replace(
                "threshold = 1.0\n", "thresold = 1.0\nthreshold = 1.0\n"
            ),
            "typo.toml",
        )
        with pytest.raises(
            ValueError, match="did you mean.*threshold"
        ):
            load_run_config(path)
        for name, text, message in (
            (
                "threshold",
                base.replace("threshold = 1.0", 'threshold = "none"'),
                "threshold must be a number",
            ),
            (
                "threshold_bool",
                base.replace("threshold = 1.0", "threshold = true"),
                "threshold must be a number",
            ),
            (
                "sustain",
                base.replace("sustain_evals = 2", "sustain_evals = 2.5"),
                "sustain_evals must be an integer",
            ),
            (
                "sustain_bool",
                base.replace("sustain_evals = 2", "sustain_evals = true"),
                "sustain_evals must be an integer",
            ),
            (
                "metric",
                base.replace(
                    'metric_key = "bounce_count_ep_mean"', "metric_key = 5"
                ),
                "metric_key must be a string",
            ),
        ):
            path = _write(tmp_path, text, f"{name}.toml")
            with pytest.raises(ValueError, match=message):
                load_run_config(path)

    def test_gate_stages_shape_is_fully_validated(self, tmp_path):
        head = (
            "[train.performance_gate]\n"
            'metric_key = "m"\n'
            "threshold = 1.0\n"
            "sustain_evals = 2\n"
        )
        for name, tail in (
            ("scalar", "stages = 5\n"),
            ("non_table_items", "stages = [1, 2]\n"),
            ("empty_table", "[[train.performance_gate.stages]]\n"),
        ):
            path = _write(tmp_path, head + tail, f"stages_{name}.toml")
            with pytest.raises(
                ValueError, match="non-empty array of non-empty tables"
            ):
                load_run_config(path)

    def test_gate_stage_values_get_the_none_sentinel(self, tmp_path):
        # Stage attrs are env kwargs; "none" must reach the env as None,
        # not as a truthy string, when the gate advances mid-run.
        path = _write(
            tmp_path,
            "[train.performance_gate]\n"
            'metric_key = "m"\n'
            "threshold = 1.0\n"
            "sustain_evals = 2\n"
            "[[train.performance_gate.stages]]\n"
            'early_touch_penalty = "none"\n',
        )
        gate = load_run_config(path).train["performance_gate"]
        assert gate["stages"] == [{"early_touch_penalty": None}]

    def test_gate_staleness_and_entropy_keys_load_and_type_check(
        self, tmp_path
    ):
        # The 0.20.0 entropy pair and the 0.24.0 staleness pair:
        # train() accepted all four since their releases, but the
        # loader's hand-copied allowlist rejected the staleness pair
        # for two releases. The allowlist is now derived from
        # train.PERFORMANCE_GATE_KEYS; this pins the levers as
        # file-configurable with per-key validation.
        base = (
            "[train.performance_gate]\n"
            'metric_key = "bounce_count_ep_mean"\n'
            "threshold = 3.0\n"
            "sustain_evals = 2\n"
            "reset_entropy_on_advance = true\n"
            "entropy_reset_value = 0.05\n"
            "stage_eval_budget = 40\n"
            'stage_eval_budget_action = "advance"\n'
            "[[train.performance_gate.stages]]\n"
            "serve_vy_max = 1.2\n"
        )
        gate = load_run_config(_write(tmp_path, base)).train[
            "performance_gate"
        ]
        assert gate["reset_entropy_on_advance"] is True
        assert gate["entropy_reset_value"] == 0.05
        assert gate["stage_eval_budget"] == 40
        assert gate["stage_eval_budget_action"] == "advance"

        for broken, match in (
            (
                base.replace(
                    "reset_entropy_on_advance = true\n",
                    "reset_entropy_on_advance = 1\n",
                ),
                "reset_entropy_on_advance must be a boolean",
            ),
            (
                base.replace(
                    "entropy_reset_value = 0.05\n",
                    'entropy_reset_value = "auto"\n',
                ),
                "entropy_reset_value must be a number",
            ),
            (
                base.replace(
                    "stage_eval_budget = 40\n",
                    "stage_eval_budget = 0\n",
                ),
                "stage_eval_budget must be a positive integer",
            ),
            (
                base.replace(
                    "stage_eval_budget = 40\n",
                    "stage_eval_budget = true\n",
                ),
                "stage_eval_budget must be a positive integer",
            ),
            (
                base.replace(
                    'stage_eval_budget_action = "advance"\n',
                    'stage_eval_budget_action = "pause"\n',
                ),
                "stage_eval_budget_action must be",
            ),
        ):
            path = _write(tmp_path, broken, "broken_gate.toml")
            with pytest.raises(ValueError, match=match):
                load_run_config(path)

        # The "none" sentinel is accepted only by the levers whose
        # downstream type admits None (budget off, gate-derived entropy
        # target).
        nulls = base.replace(
            "stage_eval_budget = 40\n", 'stage_eval_budget = "none"\n'
        ).replace(
            "entropy_reset_value = 0.05\n",
            'entropy_reset_value = "none"\n',
        )
        gate = load_run_config(
            _write(tmp_path, nulls, "nulls.toml")
        ).train["performance_gate"]
        assert gate["stage_eval_budget"] is None
        assert gate["entropy_reset_value"] is None

    def test_loader_allowlists_are_derived_from_the_consumers(self):
        # The drift class behind the 0.24.0/0.25.0 gaps: train() and
        # the certifier grew keys the loader's hand-copied lists never
        # learned, so live-recipe specs were unwritable as TOML. The
        # allowlists are now derived; this pins the derivation, and
        # pins train's constant to the gate callback's actual
        # constructor surface so the next lever cannot ship half-wired.
        import inspect

        from courtside_dynamics import run_config
        from courtside_dynamics.callbacks.performance_gate import (
            PerformanceGatedEnvStagesCallback,
        )
        from courtside_dynamics.training import ladder_certification
        from courtside_dynamics.training.train import (
            PERFORMANCE_GATE_KEYS,
        )

        assert set(run_config._gate_known_keys()) == set(
            PERFORMANCE_GATE_KEYS
        )
        assert set(run_config._ladder_cert_known_keys()) == set(
            ladder_certification.SPEC_KEYS
        )
        # Constructor params that are runtime wiring, not gate data.
        # A new *data* lever on the callback must be added to
        # PERFORMANCE_GATE_KEYS (making it file-configurable and
        # provenance-recorded) or fail here; a new wiring param must be
        # added to this exclusion set with a reason.
        wiring = {
            "self",
            "info_eval",
            "extra_target_envs",  # live VecEnv handles
            "stage_bests_dir",
            "stage_history_path",
            "run_config_path",
            "verbose",
        }
        params = set(
            inspect.signature(
                PerformanceGatedEnvStagesCallback.__init__
            ).parameters
        )
        assert PERFORMANCE_GATE_KEYS == params - wiring


class TestBuildTrainConfig:
    def test_file_overrides_recipe_and_deep_merges_model_kwargs(
        self, tmp_path
    ):
        path = _write(
            tmp_path,
            "[train]\n"
            "n_envs = 4\n"
            "[train.model_kwargs]\n"
            'ent_coef = "auto_0.05"\n',
        )
        cfg = build_train_config(
            "WallBallBootstrap", log_dir=str(tmp_path), config_file=path
        )
        assert cfg.n_envs == 4
        # The tweaked key wins; the recipe's calibrated bundle survives.
        recipe_kwargs = RECIPES["WallBallBootstrap"].algo_cfg["SAC"][
            "model_kwargs"
        ]
        assert cfg.model_kwargs["ent_coef"] == "auto_0.05"
        assert cfg.model_kwargs["learning_starts"] == (
            recipe_kwargs["learning_starts"]
        )
        assert cfg.model_kwargs["buffer_size"] == recipe_kwargs["buffer_size"]
        # The recipe registry itself is never mutated.
        assert recipe_kwargs["ent_coef"] == "auto_0.02"
        assert cfg.run_config_file is not None
        assert cfg.run_config_file.path == str(path)

    def test_only_the_run_family_table_merges(self, tmp_path):
        path = _write(
            tmp_path,
            "[train]\n"
            "n_envs = 4\n"
            "early_stop_patience = 30\n"
            "[train.algo.sac]\n"
            "early_stop_patience = 40\n"
            "[train.algo.sac.model_kwargs]\n"
            'ent_coef = "auto_0.05"\n'
            "[train.algo.ppo]\n"
            "early_stop_patience = 50\n"
            "[train.algo.ppo.model_kwargs]\n"
            "n_steps = 256\n",
        )
        sac = build_train_config(
            "PaddleTennis", log_dir=str(tmp_path), seed=0, config_file=path
        )
        demosac = build_train_config(
            "PaddleTennis",
            algo="DemoSAC",
            log_dir=str(tmp_path),
            seed=0,
            config_file=path,
        )
        ppo = build_train_config(
            "PaddleTennis",
            algo="PPO",
            log_dir=str(tmp_path),
            seed=0,
            config_file=path,
        )
        recipe_sac = RECIPES["PaddleTennis"].algo_cfg["SAC"]["model_kwargs"]
        for cfg in (sac, demosac):
            # Flat [train], then the SAC table on top; DemoSAC reads sac.
            assert cfg.n_envs == 4
            assert cfg.early_stop_patience == 40
            # Deep-merged onto the recipe's SAC block, one level.
            assert cfg.model_kwargs == {**recipe_sac, "ent_coef": "auto_0.05"}
        assert ppo.n_envs == 4
        assert ppo.early_stop_patience == 50
        assert ppo.model_kwargs["n_steps"] == 256
        # No SAC-only key, and no SAC value, reaches the PPO run.
        assert "target_entropy" not in ppo.model_kwargs
        assert "train_freq" not in ppo.model_kwargs
        assert ppo.model_kwargs.get("ent_coef") != "auto_0.05"

    def test_quick_test_and_explicit_kwargs_beat_the_family_table(
        self, tmp_path
    ):
        path = _write(
            tmp_path,
            "[train.algo.sac]\ntotal_timesteps = 999_999\nn_envs = 4\n",
        )
        cfg = build_train_config(
            "WallBallBootstrap",
            log_dir=str(tmp_path),
            config_file=path,
            quick_test=True,
            n_envs=2,
        )
        assert cfg.total_timesteps < 999_999
        assert cfg.n_envs == 2

    def test_quick_test_and_explicit_kwargs_beat_the_file(self, tmp_path):
        path = _write(
            tmp_path,
            "[train]\ntotal_timesteps = 999_999\nn_envs = 4\n",
        )
        cfg = build_train_config(
            "WallBallBootstrap",
            log_dir=str(tmp_path),
            config_file=path,
            quick_test=True,
            n_envs=2,
        )
        # quick_test presets shrink whatever the file asked for, and the
        # explicit keyword wins over both.
        assert cfg.total_timesteps < 999_999
        assert cfg.n_envs == 2

    def test_env_table_reaches_both_envs_below_recipe_eval_overrides(
        self, tmp_path
    ):
        path = _write(
            tmp_path,
            "[env]\n"
            "paddle_joint_damping = 6.0\n"
            "serve_vy_max = 1.3\n"
            "[eval_env]\n"
            "episode_len = 900\n",
        )
        cfg = build_train_config(
            "WallBallBootstrap", log_dir=str(tmp_path), config_file=path
        )
        train_env = cfg.env_fn()
        try:
            # [env] reaches the training env.
            assert train_env.paddle_joint_damping == 6.0
            assert train_env.serve_vy_max == 1.3
        finally:
            train_env.close()
        eval_env = cfg.eval_env_fn()
        try:
            # Physics tweaks reach the eval env too (no silent split)...
            assert eval_env.paddle_joint_damping == 6.0
            # ...but the recipe's canonical eval serve still wins over
            # [env], and [eval_env] wins last.
            assert eval_env.serve_vy_max == 2.0
            assert eval_env.episode_len == 900
        finally:
            eval_env.close()

    def test_typoed_env_kwarg_fails_at_build_time(self, tmp_path):
        path = _write(tmp_path, "[env]\nserve_vy_maximum = 1.3\n")
        with pytest.raises((TypeError, ValueError)):
            build_train_config(
                "WallBallBootstrap", log_dir=str(tmp_path), config_file=path
            )

    def test_run_config_file_override_is_rejected(self, tmp_path):
        # Injecting run_config_file directly would record provenance for
        # a file the builder never loaded (or crash artifacts on a str).
        # Rejected ALWAYS: without a config_file...
        with pytest.raises(ValueError, match="config_file"):
            build_train_config(
                "WallBallBootstrap",
                log_dir=str(tmp_path),
                run_config_file="fake.toml",
            )
        # ...and with one (where it would clobber the loaded provenance).
        path = _write(tmp_path, "[train]\nn_envs = 4\n")
        with pytest.raises(ValueError, match="config_file"):
            build_train_config(
                "WallBallBootstrap",
                log_dir=str(tmp_path),
                config_file=path,
                run_config_file="fake.toml",
            )

    def test_explicit_env_factories_conflict_with_config_file(
        self, tmp_path
    ):
        # An explicit factory would silently discard the file's
        # [env]/[eval_env] tables while config.json claims they applied.
        path = _write(tmp_path, "[env]\nserve_vy_max = 1.3\n")
        for key in ("env_fn", "eval_env_fn"):
            with pytest.raises(ValueError, match=key):
                build_train_config(
                    "WallBallBootstrap",
                    log_dir=str(tmp_path),
                    config_file=path,
                    **{key: lambda: None},
                )

    def test_explicit_env_factories_stay_allowed_without_config_file(
        self, tmp_path
    ):
        # The conflict guard must not break the legitimate no-file API.
        def sentinel_factory():  # pragma: no cover - never called
            raise AssertionError

        cfg = build_train_config(
            "WallBallBootstrap",
            log_dir=str(tmp_path),
            env_fn=sentinel_factory,
        )
        assert cfg.env_fn is sentinel_factory

    def test_performance_gate_replaces_wholesale(self, tmp_path):
        path = _write(
            tmp_path,
            "[train.performance_gate]\n"
            'metric_key = "bounce_count_ep_mean"\n'
            "threshold = 1.0\n"
            "sustain_evals = 3\n"
            "[[train.performance_gate.stages]]\n"
            "serve_vy_max = 1.2\n"
            "[[train.performance_gate.stages]]\n"
            "serve_vy_max = 2.0\n",
        )
        cfg = build_train_config(
            "WallBallBootstrap", log_dir=str(tmp_path), config_file=path
        )
        gate = cfg.performance_gate
        assert gate["sustain_evals"] == 3
        # Wholesale replacement: the recipe's 4-stage ladder is gone.
        assert [stage["serve_vy_max"] for stage in gate["stages"]] == [
            1.2,
            2.0,
        ]

    def test_per_key_min_delta_table_replaces_the_recipe_mapping(
        self, tmp_path
    ):
        """Contract C3: a ``[train.best_metric_min_delta]`` table reaches
        TrainConfig as the per-key mapping, replacing the recipe's
        value wholesale (no element-wise merge of scalar and table, nor
        of two tables: the recipe's own mapping names a third key)."""
        assert "episode_reward_mean" in (
            RECIPES["PaddleTennis"].extra_cfg["best_metric_min_delta"]
        )
        path = _write(
            tmp_path,
            "[train.best_metric_min_delta]\n"
            "episode_rally_returns_a_ep_mean = 0.1\n"
            "success_rate = 0.05\n",
        )
        cfg = build_train_config(
            "PaddleTennis", log_dir=str(tmp_path), config_file=path
        )
        assert cfg.best_metric_min_delta == {
            "episode_rally_returns_a_ep_mean": 0.1,
            "success_rate": 0.05,
        }


    def test_update_floor_and_worker_kind_load_per_family(self, tmp_path):
        """PPO plan Steps 6 and 13: both fields are file-settable; the
        update floor belongs in [train.algo.ppo], and a flat one is
        refused at build time under the SAC family."""
        path = _write(
            tmp_path,
            '[train]\nvec_env = "subproc"\n'
            "[train.algo.ppo]\nmin_policy_updates_before_stop = 30\n",
        )
        ppo = build_train_config(
            "BallBalance", algo="PPO", log_dir=str(tmp_path), config_file=path
        )
        sac = build_train_config(
            "BallBalance", algo="SAC", log_dir=str(tmp_path), config_file=path
        )
        assert ppo.vec_env == sac.vec_env == "subproc"
        assert ppo.min_policy_updates_before_stop == 30
        assert sac.min_policy_updates_before_stop == 20
        flat = _write(
            tmp_path, "[train]\nmin_policy_updates_before_stop = 30\n", "flat.toml"
        )
        with pytest.raises(ValueError, match="applies to on-policy runs only"):
            build_train_config(
                "BallBalance", algo="SAC", log_dir=str(tmp_path), config_file=flat
            )
        bad = _write(tmp_path, '[train]\nvec_env = "threads"\n', "bad.toml")
        with pytest.raises(ValueError, match="vec_env must be one of"):
            build_train_config("BallBalance", log_dir=str(tmp_path), config_file=bad)

    def test_action_noise_floor_loads_per_family(self, tmp_path):
        """A PPO-only field, set in [train.algo.ppo]; "none" clears it."""
        path = _write(
            tmp_path, "[train.algo.ppo]\naction_noise_floor = 0.2\n", "floor.toml"
        )
        ppo = build_train_config(
            "PaddleTennis", algo="PPO", log_dir=str(tmp_path), seed=0, config_file=path
        )
        sac = build_train_config(
            "PaddleTennis", algo="SAC", log_dir=str(tmp_path), seed=0, config_file=path
        )
        assert ppo.action_noise_floor == 0.2
        assert sac.action_noise_floor is None
        cleared = _write(tmp_path, '[train]\naction_noise_floor = "none"\n', "none.toml")
        assert (
            build_train_config(
                "BallBalance", algo="PPO", log_dir=str(tmp_path), config_file=cleared
            ).action_noise_floor
            is None
        )
        flat = _write(tmp_path, "[train]\naction_noise_floor = 0.2\n", "flat.toml")
        with pytest.raises(ValueError, match="action_noise_floor.*on-policy runs only"):
            build_train_config(
                "BallBalance", algo="SAC", log_dir=str(tmp_path), config_file=flat
            )
        unread = _write(
            tmp_path,
            "[train.algo.ppo]\naction_noise_floor = 0.2\n"
            "[train.algo.ppo.model_kwargs.policy_kwargs]\nuse_expln = true\n",
            "unread.toml",
        )
        with pytest.raises(ValueError, match="cannot be combined with.*use_expln"):
            build_train_config(
                "PaddleTennis",
                algo="PPO",
                log_dir=str(tmp_path),
                seed=0,
                config_file=unread,
            )
        bad = _write(tmp_path, "[train]\naction_noise_floor = -0.2\n", "bad.toml")
        with pytest.raises(ValueError, match="action_noise_floor must be nonnegative"):
            build_train_config(
                "BallBalance", algo="PPO", log_dir=str(tmp_path), config_file=bad
            )

    def test_action_bound_cost_loads_per_family(self, tmp_path):
        """A PPO-only field, set in [train.algo.ppo]; "none" clears it."""

        def build(text, algo, recipe="PaddleTennis"):
            path = _write(tmp_path, text, "bound.toml")
            return build_train_config(
                recipe, algo=algo, log_dir=str(tmp_path), seed=0, config_file=path
            ).action_bound_cost

        scoped = "[train.algo.ppo]\naction_bound_cost = 0.1\n"
        assert build(scoped, "PPO") == 0.1
        assert build(scoped, "SAC") is None
        assert build('[train]\naction_bound_cost = "none"\n', "PPO") is None
        with pytest.raises(ValueError, match="action_bound_cost.*on-policy runs only"):
            build("[train]\naction_bound_cost = 0.1\n", "SAC")
        with pytest.raises(ValueError, match="action_bound_cost must be nonnegative"):
            build("[train]\naction_bound_cost = -0.1\n", "PPO")
        with pytest.raises(ValueError, match="ramp_steps=8 needs action_bound_cost"):
            build("[train]\naction_bound_ramp_steps = 8\n", "PPO")
        with pytest.raises(ValueError, match="ramp_steps must be a nonnegative"):
            build(scoped + "action_bound_ramp_steps = -8\n", "PPO")
        assert build(scoped + "action_bound_ramp_steps = 8\n", "PPO") == 0.1
        with pytest.raises(ValueError, match="cannot be combined with.*squash_output"):
            build(
                scoped + "[train.algo.ppo.model_kwargs.policy_kwargs]\n"
                "squash_output = true\n",
                "PPO",
            )

    def test_eval_n_envs_loads_and_validates(self, tmp_path):
        """Track 2.1: eval_n_envs loads positive ints and the 'none' sentinel,
        and refuses non-positive or boolean values at load time."""
        good = _write(tmp_path, "[train]\neval_n_envs = 4\n", "good.toml")
        cfg = build_train_config(
            "BallBalance", log_dir=str(tmp_path), config_file=good
        )
        assert cfg.eval_n_envs == 4

        cleared = _write(tmp_path, '[train]\neval_n_envs = "none"\n', "none.toml")
        assert (
            build_train_config(
                "BallBalance", log_dir=str(tmp_path), config_file=cleared
            ).eval_n_envs
            is None
        )

        for name, toml_val in (("zero", "0"), ("neg", "-2"), ("bool", "true")):
            bad = _write(
                tmp_path, f"[train]\neval_n_envs = {toml_val}\n", f"{name}.toml"
            )
            with pytest.raises(ValueError, match="eval_n_envs must be a positive integer"):
                load_run_config(bad)


class TestEvaluationFields:
    """Contract C3's new TrainConfig fields load from TOML and fail at load
    on the wrong shape (train() re-checks the semantics)."""

    def test_fields_load(self, tmp_path):
        path = _write(
            tmp_path,
            "[train]\n"
            'degenerate_flat_keys = ["crossings_ep_mean", "success_rate"]\n'
            "eval_seed = 7\n"
            'eval_reset_options = [{serve_side = "a"}, {serve_side = "b"}]\n'
            'monitor_info_keywords = ["episode_legal_hit_count_a"]\n'
            "[train.best_metric_min_delta]\n"
            "crossings_ep_mean = 0.25\n"
            "success_rate = 0.05\n",
        )
        train = load_run_config(path).train
        assert train["best_metric_min_delta"] == {
            "crossings_ep_mean": 0.25,
            "success_rate": 0.05,
        }
        assert train["degenerate_flat_keys"] == [
            "crossings_ep_mean",
            "success_rate",
        ]
        assert train["eval_seed"] == 7
        assert train["eval_reset_options"] == [
            {"serve_side": "a"},
            {"serve_side": "b"},
        ]
        assert train["monitor_info_keywords"] == ["episode_legal_hit_count_a"]
        # Scalars and the Optional fields' sentinel still load.
        path = _write(
            tmp_path,
            "[train]\n"
            "best_metric_min_delta = 0.1\n"
            'eval_seed = "none"\n'
            'degenerate_flat_keys = "none"\n'
            'eval_reset_options = "none"\n',
            "scalars.toml",
        )
        train = load_run_config(path).train
        assert train["best_metric_min_delta"] == 0.1
        assert train["eval_seed"] is None
        assert train["degenerate_flat_keys"] is None
        assert train["eval_reset_options"] is None

    @pytest.mark.parametrize(
        ("text", "message"),
        [
            (
                "[train.best_metric_min_delta]\nsuccess_rate = true\n",
                "success_rate must be a number",
            ),
            (
                '[train.best_metric_min_delta]\nsuccess_rate = "none"\n',
                "success_rate must be a number",
            ),
            (
                '[train]\nbest_metric_min_delta = "0.25"\n',
                "number or a table",
            ),
            (
                '[train]\nbest_metric_min_delta = "none"\n',
                "best_metric_min_delta.*not supported",
            ),
            (
                '[train]\ndegenerate_flat_keys = "success_rate"\n',
                "degenerate_flat_keys must be an array of strings",
            ),
            (
                "[train]\nmonitor_info_keywords = [1]\n",
                "monitor_info_keywords must be an array of strings",
            ),
            (
                '[train]\nmonitor_info_keywords = "none"\n',
                "monitor_info_keywords.*not supported",
            ),
            ("[train]\neval_seed = 1.5\n", "eval_seed must be an integer"),
            ("[train]\neval_seed = true\n", "eval_seed must be an integer"),
            (
                '[train]\neval_reset_options = ["a"]\n',
                "eval_reset_options must be an array of tables",
            ),
            (
                '[train.eval_reset_options]\nserve_side = "a"\n',
                "eval_reset_options must be an array of tables",
            ),
            (
                "[train]\nreuse_log_dir = true\n",
                "reuse_log_dir.*not file-configurable",
            ),
            (
                '[train]\nsync_dir = "/mnt/mirror/runs"\n',
                "sync_dir.*not file-configurable",
            ),
        ],
    )
    def test_bad_shapes_fail_at_load(self, tmp_path, text, message):
        path = _write(tmp_path, text)
        with pytest.raises(ValueError, match=message):
            load_run_config(path)


class TestArtifacts:
    def test_run_dir_gets_copy_and_provenance_block(self, tmp_path):
        from courtside_dynamics.training.artifacts import write_run_config

        text = "[train]\nn_envs = 4\n"
        path = _write(tmp_path, text)
        cfg = build_train_config(
            "WallBallBootstrap", log_dir=str(tmp_path), config_file=path
        )
        out = write_run_config(cfg, str(tmp_path))

        copied = tmp_path / "run_config.toml"
        assert copied.read_text(encoding="utf-8") == text

        payload = json.loads(Path(out).read_text(encoding="utf-8"))
        block = payload["run_config_file"]
        assert block["path"] == str(path)
        assert block["sha256"] == cfg.run_config_file.sha256
        assert block["content"] == {"train": {"n_envs": 4}}

    def test_no_file_records_null_and_copies_nothing(self, tmp_path):
        from courtside_dynamics.training.artifacts import write_run_config

        cfg = build_train_config("WallBallBootstrap", log_dir=str(tmp_path))
        out = write_run_config(cfg, str(tmp_path))
        assert (
            json.loads(Path(out).read_text(encoding="utf-8"))["run_config_file"]
            is None
        )
        assert not (tmp_path / "run_config.toml").exists()


class TestRequiresAlgo:
    """A file for one algorithm is refused for every other one."""

    PPO_SETUP = (
        Path(courtside_dynamics.__file__).parent / "run_configs/paddle_tennis_ppo.toml"
    )

    @pytest.mark.parametrize("algo", [None, "SAC", "DemoSAC"])
    def test_the_ppo_setup_never_trains_anything_else(self, tmp_path, algo):
        with pytest.raises(ValueError, match="requires PPO.*pass algo='PPO'"):
            build_train_config(
                "PaddleTennis",
                algo=algo,
                log_dir=str(tmp_path),
                config_file=self.PPO_SETUP,
            )

    def test_the_named_algorithm_is_accepted(self, tmp_path):
        config = build_train_config(
            "PaddleTennis",
            algo="ppo",
            log_dir=str(tmp_path),
            seed=0,
            config_file=self.PPO_SETUP,
        )
        assert config.total_timesteps == 983_040
        assert config.run_config_file.requires_algo == "PPO"

    def test_a_file_without_the_key_allows_any(self, tmp_path):
        path = _write(tmp_path, "[train]\nn_envs = 8\n")
        assert load_run_config(path).requires_algo is None

    @pytest.mark.parametrize(
        "text", ['requires_algo = "PP0"', "requires_algo = 1", "[requires_algo]"]
    )
    def test_anything_but_an_algorithm_fails_at_load(self, tmp_path, text):
        with pytest.raises(ValueError, match="requires_algo must be one of"):
            load_run_config(_write(tmp_path, text + "\n"))


def _starter_params():
    from courtside_dynamics.run_config import available_run_configs

    return [
        pytest.param(path, name, id=path.stem)
        for name, path in sorted(available_run_configs().items())
    ]


class TestStarterConfigs:
    """The packaged starters stay loadable and drift-free.

    courtside_dynamics/run_configs/README.md promises that running with a starter file is
    equivalent to running without it -- the file documents the tuning
    surface, it does not fork the calibration. When a recipe changes,
    the matching starter must be updated in the same commit.
    """

    _SKIP_FIELDS = frozenset({"env_fn", "eval_env_fn", "run_config_file"})

    def test_every_recipe_has_a_starter(self):
        from courtside_dynamics.run_config import available_run_configs

        catalog = available_run_configs()
        prefixes = [recipe.name_prefix for recipe in RECIPES.values()]
        assert len(prefixes) == len(set(prefixes)), (
            "recipe name_prefix values must be unique"
        )
        assert set(catalog) == set(RECIPES)
        # And no orphan TOMLs ship without a recipe to consume them.
        package_dir = next(iter(catalog.values())).parent
        stems = {path.stem for path in package_dir.glob("*.toml")}
        # A named setup of a recipe, tested in tests/test_studies.py.
        named = {"paddle_tennis_ppo"}
        orphans = stems - {r.name_prefix for r in RECIPES.values()} - named
        assert not orphans, f"starters without a recipe: {orphans}"

    @pytest.mark.parametrize("toml_path, recipe_name", _starter_params())
    def test_starter_matches_its_recipe_under_the_other_family(
        self, toml_path, recipe_name, tmp_path
    ):
        """A starter is family-safe: under the family its recipe does not
        default to, it resolves exactly like the recipe does (or both
        refuse alike), so its flat [train] table carries no key written
        for one family only."""
        from courtside_dynamics.training.algos import algo_family

        default = algo_family(RECIPES[recipe_name].default_algo)
        other = "SAC" if default == "PPO" else "PPO"

        def build(**kwargs):
            try:
                return build_train_config(
                    recipe_name,
                    algo=other,
                    log_dir=str(tmp_path),
                    seed=0,
                    **kwargs,
                )
            except ValueError as error:
                return f"refused: {error}"

        file_cfg, plain_cfg = build(config_file=toml_path), build()
        if isinstance(plain_cfg, str):
            assert isinstance(file_cfg, str), file_cfg
            return
        assert not isinstance(file_cfg, str), file_cfg
        for field in dataclasses.fields(type(plain_cfg)):
            if field.name in self._SKIP_FIELDS:
                continue
            file_value, plain_value = (
                getattr(cfg, field.name) for cfg in (file_cfg, plain_cfg)
            )
            if isinstance(plain_value, (list, tuple)):
                file_value, plain_value = tuple(file_value), tuple(plain_value)
            assert file_value == plain_value, (
                f"{toml_path.name}: TrainConfig.{field.name} drifted under "
                f"{other}"
            )

    @pytest.mark.parametrize("toml_path, recipe_name", _starter_params())
    def test_starter_matches_its_recipe(
        self, toml_path, recipe_name, tmp_path
    ):
        file_cfg = build_train_config(
            recipe_name, log_dir=str(tmp_path), config_file=toml_path
        )
        plain_cfg = build_train_config(recipe_name, log_dir=str(tmp_path))

        def norm_cfg(value):
            # TOML arrays parse as lists where recipes pin tuples;
            # train() only iterates these, so the shapes are equivalent.
            if isinstance(value, (list, tuple)):
                return tuple(value)
            return value

        for field in dataclasses.fields(type(plain_cfg)):
            if field.name in self._SKIP_FIELDS:
                continue
            assert norm_cfg(getattr(file_cfg, field.name)) == norm_cfg(
                getattr(plain_cfg, field.name)
            ), f"{toml_path.name}: TrainConfig.{field.name} drifted"

        parsed = load_run_config(toml_path)

        def norm(value):
            if isinstance(value, (list, tuple)):
                return tuple(value)
            return value

        if parsed.env:
            env_file, env_plain = file_cfg.env_fn(), plain_cfg.env_fn()
            try:
                for key in parsed.env:
                    assert norm(getattr(env_file, key)) == norm(
                        getattr(env_plain, key)
                    ), f"{toml_path.name}: env.{key} drifted"
            finally:
                env_file.close()
                env_plain.close()

        # The [eval_env] table guards scoring strictness (e.g. the
        # baseline's weak_return_penalty = "none"); compare the built
        # eval envs over every key either layer touches so a drifted
        # starter cannot silently change what evaluation measures.
        eval_keys = set(parsed.env) | set(parsed.eval_env) | set(
            RECIPES[recipe_name].eval_env_overrides
        )
        if eval_keys and plain_cfg.eval_env_fn is not None:
            eval_file = file_cfg.eval_env_fn()
            eval_plain = plain_cfg.eval_env_fn()
            try:
                for key in sorted(eval_keys):
                    assert norm(getattr(eval_file, key)) == norm(
                        getattr(eval_plain, key)
                    ), f"{toml_path.name}: eval_env.{key} drifted"
            finally:
                eval_file.close()
                eval_plain.close()


class TestStarterHelpers:
    def test_copy_starter_config_copies_and_refuses_clobber(self, tmp_path):
        from courtside_dynamics.run_config import (
            available_run_configs,
            copy_starter_config,
        )

        dest = copy_starter_config("WallBallBootstrap", tmp_path / "cfgs")
        assert dest == tmp_path / "cfgs" / "wall_ball_bootstrap.toml"
        assert (
            dest.read_bytes()
            == available_run_configs()["WallBallBootstrap"].read_bytes()
        )
        # The copy is loadable and buildable as-is.
        cfg = build_train_config(
            "WallBallBootstrap", log_dir=str(tmp_path), config_file=dest
        )
        assert cfg.run_config_file is not None

        # Re-running the copy cell after a runtime restart is a no-op
        # while the copy is unedited (byte-identical short-circuit).
        assert (
            copy_starter_config("WallBallBootstrap", tmp_path / "cfgs")
            == dest
        )

        # User edits must never be silently reset...
        dest.write_text("[train]\nn_envs = 2\n", encoding="utf-8")
        with pytest.raises(FileExistsError, match="overwrite=True"):
            copy_starter_config("WallBallBootstrap", tmp_path / "cfgs")
        assert dest.read_text(encoding="utf-8") == "[train]\nn_envs = 2\n"
        # ...unless explicitly requested.
        copy_starter_config(
            "WallBallBootstrap", tmp_path / "cfgs", overwrite=True
        )
        assert b"n_envs = 8" in dest.read_bytes()

    def test_copy_starter_config_unknown_recipe(self, tmp_path):
        from courtside_dynamics.run_config import copy_starter_config

        with pytest.raises(KeyError, match="WallBallBootstrap"):
            copy_starter_config("NoSuchEnv", tmp_path)


    def test_copy_starter_config_rejects_bad_destination_shapes(
        self, tmp_path
    ):
        from courtside_dynamics.run_config import copy_starter_config

        not_a_dir = tmp_path / "iamafile"
        not_a_dir.write_text("x", encoding="utf-8")
        with pytest.raises(NotADirectoryError, match="not a directory"):
            copy_starter_config("WallBallBootstrap", not_a_dir)

        (tmp_path / "wall_ball_bootstrap.toml").mkdir()
        with pytest.raises(IsADirectoryError, match="is a directory"):
            copy_starter_config("WallBallBootstrap", tmp_path)


    def test_court_style_none_sentinel_builds(self, tmp_path):
        # [env] court_style = "none" becomes None via the sentinel; the
        # env accepts it as the "none" style (bare floor).
        path = tmp_path / "style.toml"
        path.write_text('[env]\ncourt_style = "none"\n', encoding="utf-8")
        cfg = build_train_config(
            "WallBallBaseline", log_dir=str(tmp_path), config_file=path
        )
        env = cfg.env_fn()
        try:
            assert env.court_style == "none"
        finally:
            env.close()


def test_policy_kwargs_deep_merges_without_dropping_recipe_keys(tmp_path):
    """Tweaking one key under [train.model_kwargs.policy_kwargs] merges
    onto the recipe's policy_kwargs instead of dropping sibling keys such
    as net_arch."""
    from courtside_dynamics.run_config import merge_train_overrides

    base = {
        "model_kwargs": {
            "learning_rate": 3e-4,
            "policy_kwargs": {"net_arch": [256, 256], "log_std_init": -2.0},
        }
    }
    merged = merge_train_overrides(
        base,
        {"model_kwargs": {"policy_kwargs": {"log_std_init": -1.5}}},
    )
    assert merged["model_kwargs"] == {
        "learning_rate": 3e-4,
        "policy_kwargs": {"net_arch": [256, 256], "log_std_init": -1.5},
    }

    # End-to-end via TOML on a PPO recipe whose algo block sets policy_kwargs.
    toml = _write(
        tmp_path,
        "[train.algo.ppo.model_kwargs.policy_kwargs]\n"
        "log_std_init = -1.5\n",
        "tweak_policy.toml",
    )
    plain = build_train_config("PaddleTennis", algo="PPO", log_dir=str(tmp_path))
    tweaked = build_train_config(
        "PaddleTennis", algo="PPO", log_dir=str(tmp_path), config_file=toml
    )
    expected_pk = {**plain.model_kwargs["policy_kwargs"], "log_std_init": -1.5}
    assert tweaked.model_kwargs["policy_kwargs"] == expected_pk
