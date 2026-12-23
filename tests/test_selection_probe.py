"""The Phase 5D probe must use the paired block and the exact scheduled save."""

from __future__ import annotations

import pytest

from courtside_dynamics.experiments import pilot_training, records, serve_training
from courtside_dynamics.experiments import selection_probe as probe
from courtside_dynamics.experiments.pilot_analysis import BUDGET, EVAL_FREQ
from courtside_dynamics.experiments.protocols import resolve_seed_block
from tests._helpers import reopen_paddle_ground2


def test_probe_reuses_run_confirmation_seeds_and_snapshot_normalizer(
    tmp_path, monkeypatch
):
    cfg = serve_training.build_job("straight-2", tmp_path)
    config = records.read_json_object(pilot_training.write_run_config(cfg, tmp_path))
    model = tmp_path / "snapshots/snapshot_753664_steps.zip"
    norm = model.with_name("snapshot_vecnormalize_753664_steps.pkl")
    saved = records.VerifiedCheckpoint(
        model, norm, "policy", "statistics", config, 753664, True, run_id="test"
    )

    def resolve(path):
        assert path == model
        return saved

    batch = {
        **dict.fromkeys(probe.METRICS, 0.0),
        "episode_length": 1500.0,
        pilot_training.FIRST_SERVE: 0.5,
        "episode_reward_mean": -2.0,
        probe.CREDIT_A: 0.2,
        "unrelated": 1.0,
    }

    def evaluate(path, normalizer, protocol, *, block):
        assert (path, normalizer, block) == (model, norm, "confirm")
        seeds = resolve_seed_block(protocol, run_config=config, blocks=(block,))
        assert seeds.for_block(protocol, block) == 13_102_000
        assert protocol.env_kwargs["serve_config"] is None
        return batch

    monkeypatch.setattr(records, "resolve_checkpoint", resolve)
    monkeypatch.setattr(probe.harness, "evaluate", evaluate)
    with pytest.raises(ValueError, match="v4 evaluation protocol"):
        probe.confirm(tmp_path, 753664)  # a run on the current task
    reopen_paddle_ground2(monkeypatch)
    assert probe.confirm(tmp_path, 753664) == {key: batch[key] for key in probe.METRICS}
    batch["rew_unsafe_ep_sum_mean"] = -1
    with pytest.raises(ValueError, match="unsafe"):
        probe.confirm(tmp_path, 753664)
    batch[probe.CREDIT_A] = float("nan")
    with pytest.raises(ValueError, match=probe.CREDIT_A):
        probe.confirm(tmp_path, 753664)


@pytest.mark.parametrize("step", [0, EVAL_FREQ + 1, BUDGET + EVAL_FREQ])
def test_probe_rejects_unscheduled_steps_before_loading(tmp_path, step):
    with pytest.raises(ValueError, match="unscheduled"):
        probe.checkpoint(tmp_path, step)
