"""Replay a Phase 5B snapshot on the training run's paired confirmation block."""

from __future__ import annotations

from pathlib import Path

from courtside_dynamics.experiments import harness, pilot_training, records, snapshots
from courtside_dynamics.experiments.paddle_ground2 import FINGERPRINTS
from courtside_dynamics.experiments.pilot_analysis import BUDGET, EVAL_FREQ
from courtside_dynamics.experiments.protocols import protocol_for_run
from courtside_dynamics.experiments.select import selection_score

CREDIT_A = "episode_valid_return_count_a_ep_mean"
METRICS = (*pilot_training.KEYS, *pilot_training.SAFETY, CREDIT_A)


def checkpoint(directory: Path, step: int) -> records.VerifiedCheckpoint:
    """Use the policy and observation statistics saved at the scheduled evaluation."""
    if type(step) is not int or step not in range(EVAL_FREQ, BUDGET + 1, EVAL_FREQ):
        raise ValueError(f"unscheduled snapshot step {step!r}")
    model = directory / snapshots.SNAPSHOTS_DIR_NAME / snapshots.model_file_name(step)
    saved = records.resolve_checkpoint(model)
    if saved.step != step or not saved.normalizer_sha256 or not saved.run_id:
        raise ValueError(f"incomplete snapshot at {step}")
    return saved


def confirm(directory: Path, step: int) -> dict[str, float]:
    """Run only the 30 original paired confirmation feeds, regardless of ranking."""
    saved = checkpoint(directory, step)
    protocol = protocol_for_run(directory)
    if protocol.fingerprint != FINGERPRINTS["paddle-npoint@v4"]:
        raise ValueError("expected the standard PaddleTennis v4 evaluation protocol")
    metrics = harness.evaluate(saved.model, saved.normalizer, protocol, block="confirm")
    values = selection_score(metrics, METRICS, label=f"confirmation at {step}")
    result = dict(zip(METRICS, values, strict=True))
    pilot_training._check_batch(result)
    return result
