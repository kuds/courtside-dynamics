"""The published PaddleTennis studies outlive the task version they ran on."""

import sys
from pathlib import Path

import pytest

from courtside_dynamics.experiments import (
    paddle_ground2,
    paddle_pilot,
    paddle_rewards,
    paddle_selection,
    pilot_training,
    records,
)
from courtside_dynamics.experiments.protocols import RECIPE_PROTOCOLS, get_protocol
from tools import (
    paddle_bound_cost,
    paddle_control_check,
    paddle_long_runs,
    paddle_reach_comparison,
    paddle_shot_comparison,
)

DOCS = Path(__file__).resolve().parents[1] / "docs"


def test_later_protocols_score_the_same_settings_on_a_new_task():
    # The task changed, not how a policy is scored. If a later protocol
    # changes the settings too, this comparison ends, not the frozen values.
    protocol = get_protocol(RECIPE_PROTOCOLS["PaddleTennis"])
    assert protocol.env_kwargs == paddle_ground2.EVALUATION_ENV
    assert protocol.selection_rule() == paddle_ground2.SELECTION_RULE
    assert protocol.fingerprint not in paddle_ground2.FINGERPRINTS.values()


def test_frozen_fingerprints_are_the_published_ones():
    report = records.read_json_object(DOCS / "paddle_reward_report.json")
    assert report["protocols"] == paddle_ground2.FINGERPRINTS


def test_selection_evidence_recounts_without_the_old_protocols():
    with pytest.raises(KeyError, match="unknown evaluation protocol"):
        get_protocol("paddle-npoint@v4")
    assert paddle_selection.recount(DOCS / "paddle_selection_evidence")


@pytest.mark.parametrize(
    "command",
    [
        lambda root: paddle_pilot.freeze(root),
        lambda root: paddle_pilot.freeze(root, comparison=True),
        # The selection, swing and receiving studies register through this.
        lambda root: pilot_training.ppo_registration(),
        lambda root: paddle_rewards.run(root, workers=1, study=None),
        lambda root: paddle_control_check.main(),
        lambda root: paddle_reach_comparison.run(root, "scripted"),
        lambda root: paddle_shot_comparison.run(root, "scripted"),
        lambda root: paddle_long_runs.run(root, "scripted"),
        lambda root: paddle_bound_cost.run(root, "s3-start", root),
    ],
    ids=[
        "pilot",
        "serves",
        "registration",
        "rewards",
        "controls",
        "reach",
        "shot",
        "long",
        "bound",
    ],
)
def test_commands_that_play_refuse_a_later_task(monkeypatch, tmp_path, command):
    monkeypatch.setattr(sys, "argv", ["paddle_control_check.py"])
    root = tmp_path / "study"
    with pytest.raises((ValueError, SystemExit), match=paddle_ground2.TAG):
        command(root)
    assert not root.exists()
