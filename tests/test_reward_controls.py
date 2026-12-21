"""Behavioral checks for the fixed first-shot reward controls."""

import numpy as np
import pytest

from courtside_dynamics.envs.paddle_tennis import PaddleTennisEnv
from courtside_dynamics.experiments.reward_controls import CONTROLS, control
from courtside_dynamics.training.paddle_diagnosis import run_episode


@pytest.mark.parametrize("server", ["a", "b"])
def test_first_shot_controls_share_feed_and_ground_approach(server):
    traces = {}
    actions = {}
    launches = {}
    with PaddleTennisEnv(points_per_episode=1) as env:
        for name in CONTROLS:
            policy = control(name, env)
            actions[name] = []

            def observe(obs, player=policy, key=name):
                if not actions[key]:
                    launches[key] = obs.copy()
                action = player(obs)
                actions[key].append(action)
                return action

            (trace,), _ = run_episode(env, observe, 1000, first_server=server)
            traces[name] = trace
            np.testing.assert_array_equal(launches[name], launches["wait"])

    assert traces["wait"].ender == "policy_never_reached"
    assert not traces["wait"].first_return["contact"]
    assert traces["early_volley"].ender == "policy_volley_fault"
    assert traces["early_volley"].policy_hits == 0
    assert traces["legal_out"].first_return["outcome"] == "out"
    assert traces["return_in"].first_return["outcome"] == "in"
    assert traces["legal_out"].policy_hits == traces["return_in"].policy_hits == 1

    # The same bounce and paddle approach precede the two ground strokes.
    # Only the forward target changes at their first differing action.
    gaps = [
        traces[name].first_return["bounce_gap_xy_m"]
        for name in ("legal_out", "return_in")
    ]
    assert gaps[0] is not None and gaps[0] == gaps[1]
    for hard, soft in zip(actions["legal_out"], actions["return_in"], strict=False):
        if not np.array_equal(hard, soft):
            np.testing.assert_array_equal(hard[1:], soft[1:])
            assert hard[0] > soft[0]
            break
    else:
        pytest.fail("ground strokes never differed")


def test_return_control_rearms_on_relaunch():
    with PaddleTennisEnv(points_per_episode=None) as env:
        traces, _ = run_episode(env, control("return_in", env), 1000, first_server="b")
    assert sum(t.policy_hits for t in traces) >= 2
    assert all(t.policy_hits <= 1 for t in traces)


def test_invalid_control_and_unsupported_rules():
    with PaddleTennisEnv() as env:
        with pytest.raises(ValueError, match="unknown reward control"):
            control("unknown", env)
    with PaddleTennisEnv(volley_rule="legal") as env:
        with pytest.raises(ValueError, match="volley fault"):
            control("early_volley", env)
