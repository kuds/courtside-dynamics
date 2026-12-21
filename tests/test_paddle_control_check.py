"""Regression checks for the PaddleTennis control ledger."""

import pytest

from courtside_dynamics.envs._paddle_court import scripted_ground_opponent
from courtside_dynamics.envs.paddle_tennis import PaddleTennisEnv
from courtside_dynamics.envs.tennis_rules import CourtSide
from courtside_dynamics.experiments.reward_ledger import audit_episode


@pytest.mark.parametrize(("horizon", "confirmed"), [(100, 0), (220, 1)])
def test_receiving_point_keeps_a_legal_hit_across_partial_timeout(horizon, confirmed):
    # Seed 1000 produces a legal hit on step 98 and its first landing on 213.
    with PaddleTennisEnv(
        episode_len=horizon, contact_shaping=0.25, reach_shaping=0.25
    ) as env:
        episode = audit_episode(env, scripted_ground_opponent, 1000, CourtSide.B)
    assert episode["partial"] == 1
    assert episode["faults"] == 0
    assert episode["points"] == [
        dict(server="B", hits=1, a=confirmed, b=0, end="partial")
    ]
    assert episode["rew_reach"] > 0
    assert episode["rew_reach_clawback"] == 0
    assert episode["rew_shaping_clawback"] == (-0.25 if confirmed == 0 else 0)
    assert episode["reward"] == pytest.approx(episode["rew_reach"] + 1.25 * confirmed)


@pytest.mark.parametrize("corrupt", ["rebalance", "server", "faults", "hits"])
def test_control_check_refuses_a_corrupt_ledger_even_with_correct_return(
    monkeypatch, corrupt
):
    with PaddleTennisEnv(episode_len=1) as env:
        step = env.step

        def bad_step(action):
            obs, reward, terminated, truncated, info = step(action)
            if corrupt == "rebalance":
                info["rew_return"] += 1
                info["rew_fault"] -= 1
            elif corrupt == "server":
                info["serve_side_is_policy"] = 0
            elif corrupt == "faults":
                info["point_end_ball_net"] = 1
            else:
                info["episode_legal_hit_count_a"] += 1
            return obs, reward, terminated, truncated, info

        monkeypatch.setattr(env, "step", bad_step)
        with pytest.raises(ValueError, match="seed 1000 step 1"):
            audit_episode(env, scripted_ground_opponent, 1000, CourtSide.A)
