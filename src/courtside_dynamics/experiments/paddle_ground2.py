"""The task version and evaluation behind the published PaddleTennis studies.

The studies from docs/paddle_ppo_pilot.md to docs/paddle_bound_cost.md
played ``paddle-tennis-ground/2`` and were scored under the v4 protocols.
These literals keep their evidence countable after a later task version
removes those protocols. Never update them to a newer version.
"""

from __future__ import annotations

from typing import Any

from courtside_dynamics.envs.paddle_tennis import PaddleTennisEnv
from courtside_dynamics.experiments.select import SelectionRule

TASK_ID = "paddle-tennis-ground/2"
#: The last commit with this task, and its git tag.
COMMIT = "a614266"
TAG = "paddle-tennis-ground-2-final"
#: The v4 protocols, as the plans and reports record them.
FINGERPRINTS = {
    "paddle-npoint@v4": (
        "326535bca06a59bf4c99b4e7a0ebda81e7151c241df9ee9d49994b169186a8a6"
    ),
    "paddle-shaped@v4": (
        "705da0ff18c975440bd5834e3d21260574db5d2b5bc89685722d9a95e34490d7"
    ),
}
#: How ``paddle-npoint@v4`` picks a checkpoint.
SELECTION_RULE = SelectionRule(
    keys=("episode_rally_returns_a_ep_mean", "success_rate", "episode_reward_mean"),
    min_deltas=(0.5 / 30, 0.5 / 30, 0.25),
    confirm=True,
)
#: The environment settings of ``paddle-npoint@v4``.
EVALUATION_ENV: dict[str, Any] = {
    "episode_len": 1500,
    "serve_config": None,
    "opponent_controller": None,
    "court_style": "diagnostic",
    "volley_rule": "fault",
    "return_reward": 1.0,
    "fault_penalty": 1.0,
    "unsafe_physics_penalty": 2.0,
    "contact_shaping": 0.0,
    "reach_shaping": 0.0,
    "reach_shaping_radius": 3.0,
    "hold_shaping": 0.0,
    "hold_shaping_travel": 4.0,
    "points_per_episode": None,
    "drill_library": None,
    "drill_fraction": 0.0,
    "drill_context": "feed",
    "deep_contact_depth": 5.5,
    "render_mode": "rgb_array",
}


def task_problem() -> str | None:
    """Why these studies cannot train or play any more, if so."""
    if PaddleTennisEnv.task_id == TASK_ID:
        return None
    return (
        f"this study ran on {TASK_ID}, but PaddleTennis is now "
        f"{PaddleTennisEnv.task_id}. To run it, check out the git tag {TAG} "
        f"(commit {COMMIT})"
    )
