"""Measure the pass marks of the next PaddleTennis version.

docs/design_paddle_tennis_ground3.md lists the marks. The scripted player
that belongs to a task plays both sides, on seeds that only this tool uses.

Usage::

    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    python tools/paddle_task_marks.py run limit marks/limit.json
    python tools/paddle_task_marks.py report marks/*.json

``run`` measures one task in about two minutes. ``today`` is the task that
the new version replaces, and the other names are the arms of the control
test. ``report`` prints a table and says which marks each task misses.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from courtside_dynamics.envs._paddle_trials import (
    FORWARD_LIMIT,
    FULL_SPEED,
    TRIAL_ENVS,
)
from courtside_dynamics.envs.paddle_tennis import PaddleTennisEnv
from courtside_dynamics.envs.tennis_rules import CourtSide, RallyStateMachine
from courtside_dynamics.experiments import records
from courtside_dynamics.seed_ledger import PASS_MARKS

try:
    from tools import paddle_reach_comparison as reach
except ModuleNotFoundError:  # invoked via python tools/paddle_task_marks.py
    import paddle_reach_comparison as reach  # type: ignore[no-redef]

TODAY = "today"
TASKS: dict[str, type[PaddleTennisEnv]] = {TODAY: PaddleTennisEnv, **TRIAL_ENVS}
TOP_SPEED = {"limit": FORWARD_LIMIT, "speed": FULL_SPEED}
#: 50 legal shots by A that land 6.0-6.45 m deep and within 2 m of the
#: centre, with both paddles as they stood in a scripted rally on today's task.
DEEP_SHOTS = Path(__file__).with_name("paddle_deep_shots.json")
SERVES = 56
HEIGHTS = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
TIMINGS = 20
GRAVITY = 9.81


def must_hit(observation: np.ndarray) -> bool:
    """A live ball has bounced on this side and is this player's to return."""
    return bool(observation[33] >= 1 and observation[29] > 0 and observation[30] > 0)


def full_forward(env: PaddleTennisEnv, server: str) -> int:
    """Serves that A returns by holding full forward from the bounce to its hit."""
    returned = 0
    for seed in range(PASS_MARKS[0], PASS_MARKS[0] + SERVES):
        observation, _ = env.reset(seed=seed, options={"serve_side": server})
        waiting, holding, done = True, False, False
        while not done:
            action = env.scripted_player(observation)
            holding = holding or must_hit(observation)
            if waiting and holding:
                action[0] = 1.0
            observation, _, ended, late, info = env.step(action)
            waiting = waiting and not info["event_valid_racket_hit_a"]
            if info["event_valid_return_a"]:
                returned += 1
                break
            done = ended or late
    return returned


def deep_shots(env: PaddleTennisEnv) -> int:
    """How many of the committed deep shots the opponent returns.

    Each shot starts a point as a feed from A. A then stands still.
    """
    returned = 0
    env.reset(seed=PASS_MARKS[0])
    for shot in json.loads(DEEP_SHOTS.read_text()):
        env.set_state(np.array(shot["qpos"]), np.array(shot["qvel"]))
        env._rules = RallyStateMachine(
            serving_side=CourtSide.A, rules=env._rally_rules, court=env._rules.court
        )
        env._event_sampler.reset(env.data, ball_side=CourtSide.A)
        hold = env.data.ctrl.copy()
        hold[:3] = np.array(shot["qpos"][:3])
        for step in range(500):
            observation = env.observation_for_side(CourtSide.B)
            env._apply_side_action(
                CourtSide.B, np.clip(env.scripted_player(observation), -1.0, 1.0)
            )
            env.data.ctrl[:3] = hold[:3]
            env.step_number = step
            env._step_mujoco_simulation(None, env.frame_skip)
            batch = env._latest_event_batch
            assert batch is not None
            now = env._rules.advance(batch.events, contact_peaks=batch.contact_peaks)
            if CourtSide.B in now.confirmed_returns:
                returned += 1
            if CourtSide.B in now.confirmed_returns or now.terminated_now:
                break
    return returned


def top_speed(env: PaddleTennisEnv) -> float:
    """The fastest A's paddle moves forward from its back edge, without a ball."""
    env.reset(seed=PASS_MARKS[0])
    qpos, qvel = env.data.qpos.copy(), np.zeros(env.model.nv)
    qpos[0] = env.model.joint("player_a_slide_x").range[0]
    qpos[env._ball_qposadr : env._ball_qposadr + 3] = (0.0, 10.0, 5.0)
    env.set_state(qpos, qvel)
    fastest = 0.0
    for _ in range(80):
        env._apply_side_action(CourtSide.A, np.array([1.0, 0.0, 0.0]))
        mujoco.mj_step(env.model, env.data, env.frame_skip)
        fastest = max(fastest, float(env._paddles[CourtSide.A].velocity(env.data)[0]))
    return fastest


def rebounds(env: PaddleTennisEnv) -> list[list[float]]:
    """Speed kept by a ball dropped on the court, one row per height.

    The 20 timings of a height differ in where the first contact falls
    inside a physics step.
    """
    model, data = env.model, env.data
    q, u = env._ball_qposadr, env._ball_dofadr
    rows = []
    for height in HEIGHTS:
        speed = math.sqrt(2 * GRAVITY * height)
        row = []
        for timing in range(TIMINGS):
            mujoco.mj_resetData(model, data)
            gap = 0.02 + timing * 1e-4 * speed
            data.qpos[q : q + 4] = (-3.0, 2.5, 0.07 + gap, 1.0)
            data.qvel[u + 2] = -math.sqrt(speed**2 - 2 * GRAVITY * gap)
            touched = False
            while True:
                mujoco.mj_step(model, data)
                contact = any(
                    data.contact[i].efc_address >= 0 for i in range(data.ncon)
                )
                touched = touched or contact
                if touched and not contact and data.qvel[u + 2] > 0:
                    break
            risen = data.qpos[q + 2] - 0.07
            row.append(math.sqrt(data.qvel[u + 2] ** 2 + 2 * GRAVITY * risen) / speed)
        rows.append(row)
    return rows


def relative_speed(env: PaddleTennisEnv, today: PaddleTennisEnv) -> float:
    """Simulated steps per CPU second, as a share of today's task."""
    ratios = []
    for repeat in range(8):
        spent = []
        for each in (today, env):
            observation, _ = each.reset(seed=PASS_MARKS[0] + repeat)
            start = time.process_time()
            for _ in range(700):
                observation = each.step(each.scripted_player(observation))[0]
            spent.append(time.process_time() - start)
        ratios.append(spent[0] / spent[1])
    return float(np.median(ratios))


def measure(name: str) -> dict[str, Any]:
    task = TASKS[name]
    scored = reach.score(task.scripted_player, PASS_MARKS, env_class=task)
    rates = reach.rates(scored)
    result: dict[str, Any] = {
        "task": name,
        "task_id": task.task_id,
        # The score refuses an episode that ends before its time limit.
        "unsafe": 0,
        "rally_returns": rates["rally_returns"],
        "first_in": rates["receiving_landed"],
        "second_hit": rates["receiving_k2"],
    }
    with task(points_per_episode=1) as env:
        if name in TOP_SPEED:
            result["full_forward"] = [full_forward(env, server) for server in "ba"]
            result["top_speed"] = top_speed(env)
        result["deep_shots"] = deep_shots(env)
        kept = np.array(rebounds(env))
        result["rebound"] = float(kept.mean())
        result["rebound_spread"] = float(kept.std(axis=1).max())
    if name != TODAY:
        with (
            task(points_per_episode=None) as env,
            PaddleTennisEnv(points_per_episode=None) as today,
        ):
            result["speed"] = relative_speed(env, today)
    return result


def misses(row: Mapping[str, Any], today: float) -> list[str]:
    """The marks that one task does not reach."""
    checks = {
        "rally returns": row["rally_returns"] >= max(4.1, today),
        "first shot in": row["first_in"] >= 0.85,
        "second hit": row["second_hit"] >= 0.75,
        "unsafe endings": row["unsafe"] == 0,
        "deep shots": row["deep_shots"] >= 30,
        "average rebound": 0.60 <= row["rebound"] <= 0.64,
        "rebound spread": row["rebound_spread"] <= 0.005,
        "simulation speed": row["speed"] >= 0.9,
    }
    if row["task"] in TOP_SPEED:
        serves = row["full_forward"]
        checks["full forward"] = serves[0] >= 54 and serves[1] >= 52
        checks["top speed"] = abs(row["top_speed"] - TOP_SPEED[row["task"]]) <= 0.1
    return [name for name, passed in checks.items() if not passed]


def report(rows: list[Mapping[str, Any]]) -> str:
    """One line per task. ``today`` is the reference, so it has no verdict."""
    (today,) = [row["rally_returns"] for row in rows if row["task"] == TODAY]
    lines = [
        "| Task | Rally returns | First shot in | Second hit | Unsafe | Deep shots "
        "| Full forward | Top speed | Rebound | Spread | Speed | Marks missed |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        verdict = (
            "–" if row["task"] == TODAY else ", ".join(misses(row, today)) or "none"
        )
        forward = " and ".join(map(str, row.get("full_forward", ()))) or "–"
        top = f"{row['top_speed']:.2f}" if "top_speed" in row else "–"
        speed = f"{row['speed']:.2f}" if "speed" in row else "–"
        lines.append(
            f"| {row['task']} | {row['rally_returns']:.2f} | {row['first_in']:.1%} | "
            f"{row['second_hit']:.1%} | {row['unsafe']} | {row['deep_shots']} | "
            f"{forward} | {top} | {row['rebound']:.3f} | {row['rebound_spread']:.4f} | "
            f"{speed} | {verdict} |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    commands = parser.add_subparsers(dest="command", required=True)
    launch = commands.add_parser("run", help="measure one task")
    launch.add_argument("task", choices=tuple(TASKS))
    launch.add_argument("output", type=Path)
    show = commands.add_parser("report", help="print the table")
    show.add_argument("files", type=Path, nargs="+", help="one task or a list each")
    args = parser.parse_args(argv)
    if args.command == "run":
        args.output.parent.mkdir(parents=True, exist_ok=True)
        records.write_json_atomic(args.output, measure(args.task))
    else:
        rows: list[Mapping[str, Any]] = []
        for path in args.files:
            saved = json.loads(path.read_text())
            rows += saved if isinstance(saved, list) else [saved]
        print(report(rows))


if __name__ == "__main__":
    main()
