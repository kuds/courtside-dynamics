"""Compare the two PaddleTennis reach rewards on matched PPO training seeds.

The plan, its decision rule and the results are in
docs/paddle_reach_reward.md. Each job trains one policy from scratch with
the shipped PaddleTennis recipe and changes only ``reach_mode``. Two jobs
with the same profile and seed start from the same network.

Usage, one CPU thread per job, from a clean clone that stays untouched
until the last job has started::

    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=$PWD/src
    python tools/paddle_reach_comparison.py run DIR tuned-approach-1
    python tools/paddle_reach_comparison.py report DIR --write docs/paddle_reach_evidence.json
    python tools/paddle_reach_comparison.py report --read docs/paddle_reach_evidence.json

``run`` trains and then scores one job, and refuses uncommitted code. A
job directory is used once. ``report`` refuses jobs from different
revisions and marks the comparison incomplete until every job is scored.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from courtside_dynamics.envs._paddle_court import scripted_ground_opponent
from courtside_dynamics.envs.paddle_tennis import PaddleTennisEnv
from courtside_dynamics.experiments import paddle_ground2, records
from courtside_dynamics.experiments.harness import run_artifacts
from courtside_dynamics.recipes import RECIPES, build_train_config, make_env_fn
from courtside_dynamics.seed_ledger import REACH_COMPARISON, validate_seed_range
from courtside_dynamics.training import TrainConfig, train
from courtside_dynamics.training.algos import CheckpointPolicy
from courtside_dynamics.training.artifacts import _git_dirty
from courtside_dynamics.training.paddle_diagnosis import EpisodeTrace, run_episode

try:
    from tools._checkout import checkout_package_mismatch
except ModuleNotFoundError:  # invoked via python tools/paddle_reach_comparison.py
    from _checkout import checkout_package_mismatch  # type: ignore[no-redef]

SCHEMA = "paddle-reach-comparison/1"
PROFILES = ("tuned", "recipe")
MODES = ("bounce", "approach")
#: Training seeds. Their evaluation streams start 1,000,000 higher.
SEEDS = {"1": 15_001_000, "2": 15_002_000, "3": 15_003_000}
JOBS = tuple(f"{p}-{m}-{s}" for p in PROFILES for s in SEEDS for m in MODES)
SCRIPTED = "scripted"
STEPS = 983_040  # 120 rollouts of 8 x 1,024, the PPO pilot's budget
HALF = STEPS // 2
FIRST, LAST = REACH_COMPARISON
EPISODES = LAST - FIRST + 1
#: Per episode and A role: points, points with a legal A hit, points whose
#: first A shot crossed the net, landed in, and points with a second hit.
COUNTS = ("points", "k1", "crossed", "landed", "k2")
ROLES = ("receiving", "serving")
#: The decision rule for the primary measure, receiving k=1 at STEPS.
MINIMUM_GAIN = 0.20
DRAWS, DRAW_SEED = 10_000, 732


def config(job: str, directory: Path) -> TrainConfig:
    """The recipe's PPO run, with one reward option and sparse evaluation."""
    profile, mode, pair = job.split("-")
    model = dict(RECIPES["PaddleTennis"].algo_cfg["PPO"]["model_kwargs"])
    if profile == "tuned":
        # The settings of docs/repo_review_20261221.md, section 3.2.
        model |= {"target_kl": None, "gamma": 0.995, "batch_size": 1024}
        model["policy_kwargs"] = {
            "log_std_init": -1.0,
            "ortho_init": True,
            "net_arch": [256, 256],
        }
    return build_train_config(
        "PaddleTennis",
        algo="PPO",
        log_dir=str(directory),
        env_fn=make_env_fn("PaddleTennis", env_overrides={"reach_mode": mode}),
        model_kwargs=model,
        seed=SEEDS[pair],
        n_envs=8,
        vec_env="dummy",
        eval_n_envs=1,
        total_timesteps=STEPS,
        # Scoring happens afterwards. These evaluations only make the
        # trainer save the halfway policy.
        eval_freq=HALF,
        n_eval_episodes=2,
        snapshot_evals=True,
        early_stop_patience=None,
        early_stop_degenerate_evals=0,
        checkpoint_freq=0,
        checkpoint_diagnosis=None,
        record_video=False,
        video_freq=0,
    )


def score(
    policy: Callable[[np.ndarray], np.ndarray],
    seeds: tuple[int, int] = REACH_COMPARISON,
    more: Callable[[list[EpisodeTrace]], Mapping[str, Any]] | None = None,
    env_class: type[PaddleTennisEnv] = PaddleTennisEnv,
) -> dict[str, Any]:
    """Play a comparison's own episodes on the unshaped evaluation task.

    ``more`` reads an episode's points and adds to its row. ``env_class`` is
    the task, for a policy that was not trained on today's.
    """
    start, last = seeds
    validate_seed_range(start, last - start + 1, allow=(seeds,))
    env = env_class(**paddle_ground2.EVALUATION_ENV)
    episodes = []
    try:
        for index, seed in enumerate(range(start, last + 1)):
            points, _ = run_episode(env, policy, seed, first_server="ab"[index % 2])
            if points[-1].episode_end != "timeout":
                raise ValueError(f"seed {seed} ended early or unsafely")
            row: dict[str, Any] = {
                "returns": points[-1].episode_valid_return_count_a,
                "rally_returns": points[-1].episode_rally_returns_a,
            }
            for role, serving in zip(ROLES, (False, True), strict=True):
                own = [p for p in points if p.serve_side_is_policy == serving]
                first = [p.first_return or {} for p in own]
                row[role] = [
                    len(own),
                    sum(p.policy_hits >= 1 for p in own),
                    sum(bool(f.get("crossed")) for f in first),
                    sum(bool(f.get("landed_in")) for f in first),
                    sum(p.policy_hits >= 2 for p in own),
                ]
            episodes.append(row | dict(more(points)) if more else row)
    finally:
        env.close()
    return {"seed_start": start, "episodes": episodes}


def run(root: Path, job: str) -> None:
    """Train and score one job, writing ``DIR/JOB/score.json`` last."""
    problem = (
        checkout_package_mismatch(Path(__file__).resolve().parents[1])
        or paddle_ground2.task_problem()
    )
    if problem or _git_dirty() is not False:
        raise SystemExit(problem or "commit the code before running a job")
    folder = root / job
    folder.mkdir(parents=True)
    result: dict[str, Any] = {"schema": SCHEMA, "job": job}
    if job == SCRIPTED:
        result["scores"] = {"0": score(scripted_ground_opponent)}
    else:
        directory = folder / "train"
        train(config(job, directory))
        record = records.read_json_object(directory / records.RUN_RECORD_NAME)
        if record["budget"]["trained_timesteps"] != STEPS:
            raise ValueError(f"{job} stopped before {STEPS} steps")
        artifacts, problems = run_artifacts(directory, ("snapshots",))
        if problems or [a.step for a in artifacts] != [HALF, STEPS]:
            raise ValueError(f"{job} has missing or damaged snapshots: {problems}")
        # The snapshot at STEPS precedes the last update. Score the final
        # model instead, the policy that training ends with.
        policies = {
            HALF: directory / artifacts[0].model,
            STEPS: directory / "model" / "final_model.zip",
        }
        result |= {
            "git": record["git"],
            "seed": record["seeds"]["requested"]["seed"],
            "scores": {
                str(step): score(
                    CheckpointPolicy(
                        records.resolve_checkpoint(model), PaddleTennisEnv, algo="PPO"
                    )
                )
                for step, model in policies.items()
            },
        }
    records.write_json_atomic(folder / "score.json", result)


def rates(scored: Mapping[str, Any]) -> dict[str, float]:
    """Pool the episodes of one scored policy into shares of points."""
    episodes = scored["episodes"]
    result = {
        key: float(np.mean([e[key] for e in episodes]))
        for key in ("returns", "rally_returns")
    }
    for role in ROLES:
        total = np.sum([e[role] for e in episodes], axis=0)
        for name, count in zip(COUNTS[1:], total[1:], strict=True):
            result[f"{role}_{name}"] = float(count / total[0])
    return result


def difference(bounce: Mapping[str, Any], approach: Mapping[str, Any]) -> dict[str, Any]:
    """Receiving k=1, approach minus bounce, on the same evaluation episodes.

    The interval resamples episodes. It covers evaluation noise for this
    one pair of policies, not the variation between training seeds.
    """
    counts = np.array(
        [[e["receiving"][:2] for e in arm["episodes"]] for arm in (approach, bounce)]
    )
    draws = np.random.default_rng(DRAW_SEED).integers(
        counts.shape[1], size=(DRAWS, counts.shape[1])
    )
    total = counts.sum(axis=1)
    sampled = counts[:, draws].sum(axis=2)
    share = sampled[..., 1] / sampled[..., 0]
    return {
        "gain": float(total[0, 1] / total[0, 0] - total[1, 1] / total[1, 0]),
        "ci95": np.quantile(share[0] - share[1], [0.025, 0.975]).tolist(),
    }


def verdict(gains: list[float]) -> str:
    """The pre-stated rule: every seed gains, and the mean gain is large."""
    if len(gains) != len(SEEDS):
        return "INCOMPLETE"
    if min(gains) > 0 and float(np.mean(gains)) >= MINIMUM_GAIN:
        return "SUPPORTED"
    return "NOT SUPPORTED"


def collect(root: Path) -> dict[str, Any]:
    """Read every finished job and check they came from one clean revision."""
    jobs = {}
    for job in (SCRIPTED, *JOBS):
        path = root / job / "score.json"
        if path.is_file():
            row = records.read_json_object(path)
            if row["schema"] != SCHEMA or row["job"] != job:
                raise ValueError(f"{path} is not {job}'s score")
            jobs[job] = row
    revisions = {json.dumps(r["git"], sort_keys=True) for r in jobs.values() if "git" in r}
    if len(revisions) > 1 or any(json.loads(r)["dirty"] for r in revisions):
        raise ValueError(f"jobs come from mixed or uncommitted code: {revisions}")
    return {"schema": SCHEMA, "steps": STEPS, "jobs": jobs}


def report(evidence: Mapping[str, Any]) -> str:
    """The results as Markdown tables, one per PPO profile."""
    jobs = evidence["jobs"]

    def row(label: str, scored: Mapping[str, Any]) -> str:
        r = rates(scored)
        return (
            f"| {label} | {r['receiving_k1']:.1%} | {r['receiving_crossed']:.1%} | "
            f"{r['receiving_landed']:.1%} | {r['receiving_k2']:.1%} | "
            f"{r['serving_k1']:.1%} | {r['serving_crossed']:.1%} | "
            f"{r['returns']:.2f} | "
            f"{r['rally_returns']:.2f} |"
        )

    lines = []
    for profile in PROFILES:
        lines += [
            f"**{profile} PPO settings**",
            "",
            "| Reward, seed, steps | Receiving k=1 | First shot crossed | First shot in "
            "| Receiving k=2 | Serving k=1 | Serving, first shot crossed "
            "| A's returns | Rally returns |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for step in (HALF, STEPS):
            for mode in MODES:
                for pair in SEEDS:
                    job = jobs.get(f"{profile}-{mode}-{pair}")
                    if job:
                        lines.append(
                            row(f"{mode} {pair}, {step:,}", job["scores"][str(step)])
                        )
        if SCRIPTED in jobs:
            lines.append(row("scripted player", jobs[SCRIPTED]["scores"]["0"]))
        gains = []
        lines.append("")
        for pair in SEEDS:
            arms = [jobs.get(f"{profile}-{mode}-{pair}") for mode in MODES]
            if arms[0] and arms[1]:
                d = difference(*(a["scores"][str(STEPS)] for a in arms if a))
                gains.append(d["gain"])
                low, high = d["ci95"]
                lines.append(
                    f"- Seed {pair}: {d['gain']:+.1%} receiving k=1 "
                    f"[{low:+.1%}, {high:+.1%}]"
                )
        mean = f", mean gain {np.mean(gains):+.1%}" if gains else ""
        lines += [f"- **{verdict(gains)}**{mean}", ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    commands = parser.add_subparsers(dest="command", required=True)
    launch = commands.add_parser("run", help="train and score one job")
    launch.add_argument("root", type=Path)
    launch.add_argument("job", choices=(SCRIPTED, *JOBS))
    show = commands.add_parser("report", help="print the tables")
    show.add_argument("root", type=Path, nargs="?")
    show.add_argument("--read", type=Path, help="use saved evidence instead of DIR")
    show.add_argument("--write", type=Path, help="save DIR's scores as evidence")
    args = parser.parse_args(argv)
    if args.command == "run":
        run(args.root, args.job)
        return
    if (args.root is None) == (args.read is None):
        parser.error("report needs a run directory or --read, not both")
    evidence = records.read_json_object(args.read) if args.read else collect(args.root)
    if args.write:
        args.write.write_text(
            json.dumps(evidence, separators=(",", ":"), sort_keys=True) + "\n"
        )
    print(report(evidence))


if __name__ == "__main__":
    main()
