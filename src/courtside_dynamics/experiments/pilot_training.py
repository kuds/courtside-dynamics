"""Freeze a PPO pilot, capture the actual confirmation draws and replay selection."""

from __future__ import annotations

import csv
import dataclasses
import math
import os
import platform
import tempfile
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import numpy as np
from gymnasium import Wrapper
from stable_baselines3.common.callbacks import BaseCallback

from courtside_dynamics.callbacks.info_dict_eval import InfoDictEvalCallback
from courtside_dynamics.experiments import paddle_ground2, pilot_analysis, records
from courtside_dynamics.experiments.harness import run_artifacts
from courtside_dynamics.experiments.pilot_analysis import (
    BENCHMARK,
    BUDGET,
    EPISODES,
    EVAL_FREQ,
    FRESH,
    HORIZON,
    JOBS,
)
from courtside_dynamics.experiments.protocols import from_train_config, protocol_for_run
from courtside_dynamics.experiments.select import (
    SELECTION_RULE_VERSION,
    Decision,
    SelectionRule,
)
from courtside_dynamics.recipes import build_train_config
from courtside_dynamics.seed_ledger import PPO_FRESH_BLOCKS, validate_seed_range
from courtside_dynamics.training.artifacts import write_run_config
from courtside_dynamics.training.train import TrainConfig, resolve_seed_plan

SCHEMA = "paddle-ppo-pilot/2"
TRACE = "reports/pilot_selection.json"
KEYS = ("episode_rally_returns_a_ep_mean", "success_rate", "episode_reward_mean")
FIRST_SERVE = "initial_serve_side_is_policy_ep_mean"
SAFETY = (
    "episode_length",
    "term_nonfinite_ep_mean",
    "rew_unsafe_ep_sum_mean",
    FIRST_SERVE,
)
SERVERS = "ab"


class AlternateFirstServe(Wrapper):
    """Training-only reset schedule independent of in-episode relaunches."""

    _episode = 0

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self._episode = 0
        if options and "serve_side" in options:
            raise ValueError("training first serves already follow a fixed schedule")
        first = SERVERS[self._episode % len(SERVERS)]
        observation, info = self.env.reset(
            seed=seed, options={**(options or {}), "serve_side": first}
        )
        self._episode += 1
        return observation, info


def budget(name: str) -> int:
    return EVAL_FREQ if name == BENCHMARK else BUDGET


def build_job(name: str, directory: Path) -> TrainConfig:
    """Use the PPO profile unchanged, including the recipe's training shaping."""
    return ppo_job(
        directory, seed=8_000_000 + JOBS.index(name) * 1_000, steps=budget(name)
    )


def ppo_job(directory: Path, *, seed: int, steps: int) -> TrainConfig:
    """One CPU profile for the original pilot and its matched follow-ups."""
    return build_train_config(
        "PaddleTennis",
        algo="PPO",
        log_dir=str(directory),
        seed=seed,
        n_envs=8,
        vec_env="dummy",
        eval_n_envs=1,
        require_device=None,
        total_timesteps=steps,
        eval_freq=EVAL_FREQ,
        n_eval_episodes=EPISODES,
        early_stop_patience=None,
        early_stop_degenerate_evals=0,
        snapshot_evals=True,
        checkpoint_freq=0,
        checkpoint_diagnosis=None,
        record_video=False,
        video_freq=0,
        eval_verbose=1,
    )


def _profile(config: dict[str, Any]) -> dict[str, Any]:
    # These per-job fields are checked against the allocation separately.
    training = dict(config["train_config"])
    for key in ("seed", "total_timesteps", "log_dir"):
        del training[key]
    return {
        "train_config": training,
        **{
            key: config[key]
            for key in (
                "env",
                "evaluation_env",
                "algorithm",
                "versions",
                "git_sha",
                "comparability_key",
            )
        },
    }


def pilot_allocations() -> tuple[dict[str, Any], set[int]]:
    """Reserve the full pilot schedule, including the conditional jobs."""
    jobs = {}
    assigned: set[int] = set()
    for name in JOBS:
        job = build_job(name, Path("."))
        plan = resolve_seed_plan(job)
        for label, first, count in plan.allocations():
            block = range(first, first + count)
            if not assigned.isdisjoint(block):
                raise ValueError(f"overlapping {name} {label} seeds")
            assigned.update(block)
        if name in FRESH:
            low, high = FRESH[name]
            validate_seed_range(low, EPISODES, allow=PPO_FRESH_BLOCKS)
            if high - low + 1 != EPISODES or not assigned.isdisjoint(
                range(low, high + 1)
            ):
                raise ValueError(f"invalid {name} fresh block")
            assigned.update(range(low, high + 1))
        jobs[name] = {
            "steps": budget(name),
            "seeds": dataclasses.asdict(plan),
            "fresh_inclusive": FRESH.get(name),
        }

    return jobs, assigned


def job_profile(cfg: TrainConfig) -> dict[str, Any]:
    """Capture settings through the same config writer used during training."""
    with tempfile.TemporaryDirectory() as temporary:
        return _profile(records.read_json_object(write_run_config(cfg, temporary)))


def ppo_registration() -> dict[str, Any]:
    """Pin the corrected task, protocol, software and host for CPU PPO.

    Every study that trains or replays these policies calls this before
    its first episode, so all of them stop here once the task moves on.
    """
    if problem := paddle_ground2.task_problem():
        raise ValueError(problem)
    cfg = build_job(JOBS[1], Path("."))
    profile = job_profile(cfg)
    protocol = from_train_config(cfg, id="pilot")
    if profile["comparability_key"]["eval_protocol"] != {
        "id": "paddle-npoint@v4",
        "device": "cpu",
        "fingerprint": protocol.fingerprint,
    }:
        raise ValueError("pilot requires paddle-npoint@v4 with pinned CPU numerics")
    if (
        profile["env"].get("task_id") != "paddle-tennis-ground/2"
        or profile["env"].get("observation_id") != "paddle-world-spin/2"
        or protocol.env_kwargs["points_per_episode"] is not None
        or protocol.env_kwargs["episode_len"] != HORIZON
        or any(
            protocol.env_kwargs[key]
            for key in (
                "drill_fraction",
                "drill_library",
                "contact_shaping",
                "reach_shaping",
                "hold_shaping",
            )
        )
        or not protocol.paired
        or protocol.reset_options != ({"serve_side": "a"}, {"serve_side": "b"})
        or not protocol.confirm
        or protocol.selection_keys != KEYS
        or protocol.min_deltas != (1 / 60, 1 / 60, 0.25)
        or profile["env"]["constructor_kwargs"]["episode_len"] != HORIZON
        or profile["env"]["constructor_kwargs"]["points_per_episode"] is not None
        or profile["env"]["constructor_kwargs"]["contact_shaping"] != 0.25
        or profile["env"]["constructor_kwargs"]["reach_shaping"] != 0.25
        or profile["env"]["constructor_kwargs"]["drill_fraction"] != 0
        or profile["env"]["constructor_kwargs"]["volley_rule"] != "fault"
        or cfg.success_threshold != 1.0
        or cfg.n_eval_episodes != EPISODES
        or cfg.model_kwargs["device"] != "cpu"
        or cfg.n_envs * cfg.model_kwargs["n_steps"] != 8192
        or cfg.warm_start is not None
    ):
        raise ValueError("recipe differs from the corrected continuous PPO pilot")
    cpu = Path("/proc/cpuinfo")
    hardware = {
        "machine": platform.machine(),
        "cpu": next(
            (
                line.partition(":")[2].strip()
                for line in cpu.read_text().splitlines()
                if line.startswith("model name")
            ),
            None,
        )
        if cpu.exists()
        else platform.processor(),
        "logical_cpus": os.cpu_count(),
        "threads": {
            name: os.environ.get(name)
            for name in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")
        },
    }
    for key in ("cpu.max", "memory.max"):
        path = Path("/sys/fs/cgroup") / key
        if path.exists():
            hardware[key] = path.read_text().strip()
    # Bind installed files even if git metadata is absent or points at a
    # commit with local changes. Do not hash generated bytecode or caches.
    package = Path(__file__).resolve().parents[1]
    sources = {
        path.relative_to(package).as_posix(): records.sha256_file(path)
        for path in package.rglob("*")
        if path.suffix in (".py", ".xml", ".yaml", ".yml", ".json", ".toml")
        and path.is_file()
    }
    return {
        "source_sha256": records.canonical_sha256(sources),
        "hardware": hardware,
        "profile": profile,
        "selection_rule_version": SELECTION_RULE_VERSION,
        "protocol_fingerprint": protocol.fingerprint,
    }


def registration() -> dict[str, Any]:
    """Resolve the pre-training commitment using the trainer's actual config writer."""
    jobs, _ = pilot_allocations()
    return {
        "schema": SCHEMA,
        **ppo_registration(),
        "jobs": jobs,
        "analysis": {
            "episodes": pilot_analysis.EPISODES,
            "horizon": pilot_analysis.HORIZON,
            "pilot_receiving_k1": pilot_analysis.PILOT_BAR,
            "pilot_passes": 2,
            "pilot_max_seeds": 3,
            "replication_receiving_k2": pilot_analysis.REPLICATION_BAR,
            "replication_passes": 3,
            "partial_points_included": True,
            "evaluation_first_serve_order": ["A", "B"],
            "training_first_serve_order": list(SERVERS.upper()),
            "receiving_denominator": "all points served by B",
            "numerator": "points with at least k legal A hits",
            "failure": "pause on unsafe, incomplete or unverifiable evidence",
            "extension": "one third pilot only on a split",
            "acceptance": "inclusive point estimates for each seed",
            "scale_automatically": False,
            "cluster": "episode",
            "bootstrap_draws": pilot_analysis.BOOTSTRAP_DRAWS,
            "bootstrap_seed": pilot_analysis.BOOTSTRAP_SEED,
            "interval": [0.025, 0.975],
        },
    }


def _updates(model: Any) -> dict[str, int]:
    """SB3 counts PPO epochs, Adam counts actual minibatch updates."""
    steps = [
        int(v["step"]) for v in model.policy.optimizer.state.values() if "step" in v
    ]
    return {
        "optimizer_steps": max(steps, default=0),
        "n_updates": int(model._n_updates),
    }


def _check_batch(metrics: dict[str, float]) -> None:
    if (
        metrics["episode_length"] != HORIZON
        or metrics["term_nonfinite_ep_mean"] != 0
        or metrics["rew_unsafe_ep_sum_mean"] != 0
        or metrics[FIRST_SERVE] != 0.5
    ):
        raise ValueError("unsafe or incomplete evaluation batch")


def _check_closing(row: dict[str, Any]) -> None:
    if (
        row["length"] != HORIZON
        or row["term_timeout"] != 1
        or row["truncated"] is not True
        or row["term_nonfinite"] != 0
        or row["rew_unsafe"] != 0
    ):
        raise ValueError("unsafe or incomplete closing evaluation")


class PilotRecorder(BaseCallback):
    """Capture every actual draw immediately after the trainer's evaluator."""

    def __init__(self, directory: Path, plan_digest: str):
        super().__init__()
        self.path = directory / TRACE
        self.trace: dict[str, Any] = {
            "plan_sha256": plan_digest,
            "measurements": [],
            "closing_episodes": [],
            "training_first_serves": [],
        }

    def _on_training_start(self) -> None:
        [self.evaluator] = [
            cb
            for cb in self.locals["callback"].callbacks
            if isinstance(cb, InfoDictEvalCallback)
        ]

    def _on_step(self) -> bool:
        episode, offset = divmod(self.n_calls - 1, HORIZON)
        first = SERVERS[episode % len(SERVERS)]
        servers = []
        for info, done in zip(self.locals["infos"], self.locals["dones"], strict=True):
            if (
                info["term_nonfinite"]
                or info["rew_unsafe"]
                or bool(done) != (offset == HORIZON - 1)
            ):
                raise ValueError(
                    f"unsafe or short training episode at step {self.num_timesteps}"
                )
            if offset == 0:
                if info["initial_serve_side_is_policy"] != int(first == "a"):
                    raise ValueError("unexpected first training serve")
                servers.append(first)
        if offset == 0:
            self.trace["training_first_serves"].append("".join(servers))
        if self.num_timesteps % EVAL_FREQ:
            return True
        main = self.evaluator.last_metrics
        confirm = self.evaluator.last_confirmation_metrics
        if (
            main is None
            or self.evaluator.completed_evals != self.num_timesteps // EVAL_FREQ
        ):
            raise ValueError("missing scheduled evaluation")
        for batch in (main, confirm):
            if batch is not None:
                _check_batch(batch)
        self.trace["measurements"].append(
            {
                "step": self.num_timesteps,
                **_updates(self.model),
                "standard": {k: main[k] for k in (*KEYS, *SAFETY)},
                "confirmation": None
                if confirm is None
                else {k: confirm[k] for k in (*KEYS, *SAFETY)},
            }
        )
        records.write_json_atomic(self.path, self.trace)
        return True

    def closing_step(self, state: dict[str, Any], _: dict[str, Any]) -> None:
        """Record every terminal outcome, including unsafe endings at the horizon."""
        info = state["info"]
        if not (state["done"] or info["term_nonfinite"] or info["rew_unsafe"]):
            return
        row = {
            "length": int(state["current_lengths"][state["i"]]),
            "term_nonfinite": float(info["term_nonfinite"]),
            "rew_unsafe": float(info["rew_unsafe"]),
            "term_timeout": float(info["term_timeout"]),
            "truncated": bool(info["TimeLimit.truncated"]),
        }
        self.trace["closing_episodes"].append(row)
        records.write_json_atomic(self.path, self.trace)
        _check_closing(row)

    def _on_training_end(self) -> None:
        self.trace["final"] = _updates(self.model)
        records.write_json_atomic(self.path, self.trace)


def _replay(rows: list[dict[str, Any]], rule: SelectionRule) -> Decision:
    best: Decision | None = None
    for row in rows:
        standard, confirm = row["standard"], row["confirmation"]
        _check_batch(standard)
        if confirm is not None:
            _check_batch(confirm)

        def recorded_confirmation(
            values: dict[str, float] | None = confirm,
        ) -> dict[str, float]:
            if values is None:
                raise ValueError("missing paired confirmation")
            return values

        decision = rule.decide(
            row["step"],
            standard,
            best=best.score if best else None,
            best_confirm=best.confirm_score if best else None,
            collect_confirmation=recorded_confirmation,
        )
        if (decision.confirm_score is None) != (confirm is None):
            raise ValueError("confirmation cadence disagrees with the selection rule")
        if decision.accepted:
            best = decision
    if best is None:
        raise ValueError("no verified selection")
    return best


def verify_training(
    directory: Path, plan: dict[str, Any], name: str
) -> tuple[records.VerifiedCheckpoint, dict[str, Any]]:
    """Bind the winning checkpoint to all scheduled snapshots and confirmations."""
    checked = records.verify_run_dir(directory, strict=True)
    if not checked.clean:
        raise ValueError(f"unverified run: {checked.problems} {checked.warnings}")
    saved = records.resolve_best_checkpoint(directory)
    config = saved.config
    record = records.read_json_object(directory / records.RUN_RECORD_NAME)
    trace = records.read_json_object(directory / TRACE)
    protocol = protocol_for_run(directory)
    expected = plan["jobs"][name]
    profile = expected["profile"] if "profile" in expected else plan["profile"]
    if (
        records.canonical_sha256(_profile(config)) != records.canonical_sha256(profile)
        or protocol.fingerprint != plan["protocol_fingerprint"]
        or trace["plan_sha256"] != records.canonical_sha256(plan)
        or record["status"] != records.COMPLETED
        or record["stop_reason"] is not None
        or record["budget"]["trained_timesteps"] != expected["steps"]
        or config["train_config"]["total_timesteps"] != expected["steps"]
        or config["train_config"]["seed"] != expected["seeds"]["trainer"]
        or records.canonical_sha256(config["seed_plan"])
        != records.canonical_sha256(expected["seeds"])
    ):
        raise ValueError("training did not meet the frozen settings or budget")
    closing = trace["closing_episodes"]
    if len(closing) != EPISODES:
        raise ValueError("missing closing evaluation episodes")
    for outcome in closing:
        _check_closing(outcome)
    workers = config["train_config"]["n_envs"]
    if trace["training_first_serves"] != [
        SERVERS[i % len(SERVERS)] * workers
        for i in range(math.ceil(expected["steps"] / (HORIZON * workers)))
    ]:
        raise ValueError("training first serve evidence disagrees with schedule")
    steps = list(range(EVAL_FREQ, expected["steps"] + 1, EVAL_FREQ))
    artifacts, problems = run_artifacts(directory, ("snapshots",))
    rows = trace["measurements"]
    if (
        problems
        or [a.step for a in artifacts] != steps
        or [r["step"] for r in rows] != steps
    ):
        raise ValueError(f"missing, damaged or reordered snapshots: {problems}")
    with (directory / "metrics/eval_info.csv").open(newline="") as stream:
        csv_metrics: dict[int, dict[str, float]] = {}
        for entry in csv.DictReader(stream):
            group = csv_metrics.setdefault(int(entry["timestep"]), {})
            key = entry["metric"]
            if key in group:
                raise ValueError("duplicate evaluation metric")
            group[key] = float(entry["value"])
    if list(csv_metrics) != steps:
        raise ValueError("evaluation history disagrees with schedule")
    with np.load(directory / "metrics/evaluations.npz") as npz:
        if (
            npz["timesteps"].tolist() != steps
            or npz["results"].shape != (len(steps), EPISODES)
            or npz["ep_lengths"].shape != (len(steps), EPISODES)
            or not (npz["ep_lengths"] == HORIZON).all()
            or not np.isfinite(npz["results"]).all()
            or not np.allclose(
                npz["results"].mean(axis=1),
                [csv_metrics[step]["episode_reward_mean"] for step in steps],
                rtol=1e-10,
                atol=1e-10,
            )
        ):
            raise ValueError("short or invalid evaluation series")
    prior = 0
    for row, artifact in zip(rows, artifacts, strict=True):
        group = csv_metrics[row["step"]]
        if (
            not artifact.verified
            or not artifact.normalizer_sha256
            or group["n_updates"] != row["n_updates"]
            or row["n_updates"] != artifact.n_updates
            or not prior < row["optimizer_steps"]
            or any(group[key] != row["standard"][key] for key in (*KEYS, *SAFETY))
        ):
            raise ValueError(f"snapshot disagrees with evaluation at {artifact.step}")
        prior = row["optimizer_steps"]
    chosen = _replay(rows, protocol.selection_rule())
    selected = rows[steps.index(chosen.step)]
    snapshot = artifacts[steps.index(chosen.step)]
    # Independently saved ZIPs can have different timestamps. Check the
    # actual policy payload before trusting the winner for fresh scoring.
    with (
        ZipFile(saved.model) as winner,
        ZipFile(directory / snapshot.model) as scheduled,
    ):
        if winner.read("policy.pth") != scheduled.read("policy.pth"):
            raise ValueError("selected policy differs from its scheduled snapshot")
    meta = saved.meta or {}
    if (
        saved.step != chosen.step
        or saved.n_updates != selected["n_updates"]
        or not saved.normalizer_sha256
        or snapshot.normalizer_sha256 != saved.normalizer_sha256
        or meta["selection_rule_version"] != SELECTION_RULE_VERSION
        or meta["eval_seed"] != expected["seeds"]["streams"]["eval_info"]
        or any(
            meta["selection_values"][k] != selected["standard"][k]
            or meta["confirmation_values"][k] != selected["confirmation"][k]
            for k in KEYS
        )
        or trace["final"]["n_updates"] != record["budget"]["n_updates"]
        or trace["final"]["optimizer_steps"] <= prior
    ):
        raise ValueError(
            "selected save or final update disagrees with the evaluation evidence"
        )
    clock = record["wall_clock"]
    training_time = (
        clock["total_seconds"]
        - clock["periodic_eval_seconds"]
        - clock["closing_eval_seconds"]
    )
    if any(
        not math.isfinite(value) or value < 0
        for value in (
            clock["total_seconds"],
            clock["periodic_eval_seconds"],
            clock["closing_eval_seconds"],
            training_time,
        )
    ):
        raise ValueError("invalid training or evaluation duration")
    return saved, {
        "closing_episodes": len(closing),
        "run_id": saved.run_id,
        "training_seed": expected["seeds"]["trainer"],
        "training_steps": expected["steps"],
        "plan_sha256": trace["plan_sha256"],
        "manifest_sha256": records.sha256_file(directory / records.SYNC_MANIFEST_NAME),
        "model_sha256": saved.model_sha256,
        "normalizer_sha256": saved.normalizer_sha256,
        "selected": selected,
        "final": trace["final"],
        "evaluations": len(rows),
        "confirmations": sum(row["confirmation"] is not None for row in rows),
        "seconds": {**clock, "training_and_overhead": round(training_time, 3)},
    }
