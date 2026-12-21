"""Reproduce and audit the two short CPU PaddleTennis jobs.

Run from the checkout with media dependencies, a working MuJoCo render
backend and CPU thread pins, for example::

    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MKL_CBWR=COMPATIBLE MUJOCO_GL=egl
    python tools/paddle_pipeline_check.py /tmp/paddle-check
    python tools/paddle_pipeline_check.py /tmp/paddle-check --resume
    python tools/paddle_pipeline_check.py /tmp/paddle-check --recheck

Use --algo PPO or --algo SAC to run just one leg. A fresh job requires
an unused leg directory. Resume starts missing legs and re-enters sealed
ones at campaign scoring, regenerating plots, video and offline scores.
Recheck only reads the existing evidence. Both refuse incomplete runs.
These jobs test pipeline integrity and cannot establish policy quality.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import math
import zipfile
from dataclasses import replace
from pathlib import Path
from typing import Any

import imageio.v3 as imageio
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from courtside_dynamics import notebook_utils as nu
from courtside_dynamics.callbacks.info_dict_eval import InfoDictEvalCallback
from courtside_dynamics.experiments import harness, protocols, records
from courtside_dynamics.experiments.campaign_report import campaign_report
from courtside_dynamics.experiments.seeds import SeedPlan
from courtside_dynamics.experiments.select import in_loop_select
from courtside_dynamics.numerics import cpu_numerics_problem
from courtside_dynamics.recipes import build_train_config
from courtside_dynamics.training import TrainConfig, train
from courtside_dynamics.training.artifacts import RUN_LAYOUT
from courtside_dynamics.training.paddle_diagnosis import format_diagnosis
from courtside_dynamics.training.train import resolve_seed_plan

try:
    from tools._checkout import checkout_package_mismatch
except ModuleNotFoundError:  # invoked via python tools/paddle_pipeline_check.py
    from _checkout import checkout_package_mismatch  # type: ignore[no-redef]

ROOT = Path(__file__).resolve().parents[1]
BUDGETS = {"PPO": 4_096, "SAC": 6_144}
PROBE = {"episodes": 3, "seed_start": 5_200}
REPLAY_FRAMES = 100


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _config(run: Path, algo: str) -> TrainConfig:
    total = BUDGETS[algo]
    cfg = build_train_config(
        "PaddleTennis",
        algo=algo,
        config_file=ROOT / "src/courtside_dynamics/run_configs/paddle_tennis.toml",
        log_dir=str(run),
        quick_test=algo == "PPO",
        seed=17,
        n_envs=2,
        total_timesteps=total,
        eval_freq=total // 2,
        checkpoint_freq=total // 2,
        video_freq=total,
        video_length=40,
        checkpoint_diagnosis=PROBE,
    )
    return replace(cfg, model_kwargs={**cfg.model_kwargs, "device": "cpu"})


def _bars() -> dict[str, Any]:
    """Read the notebook's literal table without executing its cells."""
    notebook = records.read_json_object(ROOT / "notebooks/paddle_tennis_campaign.ipynb")
    for cell in notebook["cells"]:
        code = "".join(cell["source"])
        if cell["cell_type"] == "code" and "GATE_BARS =" in code:
            for node in ast.parse(code).body:
                if isinstance(node, ast.Assign) and any(
                    isinstance(t, ast.Name) and t.id == "GATE_BARS" for t in node.targets
                ):
                    return ast.literal_eval(node.value)
    raise ValueError("Campaign notebook has no GATE_BARS table")


def _verify_seal(run: Path) -> None:
    verdict = records.verify_run_dir(run)
    _require(
        verdict.clean and verdict.complete and verdict.status == records.COMPLETED,
        f"{run}: expected a clean, completed run, got {verdict}",
    )


def _check_plan(
    run: Path, cfg: TrainConfig, record: dict[str, Any], protocol: protocols.EvalProtocol
) -> None:
    config = records.read_json_object(run / "config.json")
    nu.validate_run_config_against_plan(
        run / "config.json",
        {
            key: getattr(cfg, key)
            for key in (
                "seed",
                "algo",
                "total_timesteps",
                "n_envs",
                "eval_freq",
                "checkpoint_freq",
                "model_kwargs",
            )
        },
    )
    expected = protocols.from_train_config(cfg, id=protocol.id)
    _require(
        protocol.fingerprint
        == expected.fingerprint
        == record["task"]["eval_protocol"]["fingerprint"]
        and protocol.paired
        and protocol.confirm,
        f"{run}: wrong evaluation task or selection protocol",
    )
    _require(
        record["seeds"]["requested"] == {"seed": cfg.seed, "eval_seed": cfg.eval_seed}
        and config["seed_plan"] == record["seeds"]["effective"]
        and SeedPlan.from_config(config) == resolve_seed_plan(cfg),
        f"{run}: requested or effective seed plan drifted",
    )
    _require(
        record["budget"]["total_timesteps"]
        == record["budget"]["trained_timesteps"]
        == cfg.total_timesteps
        and config["train_config"]["checkpoint_diagnosis"] == PROBE,
        f"{run}: wrong budget or diagnosis block",
    )
    # Exercise the actual trained-but-unscored campaign resume preconditions.
    action = nu.campaign_leg_resume_point(
        {"status": "trained", "run_dir": str(run), "config_validation": {"verdict": "ok"}}
    )
    _require(action == ("score", str(run)), f"{run}: cannot resume at scoring")


def _publish(run: Path, cfg: TrainConfig, protocol: protocols.EvalProtocol) -> None:
    import matplotlib.pyplot as plt

    nu.print_stage_summary(run)
    for plot, name in (
        (nu.plot_learning_curve, "learning_curve"),
        (nu.plot_eval_info, "eval_info"),
        (nu.plot_training_health, "training_health"),
    ):
        plot(run, show=False, save_path=str(run / "reports" / f"{name}.png"))
        plt.close("all")
    nu.score_paddle_stage(
        run, bars=_bars(), episodes=PROBE["episodes"], seed_start=PROBE["seed_start"]
    )
    nu.record_best_model_video(run, cfg.eval_env_fn or cfg.env_fn, video_length=REPLAY_FRAMES)
    harness.rescore([run], protocol, which=["snapshots"])


def _check_media(run: Path, cfg: TrainConfig) -> None:
    missing = nu.check_run_artifacts(run)
    _require(not missing, f"{run}: missing {missing}")
    for chart in (run / "reports").glob("*.png"):
        _require(bool(np.ptp(imageio.imread(chart)[:, :, :3])), f"Empty chart: {chart}")
    [milestone] = (run / RUN_LAYOUT["videos_dir"]).glob("*.mp4")
    for path, length in (
        (run / RUN_LAYOUT["best_model_video"], REPLAY_FRAMES),
        (milestone, cfg.video_length + 1),  # VecVideoRecorder includes the initial frame.
    ):
        frames = 0
        for frame in imageio.imiter(path, plugin="FFMPEG"):
            _require(frame.ndim == 3 and bool(np.ptp(frame)), f"{path}: invalid frame")
            frames += 1
        _require(frames == length, f"{path}: decoded {frames} usable frames, expected {length}")


def _read_evaluations(path: Path, steps: list[int]) -> dict[int, dict[str, float]]:
    history: dict[int, dict[str, float]] = {}
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            step, name, value = int(row["timestep"]), row["metric"], float(row["value"])
            batch = history.setdefault(step, {})
            _require(name not in batch and math.isfinite(value), f"{path}: invalid {step}/{name}")
            batch[name] = value
    _require(
        list(history) == steps, f"{path}: expected evaluations at {steps}, got {list(history)}"
    )
    return history


def _check_totals(metrics: dict[str, float], label: str) -> None:
    rewards = [v for k, v in metrics.items() if k.startswith("rew_") and k.endswith("_ep_sum_mean")]
    _require(len(rewards) == 9, f"{label}: expected nine reward components")
    for name, actual, expected in (
        ("reward", math.fsum(rewards), metrics["episode_reward_mean"]),
        ("phase", math.fsum(v for k, v in metrics.items() if k.startswith("phase_frac_")), 1.0),
        (
            "point endings",
            math.fsum(v for k, v in metrics.items() if k.startswith("point_end_")),
            metrics["points_played_ep_mean"],
        ),
    ):
        _require(abs(actual - expected) < 1e-10, f"{label}: {name} total {actual} != {expected}")


def _check_logs(
    run: Path, protocol: protocols.EvalProtocol, history: dict[int, dict[str, float]], updates: int
) -> None:
    """Compare all live scalars with their batch, including their timestamps."""
    root = run / "metrics"
    steps = list(history)
    with (root / "progress.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    training = [int(row["train/n_updates"]) for row in rows if row.get("train/n_updates")]
    _require(bool(training) and training[-1] == updates, "Missing terminal training update")
    live = [
        row
        for row in rows
        if any(value and key.startswith(("eval/", "eval_info/")) for key, value in row.items())
    ]
    _require([int(r["time/total_timesteps"]) for r in live] == steps, "Wrong progress.csv steps")
    tb = EventAccumulator(str(root / "tensorboard")).Reload()
    with np.load(root / "evaluations.npz") as data:
        _require(list(data["timesteps"]) == steps, "Wrong NPZ steps")
        n = protocol.n_episodes
        _require(
            data["results"].shape == data["ep_lengths"].shape == (len(steps), n),
            "Wrong episode counts",
        )
        _require(
            bool(np.all(data["ep_lengths"] == protocol.env_kwargs["episode_len"])),
            "Incomplete evaluation episode",
        )
        for index, step in enumerate(steps):
            info = history[step]
            _require(
                info["episode_reward_mean"] == np.mean(data["results"][index])
                and info["episode_length"] == np.mean(data["ep_lengths"][index]),
                f"NPZ mismatch at {step}",
            )
            expected = {
                **{f"eval_info/{key}": value for key, value in info.items()},
                "eval_info/n_episodes": n,
                "eval/n_episodes": n,
                "eval/n_updates": info["n_updates"],
                "eval/mean_reward": info["episode_reward_mean"],
                "eval/mean_ep_length": info["episode_length"],
            }
            for key, value in expected.items():
                events = tb.Scalars(key)
                _require(float(live[index][key]) == value, f"progress.csv mismatch at {step}/{key}")
                _require(
                    [e.step for e in events] == steps and events[index].value == np.float32(value),
                    f"TensorBoard mismatch at {step}/{key}",
                )


def _check_models(
    run: Path, cfg: TrainConfig, record: dict[str, Any], history: dict[int, dict[str, float]]
) -> None:
    artifacts, problems = harness.run_artifacts(run)
    _require(not problems, f"{run}: {problems}")
    pairs = {(kind, step) for kind in ("checkpoint", "snapshot") for step in history}
    pairs.add(("best", record["selection"]["timestep"]))
    _require(
        {(a.kind, a.step) for a in artifacts} == pairs and len(artifacts) == len(pairs),
        "Missing or duplicate model",
    )

    # Read the counters inside the zipped SB3 saves independently of the
    # snapshot index. Periodic checkpoints have no separate update ledger.
    def check_model(path: Path, step: int, updates: float) -> None:
        with zipfile.ZipFile(path) as archive:
            data = json.loads(archive.read("data"))
        _require(
            data["num_timesteps"] == step
            and data["_n_updates"] == updates
            and data["seed"] == cfg.seed,
            f"{path}: incorrect budget, updates or seed",
        )

    for item in artifacts:
        _require(
            item.verified and item.normalizer is not None and item.run_id == record["run_id"],
            f"{item.model}: unverified checkpoint pair",
        )
        if item.step is None:
            raise ValueError(f"{item.model}: missing step")
        check_model(run / item.model, item.step, history[item.step]["n_updates"])
    updates = record["budget"]["n_updates"]
    check_model(run / RUN_LAYOUT["final_model"], cfg.total_timesteps, updates)
    _require(updates > history[cfg.total_timesteps]["n_updates"], "Missing last rollout update")


def _metric_names(protocol: protocols.EvalProtocol) -> frozenset[str]:
    """Require the declared metric set even if both collectors drop the same field."""
    # Import SB3 after the package has pinned CPU numerics.
    from stable_baselines3.common.vec_env import DummyVecEnv

    settings = protocol.measurement_kwargs()
    settings.pop("reset_options")  # reset schedules do not change metric names
    keys = set(protocol.info_keys or ()) | set(protocol.terminal_info_keys)
    keys.update(protocol.distribution_keys)
    keys.update(protocol.survival_thresholds)
    keys.update(key for key in (protocol.phase_key, protocol.success_key) if key)
    env = DummyVecEnv([protocol.make_env])
    try:
        return InfoDictEvalCallback(env, **settings).producible_metric_names(keys)
    finally:
        env.close()


def _check_scores(
    run: Path,
    protocol: protocols.EvalProtocol,
    record: dict[str, Any],
    history: dict[int, dict[str, float]],
) -> None:
    keys = _metric_names(protocol)
    rows = harness.validated_scores(
        run / "scores" / harness.scores_file_name(protocol),
        run,
        protocol,
        which=["snapshots"],
        required_metrics=keys,
    )
    streams = record["seeds"]["effective"]["streams"]
    for row in rows:
        step = row["step"]
        info = history[step]
        _require(
            row["seed_start"] == streams["eval_info"]
            and row["confirm_seed_start"] == streams["eval_info_confirmation"],
            f"{step}: wrong offline reset blocks",
        )
        _require(
            row["metrics"] | {"n_updates": row["n_updates"]} == info
            and set(row["metrics"]) == set(row["confirm_metrics"]) == keys,
            f"{step}: live and offline metric series differ",
        )
        for block in ("metrics", "confirm_metrics"):
            _check_totals(row[block], f"{step}/{block}")
        print(
            f"{step}: {len(keys)} metrics matched, {row['n_updates']} updates, "
            f"{row['n_episodes']} episodes per block, rewards "
            f"{row['metrics']['episode_reward_mean']} and {row['confirm_metrics']['episode_reward_mean']}"
        )
    winner = in_loop_select(rows, protocol)
    meta = records.read_json_object(run / RUN_LAYOUT["best_model_meta"])
    _require(
        winner.step == meta["timestep"]
        and winner.row["n_updates"] == meta["n_updates"]
        and winner.row["metrics"] == meta["metrics"]
        and winner.row["selection_rule_version"] == meta["selection_rule_version"]
        and meta["eval_seed"] == streams["eval_info"]
        and meta["selection_keys"] == list(protocol.selection_keys)
        and record["selection"]
        == records.selection_from_best_model_meta(meta, directory=run / "model")
        and record["selection"]["bindings"] == records.BINDINGS_VERIFIED,
        f"{run}: selection does not reproduce the protected best",
    )
    for source, field in (
        ("metrics", "selection_values"),
        ("confirm_metrics", "confirmation_values"),
    ):
        _require(
            {k: winner.row[source][k] for k in protocol.selection_keys} == meta[field],
            f"{run}: best-model {field} differ from replay",
        )


def _check_reports(run: Path, record: dict[str, Any], history: dict[int, dict[str, float]]) -> None:
    steps = list(history)
    selected = record["selection"]["timestep"]
    pair = nu.verify_best_checkpoint_pair(run)
    report = records.read_json_object(run / "reports" / nu.PADDLE_GATE_REPORT_NAME)
    _require(
        report["policy"]["selected_timestep"] == selected
        and report["policy"]["algo"] == record["algo"]["name"]
        and report["policy"]["sha256"] == pair["model_sha256"]
        and report["normalization"]["sha256"] == pair["normalizer_sha256"]
        and report["policy"]["pair_verification"] == pair["pair_verification"]
        and report["campaign"] == campaign_report(run, run_id=record["run_id"]),
        "Campaign report disagrees with checkpoint or history",
    )
    for step in steps:
        path = run / RUN_LAYOUT["diagnosis_dir"] / f"diagnosis_probe_{step}.json"
        probe = records.read_json_object(path)
        _require(
            probe["step"] == step
            and probe["run_id"] == record["run_id"]
            and all(probe[k] == report["evaluation"][k] == v for k, v in PROBE.items())
            and path.with_suffix(".txt").read_text() == format_diagnosis(probe) + "\n",
            f"{path}: diagnosis report mismatch",
        )
        if step == selected:
            metrics = probe["metrics"]
            _require(
                report["checkpoint_reading"]
                == {"metrics": metrics, **nu.score_campaign_bars(metrics, _bars())},
                "Replayed diagnosis differs from the in-training checkpoint",
            )
    summary = (run / RUN_LAYOUT["stage_summary"]).read_text()
    peak = max(steps, key=lambda step: history[step]["episode_reward_mean"])
    expected = {
        "Series peak": f"{history[peak]['episode_reward_mean']:.3f} at {peak:,} steps",
        "Best model": f"step {selected:,}, SB3 n_updates {record['selection']['n_updates']:,}",
        "Periodic eval": f"batches={len(steps)}, episodes per batch={record['seeds']['effective']['info_episodes']}",
        "SB3 n_updates": f"{record['budget']['n_updates']:,} (",
    }
    for label, text in expected.items():
        matching = [line for line in summary.splitlines() if line.startswith(label + ":")]
        _require(len(matching) == 1 and text in matching[0], f"Expected {label} to show {text}")


def check(run: Path, cfg: TrainConfig, *, recheck: bool) -> None:
    _verify_seal(run)
    record = records.read_json_object(run / "run_record.json")
    protocol = protocols.protocol_for_run(run)
    _check_plan(run, cfg, record, protocol)
    steps = [cfg.eval_freq, cfg.total_timesteps]
    history = _read_evaluations(run / RUN_LAYOUT["eval_info_csv"], steps)
    _check_models(run, cfg, record, history)
    _check_logs(run, protocol, history, record["budget"]["n_updates"])
    if not recheck:
        _publish(run, cfg, protocol)
    _check_scores(run, protocol, record, history)
    _check_reports(run, record, history)
    _check_media(run, cfg)
    _verify_seal(run)
    print(
        f"{run}: verified {protocol.fingerprint}, selected step "
        f"{record['selection']['timestep']}, final updates {record['budget']['n_updates']}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("output", type=Path)
    parser.add_argument("--algo", choices=BUDGETS)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--resume", action="store_true", help="Reuse completed training, regenerate outputs"
    )
    mode.add_argument(
        "--recheck", action="store_true", help="Verify existing outputs without rewriting them"
    )
    args = parser.parse_args()
    problem = checkout_package_mismatch(ROOT) or cpu_numerics_problem()
    if problem:
        parser.error(problem)
    for algo in [args.algo] if args.algo else BUDGETS:
        run = args.output.resolve() / algo
        if run.exists() and not (args.resume or args.recheck):
            parser.error(f"{run} already exists, use --resume or --recheck")
        cfg = _config(run, algo)
        if not args.recheck and not run.exists():
            train(cfg)
        check(run, cfg, recheck=args.recheck)


if __name__ == "__main__":
    main()
