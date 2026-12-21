"""Diagnose post-bounce forward travel on the Phase 5D PPO checkpoint."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from functools import lru_cache, partial
from multiprocessing import get_context
from pathlib import Path

from courtside_dynamics.envs.paddle_tennis import PaddleTennisEnv
from courtside_dynamics.experiments import (
    paddle_selection,
    pilot_analysis,
    pilot_training,
    records,
    selection_probe,
    serve_analysis,
    swing_analysis,
    swing_replay,
)
from courtside_dynamics.experiments.pilot_analysis import EPISODES, HORIZON
from courtside_dynamics.experiments.swing_replay import GAINS, Row
from courtside_dynamics.seed_ledger import (
    DIAGNOSIS_CALIBRATION,
    validate_diagnosis_seeds,
)
from courtside_dynamics.training.algos import CheckpointPolicy
from courtside_dynamics.training.paddle_diagnosis import evaluation_kwargs

EVIDENCE = Path("docs/paddle_selection_evidence")
JOB = "straight-2"
STEP = 983_040
START = DIAGNOSIS_CALIBRATION[0]
ARMS = ("100", *GAINS)


def design() -> Row:
    """Pin the selected scheduled save, including its own observation statistics."""
    validate_diagnosis_seeds(START, EPISODES * 2)
    report = records.read_json_object(EVIDENCE / "report.json")
    name = f"{JOB}-{STEP}.json"
    path = EVIDENCE / "fresh" / name
    if report["jobs"][JOB]["selected"]["returns"] != STEP or report["fresh_sha256"][
        name
    ] != records.sha256_file(path):
        raise ValueError("unexpected Phase 5D selection")
    saved = records.read_json_object(path)
    return {
        "schema": "paddle-swing/1",
        "source_report_sha256": records.sha256_file(EVIDENCE / "report.json"),
        "job": JOB,
        "step": STEP,
        "run_id": saved["diagnosis"]["run_id"],
        "policy": saved["policy"],
        "normalizer": saved["normalizer"],
        "isolated_start": START,
        "continuous_start": START + EPISODES,
        "episodes": EPISODES,
        "horizon": HORIZON,
        "travel_fractions": GAINS,
        "primary": "50% minus original first landing rate on matched B-served points",
        "bootstrap_draws": pilot_analysis.BOOTSTRAP_DRAWS,
        "bootstrap_seed": pilot_analysis.BOOTSTRAP_SEED,
    }


def _checkpoint(train: Path) -> records.VerifiedCheckpoint:
    source = design()
    saved = selection_probe.checkpoint(train, STEP)
    if (
        saved.run_id != source["run_id"]
        or saved.model_sha256 != source["policy"]
        or saved.normalizer_sha256 != source["normalizer"]
    ):
        raise ValueError("unexpected checkpoint or normalizer")
    return saved


def _registration(study: Path) -> Row:
    train = study / JOB / "train"
    published = paddle_selection.EVIDENCE / JOB / "train" / records.SYNC_MANIFEST_NAME
    if records.sha256_file(train / records.SYNC_MANIFEST_NAME) != records.sha256_file(
        published
    ):
        raise ValueError("training manifest differs from published run")
    paddle_selection.recount(EVIDENCE)
    saved = _checkpoint(train)
    runtime = pilot_training.ppo_registration()
    profile = runtime.pop("profile")
    if profile["versions"] != saved.config["versions"]:
        raise ValueError("use the producing evaluation software versions")
    return {
        "design": design(),
        "installed_sha": profile["git_sha"],
        "versions": profile["versions"],
        **runtime,
    }


@lru_cache(maxsize=1)
def _policy(train: Path) -> CheckpointPolicy:
    return CheckpointPolicy(_checkpoint(train), PaddleTennisEnv, algo="PPO")


def _run_seed(study: Path, seed: int) -> Row:
    policy = _policy(study / JOB / "train")
    procedure = (
        swing_replay.isolated if seed < START + EPISODES else swing_replay.continuous
    )
    with closing(PaddleTennisEnv(**evaluation_kwargs(policy.checkpoint.config))) as env:
        return procedure(env, policy, seed, "ab"[(seed - START) % 2])


def _expand(episode: Row) -> dict[str, list[Row]]:
    """Only replace the targeted point. Each branch keeps its own end time."""
    original = episode["original"]["points"]
    replayed = {name: list(original) for name in GAINS}
    previous = -1
    for branch in episode["branches"]:
        i, first = branch["point_index"], branch["first_change_step"]
        if (
            type(i) is not int
            or not previous < i < len(original)
            or type(first) is not int
            or not (original[i - 1]["end_step"] if i else 0)
            < first
            <= original[i]["end_step"]
            or set(branch["variants"]) != set(GAINS)
        ):
            raise ValueError("invalid replay index, start or treatment set")
        previous = i
        for name, data in branch["variants"].items():
            point = data["point"]
            end, count = point["end_step"], data["changed_steps"]
            if (
                type(end) is not int
                or not first <= end <= HORIZON
                or type(count) is not int
                or not 1 <= count <= end - first + 1
                or (point["partial"] and end != HORIZON)
            ):
                raise ValueError("invalid replay duration")
            replayed[name][i] = point
    return replayed


def summarize(data: Row) -> Row:
    """Recount each point opportunity once and each complete episode separately."""
    originals = [ep["original"] for ep in data["isolated"]]
    serve_analysis.analyze_policy("original", originals, seed_start=START)
    original = [ep["points"] for ep in originals]
    expanded = [_expand(ep) for ep in data["isolated"]]
    isolated: Row = {
        "modified_points": sum(len(ep["branches"]) for ep in data["isolated"]),
        "arms": {},
        "differences": {},
        "matched": {},
    }
    for name in GAINS:
        stats = swing_analysis.paired_effects(original, [ep[name] for ep in expanded])
        isolated["arms"]["100"] = stats["baseline"]
        isolated["arms"][name] = stats["variant"]
        for key in ("differences", "matched"):
            isolated[key][name] = stats[key]

    if any(set(ep) != set(ARMS) for ep in data["continuous"]):
        raise ValueError("incomplete continuous comparison")
    batches = {name: [ep[name] for ep in data["continuous"]] for name in ARMS}
    arms = {
        name: serve_analysis.analyze_policy(name, episodes, seed_start=START + EPISODES)
        for name, episodes in batches.items()
    }
    differences = {
        name: serve_analysis.paired_differences(
            batches["100"], batches[name], arms["100"], arms[name]
        )
        for name in GAINS
    }
    return {
        "isolated": isolated,
        "continuous": {"arms": arms, "differences": differences},
    }


def freeze(root: Path, study: Path) -> str:
    plan = _registration(study)
    digest = records.canonical_sha256(plan)
    root.mkdir(parents=True, exist_ok=False)
    records.write_json_atomic(
        root / "plan.json",
        {"registration": plan, "frozen_at": records.utc_now(), "sha256": digest},
    )
    return digest


def _digest(root: Path) -> str:
    frozen = records.read_json_object(root / "plan.json")
    plan = frozen["registration"]
    if records.canonical_sha256(plan) != frozen["sha256"] or plan["design"] != design():
        raise ValueError("unexpected swing registration")
    return frozen["sha256"]


def _report(root: Path, digest: str) -> Row:
    path = root / "trials.json"
    return {
        "plan_sha256": digest,
        "trials_sha256": records.sha256_file(path),
        **summarize(records.read_json_object(path)),
    }


def run(root: Path, study: Path, workers: int) -> Row:
    digest = _digest(root)
    if records.canonical_sha256(_registration(study)) != digest:
        raise ValueError("source, settings or archive changed after registration")
    # Claim the experiment before the first rollout. Preserve failed attempts.
    with (root / "trials.json").open("x"):
        pass
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=get_context("spawn")
    ) as pool:
        results = list(
            pool.map(partial(_run_seed, study), range(START, START + 2 * EPISODES))
        )
    records.write_json_atomic(
        root / "trials.json",
        {
            "isolated": results[:EPISODES],
            "continuous": results[EPISODES:],
        },
    )
    report = _report(root, digest)
    records.write_json_atomic(root / "report.json", report)
    return report


def recount(root: Path) -> Row:
    digest = _digest(root)
    report = records.read_json_object(root / "report.json")
    if records.sha256_file(root / "trials.json") != report["trials_sha256"]:
        raise ValueError("swing measurements changed")
    if report != _report(root, digest):
        raise ValueError("swing report disagrees with measured points")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    for action in ("freeze", "run", "recount"):
        command = actions.add_parser(action)
        command.add_argument("directory", type=Path)
        if action != "recount":
            command.add_argument("--study", type=Path, required=True)
        if action == "run":
            command.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    args = parser.parse_args()
    if args.action == "freeze":
        print(freeze(args.directory, args.study))
        return
    if args.action == "run":
        report = run(args.directory, args.study, args.workers)
    else:
        report = recount(args.directory)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
