"""Diagnose post-bounce forward travel on the Phase 5D PPO checkpoint."""

from __future__ import annotations

from pathlib import Path

from courtside_dynamics.experiments import (
    pilot_analysis,
    records,
    serve_analysis,
    study_cli,
    swing_analysis,
    swing_replay,
    swing_study,
)
from courtside_dynamics.experiments.pilot_analysis import EPISODES, HORIZON
from courtside_dynamics.experiments.swing_replay import GAINS, Row
from courtside_dynamics.seed_ledger import (
    DIAGNOSIS_CALIBRATION,
    validate_diagnosis_seeds,
)

START = DIAGNOSIS_CALIBRATION[0]
ARMS = ("100", *GAINS)


def design() -> Row:
    """Pin the selected scheduled save, including its own observation statistics."""
    validate_diagnosis_seeds(START, EPISODES * 2)
    return {
        "schema": "paddle-swing/1",
        **swing_study.checkpoint_identity(),
        "isolated_start": START,
        "continuous_start": START + EPISODES,
        "episodes": EPISODES,
        "horizon": HORIZON,
        "travel_fractions": GAINS,
        "primary": "50% minus original first landing rate on matched B-served points",
        "bootstrap_draws": pilot_analysis.BOOTSTRAP_DRAWS,
        "bootstrap_seed": pilot_analysis.BOOTSTRAP_SEED,
    }


def _registration(study: Path) -> Row:
    return swing_study.registration(study, design())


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
    if any(ep["changed_steps"] != 0 for ep in originals):
        raise ValueError("baseline actions changed")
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
    for name, episodes in batches.items():
        limit = 0 if name == "100" else HORIZON
        for episode in episodes:
            count = episode["changed_steps"]
            if type(count) is not int or not 0 <= count <= limit:
                raise ValueError("invalid number of changed actions")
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
    return study_cli.write_plan(root, _registration(study))


def _digest(root: Path) -> str:
    return study_cli.read_plan(root, design())["sha256"]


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
    results = swing_study.measure(
        study,
        workers,
        [
            (swing_replay.isolated, range(START, START + EPISODES)),
            (swing_replay.continuous, range(START + EPISODES, START + 2 * EPISODES)),
        ],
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
    study_cli.command(__doc__, freeze, run, recount)


if __name__ == "__main__":
    main()
