"""Evaluate a shorter first swing only when receiving on fresh episode pairs."""

from __future__ import annotations

import json
from pathlib import Path

from courtside_dynamics.experiments import (
    pilot_analysis,
    receiving_analysis,
    records,
    study_cli,
    swing_replay,
    swing_study,
)
from courtside_dynamics.experiments.swing_replay import Row
from courtside_dynamics.seed_ledger import RECEIVING_FRESH, validate_seed_range

START, LAST = RECEIVING_FRESH
PAIRS = LAST - START + 1


def design() -> Row:
    validate_seed_range(START, PAIRS, allow=(RECEIVING_FRESH,))
    return {
        "schema": "paddle-receiving/1",
        **swing_study.checkpoint_identity(),
        "fresh_inclusive": [START, LAST],
        "pairs": PAIRS,
        "horizon": pilot_analysis.HORIZON,
        "first_server": "alternate A then B",
        "intervention": "forward travel after bounce before first A hit on B serves",
        "travel_fraction": swing_replay.RECEIVING_GAIN,
        "primary": "receiving minus original first landing rate on all B-served points",
        "secondary": [
            "first landing and legal hit rates on A serves",
            "A double hits and second confirmed returns by role",
            "all and later confirmed returns per episode",
        ],
        "bootstrap_draws": pilot_analysis.BOOTSTRAP_DRAWS,
        "bootstrap_seed": pilot_analysis.BOOTSTRAP_SEED,
    }


def freeze(root: Path, study: Path) -> str:
    return study_cli.write_plan(root, swing_study.registration(study, design()))


def _report(root: Path, digest: str) -> Row:
    path = root / "pairs.jsonl"
    with path.open(encoding="utf-8") as stream:
        pairs = [json.loads(line) for line in stream]
    return {
        "plan_sha256": digest,
        "pairs_sha256": records.sha256_file(path),
        **receiving_analysis.compare(pairs, seed_start=START, episodes=PAIRS),
    }


def run(root: Path, study: Path, workers: int) -> Row:
    digest = study_cli.read_plan(root, design())["sha256"]
    if records.canonical_sha256(swing_study.registration(study, design())) != digest:
        raise ValueError("source, settings or archive changed after registration")
    # Claim the output before touching the fresh block, even if rollout fails.
    with (root / "pairs.jsonl").open("x", encoding="utf-8", newline="\n") as stream:
        pairs = swing_study.measure(
            study, workers, [(swing_replay.receiving_pair, range(START, LAST + 1))]
        )
        for pair in pairs:
            stream.write(
                json.dumps(pair, separators=(",", ":"), allow_nan=False) + "\n"
            )
    report = _report(root, digest)
    records.write_json_atomic(root / "report.json", report)
    return report


def recount(root: Path) -> Row:
    digest = study_cli.read_plan(root, design())["sha256"]
    report = records.read_json_object(root / "report.json")
    if records.sha256_file(root / "pairs.jsonl") != report["pairs_sha256"]:
        raise ValueError("episode pairs changed")
    if report != _report(root, digest):
        raise ValueError("receiving report disagrees with measured points")
    return report


def main() -> None:
    study_cli.command(__doc__, freeze, run, recount)


if __name__ == "__main__":
    main()
