"""Verify the published comparison without opening models or running simulation."""

from pathlib import Path
from shutil import copytree

import pytest

from courtside_dynamics.experiments import paddle_selection as study
from courtside_dynamics.experiments import records
from courtside_dynamics.experiments.pilot_analysis import EPISODES
from courtside_dynamics.seed_ledger import ReservedSeedError, validate_seed_range

EVIDENCE = Path(__file__).resolve().parents[1] / "docs" / "paddle_selection_evidence"


def test_recount_original_and_alternate_checkpoint_decisions():
    report = study.recount(EVIDENCE)
    assert len(report["jobs"]) == len(study.FRESH) == 4
    assert sum(job["confirmations"]["reward"] for job in report["jobs"].values()) == 34
    assert len(set(study.FRESH.values())) == len(study.FRESH)
    for name, job in report["jobs"].items():
        first, last = study.FRESH[name]
        assert last - first + 1 == EPISODES
        with pytest.raises(ReservedSeedError):
            validate_seed_range(first, EPISODES)
        assert job["confirmations"]["union"] >= max(
            job["confirmations"]["reward"], job["confirmations"]["returns"]
        )
        for role, effects in job["analysis"]["differences"].items():
            before = job["analysis"]["reward"][role]
            after = job["analysis"]["returns"][role]
            for metric, result in effects.items():
                assert result["difference"] == (
                    after[metric]["count"] / after["points"]
                    - before[metric]["count"] / before["points"]
                )


@pytest.mark.parametrize(
    "field,error",
    [
        ("standard", "standard evaluations"),
        ("confirmation", "confirmation differs"),
        ("missing", "missing paired confirmation"),
        ("incumbent", "inconsistent decisions"),
    ],
)
def test_damaged_selection_evidence_fails_replay(tmp_path, field, error):
    root = copytree(EVIDENCE, tmp_path / "comparison")
    path = root / "selection.json"
    evidence = records.read_json_object(path)
    row = evidence["rows"]["full-1"][0]
    if field == "missing":
        row["confirmation"] = None
    elif field == "incumbent":
        row["returns"]["incumbent"] += 1
    else:
        row[field]["episode_reward_mean"] += 1
    records.write_json_atomic(path, evidence)
    with pytest.raises(ValueError, match=error):
        study.recount(root)


@pytest.mark.parametrize("field", ["policy", "normalizer", "diagnosis"])
def test_reject_swapped_snapshot_or_inconsistent_diagnosis(tmp_path, field):
    root = copytree(EVIDENCE, tmp_path / "comparison")
    path = next((root / "fresh").glob("full-1-*.json"))
    fresh = records.read_json_object(path)
    if field == "diagnosis":
        fresh[field]["metrics"]["k1_serving_count"] += 1
    else:
        fresh[field] = "wrong digest"
    records.write_json_atomic(path, fresh)
    with pytest.raises(ValueError, match="snapshot|point totals"):
        study.recount(root)


def test_freeze_binds_launch_and_excludes_duplicate_attempts(monkeypatch, tmp_path):
    registration = {"design": study._design(), "source": "original"}

    def fake_registration(study_dir):
        return registration, {}

    monkeypatch.setattr(study, "_registration", fake_registration)
    root = tmp_path / "comparison"
    digest = study.freeze(root, tmp_path)
    assert study._plan(root)["sha256"] == digest
    with pytest.raises(FileExistsError):
        study.freeze(root, tmp_path)
    registration["source"] = "other"
    with pytest.raises(ValueError, match="archive changed"):
        study.run(root, tmp_path, 1)
    assert not (root / "fresh").exists()
    registration["source"] = "original"
    (root / "fresh").mkdir()
    with pytest.raises(FileExistsError):
        study.run(root, tmp_path, 1)
