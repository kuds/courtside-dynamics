"""The merge verifier must account for every difference and never excuse a failed gate."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tools import verify_refactor as verify

BASE = "a" * 40
HEAD = "b" * 40


def _side(commit: str, digest: str):
    return {
        "commit": commit,
        "jobs": {
            name: {"job": name, "components": {"policy": digest}}
            for name in verify.JOBS
        },
    }


def test_snapshot_inventory_includes_both_stream_sets_and_full_recipe_rows(monkeypatch):
    def show(command, path):
        assert command == "show"
        ref, file = path.split(":")
        if file.endswith("env_digests.json"):
            return json.dumps(
                {
                    "format": "env-v1",
                    "sets": {
                        "ci": {"stable": {"sha": "abc"}},
                        "full": {
                            "case": {
                                "sha": "abc",
                                "versions": {"v": 1 if ref == BASE else 2},
                            }
                        },
                    },
                }
            )
        assert file.endswith("recipe_snapshot.json")
        return json.dumps(
            {
                "format": "recipe-v1",
                "entries": {
                    "recipe": {
                        "train_config": {"kwargs": {"a": 1 if ref == BASE else 1.0}}
                    }
                },
            }
        )

    monkeypatch.setattr(verify, "_git", show)
    before = verify._snapshots(BASE)
    after = verify._snapshots(HEAD)
    assert set(before) == {
        "env/format",
        "recipe/format",
        "env/ci/stable",
        "env/full/case",
        "recipe/recipe",
    }
    assert set(verify._changes(before, after)) == {"env/full/case", "recipe/recipe"}


def test_additions_and_deletions_are_explicit():
    assert verify._changes({"old": "left"}, {"new": "right"}) == {
        "old": {"before": "left", "after": None},
        "new": {"before": None, "after": "right"},
    }


@pytest.fixture
def harness(tmp_path, monkeypatch):
    """Drive the CLI with synthetic jobs and Git responses, never recurse into pytest."""
    trainer = {"base": _side(BASE, "f" * 64), "head": _side(HEAD, "f" * 64)}
    snapshots = {BASE: {"recipe/r": "a" * 64}, HEAD: {"recipe/r": "a" * 64}}
    failures = {}
    args = ["--base", BASE, "--out", str(tmp_path / "result")]

    def gate(command, log_path, env):
        assert env["PYTHONPATH"] == str(verify.ROOT / "src")
        assert all(env[key] == "1" for key in verify.THREADS)
        if log_path.stem == "trainer":
            assert command[-4:-1] == ["--base", BASE, "--report"]
            Path(command[-1]).write_text(json.dumps(trainer))
        return failures.get(log_path.stem, 0)

    def invoke(exit_code, expected=None):
        if expected is not None:
            manifest = tmp_path / "expected.json"
            manifest.write_text(
                json.dumps({"base": BASE, "reason": "Task v2", "changes": expected})
            )
            args.extend(["--expected", str(manifest)])
        assert verify.main(args) == exit_code
        report = json.loads((tmp_path / "result" / "verification.json").read_text())
        assert report["passed"] is (exit_code == 0)
        return report

    monkeypatch.setattr(verify, "_git", lambda *args: BASE)
    monkeypatch.setattr(verify, "_clean_commit", lambda: HEAD)
    monkeypatch.setattr(verify, "_snapshots", snapshots.__getitem__)
    monkeypatch.setattr(verify, "_gate", gate)
    return invoke, trainer, snapshots, failures


def test_unchanged_runs_every_gate(harness):
    invoke, *_ = harness
    report = invoke(0)
    assert set(report["checks"]) == {
        "ruff",
        "mypy",
        "pytest",
        "full",
        "recipes",
        "trainer",
    }
    assert not report["changes"]


@pytest.mark.parametrize("mode", ["exact", "unexpected", "missing", "incorrect"])
def test_only_an_exact_declaration_can_pass(harness, mode):
    invoke, trainer, snapshots, failures = harness
    name = next(iter(verify.JOBS))
    # The displayed digest prefixes are identical. Check all 64 characters.
    trainer["head"]["jobs"][name]["components"]["policy"] = "f" * 63 + "0"
    failures["trainer"] = 1
    snapshots[HEAD]["recipe/r"] = "b" * 64
    expected = {
        f"trainer/{name}/policy": {"before": "f" * 64, "after": "f" * 63 + "0"},
        "recipe/r": {"before": "a" * 64, "after": "b" * 64},
    }
    if mode == "unexpected":
        del expected["recipe/r"]
    elif mode == "missing":
        snapshots[HEAD] = snapshots[BASE]
    elif mode == "incorrect":
        expected["recipe/r"]["after"] = "c" * 64
    report = invoke(0 if mode == "exact" else 1, expected)
    if mode != "exact":
        assert report[mode] == ["recipe/r"]


@pytest.mark.parametrize(
    "mode", ["error", "binding", "omitted", "wrong_sha", "dirty", "patched"]
)
def test_untrustworthy_job_results_always_fail(harness, mode):
    invoke, trainer, _, failures = harness
    name = next(iter(verify.JOBS))
    side = trainer["head"]
    job = side["jobs"][name]
    if mode == "error":
        job["error"] = ["training crashed"]
    elif mode == "binding":
        job["components"]["policy"] = "FAILED: stale artifact"
    elif mode == "omitted":
        del side["jobs"][name]
    elif mode == "wrong_sha":
        side["commit"] = BASE
    else:
        side[mode] = True
    failures["trainer"] = 1
    report = invoke(
        1,
        {
            f"trainer/{name}/policy": {
                "before": "f" * 64,
                "after": "FAILED: stale artifact",
            },
        },
    )
    assert "trainer" in report["error"]


@pytest.mark.parametrize("gate", ["pytest", "trainer"])
def test_nonzero_exit_cannot_be_eclipsed_by_matching_hashes(harness, gate):
    invoke, _, _, failures = harness
    failures[gate] = 1
    report = invoke(1)
    assert gate in report["error"]


def test_refuses_moving_baseline_dirty_tree_or_unsafe_output(tmp_path, monkeypatch):
    monkeypatch.setattr(verify, "_git", lambda *args: BASE)
    with pytest.raises(SystemExit):
        verify.main(["--base", "main", "--out", str(tmp_path / "bad")])
    with pytest.raises(SystemExit):
        verify.main(["--base", BASE, "--out", str(tmp_path / "bad")])
    assert not (tmp_path / "bad").exists()
    monkeypatch.setattr(verify, "_clean_commit", lambda: HEAD)
    for out in [verify.ROOT / "verification", tmp_path]:
        with pytest.raises(SystemExit):
            verify.main(["--base", BASE, "--out", str(out)])


def test_requires_a_baseline_specific_reason(tmp_path):
    manifest = tmp_path / "expected.json"
    for commit, reason in [(HEAD, "v2"), (BASE, "  ")]:
        manifest.write_text(
            json.dumps({"base": commit, "reason": reason, "changes": {}})
        )
        with pytest.raises(ValueError):
            verify._expected(manifest, BASE)
