"""Run the merge checks and account for every changed snapshot and trainer component.

A checkout can pass its local snapshot checks simply because the snapshots
changed along with it. Compare the complete rows in Git as well as running the
live checks. Deliberate differences must be reviewed against an immutable
baseline, down to the exact pair of values. Never write new baselines here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

try:
    from tools.trainer_digest import JOBS
except ModuleNotFoundError:  # direct execution puts tools/ on sys.path
    from trainer_digest import JOBS  # type: ignore[no-redef]

ROOT = Path(__file__).resolve().parents[1]
THREADS = {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
CHECK_ERRORS = (
    OSError,
    ValueError,
    KeyError,
    TypeError,
    PackageNotFoundError,
    subprocess.CalledProcessError,
)
Changes = dict[str, dict[str, str | None]]


def _git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def _clean_commit() -> str:
    if _git("status", "--porcelain"):
        raise ValueError("verify a clean checkout, including untracked files")
    return _git("rev-parse", "HEAD")


def _fingerprint(row: Any) -> str:
    canonical = json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode()).hexdigest()


def _snapshots(commit: str) -> dict[str, str]:
    def read(name: str) -> dict[str, Any]:
        return json.loads(_git("show", f"{commit}:tests/golden/{name}.json"))

    env, recipe = read("env_digests"), read("recipe_snapshot")
    streams, recipes = env["sets"], recipe["entries"]
    if not streams.get("ci") or not streams.get("full") or not recipes:
        raise ValueError(f"incomplete snapshots at {commit}")
    return {
        "env/format": env["format"],
        "recipe/format": recipe["format"],
        **{
            f"env/{group}/{case}": _fingerprint(row)
            for group, cases in streams.items()
            for case, row in cases.items()
        },
        **{f"recipe/{name}": _fingerprint(row) for name, row in recipes.items()},
    }


def _components(side: dict[str, Any], commit: str) -> dict[str, str]:
    if side["commit"] != commit or side.get("dirty") or side.get("patched"):
        raise ValueError(f"trainer results do not match clean {commit}")
    if set(side["jobs"]) != set(JOBS):
        raise ValueError(f"incomplete trainer jobs at {commit}")
    values = {}
    for name, job in side["jobs"].items():
        if "error" in job or not job.get("components") or job["job"] != name:
            raise ValueError(f"trainer job {name} failed at {commit}")
        for key, value in job["components"].items():
            if not isinstance(value, str) or value.startswith("FAILED"):
                raise ValueError(f"trainer check {name}/{key} failed at {commit}")
            values[f"trainer/{name}/{key}"] = value
    return values


def _changes(before: dict[str, str], after: dict[str, str]) -> Changes:
    return {
        key: {"before": before.get(key), "after": after.get(key)}
        for key in sorted(before.keys() | after.keys())
        if before.get(key) != after.get(key)
    }


def _expected(path: Path | None, base: str) -> tuple[Changes, str | None]:
    if path is None:
        return {}, None
    declaration = json.loads(path.read_text(encoding="utf-8"))
    if declaration["base"] != base:
        raise ValueError("expected changes refer to a different baseline")
    if not isinstance(declaration["reason"], str) or not declaration["reason"].strip():
        raise ValueError("expected changes require a reason")
    expected = declaration["changes"]
    if not isinstance(expected, dict):
        raise ValueError("expected changes must map check names to before/after values")
    return expected, declaration["reason"]


def _gate(command: list[str], log_path: Path, env: dict[str, str]) -> int:
    with log_path.open("w", encoding="utf-8") as log:
        return subprocess.run(
            command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT
        ).returncode


def _run(
    base: str, head: str, out: Path, expected: Changes, report: dict[str, Any]
) -> bool:
    trainer_path = out / "trainer.json"
    commands = {
        "ruff": ["-m", "ruff", "check", "."],
        "mypy": ["-m", "mypy"],
        "pytest": ["-m", "pytest", "-n", "2"],  # Match CI, including its streams.
        "full": ["tools/golden_digest.py", "--full"],
        "recipes": ["tools/recipe_snapshot.py"],
        "trainer": [
            "tools/trainer_digest.py",
            "--base",
            base,
            "--report",
            str(trainer_path),
        ],
    }
    env = {
        **os.environ,
        **THREADS,
        "PYTHONPATH": str(ROOT / "src"),
        "PYTEST_ADDOPTS": "",
    }
    for gate, args in commands.items():
        log_path = out / f"{gate}.log"
        print(f"Running {gate} → {log_path}", flush=True)
        command = [sys.executable, *args]
        start = time.monotonic()
        code = _gate(command, log_path, env)
        report["checks"][gate] = {
            "command": command,
            "exit": code,
            "seconds": round(time.monotonic() - start, 2),
        }
        # A trainer difference exits 1. Only accept it if both jobs completed,
        # all integrity checks passed and every difference matches exactly.
        if code and not (gate == "trainer" and code == 1):
            raise ValueError(f"{gate} failed, see {log_path}")
    trainer = json.loads(trainer_path.read_text(encoding="utf-8"))
    changes = _changes(
        _components(trainer["base"], base), _components(trainer["head"], head)
    )
    if report["checks"]["trainer"]["exit"] != int(bool(changes)):
        raise ValueError("trainer exit code disagrees with component report")
    changes.update(_changes(_snapshots(base), _snapshots(head)))
    report.update(
        changes=changes,
        unexpected=sorted(changes.keys() - expected.keys()),
        missing=sorted(expected.keys() - changes.keys()),
        incorrect=sorted(
            k for k in changes.keys() & expected.keys() if changes[k] != expected[k]
        ),
    )
    if _clean_commit() != head:
        raise ValueError("HEAD moved during verification")
    return changes == expected


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--base", default=os.environ.get("BASE_REF"), help="full pre-change commit SHA"
    )
    parser.add_argument(
        "--out", required=True, type=Path, help="new directory outside this checkout"
    )
    parser.add_argument(
        "--expected", type=Path, help="reviewed JSON declaration of intentional changes"
    )
    args = parser.parse_args(argv)
    out = args.out.resolve()
    try:
        base = args.base
        if (
            not base
            or not re.fullmatch("[a-f0-9]{40}", base)
            or _git("rev-parse", f"{base}^{{commit}}") != base
        ):
            raise ValueError(
                "set --base or BASE_REF to the full SHA of an existing commit"
            )
        head = _clean_commit()
        expected, reason = _expected(args.expected, base)
        if out.is_relative_to(ROOT):
            raise ValueError("choose an output directory outside this checkout")
        out.mkdir(parents=True, exist_ok=False)
    except CHECK_ERRORS as exc:
        parser.error(str(exc))

    report: dict[str, Any] = {
        "base": base,
        "head": head,
        "passed": False,
        "checks": {},
        "expected": expected,
        "reason": reason,
        "python": sys.version,
        "platform": platform.platform(),
        "threads": THREADS,
    }
    try:
        report["versions"] = {
            pkg: version(pkg)
            for pkg in (
                "numpy",
                "mujoco",
                "gymnasium",
                "torch",
                "stable-baselines3",
                "ruff",
                "mypy",
                "pytest",
            )
        }
        report["passed"] = _run(base, head, out, expected, report)
    except CHECK_ERRORS as exc:
        report["error"] = str(exc)
    finally:
        path = out / "verification.json"
        path.write_text(
            json.dumps(report, sort_keys=True, indent=2) + "\n", encoding="utf-8"
        )
    if not report["passed"]:
        print(
            report.get("error", "Differences do not match the declaration"),
            file=sys.stderr,
        )
        print(f"Verification failed, see {path}", file=sys.stderr)
        return 1
    print(f"Verified {head} against {base}, see {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
