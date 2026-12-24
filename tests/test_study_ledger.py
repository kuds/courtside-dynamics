"""The December run ledger, the evidence, the version file and the index agree."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
VERSIONS = ROOT / "constraints" / "studies-2026-12.txt"
ROWS = [
    json.loads(line)
    for line in (DOCS / "paddle_december_runs.jsonl")
    .read_text(encoding="utf-8")
    .splitlines()
]
PAGES = {
    "reach": "paddle_reach_reward.md",
    "shot": "paddle_shot_reward.md",
    "long": "paddle_long_runs.md",
    "bound": "paddle_bound_cost.md",
    "control": "paddle_control_test.md",
    "limit": "paddle_limit_runs.md",
    "plain": "paddle_plain_view.md",
    "late": "paddle_late_fall.md",
}
#: Page, kind and "Pinned to" of each row in the table of docs/README.md, which
#: ends at the first empty line. A row in another form counts as missing.
INDEX = re.findall(
    r"^\| \[`(.+)`\]\(\1\) \| (.+?) \| (.+?) \| .+ \|$",
    (DOCS / "README.md")
    .read_text(encoding="utf-8")
    .split("\n|---|---|---|---|\n")[1]
    .split("\n\n")[0],
    re.MULTILINE,
)


def evidence(study):
    text = (DOCS / f"paddle_{study}_evidence.json").read_text(encoding="utf-8")
    return json.loads(text)


def test_the_ledger_has_only_the_eight_studies():
    assert {row["study"] for row in ROWS} == set(PAGES)


@pytest.mark.parametrize("study", PAGES)
def test_every_published_run_has_one_row_and_no_other_run_has(study):
    published = evidence(study)
    runs, scored_only = {}, set()
    for job, entry in published["jobs"].items():
        if "seed" in entry:
            assert entry["git"]["dirty"] is False
            runs[job] = (entry["git"]["sha"], entry["seed"], published["steps"])
        else:
            scored_only.add(job.split("-")[-1])
    # Jobs that train nothing: the scripted player and the bound study's starts.
    assert scored_only <= {"scripted", "start"}
    rows = [row for row in ROWS if row["study"] == study]
    assert len(rows) == len(runs)
    assert {
        row["job"]: (row["commit"], row["seed"], row["steps"]) for row in rows
    } == runs


def test_only_the_bound_runs_start_from_a_policy_and_the_evidence_names_it():
    jobs = evidence("bound")["jobs"]
    for row in ROWS:
        start = row["start"]
        assert (start is not None) == (row["study"] == "bound"), row["job"]
        if start:
            hashes = [start["model_sha256"], start["vec_normalize_sha256"]]
            assert hashes == jobs[row["job"]]["source"]
            assert start["job"] == f"seed-{row['job'][1]}"


def test_the_version_file_matches_every_run():
    text = VERSIONS.read_text(encoding="utf-8")
    lines = [line for line in text.splitlines() if line and line[0] not in "#-"]
    pins = {}
    for requirement in map(Requirement, lines):
        (pin,) = requirement.specifier
        assert pin.operator == "==", requirement
        pins[canonicalize_name(requirement.name)] = pin.version
    assert "--extra-index-url https://download.pytorch.org/whl/cpu" in text
    for row in ROWS:
        versions = dict(row["versions"])
        assert f"Python {versions.pop('python')} " in text
        assert f"({versions.pop('libc')})" in text
        # The project itself comes from the commit. mkl_cbwr is a setting.
        del versions["courtside_dynamics"], versions["mkl_cbwr"]
        for name, version in versions.items():
            assert pins[canonicalize_name(name)] == version


@pytest.mark.parametrize("study", PAGES)
def test_each_page_says_how_to_repeat_its_runs(study):
    page = (DOCS / PAGES[study]).read_text(encoding="utf-8")
    section = page.split("\n## Reproduce\n")[1]
    (commit,) = {row["commit"] for row in ROWS if row["study"] == study}
    assert f"\ngit checkout {commit[:7]}\n" in section
    assert VERSIONS.relative_to(ROOT).as_posix() in section
    assert "OMP_NUM_THREADS=1" in section


def test_the_index_has_one_row_for_each_page():
    pages = {path.name for path in DOCS.glob("*.md")} - {"README.md"}
    assert sorted(page for page, _, _ in INDEX) == sorted(pages)


def test_each_study_is_pinned_to_the_commit_of_its_evidence():
    commits = set()
    for path in [*DOCS.glob("paddle_*.json"), *DOCS.glob("paddle_*/plan.json")]:
        if path.name == "paddle_task_marks.json":
            continue  # the scripted player's marks, without a commit
        text = path.read_text(encoding="utf-8")
        shas = {sha[:7] for sha in re.findall(r'sha": ?"([0-9a-f]{40})"', text)}
        assert len(shas) == 1, f"{path} must name one commit: {sorted(shas)}"
        (commit,) = shas
        commits.add(commit)
        name = (path if path.parent == DOCS else path.parent).name
        pages = [page for page, _, pin in INDEX if pin == f"`{commit}`"]
        assert any(
            name in (DOCS / page).read_text(encoding="utf-8") for page in pages
        ), f"no row pinned to {commit} belongs to a page that names {name}"
    # A plan has evidence only after its runs, when its kind says so.
    ran = re.compile("Preregistered, (carried out|stopped)")
    plans = {pin.strip("`") for _, kind, pin in INDEX if ran.match(kind)}
    assert plans <= commits


def test_closed_studies_do_not_change():
    """The code that counted these tables is gone, so nothing else guards them.

    Each evidence file needs a line. That includes the studies whose code stays:
    tests/test_studies.py counts their pages, but reads only part of the evidence.
    If you correct a page, replace its line (``sha256sum``, in docs/), and
    check in the diff that no result moved.
    """
    frozen = {}
    for line in (DOCS / "closed_studies.sha256").read_text().splitlines():
        digest, name = line.split("  ")
        frozen[name] = digest
    needed = {
        path.relative_to(DOCS).as_posix()
        for path in DOCS.glob("paddle_*_evidence/**/*")
        if path.is_file() and path.name != ".gitattributes"
    }
    needed |= {f"paddle_{study}_evidence.json" for study in (*PAGES, "copy")}
    needed |= {PAGES[study] for study in PAGES.keys() - {"limit"}}
    assert needed | {"paddle_reward_report.json"} <= frozen.keys()
    assert {
        name: hashlib.sha256((DOCS / name).read_bytes()).hexdigest() for name in frozen
    } == frozen
