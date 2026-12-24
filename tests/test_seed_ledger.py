"""The probe tools' shared seed ledger and verdict exit status.

Both close the same 2026-08-28 review finding group (section 3,
"Ladder envs + tools"): five probes carried drifted private copies of
the reserved-block table (one accepted a burned block), five older
probes (shaping, volley, diagnosis, P5 transfer, and the serve-rules
probes' --certify) had no guard at all, and three probes printed a
FAIL verdict yet exited 0, so automation gating on the exit status read
a failed battery as a pass. No test here draws a
seed from any block: the refusal checks run before any env exists, and
the exit-status checks replace the batteries with canned results.
"""
from __future__ import annotations

import ast
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from courtside_dynamics import seed_ledger
from courtside_dynamics.seed_ledger import RESERVED_BLOCKS, refuse_reserved

REPOSITORY_ROOT = Path(__file__).parents[1]
TOOLS_DIR = REPOSITORY_ROOT / "tools"

#: Every tool that guards its --seed-start, with every ledger block it
#: is sanctioned to draw from (its own burned calibration block, the
#: shared diagnosis block for the diagnosis-side probes, or a
#: certification's single sanctioned opening of its reserved block).
_GUARDED_TOOLS = {
    "depth_stage_sweep": ((30_000, 30_029),),
    "paddle_tennis_hold_probe": ((6200, 6299),),
    "paddle_tennis_npoint_probe": ((4300, 4399), (5400, 5499)),
    "paddle_tennis_postswing_target_probe": ((5200, 5299),),
    "paddle_tennis_reach_probe": ((5500, 5599),),
    "paddle_tennis_k2_harvest": ((9030, 9099),),
    "paddle_tennis_k2_step0": ((9147, 9147),),
    "paddle_tennis_shaping_probe": ((5300, 5399),),
    "paddle_tennis_volley_probe": ((5100, 5199),),
    "paddle_tennis_diagnosis_probe": ((5200, 5299),),
    "paddle_tennis_p5_transfer": ((5000, 5099),),
    "paddle_tennis_probes": ((4200, 4299),),
}

#: The sealed registered-result gate: no tool may ever be sanctioned to
#: draw from it.
_SEALED_GATE = (4100, 4199)


# --- the ledger itself ------------------------------------------------


def test_ledger_blocks_are_sorted_disjoint_and_labeled():
    previous_high = -1
    for block in RESERVED_BLOCKS:
        assert block.low <= block.high
        assert block.low > previous_high, f"{block} overlaps or is unsorted"
        assert block.note
        previous_high = block.high


def test_ledger_covers_the_blocks_booked_in_decisions():
    decisions = (REPOSITORY_ROOT / "docs" / "DECISIONS.md").read_text()
    decisions = " ".join(decisions.replace("–", "-").split())
    ledger = {(block.low, block.high) for block in RESERVED_BLOCKS}
    for booking, held in (
        ("once on held-out seeds 3000-3099", (3000, 3099)),
        ("certification on fresh seeds 4000-4099", (4000, 4099)),
        ("Held-out block 4100-4199 not opened", _SEALED_GATE),
        ("(D-G) battery block 6400-6499", (6400, 6499)),
        ("scratch extension 9200-9299", (9200, 9269)),
    ):
        assert booking in decisions
        assert held in ledger


def test_ledger_is_the_union_of_the_former_tool_tables():
    """Every block any tool's private table refused is still refused --
    the shared ledger only ever widened a tool's protection."""
    former_tables = {
        "hold": [
            (4100, 4199), (4300, 4399), (5200, 5299), (5300, 5399),
            (5400, 5499), (5500, 5599), (5600, 6199),
        ],
        "npoint": [(4100, 4199), (4300, 4399)],
        "postswing": [
            (4100, 4199), (4300, 4399), (5300, 5399), (5400, 5499),
            (5500, 5599), (5600, 6199), (6200, 6299), (6300, 6399),
        ],
        "reach": [
            (4100, 4199), (4300, 4399), (5200, 5299), (5300, 5399),
            (5400, 5499),
        ],
        "k2_harvest": [
            (3000, 3099), (3100, 3199), (4000, 4099), (4100, 4199),
            (4200, 4299), (4300, 4399), (5000, 5099), (5100, 5199),
            (5200, 5299), (5300, 5399), (5400, 5499), (5500, 5599),
            (5600, 6199), (6200, 6299), (6300, 6399), (9000, 9029),
            (9100, 9146), (9147, 9147),
        ],
    }
    ledger = {(block.low, block.high) for block in RESERVED_BLOCKS}
    for tool, table in former_tables.items():
        assert set(table) <= ledger, tool
    # Plus the DECISIONS bookings: the re-booked LD1' battery and the
    # consumed part of the D-G scratch extension (its 9270-9299
    # remainder is still free scratch).
    assert {(6400, 6499), (9200, 9269)} <= ledger
    assert all(not (b.low <= 9270 <= b.high) for b in RESERVED_BLOCKS)
    # Plus the 9000-9199 scratch block's recorded consumption the tool
    # tables missed (k2 drill design section 7): the registered harvest,
    # the LH1c cross-check harvest and the arm-(c) roll-in.
    assert {(9030, 9099), (9148, 9167), (9168, 9187)} <= ledger


def test_the_evaluation_seeds_of_the_paddle_studies_stay_reserved():
    """The code of most of them is gone. Their seeds are used all the same."""
    ledger = {(block.low, block.high) for block in RESERVED_BLOCKS}
    for first, blocks, step, episodes in (
        (60_000_000, 6, 100, 30),  # docs/paddle_ppo_pilot.md
        (61_000_000, 2, 100, 30),  # docs/paddle_serves.md
        (62_000_000, 4, 100, 30),  # docs/paddle_selection.md
        (63_000_000, 1, 0, 240),  # docs/paddle_receiving.md
        (64_000_000, 6, 1_000_000, 100),  # the reach reward to the pass marks
        (83_000_000, 1, 0, 100),  # docs/paddle_limit_runs.md
    ):
        for low in (first + step * number for number in range(blocks)):
            assert (low, low + episodes - 1) in ledger


#: The design docs' seed-ledger sections that record scratch
#: consumption, with the ranges each names that are NOT wholly held:
#: the scratch bookings themselves (partly consumed) and the
#: unconsumed remainders (which must stay wholly free).
_SCRATCH_LEDGER_SECTIONS = {
    "design_paddle_tennis_k2_drill.md": (
        "## 7. Seed ledger",
        {"bookings": {(9000, 9199), (9200, 9299)}, "free": {(9188, 9199)}},
    ),
    "paddle_tennis_prefreeze_diagnostics_20260830.md": (
        "## Seed ledger",
        {"bookings": {(9000, 9199), (9200, 9299)}, "free": {(9188, 9199)}},
    ),
    "design_paddle_tennis_demo_injection.md": (
        "## 7. Seed ledger",
        {"bookings": set(), "free": {(9188, 9199), (9270, 9299)}},
    ),
}


@pytest.mark.parametrize("doc", sorted(_SCRATCH_LEDGER_SECTIONS))
def test_ledger_holds_every_range_the_scratch_ledgers_record(doc):
    """Every seed range a scratch-consuming design doc's seed ledger
    names is held by the ledger, unless it is a booking or a named
    unconsumed remainder -- which must then be wholly free. The docs
    record consumption; this keeps the guard from drifting behind them
    (9030-9099, 9148-9167 and 9168-9187 once had)."""
    heading, expected = _SCRATCH_LEDGER_SECTIONS[doc]
    text = (REPOSITORY_ROOT / "docs" / doc).read_text()
    assert heading in text
    section = text.split(heading, 1)[1].split("\n## ", 1)[0]
    ranges = {
        (int(low), int(high))
        for low, high in re.findall(r"\b(\d{4})\s*[–-]\s*(\d{4})\b", section)
    }
    held = {
        seed
        for block in RESERVED_BLOCKS
        for seed in range(block.low, block.high + 1)
    }
    assert expected["free"] <= ranges, "a named remainder vanished"
    for low, high in sorted(ranges):
        seeds = set(range(low, high + 1))
        if (low, high) in expected["free"]:
            assert not seeds & held, f"{low}-{high} is unconsumed scratch"
        elif (low, high) not in expected["bookings"]:
            assert seeds <= held, f"{doc} records {low}-{high}; ledger misses it"


@pytest.mark.parametrize(
    ("seed_start", "episodes", "block"),
    [
        (4100, 1, "4100-4199"),  # first seed of the sealed gate
        (4099, 2, "4000-4099"),  # straddles 4099/4100: the lower hit wins
        (4199, 1, "4100-4199"),  # last seed of a block
        (4050, 200, "4000-4099"),  # a span covering whole blocks
        (6300, 1, "6300-6399"),  # the burned block the hold probe missed
        (9147, 1, "9147-9147"),  # a single-seed block
        (9030, 70, "9030-9099"),  # the registered library, unallowed
        (9148, 1, "9148-9167"),  # the LH1c cross-check harvest
        (9187, 1, "9168-9187"),  # the arm-(c) roll-in's last seed
        (9180, 12, "9168-9187"),  # straddles into the free remainder
        (29_999, 2, "30000-30029"),  # startup certification
    ],
)
def test_refuse_reserved_exits_on_any_overlap(seed_start, episodes, block):
    with pytest.raises(ValueError, match=block):
        seed_ledger.validate_seed_range(seed_start, episodes)
    with pytest.raises(SystemExit, match=block):
        refuse_reserved(seed_start, episodes)


@pytest.mark.parametrize(
    ("seed_start", "episodes"),
    [
        (2900, 100),  # ends at 2999, one short of 3000-3099
        (3200, 800),  # the 3200-3999 gap exactly
        (6500, 2500),  # 6500-8999, between the battery and the scratch
        (9188, 12),  # the 9000-9199 scratch block's unconsumed remainder
        (9270, 30),  # the unconsumed D-G scratch remainder
        (4100, 0),  # an empty span draws no seed
    ],
)
def test_refuse_reserved_accepts_free_ranges(seed_start, episodes):
    refuse_reserved(seed_start, episodes)


def test_refuse_reserved_allow_sanctions_only_the_named_block():
    refuse_reserved(5400, 100, allow=((5400, 5499),))
    # The allowance is per block: spilling past it is still refused.
    with pytest.raises(SystemExit, match="5500-5599"):
        refuse_reserved(5450, 100, allow=((5400, 5499),))
    with pytest.raises(SystemExit, match="4100-4199"):
        refuse_reserved(4100, 1, allow=((5400, 5499),))


def test_refuse_reserved_rejects_an_allowance_outside_the_ledger():
    # A typo'd allowance must not read like an exemption that does nothing.
    with pytest.raises(ValueError, match="not in the seed ledger"):
        refuse_reserved(5400, 1, allow=((5400, 5498),))


def test_no_instrument_can_request_a_sealed_gate_exception():
    with pytest.raises(ValueError, match="sealed 4100-4199"):
        refuse_reserved(4100, 1, allow=(_SEALED_GATE,))


def test_diagnosis_checks_the_whole_range_before_building_an_env():
    from courtside_dynamics.training.paddle_diagnosis import run_player

    seed_ledger.validate_diagnosis_seeds(5200, 100)
    with pytest.raises(ValueError, match="5200-5299"):
        seed_ledger.validate_seed_range(5200, 1)
    with pytest.raises(ValueError, match="5300-5399"):
        run_player(_fail_if_reached, seed_start=5299, episodes=2, env_fn=_fail_if_reached)


def test_offline_seed_schedules_refuse_before_checkpoint_or_env(tmp_path):
    from courtside_dynamics.notebook_utils import (
        evaluate_best_wall_ball,
        score_paddle_stage,
    )
    from courtside_dynamics.training.tennis_curriculum import (
        HeldOutSeedSuite,
        evaluate_curriculum_stage,
    )

    with pytest.raises(ValueError, match="4100-4199"):
        evaluate_best_wall_ball(tmp_path, _fail_if_reached, seeds=(101, 4100))
    with pytest.raises(ValueError, match="5300-5399"):
        score_paddle_stage(tmp_path, bars={}, seed_start=5299, episodes=2)
    with pytest.raises(ValueError, match="3000-3099"):
        evaluate_curriculum_stage(
            _fail_if_reached, _fail_if_reached, policy_id="dummy", normalization_id="raw",
            suite=HeldOutSeedSuite(base_seed=2999, launch_count=2),
        )


# --- the tools use it ---------------------------------------------------


def _tool_sources():
    for path in sorted(TOOLS_DIR.glob("*.py")):
        if path.name == "__init__.py":
            continue
        yield path, ast.parse(path.read_text(), filename=str(path))


def test_no_tool_defines_its_own_reserved_table_or_refusal():
    """Static: no tool carries a private block table or refusal helper,
    so the drift channel the review found cannot reopen."""
    offenders = []
    for path, tree in _tool_sources():
        for node in tree.body:
            targets: list[ast.expr] = []
            if isinstance(node, ast.Assign):
                targets = list(node.targets)
            elif isinstance(node, ast.AnnAssign):
                targets = [node.target]
            for target in targets:
                if isinstance(target, ast.Name) and target.id.lstrip(
                    "_"
                ) in ("RESERVED_BLOCKS", "REFUSED_BLOCKS"):
                    offenders.append(f"{path.name}: {target.id}")
            if isinstance(node, ast.FunctionDef) and "refuse" in node.name:
                offenders.append(f"{path.name}: def {node.name}")
    assert offenders == []


def _passed_allowances(module, module_name: str) -> tuple[int, set]:
    """The ``refuse_reserved`` call sites in a tool's source, and the
    allowance blocks they pass, resolved against the imported module.

    Each allowance must use the named block from the installed ledger.
    """
    tree = ast.parse((TOOLS_DIR / f"{module_name}.py").read_text())
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "refuse_reserved"
    ]
    passed = set()
    for call in calls:
        for keyword in call.keywords:
            if keyword.arg != "allow":
                continue
            assert isinstance(keyword.value, ast.Tuple), ast.dump(keyword.value)
            for element in keyword.value.elts:
                assert isinstance(element, ast.Name), ast.dump(element)
                value = getattr(module, element.id)
                assert value is getattr(seed_ledger, element.id), element.id
                passed.add(value)
    return len(calls), passed


@pytest.mark.parametrize(("module_name", "allowed"), sorted(_GUARDED_TOOLS.items()))
def test_guarded_tools_refuse_through_the_shared_ledger(module_name, allowed):
    """Import-level: each guarded tool's refusal IS the ledger's, and the
    allowances its ``refuse_reserved`` calls actually pass (read from the
    tool, not from this table) are exactly the expected ledger blocks --
    never the sealed gate. A typo'd or widened allowance constant would
    otherwise pass here and only surface when that tool path runs."""
    import importlib

    module = importlib.import_module(f"tools.{module_name}")
    assert module.refuse_reserved is refuse_reserved
    for name in ("RESERVED_BLOCKS", "_RESERVED_BLOCKS", "_REFUSED_BLOCKS"):
        assert getattr(module, name, None) is None, name
    calls, passed = _passed_allowances(module, module_name)
    assert calls >= 1
    ledger = {(block.low, block.high) for block in RESERVED_BLOCKS}
    assert passed == set(allowed)
    assert passed <= ledger
    assert _SEALED_GATE not in passed


def test_allowance_check_rejects_local_redefinitions(monkeypatch):
    """A probe cannot silently substitute a different calibration block."""
    import importlib

    module = importlib.import_module("tools.paddle_tennis_hold_probe")
    monkeypatch.setattr(module, "HOLD_CALIBRATION", _SEALED_GATE)
    with pytest.raises(AssertionError, match="HOLD_CALIBRATION"):
        _passed_allowances(module, "paddle_tennis_hold_probe")


def _fail_if_reached(*_args, **_kwargs):
    raise AssertionError("the battery ran: the refusal did not fire first")


def test_serve_grid_checks_every_advance_before_making_a_scene(monkeypatch):
    from tools import paddle_tennis_probes

    monkeypatch.setattr(paddle_tennis_probes, "PaddleCourtScene", _fail_if_reached)
    # The last of 36 configurations would cross into the reserved block.
    with pytest.raises(SystemExit, match="3000-3099"):
        paddle_tennis_probes.main(["--points", "1", "--seed-start", "2965"])


def test_python_certification_checks_the_whole_block_before_creating_an_env(monkeypatch):
    from tools import paddle_tennis_probes

    monkeypatch.setattr(paddle_tennis_probes, "PaddleTennisEnv", _fail_if_reached)
    with pytest.raises(SystemExit, match="4100-4199"):
        paddle_tennis_probes.certify_frozen_env(seed_start=4199, episodes=2)


def test_certification_and_standalone_scorers_check_before_loading(monkeypatch):
    from courtside_dynamics.training.ladder_certification import certify_ladder
    from tools import paddle_tennis_k2_step0, ppo_learning_probe

    with pytest.raises(ValueError, match="3000-3099"):
        certify_ladder(_fail_if_reached, [], seed_start=2999, episodes=2, oracle_probes=[])
    with pytest.raises(ValueError, match="3000-3099"):
        ppo_learning_probe.score_best_model("absent", seed_start=2999, episodes=2)
    monkeypatch.setattr(sys, "argv", ["probe", "--library", "absent", "--reset-seed", "4100"])
    with pytest.raises(SystemExit, match="4100-4199"):
        paddle_tennis_k2_step0.main()


@pytest.mark.parametrize(
    ("module_name", "argv", "battery"),
    [
        (
            "paddle_tennis_shaping_probe",
            ["--seed-start", "4100", "--episodes", "1"],
            "run_witness",
        ),
        (
            "paddle_tennis_volley_probe",
            ["--seed-start", "4150", "--quick"],
            "run_cell",
        ),
        (
            "paddle_tennis_diagnosis_probe",
            ["--seed-start", "4199", "--episodes", "1"],
            "run_player",
        ),
        (
            "paddle_tennis_p5_transfer",
            ["--seed-start", "4100", "--episodes", "1"],
            "run_transfer",
        ),
        (
            "paddle_tennis_probes",
            [
                "--certify",
                "--certify-seed-start",
                "4100",
                "--certify-episodes",
                "1",
            ],
            "PaddleTennisEnv",
        ),
    ],
)
def test_older_probes_refuse_the_sealed_gate(monkeypatch, module_name, argv, battery):
    """The five older probes the 2026-08-28 review found unguarded refuse
    a mistyped --seed-start into the sealed 4100-4199 gate before any
    episode is drawn."""
    import importlib

    module = importlib.import_module(f"tools.{module_name}")
    monkeypatch.setattr(module, battery, _fail_if_reached)
    with pytest.raises(SystemExit, match="4100-4199"):
        module.main(argv)


def test_k2_harvest_reproduces_only_its_own_library(monkeypatch, tmp_path):
    """The harvest's default (9030, 70 episodes) reproduces the
    registered library from its own consumed block -- the one allowance
    -- while every other consumed scratch range, and a span spilling out
    of the allowed block, is refused before any checkpoint loads."""
    from tools import paddle_tennis_k2_harvest as harvest_tool

    harvested = []

    def fake_harvest(model, vec_normalize, seed_start, episodes, steps, *, algo, allow_legacy):
        assert not allow_legacy
        assert algo is None  # the run's config.json decides by default
        harvested.append((seed_start, episodes))
        return {"entries": [{"seed": seed_start}], "rejected": []}

    monkeypatch.setattr(harvest_tool, "harvest", fake_harvest)
    base = ["--model", "m.zip", "--vec-normalize", "v.pkl"]
    base += ["--out", str(tmp_path / "library.pkl")]
    harvest_tool.main(base)
    assert harvested == [(9030, 70)]
    harvest_tool.main(base + ["--seed-start", "9188", "--episodes", "12"])
    assert harvested[-1] == (9188, 12)

    monkeypatch.setattr(harvest_tool, "harvest", _fail_if_reached)
    for seed_start, episodes, block in (
        (9148, 20, "9148-9167"),  # the LH1c cross-check harvest
        (9168, 20, "9168-9187"),  # the arm-(c) roll-in
        (9025, 70, "9000-9029"),  # spills below the allowed block
        (9090, 20, "9100-9146"),  # spills above it
        (5200, 30, "5200-5299"),  # the diagnosis calibration block
    ):
        argv = base + ["--seed-start", str(seed_start)]
        argv += ["--episodes", str(episodes)]
        with pytest.raises(SystemExit, match=block):
            harvest_tool.main(argv)


def test_hold_probe_script_refuses_the_block_it_used_to_accept():
    """Script mode (``python tools/<name>.py``, tools/ on sys.path
    instead of the repo root) resolves the ledger too, and the hold
    probe now refuses its own re-battery block 6300-6399."""
    env = dict(os.environ, MUJOCO_GL="disable")
    result = subprocess.run(
        [
            sys.executable,
            str(TOOLS_DIR / "paddle_tennis_hold_probe.py"),
            "--seed-start",
            "6300",
            "--episodes",
            "1",
        ],
        capture_output=True,
        text=True,
        cwd=REPOSITORY_ROOT,
        env=env,
        timeout=240,
    )
    assert result.returncode == 1
    assert "Traceback" not in result.stderr
    assert "reserved/burned block 6300-6399" in result.stderr


# --- verdict exit status --------------------------------------------------


def test_npoint_probe_exits_nonzero_on_an_np1_fail(monkeypatch):
    from tools import paddle_tennis_npoint_probe as probe

    monkeypatch.setattr(probe, "run_pass", lambda *args, **kwargs: [])
    verdicts = {"value": False}
    monkeypatch.setattr(
        probe,
        "evaluate_np1",
        lambda passes: [("carryover", verdicts["value"], "canned")],
    )
    argv = ["--skip-np2", "--np1-episodes", "1", "--parker-episodes", "1"]
    assert probe.main(argv) == 1
    verdicts["value"] = True
    assert probe.main(argv) == 0


def test_shaping_probe_exits_nonzero_on_an_s1_fail(monkeypatch, capsys):
    from tools import paddle_tennis_shaping_probe as probe

    row = probe.EpisodeRow(
        seed=0,
        steps=1,
        total_reward=0.0,
        shaping_paid=0.0,
        clawback=0.0,
        hits_a=0,
        confirms_a=0,
    )
    monkeypatch.setattr(probe, "run_witness", lambda *args, **kwargs: [row])
    verdicts = {"value": False}
    monkeypatch.setattr(
        probe,
        "evaluate_criteria",
        lambda results: [("identity", verdicts["value"], "canned")],
    )
    assert probe.main(["--episodes", "1"]) == 1
    assert "S1 verdict: FAIL" in capsys.readouterr().out
    verdicts["value"] = True
    assert probe.main(["--episodes", "1"]) == 0
    assert "S1 verdict: PASS" in capsys.readouterr().out


def _volley_cell(player, volley_rule, *, crossings, volley_faults):
    from tools.paddle_tennis_volley_probe import CellResult

    return CellResult(
        player=player,
        volley_rule=volley_rule,
        episodes=100,
        mean_crossings=crossings,
        std_crossings=1.0,
        ge1_rate=0.9,
        mean_returns=crossings,
        cadence_steps_per_crossing=100.0,
        volley_fault_fraction=volley_faults,
        truncated=0,
        terminations=Counter({"volley_return": 1}),
    )


@pytest.mark.parametrize(("ground_crossings", "expected"), [(3.0, 0), (1.0, 1)])
def test_volley_probe_exits_nonzero_on_do_not_adopt(
    monkeypatch, capsys, ground_crossings, expected
):
    """The pre-registered criteria themselves decide: a ground row
    below the 2.6 feasibility floor is DO NOT ADOPT, and exits 1."""
    from tools import paddle_tennis_volley_probe as probe

    def fake_cell(player, volley_rule, *, episodes, seed_start):
        if player == "ground":
            return _volley_cell(
                player, volley_rule, crossings=ground_crossings, volley_faults=0.0
            )
        return _volley_cell(player, volley_rule, crossings=0.0, volley_faults=1.0)

    monkeypatch.setattr(probe, "run_cell", fake_cell)
    assert probe.main(["--quick"]) == expected
    out = capsys.readouterr().out
    assert ("DO NOT ADOPT" in out) == bool(expected)
