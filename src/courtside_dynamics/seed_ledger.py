"""Reserved and previously consumed seed blocks for training and evaluation.

Every scripted probe and harvest instrument draws its episodes from a
fixed seed block, and a block that a verdict has already consumed (or
that a pre-registration holds sealed) must never be drawn again by a
mistyped ``--seed-start``. Each tool used to carry its own copy of the
block table; the copies drifted to 2/5/7/8/18 entries and one burned
block (6300-6399) slipped through the hold probe's guard
(``docs/rl_pipeline_review_20260828.md`` section 3, "Seed-ledger drift
across probes"). This module is now the single source of truth: the
union of those five tables, the blocks booked in ``docs/DECISIONS.md``,
and the scratch consumption the design docs' seed ledgers record
(``design_paddle_tennis_k2_drill.md`` section 7,
``paddle_tennis_prefreeze_diagnostics_20260830.md``,
``design_paddle_tennis_demo_injection.md`` section 7), keeping only
blocks that are reserved or consumed today. A booked scratch range's
unconsumed remainder stays free scratch: today 9188-9199 and
9270-9299.

Use :func:`validate_seed_range` for library calls and :func:`refuse_reserved`
for command-line probes. Both check the complete resolved range. A tool
can name its own calibration, harvest or certification block in ``allow``.
A new booking or consumption is one entry here plus its citation.
"""
from __future__ import annotations

from collections.abc import Iterable
from typing import NamedTuple


class SeedBlock(NamedTuple):
    """One inclusive ``[low, high]`` seed block and why it is held."""

    low: int
    high: int
    note: str


# Probe defaults and validation exceptions share the same inclusive bounds.
_SEALED_GATE = (4100, 4199)
GROUND_CERTIFICATION = (4200, 4299)
NPOINT_CERTIFICATION = (4300, 4399)
P5_TRANSFER_CALIBRATION = (5000, 5099)
VOLLEY_CALIBRATION = (5100, 5199)
DIAGNOSIS_CALIBRATION = (5200, 5299)
SHAPING_CALIBRATION = (5300, 5399)
NPOINT_CALIBRATION = (5400, 5499)
REACH_CALIBRATION = (5500, 5599)
HOLD_CALIBRATION = (6200, 6299)
K2_HARVEST = (9030, 9099)
K2_REPLAY_RESET = (9147, 9147)

# The shipped WallBall ladders certify on the same 30 seeds at startup
# (wall_ball_rally_diagnosis_20260728_review.md, section 8).
LADDER_CALIBRATION = (30_000, 30_029)

# docs/paddle_ppo_pilot.md. Each selected policy gets an independent block.
PPO_FRESH_BLOCKS = tuple((s, s + 29) for s in range(60_000_000, 60_000_600, 100))

# experiments.serve_training. Each matched pair shares one fresh block.
SERVE_FRESH_BLOCKS = ((61_000_000, 61_000_029), (61_000_100, 61_000_129))


# docs/paddle_selection.md. Two selection rules share each archived job's block.
SELECTION_FRESH_BLOCKS = tuple((s, s + 29) for s in range(62_000_000, 62_000_400, 100))


# docs/paddle_receiving.md. Matched continuous episodes on new feeds.
RECEIVING_FRESH = (63_000_000, 63_000_239)


# docs/paddle_reach_reward.md. Every policy of the comparison plays these.
REACH_COMPARISON = (64_000_000, 64_000_099)


# docs/paddle_shot_reward.md. Every policy of the comparison plays these.
SHOT_COMPARISON = (65_000_000, 65_000_099)


# docs/paddle_long_runs.md. Every policy of the longer PPO runs plays these.
LONG_RUNS = (66_000_000, 66_000_099)


# docs/paddle_bound_cost.md. Every policy of the command-limit test plays these.
BOUND_COST = (67_000_000, 67_000_099)


# docs/design_paddle_tennis_ground3.md. The control test scores its policies
# on the first block. The scripted players' pass marks use the second.
CONTROL_TEST = (68_000_000, 68_000_099)
PASS_MARKS = (69_000_000, 69_000_099)


# docs/paddle_limit_runs.md. Every policy of the runs with the forward limit
# plays these. So do those of docs/paddle_plain_view.md, to be compared with them.
LIMIT_RUNS = (83_000_000, 83_000_099)


# docs/paddle_copy_start.md. Every policy of the runs from a copy plays these,
# and so do the copies before PPO and the scripted player.
COPY_START = (88_000_000, 88_000_049)


#: Every seed block that is reserved (sealed for a future verdict) or
#: burned (consumed by an adjudicated measurement) today, ascending.
#: Each entry cites the booking or the measurement that consumed it.
RESERVED_BLOCKS: tuple[SeedBlock, ...] = (
    # docs/DECISIONS.md, “Scripted probes must lead the intercept”.
    SeedBlock(3000, 3099, "WallBall scripted-probe held-out certification"),
    # paddle_tennis_env_20260802.md section 5 -- the volley-era env
    # certification's single use of its reserved block; k2_harvest.
    SeedBlock(3100, 3199, "volley-era PaddleTennis held-out certification"),
    # docs/DECISIONS.md, “certification on fresh seeds 4000-4099”.
    SeedBlock(4000, 4099, "WallBall true-baseline certification"),
    # docs/DECISIONS.md, “The registered n-point run” (2026-08-22).
    SeedBlock(*_SEALED_GATE, "SEALED registered-result held-out gate"),
    # paddle_tennis_ground_rules_20260803.md section 7 -- the
    # ground-era certification (paddle_tennis_probes.py --certify);
    # k2_harvest.
    SeedBlock(*GROUND_CERTIFICATION, "ground-rules-era held-out certification"),
    # design_paddle_tennis_npoint.md section 4a -- NP3 certification,
    # consumed (paddle_tennis_npoint_probe.py --certify); all five
    # tool tables.
    SeedBlock(*NPOINT_CERTIFICATION, "n-point NP3 held-out certification"),
    # paddle_tennis_p5_transfer_20260802.md section 4 -- P5 transfer
    # calibration, re-burned by the ground-rules re-run
    # (paddle_tennis_ground_rules_20260803.md section 7); k2_harvest.
    SeedBlock(*P5_TRANSFER_CALIBRATION, "P5 transfer calibration"),
    # paddle_tennis_ground_rules_20260803.md section 7 -- the
    # ground-rules probe matrix; k2_harvest.
    SeedBlock(*VOLLEY_CALIBRATION, "ground-rules probe calibration"),
    # paddle_tennis_diagnosis_20260808.md section 5 -- the diagnosis
    # instrument's calibration block. The in-run checkpoint diagnosis
    # and the campaign gate read it, so only diagnosis-side tools may
    # draw from it; hold, reach, k2_harvest.
    SeedBlock(*DIAGNOSIS_CALIBRATION, "diagnosis calibration (diagnosis tools only)"),
    # design_paddle_tennis_contact_shaping.md section 4 -- S1; hold,
    # reach, postswing, k2_harvest.
    SeedBlock(*SHAPING_CALIBRATION, "S1 contact-shaping probe calibration"),
    # design_paddle_tennis_npoint.md section 3 -- NP1/NP2 calibration;
    # hold, reach, postswing, k2_harvest.
    SeedBlock(*NPOINT_CALIBRATION, "n-point NP1/NP2 calibration"),
    # design_paddle_tennis_reach_shaping.md section 3a -- RS1; hold,
    # postswing, k2_harvest.
    SeedBlock(*REACH_CALIBRATION, "RS1 reach-shaping probe calibration"),
    # design_paddle_tennis_reach_shaping.md section 3 -- the review's
    # ad-hoc workpaper blocks, recorded burned; hold, postswing,
    # k2_harvest.
    SeedBlock(5600, 6199, "reach-shaping review workpaper blocks"),
    # design_paddle_tennis_postswing_hold.md section 5 -- the PH1
    # battery at (0.25, 4.0); postswing, k2_harvest.
    SeedBlock(*HOLD_CALIBRATION, "PH1 hold-shaping battery"),
    # design_paddle_tennis_postswing_hold.md section 5 -- the section 4b
    # re-battery at (0.5, 12.0), the block the hold probe's own table
    # omitted; postswing, k2_harvest.
    SeedBlock(6300, 6399, "PH1 hold-shaping re-battery"),
    # docs/DECISIONS.md, LD1' decision D-G on 2026-09-02 re-booked
    # the CR2 block released on 2026-08-30.
    SeedBlock(6400, 6499, "LD1' battery (booked, unconsumed)"),
    # design_paddle_tennis_k2_drill.md section 7 -- the 9000-9199
    # scratch block's recorded consumption (all 2026-08-30); 9000-9029,
    # 9100-9146 and 9147 came from k2_harvest's table. Only 9188-9199
    # is unconsumed, deliberately not held here.
    SeedBlock(9000, 9029, "k=2 drill feasibility probe (consumed scratch)"),
    # Section 3a's registered library's source episodes. k2_harvest's
    # default reproduces that library, so it alone is allowed here.
    SeedBlock(*K2_HARVEST, "registered k=2 harvest library (consumed scratch)"),
    SeedBlock(9100, 9146, "k=2 drill review probes (consumed scratch)"),
    SeedBlock(*K2_REPLAY_RESET, "k=2 step-0 replay reset seed (consumed scratch)"),
    # Section 3a's simplification-confound cross-check library.
    SeedBlock(9148, 9167, "LH1c cross-check harvest (consumed scratch)"),
    # paddle_tennis_prefreeze_diagnostics_20260830.md "Seed ledger"
    # (and k2_drill section 7) -- the arm-(c) roll-in, 20 episodes.
    SeedBlock(9168, 9187, "arm-(c) roll-in probe (consumed scratch)"),
    # docs/DECISIONS.md, D-G books the 9200-9299 scratch extension.
    # design_paddle_tennis_demo_injection.md section 7
    # records 9200-9269 consumed by the demo harvest. The remainder
    # 9270-9299 is unconsumed scratch, deliberately not held here.
    SeedBlock(9200, 9269, "LD1' demo harvest (consumed scratch)"),
    SeedBlock(*LADDER_CALIBRATION, "WallBall startup ladder certification"),
    *(SeedBlock(*bounds, "PaddleTennis PPO fresh evaluation") for bounds in PPO_FRESH_BLOCKS),
    *(SeedBlock(*bounds, "PaddleTennis matched serve comparison") for bounds in SERVE_FRESH_BLOCKS),
    *(SeedBlock(*bounds, "PaddleTennis checkpoint selection") for bounds in SELECTION_FRESH_BLOCKS),
    SeedBlock(*RECEIVING_FRESH, "PaddleTennis receiving-only swing comparison"),
    SeedBlock(*REACH_COMPARISON, "PaddleTennis reach reward comparison"),
    SeedBlock(*SHOT_COMPARISON, "PaddleTennis shot reward comparison"),
    SeedBlock(*LONG_RUNS, "PaddleTennis longer PPO runs"),
    SeedBlock(*BOUND_COST, "PaddleTennis PPO command-limit test"),
    SeedBlock(*CONTROL_TEST, "PaddleTennis forward control test"),
    SeedBlock(*PASS_MARKS, "PaddleTennis next version, pass marks"),
    SeedBlock(*LIMIT_RUNS, "PaddleTennis PPO runs with the forward limit"),
    SeedBlock(*COPY_START, "PaddleTennis PPO runs from a copy of the scripted player"),
)


class ReservedSeedError(ValueError):
    """A planned rollout would reuse a protected seed."""


def validate_confirmation_offset(episodes: int, offset: int) -> None:
    """Confirmation must draw a fresh set of paired feeds."""
    if episodes > offset:
        raise ValueError(
            f"standard and confirmation seed ranges overlap: {episodes} episodes "
            f"with a confirmation offset of {offset}"
        )


def validate_seed_range(
    start: int,
    episodes: int,
    *,
    allow: Iterable[tuple[int, int]] = (),
) -> None:
    """Check the entire half-open interval after applying any seed offsets.

    A named calibration may use only its own exact ledger block. The
    registered-result gate remains sealed even to calibration tools.
    """
    if isinstance(start, bool) or not isinstance(start, int) or start < 0:
        raise ValueError(f"seed start must be a nonnegative integer, got {start!r}")
    if isinstance(episodes, bool) or not isinstance(episodes, int) or episodes < 0:
        raise ValueError(f"seed count must be a nonnegative integer, got {episodes!r}")
    allowed = set(allow)
    if allowed:
        ledger = {(block.low, block.high) for block in RESERVED_BLOCKS}
        unknown = sorted(allowed - ledger)
        if unknown:
            raise ValueError(
                f"allow names blocks that are not in the seed ledger: {unknown}"
            )
        if _SEALED_GATE in allowed:
            raise ValueError("the sealed 4100-4199 gate cannot be allowed")
    if not episodes:
        return
    stop = start + episodes
    for block in RESERVED_BLOCKS:
        if (block.low, block.high) in allowed:
            continue
        if start <= block.high and stop > block.low:
            raise ReservedSeedError(
                f"seed range [{start}, {stop}) intersects reserved/burned "
                f"block {block.low}-{block.high} ({block.note})"
            )


def validate_diagnosis_seeds(seed_start: int, episodes: int) -> None:
    """The diagnosis instrument alone can reproduce its calibration block."""
    validate_seed_range(seed_start, episodes, allow=(DIAGNOSIS_CALIBRATION,))


def refuse_reserved(
    seed_start: int,
    episodes: int,
    *,
    allow: Iterable[tuple[int, int]] = (),
) -> None:
    """Exit a probe with a concise error if it would reuse protected seeds."""
    try:
        validate_seed_range(seed_start, episodes, allow=allow)
    except ReservedSeedError as error:
        raise SystemExit(str(error)) from error
