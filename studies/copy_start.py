"""PPO that trains on from a copy of the scripted player.

The plan, its decision rule and the results are in docs/paddle_copy_start.md.
"""

from __future__ import annotations

import dataclasses
from collections import defaultdict
from collections.abc import Collection, Iterable, Mapping, Sequence
from fractions import Fraction

from courtside_dynamics.seed_ledger import COPY_START
from courtside_dynamics.training import TrainConfig, WarmStartConfig
from studies import _copy
from studies import _kit as kit

#: A policy is saved and scored every 15 rollouts.
EVERY = 122_880
SCORED = tuple(range(EVERY, kit.FIRST + 1, EVERY))
#: A run's measure is its average over the last checkpoints.
LAST = 4
#: An arm keeps a pair's skill if it is at most ``MARGIN`` below the pair's
#: copy, and the copy itself makes at least ``FLOOR`` rally returns.
MARGIN, FLOOR = Fraction(1, 2), Fraction(5, 2)
#: A verdict needs this many of the eight pairs.
ENOUGH = 7


def held(base: TrainConfig) -> TrainConfig:
    start = WarmStartConfig("copy/held", reset_log_std=True)
    return dataclasses.replace(base, eval_freq=EVERY, warm_start=start)


def scratch(base: TrainConfig) -> TrainConfig:
    return dataclasses.replace(_copy.plain(base), eval_freq=EVERY)


def fresh(base: TrainConfig) -> TrainConfig:
    start = WarmStartConfig("copy/plain", reset_log_std=True)
    return dataclasses.replace(scratch(base), warm_start=start)


def frozen(base: TrainConfig) -> TrainConfig:
    start = WarmStartConfig("copy/plain", reset_log_std=True, freeze_normalizer=True)
    return dataclasses.replace(scratch(base), warm_start=start)


STUDY = kit.Study(
    name="copy_start",
    page=kit.DOCS / "paddle_copy_start.md",
    evidence=kit.DOCS / "paddle_copy_evidence.json",
    schema="paddle-copy-start/1",
    arms={
        "copy": kit.Arm(
            _copy.copying,
            make=_copy.make,
            forms={"held": kit.same, "plain": _copy.plain},
            shift=10_000,
        ),
        "held": kit.Arm(held),
        "fresh": kit.Arm(fresh),
        "frozen": kit.Arm(frozen),
        "scratch": kit.Arm(scratch),
    },
    seeds={str(n): 15_030_000 + 1_000 * n for n in range(1, 9)},
    score_seeds=COPY_START,
    scored=SCORED,
    scripted=True,
)
STARTED = ("held", "fresh", "frozen")
#: Each change that an arm tests: the arm without it, and the arm with it.
CHANGES = {
    "noise": ("Noise drawn at every step", "held", "fresh"),
    "scaling": ("Frozen input scaling", "fresh", "frozen"),
    "copy": ("Start from the copy", "scratch", "fresh"),
}
SHOTS = [
    ("First shot in, receiving", "receiving_landed", ".1%"),
    ("Second hit, receiving", "receiving_k2", ".1%"),
    ("First shot in, serving", "serving_landed", ".1%"),
    ("Second hit, serving", "serving_k2", ".1%"),
    ("Shots landed per episode", "returns", ".2f"),
    ("Rally returns per episode", "rally_returns", ".2f"),
]
#: From the training log: the mean of each third of a run.
THIRDS = [
    ("`approx_kl`, each third", "approx_kl", ".3f"),
    ("Explained variance, each third", "explained_variance", ".2f"),
    ("Training reward, each third", "reward", ".1f"),
]


def kept(copies: Iterable[Fraction], arm: Iterable[Fraction]) -> int:
    """In how many pairs the arm keeps the skill. A weak copy has none to keep."""
    return sum(a >= FLOOR and b >= a - MARGIN for a, b in zip(copies, arm, strict=True))


def decide(measures: Mapping[str, Sequence[Fraction]]) -> dict[str, str]:
    """The rule, from the measure of every copy and every run, in pair order."""
    copies = measures["copy"]
    keeps = {arm: kept(copies, measures[arm]) >= ENOUGH for arm in STARTED}
    helps = {
        change: kit.wins(measures[without], measures[having]) >= ENOUGH
        for change, (_, without, having) in CHANGES.items()
    }
    if keeps["frozen"] and (helps["scaling"] or not keeps["fresh"]):
        adopt = "FROZEN"
    else:
        adopt = "FRESH" if keeps["fresh"] else "NOTHING"
    verdict = {"adopt": adopt}
    for change, found in helps.items():
        verdict[change] = "HELPS" if found else "NOT SHOWN TO HELP"
    for arm in STARTED:
        above = kit.wins(copies, measures[arm]) >= ENOUGH
        verdict[arm] = "KEEPS" if keeps[arm] else "DOES NOT KEEP"
        verdict[f"{arm} improves"] = "IMPROVES" if above else "not shown"
    return verdict


def mean(values: Collection[float | Fraction], form: str) -> str:
    return format(float(sum(values)) / len(values), form) if values else "–"


def report(results: kit.Results) -> list[str]:
    """The page's order: the verdicts, every pair, then each arm."""
    study = results.study
    steps = {arm: study.steps(arm)[-LAST:] for arm in study.arms}
    measures = {a: results.average(a, "rally_returns", steps[a]) for a in study.arms}
    verdict: Mapping[str, str] = defaultdict(lambda: "INCOMPLETE")
    if results.complete() and results.scripted:
        verdict = decide({arm: [*found.values()] for arm, found in measures.items()})

    def compare(low: str, high: str) -> tuple[list[Fraction], list[Fraction], str]:
        """Two arms in the pairs that have both, and the average difference."""
        shared = [n for n in study.seeds if n in measures[low] and n in measures[high]]
        one, two = ([measures[arm][n] for n in shared] for arm in (low, high))
        return one, two, mean([b - a for a, b in zip(one, two, strict=True)], "+.2f")

    rules, changes = [], []
    for arm in STARTED:
        before, after, change = compare("copy", arm)
        # The mean of each third. A test run may finish no episode and have none.
        rewards = [run["updates"]["reward"] for run in results.runs[arm].values()]
        rose = sum(reward[-1:] > reward[:1] for reward in rewards)
        rules.append(
            [
                arm,
                f"{kept(before, after)} of {len(after)}",
                f"**{verdict[arm]}**",
                f"{kit.wins(before, after)} of {len(after)}",
                verdict[f"{arm} improves"],
                change,
                f"{rose} of {len(rewards)}",
            ]
        )
    for name, (title, low, high) in CHANGES.items():
        before, after, change = compare(low, high)
        above = f"{kit.wins(before, after)} of {len(after)}"
        row = [title, f"`{high}` over `{low}`", above, f"**{verdict[name]}**", change]
        changes.append(row)
    head = "Arm|Pairs that keep the skill|Verdict|Pairs above their copy|"
    head += "Above its copy|Average change from the copy|Pairs whose training reward rose"
    compared = "Change|Compared|Pairs above|Verdict|Average difference"
    pairs = [
        [number, *(mean([m[number]] if number in m else [], ".2f") for m in measures.values())]
        for number in study.seeds
    ]
    pairs.append(["average", *(mean(m.values(), ".2f") for m in measures.values())])
    shots = [
        [arm, *(mean(results.average(arm, k, steps[arm]).values(), f) for _, k, f in SHOTS)]
        for arm in study.arms
    ]
    if results.scripted:
        played = kit.rates(results.scripted["scores"]["0"])
        shots.append(["scripted player", *(format(played[k], f) for _, k, f in SHOTS)])
    lines = [
        *kit.table(head.split("|"), rules),
        "",
        f"The setup to train on from a copy: **{verdict['adopt']}**",
        "",
        *kit.table(compared.split("|"), changes),
        "",
        f"#### Rally returns of every pair (runs: average of the last {LAST} checkpoints)",
        "",
        *kit.table(["Pair", *study.arms], pairs),
        "",
        f"#### Shots by role, averages over the pairs (runs: last {LAST} checkpoints)",
        "",
        *kit.table(["Player", *(title for title, _, _ in SHOTS)], shots),
        "",
    ]
    for arm in (*STARTED, "scratch"):
        scores = [results.values(arm, "rally_returns", step) for step in study.scored]
        rallies, training = [], []
        for number, run, *row in zip(
            results.runs[arm], results.runs[arm].values(), *scores, strict=True
        ):
            rallies.append([number, *(f"{x:.2f}" for x in (*row, min(row)))])
            noise = [run["noise"][str(step)] for step in (study.scored[0], study.scored[-1])]
            thirds = [
                " / ".join(format(x, form) for x in run["updates"][key])
                for _, key, form in THIRDS
            ]
            training.append([number, " / ".join(f"{x:.2f}" for x in noise), *thirds])
        checkpoints = [f"{step:,}" for step in study.scored]
        lines += [
            f"#### `{arm}`",
            "",
            *kit.table(["Pair, rally returns at step", *checkpoints, "Worst"], rallies),
            "",
            *kit.table(
                ["Pair, training", "Real noise, first and last", *(t for t, _, _ in THIRDS)],
                training,
            ),
            "",
        ]
    return lines


if __name__ == "__main__":
    kit.main(STUDY, report)
