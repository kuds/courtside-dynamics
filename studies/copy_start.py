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
MARGIN, ENOUGH = Fraction(1, 2), 7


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
SHOTS = [
    ("First shot in, receiving", "receiving_landed", ".1%"),
    ("Second hit, receiving", "receiving_k2", ".1%"),
    ("First shot in, serving", "serving_landed", ".1%"),
    ("Second hit, serving", "serving_k2", ".1%"),
    ("A's returns", "returns", ".2f"),
    ("Rally returns", "rally_returns", ".2f"),
]
#: From the training log: the mean of each third of a run.
THIRDS = [
    ("`approx_kl`, each third", "approx_kl", ".3f"),
    ("Explained variance, each third", "explained_variance", ".2f"),
    ("Training reward, each third", "reward", ".1f"),
]


def kept(copies: Iterable[Fraction], arm: Iterable[Fraction]) -> int:
    """In how many pairs the arm is no more than the margin below its copy."""
    return sum(b >= a - MARGIN for a, b in zip(copies, arm, strict=True))


def decide(measures: Mapping[str, Sequence[Fraction]]) -> dict[str, str]:
    """The rule, from the measure of every copy and every run, in pair order."""
    copies, helped = measures["copy"], kit.wins(measures["scratch"], measures["fresh"])
    keeps = {arm: kept(copies, measures[arm]) >= ENOUGH for arm in STARTED}
    better = kit.wins(measures["fresh"], measures["frozen"]) >= ENOUGH
    if keeps["frozen"] and (better or not keeps["fresh"]):
        adopt = "FROZEN"
    else:
        adopt = "FRESH" if keeps["fresh"] else "NOTHING"
    verdict = {"adopt": adopt, "copy": "HELPS" if helped >= ENOUGH else "NOT SHOWN TO HELP"}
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

    rules = []
    for arm in STARTED:
        after = measures[arm].values()
        before = [measures["copy"][number] for number in measures[arm]]
        rules.append(
            [
                arm,
                f"{kept(before, after)} of {len(after)}",
                f"**{verdict[arm]}**",
                f"{kit.wins(before, after)} of {len(after)}",
                verdict[f"{arm} improves"],
                mean([b - a for a, b in zip(before, after, strict=True)], "+.2f"),
            ]
        )
    head = "Arm|Pairs that keep the skill|Verdict|Pairs above their copy|"
    head += "Above its copy|Average change from the copy"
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
        f"The copy, against a new network: **{verdict['copy']}**",
        "",
        "#### Rally returns of every pair",
        "",
        *kit.table(["Pair", *study.arms], pairs),
        "",
        "#### Shots by role, averages over the pairs",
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
