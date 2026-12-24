"""PPO for 3 million steps with the forward limit, at two learning rates.

The plan, its decision rules and the results are in docs/paddle_limit_runs.md.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from courtside_dynamics.seed_ledger import LIMIT_RUNS
from courtside_dynamics.training import TrainConfig
from studies import _kit as kit

BAR, ENOUGH, PAIRS = 0.10, 5, 5


def falling(base: TrainConfig) -> TrainConfig:
    """Lower the learning rate in a straight line to 0 at the last step."""
    from stable_baselines3.common.utils import LinearSchedule  # after the package

    rate = LinearSchedule(base.model_kwargs["learning_rate"], 0.0, 1.0)
    return dataclasses.replace(
        base, model_kwargs={**base.model_kwargs, "learning_rate": rate}
    )


STUDY = kit.Study(
    name="limit_runs",
    page=kit.DOCS / "paddle_limit_runs.md",
    schema="paddle-limit-runs/1",
    evidence=kit.DOCS / "paddle_limit_evidence.json",
    arms={"constant": kit.Arm(), "falling": kit.Arm(falling)},
    seeds={str(n): 15_011_000 + 1_000 * n for n in range(1, 7)},
    score_seeds=LIMIT_RUNS,
    scored=kit.LONG,
    scripted=True,
)
FINAL = [
    ("A hit the ball, receiving", "receiving_k1", ".1%"),
    ("First shot in", "receiving_landed", ".1%"),
    ("Second hit", "receiving_k2", ".1%"),
    ("A hit the ball, serving", "serving_k1", ".1%"),
    ("First shot in", "serving_landed", ".1%"),
    ("Second hit", "serving_k2", ".1%"),
    ("A's returns", "returns", ".2f"),
    ("Rally returns", "rally_returns", ".2f"),
]


def reliable(shares: list[float]) -> str:
    """The first rule, for one arm: enough seeds reach the bar."""
    if len(shares) < len(STUDY.seeds):
        return "INCOMPLETE"
    passed = sum(share >= BAR for share in shares) >= ENOUGH
    return "RELIABLE" if passed else "NOT RELIABLE"


def report(results: kit.Results) -> list[str]:
    """The page's order: the verdicts, then each arm under its own heading."""
    lines, rules = [], []
    for arm in STUDY.arms:
        _, *tables = kit.seed_table(
            results,
            arm,
            [
                ("Second hit, receiving", "receiving_k2", ".1%"),
                ("Rally returns", "rally_returns", ".2f"),
                ("Real noise", "noise", ".2f"),
            ],
            updates=True,
        )
        lines += [f"#### `{arm}`", *tables]
        ends = {n: run["scores"][str(kit.THIRD)] for n, run in results.runs[arm].items()}
        if results.scripted:
            ends["scripted player"] = results.scripted["scores"]["0"]
        rows = [
            [n, *(format(kit.rates(s)[key], form) for _, key, form in FINAL)]
            for n, s in ends.items()
        ]
        lines += [*kit.table(["Seed, at 3M", *(title for title, _, _ in FINAL)], rows), ""]
        second = results.values(arm, "receiving_k2", kit.THIRD)
        rallies = results.values(arm, "rally_returns", kit.THIRD)
        reached = f"{sum(s >= BAR for s in second)} of {len(second)}"
        mean = f"{np.mean(rallies):.2f}" if rallies else "–"
        rules.append([arm, reached, f"**{reliable(second)}**", mean])
    head = "Learning rate|Seeds with 10% second hits or more|Verdict|Average rally returns"
    better = kit.pair_rule(results, "rally_returns", kit.THIRD, PAIRS)
    return [
        *kit.table(head.split("|"), rules),
        "",
        f"More rally returns, by the pair rule: **{better}**",
        "",
        *lines,
    ]


if __name__ == "__main__":
    kit.main(STUDY, report)
