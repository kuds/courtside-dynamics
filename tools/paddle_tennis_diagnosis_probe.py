"""PaddleTennis ground-era diagnosis: where do the learned rallies die?

The ground-era pilot (run ``20260808_022106``) solved the serve return
(success 0.97) and plateaued at ~1.3 crossings — 6x below the scripted
band (7.78) — with ``out_of_bounds`` ending 83-100% of episodes, and
the run video shows the paddle wandering after its first hit. This
probe turns that video impression into numbers by instrumenting every
exchange of every point, for the learned checkpoint AND the ground
oracle on the same seeds (the oracle row calibrates every metric):

- **Shot ledger** (per racket hit): did the shot cross, where did it
  land (depth, lateral, in/out), or did it die in the net — split by
  hitter and by exchange index, so "the policy's second stroke lands
  long" and "the oracle mishandles the policy's returns" are separate
  rows, not one confounded taxonomy.
- **Exchange survival**: P(the point reaches the policy's k-th hit).
- **Point-ender attribution**: who struck the ball that ended the
  point, and how (shot out / shot net / receiver never reached it /
  volley fault / cap).
- **Recovery hold** (the "zipping all over the court" number): paddle
  XY path length from 0.3 s after the policy's own legal hit (swing
  follow-through excluded) until the opponent's next legal hit — a
  trained player holds ground while its shot is away (the oracle's
  hold-low recovery); an untrained tail wanders.
- **Ready-position error**: when an incoming ball bounces on the
  policy's side, the paddle's XY distance from the bounce point at
  bounce time, and whether the policy touches the ball at all before
  the point ends.

Hypotheses this separates (the pilot cannot): H1 credit starvation
(the policy's returns land out, so exchange 2+ is never rewarded and
its behavior there is untrained noise), H2 stroke miscalibration only
(returns land out but positioning is fine), H3 opponent asymmetry
(policy returns land in; the oracle's replies land out).

Usage::

    # Continuous evaluation on the current recipe, with no checkpoint
    python tools/paddle_tennis_diagnosis_probe.py --oracle

    # Measure the checkpoint on its recorded evaluation task
    python tools/paddle_tennis_diagnosis_probe.py \
        --model .../model/best_model.zip \
        --vec-normalize .../model/best_vec_normalize.pkl

The standalone oracle uses the continuous PaddleTennis evaluation recipe.
With a checkpoint, the recorded evaluation constructor defines the task
and its scheduled diagnosis settings supply the default seed range.
Use --one-point for a separate one-point probe and --json for the full
machine-readable measurement. Without a recorded schedule, seeds default
to calibration block **5200-5299** from the diagnosis snapshot's ledger.
The reserved block 4100-4199 is never touched here.
"""

from __future__ import annotations

import argparse
import json
import sys
from functools import partial

from courtside_dynamics.envs._paddle_court import (
    scripted_ground_opponent,
)
from courtside_dynamics.envs.paddle_tennis import PaddleTennisEnv
from courtside_dynamics.experiments.records import resolve_checkpoint
from courtside_dynamics.recipes import make_eval_env_fn
from courtside_dynamics.seed_ledger import DIAGNOSIS_CALIBRATION, refuse_reserved
from courtside_dynamics.training.algos import CheckpointPolicy
from courtside_dynamics.training.paddle_diagnosis import (
    P_DIAG_EPISODES,
    P_DIAG_SEED_START,
    diagnosis_record,
    evaluation_kwargs,
    format_diagnosis,
    run_player,
)

try:
    from tools._checkpoint import add_checkpoint_arguments
except ModuleNotFoundError:  # run as a script: tools/ itself is on sys.path
    from _checkpoint import add_checkpoint_arguments  # type: ignore[no-redef]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--episodes", type=int, help="override the recorded episode count"
    )
    parser.add_argument(
        "--seed-start",
        type=int,
        help="first calibration seed (see the snapshot's ledger)",
    )
    parser.add_argument(
        "--oracle",
        action="store_true",
        help="instrument the ground oracle (reference row; the "
        "default when no --model is given)",
    )
    parser.add_argument(
        "--one-point", action="store_true", help="end each episode at the first point"
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="write the complete diagnosis record to stdout",
    )
    parser.add_argument(
        "--alternate-first-serve",
        action="store_true",
        help="start episodes with A then B, independent of the previous point count",
    )
    add_checkpoint_arguments(parser)
    args = parser.parse_args(argv)
    if args.model and args.oracle:
        parser.error("choose either --oracle or --model")
    if args.vec_normalize and not args.model:
        parser.error("--vec-normalize requires --model")
    checkpoint = None
    schedule = None
    if args.model:
        checkpoint = resolve_checkpoint(
            args.model,
            normalizer_path=args.vec_normalize,
            allow_legacy=args.allow_legacy,
        )
        schedule = checkpoint.config.get("train_config", {}).get("checkpoint_diagnosis")
        if schedule is not None and not isinstance(schedule, dict):
            parser.error("invalid checkpoint_diagnosis in config.json")

    episodes = args.episodes
    if episodes is None:
        episodes = (
            schedule.get("episodes", 30) if schedule is not None else P_DIAG_EPISODES
        )
    if type(episodes) is not int or episodes <= 0:
        parser.error("--episodes must be positive")
    seed_start = args.seed_start
    if seed_start is None:
        seed_start = (schedule or {}).get("seed_start", P_DIAG_SEED_START)
    refuse_reserved(seed_start, episodes, allow=(DIAGNOSIS_CALIBRATION,))

    if checkpoint is None:
        policy = scripted_ground_opponent
        env_fn = make_eval_env_fn(
            "PaddleTennis",
            env_overrides={"points_per_episode": 1} if args.one_point else None,
        )
        label = "ground oracle (reference)"
    else:
        kwargs = evaluation_kwargs(checkpoint.config)
        policy = CheckpointPolicy(checkpoint, PaddleTennisEnv, algo=args.algo)
        if args.one_point:
            kwargs["points_per_episode"] = 1
        env_fn = partial(PaddleTennisEnv, **kwargs)
        label = f"checkpoint:{args.model}"

    traces, travels = run_player(
        policy,
        episodes=episodes,
        seed_start=seed_start,
        env_fn=env_fn,
        alternate_first_serve=args.alternate_first_serve,
    )
    record = diagnosis_record(
        traces,
        label,
        interpoint_travels=travels,
        step=checkpoint.step if checkpoint else None,
        run_id=checkpoint.run_id if checkpoint else None,
    )
    if checkpoint:
        record["model_sha256"] = checkpoint.model_sha256
        record["normalizer_sha256"] = checkpoint.normalizer_sha256
        record["bindings_verified"] = checkpoint.verified
    print(
        json.dumps(record, allow_nan=False) if args.json else format_diagnosis(record)
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
