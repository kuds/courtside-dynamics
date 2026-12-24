# Does ranking A's own returns select a better checkpoint?

The [reward audit](paddle_rewards.md) showed that task reward can improve
when an episode has fewer completed points, even when the policy lands
no returns. Phase 5D tests one change to checkpoint selection. Neither
the PPO recipe nor the deployed selection rule changes.

## Comparison fixed before fresh scoring

Use all 30 scheduled snapshots and their observation normalizers from
each of the [four archived Phase 5B training runs](paddle_serve_results.md).
No new training, checkpoint interpolation or final post-update save enters
the comparison. The two selectors see the same standard batches.

| Priority | Reward rule | Returns rule | Strict improvement required |
|---|---|---|---:|
| 1 | Second or later confirmed A returns per episode | Same | > 1/60 |
| 2 | Share of episodes reaching that milestone | Same | > 1/60 |
| 3 | Mean task reward | All confirmed A returns per episode | > 0.25 |

A is the policy and B is its scripted opponent. Use the first difference
outside tolerance, on each block independently. Require the challenger
to win on **both** the standard and confirmation blocks against that
rule's incumbent. An initial incumbent needs both scores. Ties keep the
incumbent. The last threshold stays fixed so only the metric changes.
For returns, that requires at least eight additional confirmations in
a 30-episode batch when the first two criteria tie.

Recover standard metrics from the original evaluation CSVs. For every
checkpoint proposed by either rule, run its scheduled policy and normalizer
on the original 30 paired confirmation feeds. Share that measurement
between the selectors. Check all seven previously recorded metrics on
the original draws, the original confirmation schedule and all four
original winners. Stop on mismatch. Write both selections for all jobs
before opening the fresh blocks. Score each distinct winner once per job.

## Fresh feeds and interpretation

Each job has its own new 30-episode block. Pair episodes by seed and
initial server, alternating A then B. Both winners face the full-variation
unshaped `paddle-npoint@v4` task for 1,500 steps per episode.

| Archived job | Fresh seeds, inclusive |
|---|---:|
| full-1 | 62000000–62000029 |
| straight-1 | 62000100–62000129 |
| full-2 | 62000200–62000229 |
| straight-2 | 62000300–62000329 |

The primary outcome is the percentage of **all B-served points** on
which A's first legal shot lands in bounds. Include partial points,
misses and illegal contacts in the denominator. Report the returns
rule minus the reward rule in percentage points. Show serving separately,
along with contact, legal hits, crossings and second hits. Reconcile
first landings plus later returns against the environment's confirmation
counter in every episode.

Use each winner's own pooled point denominator. Draw 10,000 paired
whole-episode bootstrap samples with seed 732 and report the 2.5th and
97.5th percentiles of the differences, omitting draws with an empty
denominator and counting valid draws. Keep the four comparisons separate.
The intervals describe these specific policies and feeds. An all-zero
sample cannot estimate the probability of a rare return on other feeds.
These trajectories motivated the hypothesis and come from just two
training seeds. The study is descriptive, with no automatic promotion,
extra jobs or access to the sealed holdout.

## Reproduction

The code of this study is no longer in `main`. For the commands below, check
out commit `a614266`.

Use the repository root with the training dependencies, the producing
versions and the extracted Phase 5B `paddle-phase5.zip` study. The
original study is read-only. The output directory must be new.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MKL_CBWR=COMPATIBLE
module=courtside_dynamics.experiments.paddle_selection
out=runs/checkpoint-comparison
study=/path/to/study
python -m "$module" freeze "$out" --study "$study"
python -m "$module" run "$out" --study "$study" --workers 4
python -m "$module" recount "$out"
```

Freeze verifies the training archives against the committed manifests,
checks the original selections and records the source, settings and
standard evaluation digest. Run checks those inputs again and refuses
to overwrite an attempt. Recount verifies the recorded decisions, snapshot
identities, fresh files and paired results in memory without loading any
model. It uses the frozen standard metrics and the committed Phase 5B
evidence. The full simulation also requires the archived training files.
