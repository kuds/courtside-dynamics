# Does reducing the training serve angle help on standard feeds?

The [first-return measurements](paddle_first_returns.md) show frequent
misses and long shots. This comparison tests one possible intervention
for reaching the ball. Does removing lateral angle noise during training
raise the share of **receiving points with a legal first hit** when play
returns to the usual distribution?

## Registered comparison

Each pair trains two PPO policies from scratch on the corrected ground
task. **Full** draws lateral launch angles uniformly from −4° to +4°.
**Straight** draws a zero angle. Both use the same random draws for
starting position, speed and elevation, including lateral position noise.
This changes the initial feed on both sides of the court during training.
A straight feed can still start off the centerline.

| Jobs | Training seed | Fresh episode seeds, inclusive |
|---|---:|---:|
| full-1 and straight-1 | 12001000 | 61000000–61000029 |
| full-2 and straight-2 | 12002000 | 61000100–61000129 |

The two members of each pair share their initialization, worker,
evaluation, confirmation and fresh seed assignments. Play can diverge
and produce different numbers of serves and clearance redraws. Match
**episodes by seed and initial server**. Point index is unsuitable for
matching. Both pairs use new seeds disjoint from the [pilot](paddle_ppo_pilot.md)
and reserved blocks, including the sealed 4100–4199 holdout.

Each job has the pilot's CPU PPO recipe, shaping, alternating first server,
120 rollouts of 8 × 1,024 transitions, 30 selection batches and paired
confirmation procedure. All four jobs together cost **3,932,160 training
transitions** plus evaluation. Only training receives the custom feed.
Selection, paired confirmation, closing evaluation and fresh diagnosis all
use the same full-variation, unshaped `paddle-npoint@v4` configuration.
Training and evaluation constructors are stored separately. The task and
evaluation protocol remain unchanged.

## Analysis before inspecting results

For each selected checkpoint score 30 fresh episodes of 1,500 steps,
alternating first server A and B. Count all B-served points, including
partial points. The primary comparison is the **straight minus full**
difference in first legal hit rate, in percentage points. Calculate each
rate as the pooled numerator over that arm's own point count. Also report
contact, first legal shot crossing toward B, first shot landing in bounds
and two or more legal A hits on the same point. Use the same denominators.
Show A-served points separately. Inspect approach geometry and unresolved
shots before interpreting these rates.

Compute a 95% percentile interval for each difference by drawing the same
30 episode indices with replacement in both arms 10,000 times with NumPy
seed 732. Recompute both ratios on every draw and omit zero-denominator
draws, reporting the number retained. These intervals describe variation
within a matched pair. Report the pairs separately. Two training seeds
cannot establish superiority across future training runs. There is no
extra seed, automatic promotion or change to the Phase 4 verdict.

## Run and audit

The code of this study is no longer in `main`. To start a new study with the
commands below, check out commit `a614266`. To audit the original one, use
commit `9233972`, which produced it. No other version of the code passes the
check against its plan.

Use the training dependencies on a clean revision with the registered
CPU settings. Start a new study once. Archive the printed digest and
`plan.json` before launching the four jobs.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MKL_CBWR=COMPATIBLE
pilot=courtside_dynamics.experiments.paddle_pilot
study=runs/paddle-serve-comparison
python -m "$pilot" freeze "$study" --serve-comparison
```

The study type and complete profiles are bound to the plan. Only listed
jobs may launch. The four jobs can run concurrently on a suitable host
or sequentially as shown here.

```bash
for job in full-1 straight-1 full-2 straight-2; do
    python -m "$pilot" run "$study" "$job" || break
done
python -m "$pilot" report "$study"
python -m "$pilot" report "$study" --read-only
```

Keep all attempt markers, job folders, checkpoints and normalizers,
including failed attempts. The report rechecks the source, registration,
manifests, full selection trace, best policy and fresh measurement hashes.
It recomputes first-return summaries from points. `COLLECT` identifies
outstanding work. `REVIEW` blocks further launches after a failed or
damaged attempt. `COMPLETE` means both pairs are available for inspection.
Only a complete comparison publishes differences. The read-only command
prints JSON and never rolls additional episodes.
