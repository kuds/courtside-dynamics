# Can shorter swings on incoming serves preserve A's serving game?

[Phase 5E](paddle_swing_results.md) suggested that 25% forward travel
could improve A's first return on B serves. Applying the same adjustment
to A's own serving points also cost A reach. Phase 5F tests one change
on new feeds. It leaves training, rewards and environment defaults alone.

## Fixed comparison

Use deterministic PPO from the scheduled straight-2 snapshot at step
983,040 with its own observation normalizer. Verify the policy and
normalizer against the [Phase 5D selection](paddle_selection_results.md).
Play full-variation, unshaped `paddle-npoint@v4` with the scripted opponent.

Run **240 pairs** on seeds **63,000,000–63,000,239** inclusive, alternating
the opening server from A to B. Each arm plays a full 1,500-step episode.
Use the same seed and opening server in each pair.

- **Original** uses the saved policy throughout.
- **Receiving only** uses the [Phase 5E target adjustment](paddle_swing.md)
  exclusively on points served by B. Once the ball bounces on A's side,
  while A awaits its first hit, retain 25% of positive x travel from
  A's observed paddle position toward its requested target at each step.
  Preserve retreat, lateral and vertical commands. Stop the adjustment
  at the first hit or point end. The policy responds to the resulting
  observations throughout the rest of the episode.

Check observations and policy actions through the first intervention.
Require all 120 opening A-served point records to match. Reject a changed
command on any A serve. Later serving outcomes can still differ because
earlier shots change the state at the next feed, the time left and how
many points fit in an episode.

## Outcomes and uncertainty

The **primary outcome** is the change in the share of all B-served points
where A's first legal shot lands in bounds. Subtract original from
receiving only. Count missed, unplayable and unfinished points in the
denominator, with an unconfirmed shot at timeout counting as no landing.
Pool each arm's points separately.

Check the same rate and first legal hits on A serves for a tradeoff.
Report double hits attributed to A and points with a second confirmed A
return by role. Track second legal hits separately since they may go out.
Check first landings and later confirmations against the episode counters.
Compare total and later confirmed A returns per episode to account for
different point counts within the fixed horizon.

Resample whole pairs 10,000 times with NumPy seed 732. Recompute pooled
rates on each draw and use the 2.5th and 97.5th percentiles of paired
differences with valid denominators. Apply the same draws to differences
in mean episode totals. Intervals cover feed variation for one checkpoint.
No equivalence margin is specified for serving. A serving interval that
includes zero leaves both harm and improvement possible. This study alone
cannot establish a training benefit.

## Reproduce

The code of this study is no longer in `main`. For the commands below, check
out commit `a614266`.

From a clean repository root with the original training dependencies,
use the extracted study folder from `paddle-phase5e.zip` or
`paddle-phase5f.zip`. Choose a new output directory.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MKL_CBWR=COMPATIBLE
module=courtside_dynamics.experiments.paddle_receiving
study=/path/to/study
out=runs/paddle-receiving
python -m "$module" freeze "$out" --study "$study"
python -m "$module" run "$out" --study "$study" --workers 4
python -m "$module" recount "$out"
```

Freeze checks the source revision, evaluation versions and archive.
Run rechecks the registration and claims the output before simulation.
Recount reads one episode pair per line from `pairs.jsonl`, verifies the
digests and recomputes the report without loading model weights.
