# PaddleTennis PPO pilot and replication

This preregistration asks whether a policy trained from scratch on
`paddle-tennis-ground/2` with `paddle-world-spin/2` learns a first legal hit
when receiving, then whether the same recipe produces a second legal hit
on new runs. Historical scores are descriptive only.

## Freeze and benchmark

The code of this study is no longer in `main`. To start a new study with the
commands below, check out commit `a614266`. To audit the original one, use
commit `cdb9eda`, which produced it. No other version of the code passes the
check against its plan.

Install the training dependencies with `python -m pip install '.[train]'`
or use the corresponding editable checkout. Use one new directory for this
experiment. Keep its contents together, including failed attempts.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
pilot=courtside_dynamics.experiments.paddle_pilot
study=runs/paddle-ppo
python -m "$pilot" freeze "$study"
python -m "$pilot" benchmark "$study"
python -m "$pilot" report "$study"
```

Before training, archive `plan.json` and its printed digest. It commits to
the hardware and thread settings, software versions, package source digest,
resolved training and evaluation settings, protocol, seed allocation, selection
rule and analysis. The pilot requires the registered CPU protocol with
pinned numerics. Every launch recomputes and compares the entire commitment.
Preserve the environment and producing revision for all jobs.

The separate benchmark measures four PPO rollouts and one complete
selection cycle with paired confirmation, followed by the trainer's
closing evaluation. Check the observed seconds and the two estimates in
`report.json` before committing the training budget. The estimates multiply
training and overhead by 30, use half the observed paired evaluation time
per batch, and add one closing batch. One scenario assumes only the required
first confirmation. The other assumes a confirmation at every evaluation.
Actual runtime depends on contention and episode dynamics. Budget another
45,000 simulation steps per job for fresh scoring and time it separately.

## Launch only eligible jobs

After a verified benchmark, these two jobs may run concurrently. Each uses
one process with eight training environments in a DummyVecEnv and one
evaluator worker per stream.

```bash
python -m "$pilot" run "$study" pilot-1 > "$study/pilot-1.log" 2>&1 &
first=$!
python -m "$pilot" run "$study" pilot-2 > "$study/pilot-2.log" 2>&1 &
second=$!
wait "$first"
wait "$second"
python -m "$pilot" report "$study"
```

For each further job listed under `eligible`, run
`python -m "$pilot" run "$study" JOB` and repeat the report command.
Each job claims a directory once. Keep its matching `*.attempt.json`
marker at the study root. Renaming a job or losing its directory triggers
review. Never recreate a study to reroll an unfavorable result. A missing
receipt requires a live local worker on the original POSIX host. Investigate
any interrupted attempt and preserve its partial artifacts. It cannot
qualify a later stage.

| Job | Training seed | Fresh block, inclusive |
|---|---:|---|
| benchmark | 8000000 | none |
| pilot-1 | 8001000 | 60000000–60000029 |
| pilot-2 | 8002000 | 60000100–60000129 |
| pilot-3 | 8003000 | 60000200–60000229 |
| replication-1 | 8004000 | 60000300–60000329 |
| replication-2 | 8005000 | 60000400–60000429 |
| replication-3 | 8006000 | 60000500–60000529 |

The trainer uses offsets 0–7 for training workers, 8 for closing and 9
for the info worker. Within each run the selection and confirmation
batches reuse their own 30 consecutive seeds starting at offsets 1,000,000
and 1,100,000. All blocks across runs are disjoint. The ledger reserves
the six fresh blocks. Seeds 4100–4199 remain sealed and 5200–5299 remain
diagnosis only.

## Fixed policy and scoring

Each full job uses the PaddleTennis PPO CPU profile in `plan.json` for
120 rollouts of 8 × 1,024 steps, or 983,040 transitions. Two initial
jobs cost 1,966,080 training transitions. Training keeps contact and reach
shaping at 0.25 each. Each training worker starts episode one with A
serving, then alternates the first server by episode. The pilot sets this
at reset, independently of the number of points in the previous episode.
Points within each episode retain the regular alternating serve rule.
Patience and degeneracy stops are disabled. The pilot checks actual first
serves on every worker and verifies the half A, half B split on every
selection and confirmation batch.

Every 32,768 transitions, score 30 continuous 1,500-step episodes under
`paddle-npoint@v4` with drills and shaping off. First serves alternate A
and B by episode, starting with A. This adds 1,350,000 selection steps
per full job. Each required confirmation adds 45,000 steps. Compare
mean second-or-later confirmed A returns per episode, then the share
of episodes with at least one such return, then task reward. Tolerances
are 1/60, 1/60 and 0.25, respectively. Confirm the first best and each
qualifying challenger against the incumbent on the separate paired block.

Save every evaluated policy, normalizer, PPO epoch count and Adam step
count. Verify both the training manifest and the selection replay before
opening the selected checkpoint's fresh block. The trainer's closing
evaluation uses the later final update. It records episode lengths, timeout
and truncation flags, unsafe penalties and nonfinite endings. Any short or
unsafe episode pauses the experiment, including a fault on the final step.
Closing rewards play no part in selection or the learning decision.
Fresh scoring runs deterministic CPU inference with the selected normalizer
on 30 new episodes under the same task and serve schedule.

## Read the decision

`report` checks the plan against the current package digest, recipe, protocol,
seeds, budgets, selection and analysis rules before determining eligibility.
It then verifies the training files and fresh evidence without rerolling
episodes. It writes a short recommendation to `report.md` and complete
per-job details to `report.json`. Archive these with the plan, job
receipts, `fresh.json` point and shot evidence, and each `train/` directory.
The latter includes `sync_manifest.json`, `run_record.json` and
`reports/pilot_selection.json`. Reported job seconds sum known timings,
including failed or invalid attempts with an intact time record. Missing
timings are listed, so the sum is a lower bound. Simultaneous attempts
overlap. Training and overhead exclude periodic and closing evaluations.

For a read-only audit, use `python -m "$pilot" report "$study" --read-only`.
This prints JSON without writing to the archive. Reviewers can use another
host or Git commit with the same package content, dependency versions and
pinned CPU settings. All saved training provenance is still checked against
the original plan. Eligible jobs may only launch under the original full
commitment.

For receiving, pool every B-served point across the run, including partial
points. The k=1 numerator counts points with at least one legal A hit.
For k=2, require two or more on the same point. Calculate both rates
separately on A-served points. Report partial counts, denominators, hits
and the confirmed-return headline. For each seed, resample 30 entire
episodes with replacement 10,000 times using NumPy's default generator
seeded with 732. Recompute pooled ratios in each draw. Report 2.5th and
97.5th percentiles and the number of draws with a positive denominator.
The headline uses the same episode draws. These intervals describe
variation within one run. Three training seeds provide limited precision.

- **REVIEW** pauses the experiment on a failed attempt, damaged evidence,
  unsafe scoring, unexpected seed or serve order, or zero denominator.
- **PILOT** requires fresh receiving k=1 of at least 50% on two seeds.
  If the first two split, **EXTEND** allows exactly one additional seed.
  **STOP** ends the pilot after two misses. Inspect first-hit traces,
  reward gradients and PPO settings.
- **REPLICATE** uses three new training seeds with the frozen settings.
  **REPLICATED** requires fresh receiving k=2 of at least 10% on each.
  **INVESTIGATE** means at least one missed. Check first-hit failures
  separately from losses on the second exchange and vary one factor at a time.

No result authorizes scaling automatically. A claim of improvement requires
a separately budgeted, matched comparison on a common task and protocol.
