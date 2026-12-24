# PaddleTennis: a learning rate that falls after 1 million steps

Kind: **Measured**, 2026-12-23. The plan was committed before the first run.

With the forward limit and a constant learning rate, PPO learns PaddleTennis
fast, but half of the runs then get worse. With a rate that falls from the
first step, two of the four runs that learn clearly improve after 1 million
steps and none gets clearly worse, but two runs never learn to land a shot.
Does it help to keep the rate for the first million steps and lower it after
that?

**It beats a constant rate, but does not show that the extra steps are worth
it.** With the later fall PPO lands more shots than with a constant rate in five
of six pairs. Only three of the six seeds land more than they did at 1 million
steps, and the rule needs five, so the next runs stop there. The
[results](#results) are below the plan.

## Why

The [limit runs](paddle_limit_runs.md#results) compare a constant rate with
one that falls from the start:

| Shots landed per episode | 1M | 2M | 3M |
|---|---|---|---|
| constant 1 | 2.31 | 2.80 | 2.53 |
| constant 2 | 1.53 | 1.17 | 1.15 |
| constant 3 | 3.32 | 3.19 | 3.08 |
| constant 4 | 4.02 | 3.89 | 3.21 |
| constant 5 | 1.82 | 1.93 | 1.85 |
| constant 6 | 2.08 | 2.25 | 2.37 |
| **constant, average** | 2.51 | 2.54 | 2.36 |
| falling 1 | 0.11 | 0.06 | 0.02 |
| falling 2 | 0.00 | 0.00 | 0.00 |
| falling 3 | 1.51 | 1.67 | 1.63 |
| falling 4 | 1.97 | 2.74 | 3.25 |
| falling 5 | 3.13 | 3.58 | 3.85 |
| falling 6 | 1.34 | 1.88 | 1.44 |

- **Constant: the last 2 million steps bring nothing on average.** From 1
  million steps to the end seeds 1 and 6 improve, seeds 2, 3 and 4 get worse
  and seed 5 stays the same. Against serves five of six got worse: on average
  71% of first shots land in at 1 million steps and 59% at the end.
- **Falling: four of six learned to land shots.** From 1 million steps to the
  end seeds 4 and 5 clearly improve. Seeds 3 and 6 end about where they were.

The plan was written when seeds 1 to 4 were finished. Three of those four
constant runs had got worse. Seeds 5 and 6 then landed slightly more at the
end, which makes the reason for this test weaker. They came in before any
`late` run started, and changed no rule.

The [long runs](paddle_long_runs.md) on the version before do not show whether
this is special to the forward limit. Five of the six landed more at 3 million
steps than at 1 million, but those five had landed at most 0.48 shots per
episode at 1 million. The only one that had learned by then fell from 2.42 to
1.88.

The exploration noise shrinks to its floor by about 1.9 million steps and
stays there. Most of the average drop in landed shots comes after that. The
same change of the policy then counts for more, so `approx_kl`, the size of an
update measured against the noise, grows from an average of 0.08 over the
first third of a run to 0.6 over the last. That is a plausible cause of the
decline, not a shown one.

## Plan

- **Arms.** `late` keeps the rate at 3e-4 for the first 983,040 steps and then
  lowers it in a straight line to 0 at the last step. `constant` is not
  trained again. Up to that step both arms are the same run, so they share
  the policy saved there, and any difference comes from what follows.
- **View.** The observation that wins the
  [plain-view runs](paddle_plain_view.md): `plain` if it is better there,
  otherwise the one with the labels. The other arm is the runs with that view
  and a constant rate. No job starts before that verdict is on its page. (It
  came on 2026-12-23: no clear difference, so the runs use the labels.)
- **Setup.** Otherwise that of the other arm: the same six training seeds,
  tuned PPO from scratch and 3,006,464 steps. That makes six new runs.
- **Scoring.** As in the other arm: the policies saved at 983,040 and
  1,966,080 steps and the final one play the same 100 episodes, on seeds
  83000000-83000099.
- **Check before any verdict.** The scores at 983,040 steps must be equal in
  both arms. If they are not, the runs differ in more than the rate. Then
  there is no verdict, and nothing is decided until the cause is found.
- **Measure.** Shots landed per episode by the final policy, against serves
  and returned balls together.
- **First rule.** An arm is *better* if it lands more than the other in at
  least five of the six pairs of runs with the same seed. A tie counts for
  neither. Otherwise there is no clear difference.
- **Second rule, for each arm alone.** The arm *gains after 1 million steps*
  if its final policy lands more than the shared policy at 983,040 steps in at
  least five of the six seeds.
- **What they decide.** The next runs use `late` if it is better, and the
  constant rate otherwise. If the arm they use does not gain after 1 million
  steps, they stop at 983,040 steps, because the rest of the training costs
  twice as much again and has not shown its worth.
- **Failed jobs.** A job that crashes or is interrupted starts again from
  scratch with the same seed, and the rerun is noted here. No run is replaced
  because of its score. No verdict is given before all six are scored.

**How far to trust it.**

- Without any real difference the first rule names `late` 11% of the time, if
  every pair is open. With the labels it can be more or less, because the
  scores of all six `constant` runs are known. Seeds 2, 3 and 4 ended low, so
  chance beats them more easily, and seeds 1 and 6 ended high.
- The scores at 1 million steps may be high by chance too. That works against
  both arms in the second rule. With the labels that rule is already decided
  for `constant`: it lands more at the end in only three of six seeds, so it
  does not gain. If `late` is not better there, the next runs stop at 983,040
  steps.
- If `plain` is chosen because its runs were high, that works against `late`.
- Six pairs show only a large effect. If `late` really wins 80% of all pairs,
  the first rule finds it 66% of the time.

**Also reported, without a rule:** landed shots from returned balls, rally
returns, second hits, the noise and `approx_kl`.

`tools/paddle_late_fall.py` ran, scored and reported the jobs.
[Reproduce](#reproduce) names the commits that have it. The schedule is
`HoldThenFall` in `src/courtside_dynamics/training/schedules.py`.

## Results

Run on 2026-12-23 at commit `16e376c`. All six jobs finished, with no crash or
rerun. The scores at 983,040 steps are equal in both arms, episode by episode.
Apart from run times the training logs are equal too, until the first update
with a lower rate at 991,232 steps.

More shots landed at 3M, by the rule: **LATE**

constant gains after 1M, by the rule: **NO (3 of 6 seeds)**

late gains after 1M, by the rule: **NO (3 of 6 seeds)**

Shots landed per episode:

| Seed | Both arms, 1M | `constant`, 3M | `late`, 3M | `late` minus `constant` | `late` since 1M |
|---|---|---|---|---|---|
| 1 | 2.31 | 2.53 | **3.10** | +0.57 | +0.79 |
| 2 | 1.53 | 1.15 | **1.32** | +0.17 | -0.21 |
| 3 | 3.32 | 3.08 | **3.73** | +0.65 | +0.41 |
| 4 | 4.02 | 3.21 | **3.87** | +0.66 | -0.15 |
| 5 | 1.82 | **1.85** | 1.71 | -0.14 | -0.11 |
| 6 | 2.08 | 2.37 | **2.78** | +0.41 | +0.70 |
| Average | 2.51 | 2.36 | 2.75 | +0.39 | +0.24 |

- **`late` is better by the first rule.** It lands more in five of the six
  pairs. With six open pairs chance alone does that 11% of the time. Here the
  `constant` scores were known before, so the true figure can be higher or
  lower. This is a lead and not proof.
- **`late` does not gain after 1 million steps by the second rule.** Seeds 1, 3
  and 6 land clearly more at the end than at 1 million steps. Seed 2 lands less.
  Seeds 4 and 5 end slightly lower, close to the noise of 100 episodes.
- **So the next runs stop at 983,040 steps,** as the plan says. The rate has
  not started to fall by then, so these are runs with a constant rate. A run
  that has a reason to go on lowers its rate after that step.
- **That is a choice about cost.** It does not show that the policy at 983,040
  steps is the best one. The final `late` policies land more on average, 2.75
  against 2.51. The standard error of that gain over the six seeds is 0.18, so
  they can neither show it nor rule it out.
- **`late` ends higher partly because less is lost.** Three seeds get worse with
  a constant rate. With the later fall seed 3 gains 0.41 instead of losing 0.24,
  seed 4 loses 0.15 instead of 0.81 and seed 2 loses 0.21 instead of 0.38. Seeds
  1 and 6 improve in both arms, and more with the later fall. The average loss
  with a constant rate is small next to the spread between seeds (0.15, with a
  standard error of 0.17), so a general decline is not shown either.
- **Two seeds never learn to land a returned ball.** Seeds 2 and 5 land none at 1
  million steps and none at the end. Two seeds are too few to say that a skill
  missing at 1 million steps cannot come later. Seed 5 still raises its second
  hits from 28% to 54%.

Reported without a rule, averages of the final policies:

- Second hits on the points it receives: 47.8% with `late` and 32.5% with
  `constant`. `late` is higher in all six pairs, and every seed is above 30%.
- Rally returns: 0.80 per episode against 0.47. The scripted player makes 4.45.
- Landed shots from returned balls: 1.44 per episode against 1.12.
- `approx_kl` grows much less once the rate falls. It averages 0.20 over the
  middle third of training and 0.13 over the last, against 0.33 and 0.60 with a
  constant rate. That fits the cause suggested above, but the rate also changes
  everything else about an update, so it does not prove it.

### Every run

#### `constant`

| Seed | Shots landed per episode: 1M | 2M | 3M | From returned balls: 1M | 2M | 3M | Rally returns: 1M | 2M | 3M | Second hit, receiving: 1M | 2M | 3M | Real noise: 1M | 2M | 3M | `approx_kl`, each third |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 2.31 | 2.80 | 2.53 | 0.53 | 1.40 | 1.28 | 0.29 | 0.60 | 0.36 | 35.5% | 43.4% | 29.7% | 1.00 | 0.20 | 0.20 | 0.08 / 0.27 / 0.56 |
| 2 | 1.53 | 1.17 | 1.15 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 26.6% | 18.9% | 15.1% | 0.93 | 0.20 | 0.20 | 0.07 / 0.29 / 0.62 |
| 3 | 3.32 | 3.19 | 3.08 | 2.18 | 2.13 | 2.09 | 1.15 | 1.01 | 0.95 | 51.2% | 40.2% | 26.1% | 0.85 | 0.20 | 0.20 | 0.08 / 0.37 / 0.62 |
| 4 | 4.02 | 3.89 | 3.21 | 2.90 | 2.85 | 1.95 | 2.00 | 1.84 | 0.99 | 74.1% | 65.5% | 48.0% | 0.81 | 0.20 | 0.20 | 0.09 / 0.39 / 0.64 |
| 5 | 1.82 | 1.93 | 1.85 | 0.00 | 0.01 | 0.04 | 0.00 | 0.01 | 0.02 | 28.2% | 56.1% | 47.9% | 0.91 | 0.20 | 0.20 | 0.08 / 0.33 / 0.59 |
| 6 | 2.08 | 2.25 | 2.37 | 0.72 | 1.19 | 1.34 | 0.16 | 0.31 | 0.47 | 20.0% | 23.6% | 28.0% | 0.88 | 0.20 | 0.20 | 0.08 / 0.34 / 0.61 |

#### `late`

| Seed | Shots landed per episode: 1M | 2M | 3M | From returned balls: 1M | 2M | 3M | Rally returns: 1M | 2M | 3M | Second hit, receiving: 1M | 2M | 3M | Real noise: 1M | 2M | 3M | `approx_kl`, each third |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 2.31 | 2.72 | 3.10 | 0.53 | 1.22 | 1.56 | 0.29 | 0.51 | 0.70 | 35.5% | 37.6% | 44.6% | 1.00 | 0.26 | 0.20 | 0.08 / 0.17 / 0.12 |
| 2 | 1.53 | 1.25 | 1.32 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 26.6% | 21.0% | 30.9% | 0.93 | 0.22 | 0.20 | 0.07 / 0.18 / 0.12 |
| 3 | 3.32 | 3.58 | 3.73 | 2.18 | 2.44 | 2.72 | 1.15 | 1.42 | 1.66 | 51.2% | 53.2% | 55.0% | 0.85 | 0.20 | 0.20 | 0.08 / 0.22 / 0.14 |
| 4 | 4.02 | 3.67 | 3.87 | 2.90 | 2.52 | 2.75 | 2.00 | 1.76 | 1.95 | 74.1% | 64.9% | 69.2% | 0.81 | 0.20 | 0.20 | 0.09 / 0.23 / 0.14 |
| 5 | 1.82 | 1.72 | 1.71 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 28.2% | 36.6% | 53.7% | 0.91 | 0.22 | 0.20 | 0.08 / 0.19 / 0.13 |
| 6 | 2.08 | 2.81 | 2.78 | 0.72 | 1.66 | 1.60 | 0.16 | 0.70 | 0.51 | 20.0% | 35.2% | 33.2% | 0.88 | 0.22 | 0.20 | 0.08 / 0.21 / 0.13 |

#### Averages

| Average | Shots landed per episode | From returned balls | Rally returns | Second hit, receiving |
|---|---|---|---|---|
| constant, 1M | 2.51 | 1.05 | 0.60 | 39.3% |
| late, 1M | 2.51 | 1.05 | 0.60 | 39.3% |
| constant, 2M | 2.54 | 1.26 | 0.63 | 41.3% |
| late, 2M | 2.63 | 1.31 | 0.73 | 41.4% |
| constant, 3M | 2.36 | 1.12 | 0.47 | 32.5% |
| late, 3M | 2.75 | 1.44 | 0.80 | 47.8% |

## Reproduce

The six runs trained for 1.9 to 2.0 hours each on one CPU thread, 11.6 hours in
all. Scoring took about 15 more minutes per run. Use Python 3.13.18 on Ubuntu
24.04. If you do not have this Python, or if you already have the clone from
another study, first read [`paddle_december_runs.md`](paddle_december_runs.md).
It also says what was checked.

```bash
git clone https://github.com/kuds/courtside-dynamics.git && cd courtside-dynamics
python3.13 -m venv ../study-venv && . ../study-venv/bin/activate
python -m pip install -r constraints/studies-2026-12.txt
git checkout 16e376c
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=$PWD/src

# One job:
python tools/paddle_late_fall.py run ../late-jobs flags-1
# Or all 6 jobs, four at a time:
printf '%s\n' flags-{1..6} |
  xargs -P 4 -I{} python tools/paddle_late_fall.py run ../late-jobs {}

# After the last job, collect the scores and compare them with the published file:
git checkout dfe644a
python tools/paddle_late_fall.py report ../late-jobs --write ../late.json
cmp ../late.json docs/paddle_late_evidence.json && echo equal

# The tables alone, from the published scores:
git checkout dfe644a
python tools/paddle_late_fall.py report --read docs/paddle_late_evidence.json
```

- **Jobs.** There is one job for each seed. The `constant` runs are those of
  [`paddle_limit_runs.md`](paddle_limit_runs.md#reproduce). The tool also
  offers `plain-1` to `plain-6`, which were never run. A job directory is used
  once, so remove it before you repeat a job.
- **Compare with** [`paddle_late_evidence.json`](paddle_late_evidence.json),
  which holds the published scores. An exact repeat gives the same file.
- **The trained policies are not in git.** The owner holds them. Their hashes
  are in [`paddle_december_runs.jsonl`](paddle_december_runs.jsonl).
