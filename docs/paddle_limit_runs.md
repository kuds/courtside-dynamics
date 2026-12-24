# PaddleTennis: 3 million PPO steps with the forward limit

Kind: **Measured**, 2026-12-23. The plan was committed before the first run.

**PPO now makes second hits reliably from scratch, but it still rallies very
little.** A second hit means that the policy touches the ball a second time in
a point. The shot need not land. With a constant learning rate, all six seeds
do this on 10% or more of the points they receive, but two of the six almost
never land that second shot. With a rate that falls from the start, four of
six reach 10%. The [results](#results) are below the plan.

The [control test](paddle_control_test.md#results) chose a limit on forward
speed for the next PaddleTennis version. Seven of eight PPO runs learned to
land first shots with it in 983,040 steps, and two of them began to rally.
None of the eight was finished: the exploration noise was still high when
they stopped. Two questions follow.

1. Does PPO now learn second hits reliably from scratch? The same test on
   the version before, `paddle-tennis-ground/2`,
   [failed](paddle_long_runs.md), with three seeds of six.
2. Does lowering PPO's learning rate during training keep it improving? In
   those long runs `approx_kl`, a measure of the size of an update, was more
   than ten times as large late in training as early on. The averages stopped
   rising after 2 million steps, and the best early run got worse.

## Plan

- **Task.** The next version with the forward limit. The runs use its trial
  copy, `LimitTrialEnv`, at commit `eb0d433`. It has since shipped as
  `paddle-tennis-ground/3`, which [plays exactly the
  same](DECISIONS.md) but refuses policies trained on the trial.
- **Setup.** That of the long runs: tuned PPO from scratch,
  `reach_mode="approach"`, a noise floor of 0.2 and 3,006,464 steps.
- **Arms.** `constant` keeps the learning rate at 3e-4, as before. `falling`
  lowers it in a straight line from 3e-4 to 0 at the last step. Nothing else
  differs.
- **Seeds.** Six new training seeds, 15012000 to 15017000 in steps of 1000,
  the same in both arms. That makes 12 runs.
- **Scoring.** The policies at 983,040 and 1,966,080 steps and the final one
  each play 100 continuous episodes with shaping and noise off, on seeds
  83000000-83000099, reserved for this, with alternating first servers. The
  first two are saved just before that step's update. Verdicts use only the
  final policy.
- **First rule, for each arm alone.** The rule of the long runs. The arm is
  *reliable* if at least five of the six seeds make a second hit on 10% or
  more of the points they receive. The first question is about `constant`,
  which is the setup the plan of the version asks for.
- **Second rule.** An arm is *better* if it makes more rally returns per
  episode than the other in at least five of the six pairs of runs with the
  same seed. A tie counts for neither. Otherwise there is no clear difference.
- **What it decides.** If `constant` is reliable, the version has a
  from-scratch baseline. If `falling` is better, the next runs use it. If
  neither is better, the learning rate stays constant, because that is the
  simpler setup.
- **Failed jobs.** A job that crashes or is interrupted starts again from
  scratch with the same seed, and the rerun is noted here. No run is replaced
  because of its score. No verdict is given before all 12 are scored.

**How far to trust it.** The first rule passes 83% of the time if seven
seeds in eight reach the bar, as in the control test, and 11% of the time if
half of them do. Without any real difference, the second rule still names
`falling` 11% of the time, and `constant` as often. A second hit only has to
touch the ball, so rally returns are the better measure of play. The first
rule keeps second hits so that it compares with the long runs.

**Also reported, without a rule:** the scores at 983,040 and 1,966,080 steps,
first shots in and second hits in both roles, the real noise, and
`approx_kl`, which measures how far an update moves the policy.

**What this cannot show.** The long runs were on the ball, court and control
of `paddle-tennis-ground/2` and on other training seeds, so a better result
here does not say what helped. Both
arms have the noise floor, so its effect stays unknown.

`tools/paddle_limit_runs.py` ran, scored and reported the jobs.
[Reproduce](#reproduce) names the commits that have it.
[`studies/limit_runs.py`](../studies/limit_runs.py) describes the same study
with the study kit. The scripted player plays the same 100 episodes, for
comparison only.

## Results

Run on 2026-12-23 at commit `eb0d433`. All 12 runs and the scripted player
finished, with no crash or rerun. Each policy played 100 episodes.

| Learning rate | Seeds with 10% second hits or more | Verdict | Average rally returns |
|---|---|---|---|
| constant | 6 of 6 | **RELIABLE** | 0.47 |
| falling | 4 of 6 | **NOT RELIABLE** | 0.38 |

More rally returns, by the pair rule: **NO CLEAR DIFFERENCE**

- **PPO now learns second hits from scratch, with a constant learning rate.**
  All six seeds pass the bar of 10%, with 15-48%. If each seed had only an
  even chance, at least five of six would pass 11% of the time and all six
  1.6%. All six already passed at 983,040 steps, with 20-74%.
- **This is no proof that PPO itself learns better than on the version
  before,** where the same test [failed](paddle_long_runs.md) with three of
  six. Chance alone would give a gap this large about 9% of the time (Fisher's
  exact test, one-sided). Second hits also became easier: the scripted player
  makes them on 92.5% of the points it receives, against 74.2% before.
- **A learning rate that falls from the start is not reliable.** Seeds 1 and 2
  land almost nothing at any scored step, at most 0.11 shots per episode. With
  the constant rate both learned, but two seeds are too few to show that the
  falling rate is the reason.
- **Neither makes clearly more rally returns.** The constant rate makes more
  in four pairs and the falling rate in one, seed 5. In seed 2 both make none.
- **By the plan,** the version has a from-scratch baseline, and the learning
  rate stays constant.
- **It rallies very little.** With the constant rate the final policies average
  0.47 rally returns per episode, and the scripted player makes 4.45. Two of
  the six make 0.00 and 0.02.

### Noticed after the runs

The plan did not set out to test these points.

- **With the constant rate, play against serves gets worse after 1 million
  steps.** On average 71.1% of first shots land in at 983,040 steps, 64.6% at
  1,966,080 and 58.7% at the end. Five of the six seeds end lower than they
  were at 983,040.
- **Over all balls the seeds go different ways.** Shots landed per episode
  average 2.51, 2.54 and 2.36. From 983,040 steps to the end seeds 1 and 6
  land more, seeds 2, 3 and 4 land fewer and seed 5 stays the same. Second
  hits when receiving average 39%, 41% and 32%. The run that rallied most,
  seed 4, fell from 2.00 rally returns per episode to 0.99.
- **With the falling rate, two of the four seeds that learned clearly improved
  after 983,040 steps.** Shots landed went from 1.97 to 3.25 in seed 4 and
  from 3.13 to 3.85 in seed 5. Seeds 3 and 6 end 0.12 and 0.10 higher, which
  is within the noise of 100 episodes.
  [`paddle_late_fall.md`](paddle_late_fall.md) tests a rate that falls only
  after 983,040 steps.
- **Some policies never land a ball that the opponent returned.** With the
  constant rate seed 2 lands none and seed 5 almost none, at every scored
  step. With the falling rate the same holds for seeds 3 and 6.
  [`paddle_plain_view.md`](paddle_plain_view.md) follows this up.
- **A correction to the plan.** It first said that a late update moves the
  policy about ten times as far as an early one. What grew that much is
  `approx_kl`. It rises with the square of the move, measured against the
  noise, so it also grows when only the noise shrinks. The plan above now
  says so.

### Every run

The first table of each arm has the three scored steps, and the second the
final policy.

#### `constant`

| Seed | Second hit, receiving: 1M | 2M | 3M | Rally returns: 1M | 2M | 3M | Real noise: 1M | 2M | 3M | `approx_kl`, each third |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 35.5% | 43.4% | 29.7% | 0.29 | 0.60 | 0.36 | 1.00 | 0.20 | 0.20 | 0.08 / 0.27 / 0.56 |
| 2 | 26.6% | 18.9% | 15.1% | 0.00 | 0.00 | 0.00 | 0.93 | 0.20 | 0.20 | 0.07 / 0.29 / 0.62 |
| 3 | 51.2% | 40.2% | 26.1% | 1.15 | 1.01 | 0.95 | 0.85 | 0.20 | 0.20 | 0.08 / 0.37 / 0.62 |
| 4 | 74.1% | 65.5% | 48.0% | 2.00 | 1.84 | 0.99 | 0.81 | 0.20 | 0.20 | 0.09 / 0.39 / 0.64 |
| 5 | 28.2% | 56.1% | 47.9% | 0.00 | 0.01 | 0.02 | 0.91 | 0.20 | 0.20 | 0.08 / 0.33 / 0.59 |
| 6 | 20.0% | 23.6% | 28.0% | 0.16 | 0.31 | 0.47 | 0.88 | 0.20 | 0.20 | 0.08 / 0.34 / 0.61 |

| Seed, at 3M | A hit the ball, receiving | First shot in | Second hit | A hit the ball, serving | First shot in | Second hit | A's returns | Rally returns |
|---|---|---|---|---|---|---|---|---|
| 1 | 70.7% | 56.3% | 29.7% | 60.9% | 42.8% | 4.2% | 2.53 | 0.36 |
| 2 | 72.0% | 42.4% | 15.1% | 65.2% | 0.0% | 0.0% | 1.15 | 0.00 |
| 3 | 75.0% | 56.2% | 26.1% | 77.7% | 60.6% | 40.4% | 3.08 | 0.95 |
| 4 | 90.6% | 73.7% | 48.0% | 75.4% | 52.5% | 34.4% | 3.21 | 0.99 |
| 5 | 87.0% | 76.1% | 47.9% | 56.8% | 0.8% | 0.0% | 1.85 | 0.02 |
| 6 | 68.3% | 47.2% | 28.0% | 60.9% | 39.5% | 16.8% | 2.37 | 0.47 |
| scripted player | 98.5% | 98.5% | 92.5% | 94.2% | 91.3% | 82.6% | 5.74 | 4.45 |

#### `falling`

| Seed | Second hit, receiving: 1M | 2M | 3M | Rally returns: 1M | 2M | 3M | Real noise: 1M | 2M | 3M | `approx_kl`, each third |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.0% | 0.6% | 0.0% | 0.00 | 0.00 | 0.00 | 1.42 | 0.64 | 0.48 | 0.06 / 0.07 / 0.05 |
| 2 | 0.0% | 0.0% | 0.0% | 0.00 | 0.00 | 0.00 | 1.14 | 0.42 | 0.30 | 0.05 / 0.08 / 0.06 |
| 3 | 23.7% | 48.3% | 51.5% | 0.01 | 0.00 | 0.01 | 1.16 | 0.44 | 0.32 | 0.06 / 0.08 / 0.05 |
| 4 | 22.5% | 35.8% | 48.9% | 0.03 | 0.36 | 0.77 | 1.38 | 0.49 | 0.36 | 0.06 / 0.08 / 0.05 |
| 5 | 47.4% | 49.7% | 50.6% | 0.44 | 1.21 | 1.47 | 1.09 | 0.39 | 0.27 | 0.07 / 0.10 / 0.07 |
| 6 | 0.4% | 36.4% | 23.6% | 0.00 | 0.00 | 0.00 | 1.27 | 0.47 | 0.34 | 0.06 / 0.09 / 0.06 |

| Seed, at 3M | A hit the ball, receiving | First shot in | Second hit | A hit the ball, serving | First shot in | Second hit | A's returns | Rally returns |
|---|---|---|---|---|---|---|---|---|
| 1 | 23.1% | 0.0% | 0.0% | 81.9% | 0.6% | 0.3% | 0.02 | 0.00 |
| 2 | 84.4% | 0.0% | 0.0% | 77.5% | 0.0% | 0.0% | 0.00 | 0.00 |
| 3 | 91.7% | 70.7% | 51.5% | 77.5% | 0.0% | 0.0% | 1.63 | 0.01 |
| 4 | 88.6% | 80.1% | 48.9% | 83.3% | 59.4% | 30.0% | 3.25 | 0.77 |
| 5 | 92.9% | 80.5% | 50.6% | 76.6% | 68.3% | 52.1% | 3.85 | 1.47 |
| 6 | 86.4% | 59.5% | 23.6% | 71.4% | 0.0% | 0.0% | 1.44 | 0.00 |
| scripted player | 98.5% | 98.5% | 92.5% | 94.2% | 91.3% | 82.6% | 5.74 | 4.45 |

## Reproduce

The 12 runs trained for 1.2 to 1.8 hours each on one CPU thread, 17.0 hours in
all. Scoring took about 13 more minutes per run. Use Python 3.13.18 on Ubuntu
24.04. If you do not have this Python, or if you already have the clone from
another study, first read [`paddle_december_runs.md`](paddle_december_runs.md).
It also says what was checked.

```bash
git clone https://github.com/kuds/courtside-dynamics.git && cd courtside-dynamics
python3.13 -m venv ../study-venv && . ../study-venv/bin/activate
python -m pip install -r constraints/studies-2026-12.txt
git checkout eb0d433
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=$PWD/src

# One job:
python tools/paddle_limit_runs.py run ../limit-jobs constant-1
# Or all 13 jobs, four at a time:
printf '%s\n' scripted {constant,falling}-{1..6} |
  xargs -P 4 -I{} python tools/paddle_limit_runs.py run ../limit-jobs {}

# After the last job, collect the scores and compare them with the published file:
git checkout dfe644a
python tools/paddle_limit_runs.py report ../limit-jobs --write ../limit.json
cmp ../limit.json docs/paddle_limit_evidence.json && echo equal

# The tables alone, from the published scores:
git checkout dfe644a
python tools/paddle_limit_runs.py report --read docs/paddle_limit_evidence.json
```

- **Jobs.** The names are arm and seed. `scripted` only scores the scripted
  player. A job directory is used once, so remove it before you repeat a job.
- **Compare with** [`paddle_limit_evidence.json`](paddle_limit_evidence.json),
  which holds the published scores. An exact repeat gives the same file.
- **The trained policies are not in git.** The owner holds them. Their hashes
  are in [`paddle_december_runs.jsonl`](paddle_december_runs.jsonl).
