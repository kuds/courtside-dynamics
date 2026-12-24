# PaddleTennis: PPO that trains on from a copy of the scripted player

Kind: **Measured**, 2026-12-24. The plan was committed before the first run.

**No tested setup keeps enough of the copied skill, so none is adopted.** The
tuned setup `paddle-ppo/1` erases it. With noise drawn at every step PPO keeps
most of it: 3.53 rally returns per episode, against 4.39 for the copies. Eight
runs from scratch with the same noise make 0.09. Freezing the input scaling is
not shown to help. A check after the runs shows that the training noise breaks
the copies' play: with it they make 0.98 rally returns instead of 4.39. Whether
that is why PPO loses part of the skill is not tested. The [results](#results)
are below the plan.

Can PPO train on from a copy of the scripted player without losing its
rallies, and what does it need for that?

A **rally return** is a shot that lands in, after the policy has already landed
one in the same point. An episode is 15 seconds of play with several points.

PPO from scratch hardly rallies. After 983,040 steps the six runs of
[`paddle_limit_runs.md`](paddle_limit_runs.md) make 0.60 rally returns per
episode on average, and the best makes 2.00. The scripted player makes about
4.45. A network can copy the scripted player almost perfectly, so the setup
can hold the skill. If PPO keeps a copied skill, harder play can be trained
from there.

## Pilot

These runs were exploratory: two copies, one PPO seed per run, scratch seeds.
They chose the arms of this study. They are not evidence.

- The two copies rally as well as the scripted player.
- `paddle-ppo/1` erases a copy in its first update. It holds each noise draw
  for 64 steps, and on a copy that noise is about 4.3, on actions between -1
  and 1.
- Switching only `use_sde` to false kept most of the skill in both copies.
  The noise is then 0.37 and drawn at every step.
- PPO shifts and scales every observation value by its running average and
  spread. This input scaling keeps moving during training. Freezing it helped
  in the one pair of runs that tested it.
- Scores without noise swing a lot between checkpoints. One run made 0.97
  rally returns at one checkpoint and 4.47 at the next.

**Trial of the finished code.** It is exploratory too, with other copies and
other scratch seeds. It came after the plan was made. Two pairs ran for 49,152
steps, with 20 episodes per policy:

| Rally returns, pairs 1 and 2 | Copy | At 16,384 steps | At 32,768 | At 49,152 |
|---|---|---|---|---|
| `held` | 4.65, 4.70 | 0.00, 0.00 | 0.00, 0.00 | 0.00, 0.00 |
| `fresh` | the same | 3.75, 4.75 | 2.25, 3.45 | 0.10, 2.25 |
| `frozen` | the same | 4.05, 3.50 | 2.45, 3.00 | 1.35, 3.55 |
| `scratch` | none | 0.00, 0.00 | 0.00, 0.00 | 0.00, 0.00 |

`held` lost the skill at once. `fresh` and `frozen` lost much of it early,
which is worse than in the pilot. One more `fresh` run, from a third copy,
had the full 983,040 steps and 50 episodes per policy. Its copy makes 4.34.
The run made 2.24, 3.12, 3.46 and 3.10 at the first four checkpoints, and
4.66, 4.68, 4.74 and 4.24 at the last four. So an early loss can come back,
but this is a single run.

The rule uses only the second half of each run. It asks whether the skill is
there at the end of training, not whether it was ever lost.

**A review after the trial** added four things to the plan, before the first
run of the study: the floor of 2.5 for a copy, the test of each change, the
test of the training reward, and what happens when a job fails twice. The
reviewers knew the trial's scores. None of the four makes it easier for an arm
to keep the skill.

## Plan

- **Task.** `paddle-tennis-ground/3`, with the setup
  [`paddle-ppo/1`](../src/courtside_dynamics/run_configs/paddle_tennis_ppo.toml)
  and its 983,040 steps.
- **Pairs.** Eight. Each pair has one copy, made with its own seed, and one
  PPO seed that all four arms share. Every copy is used, however well it
  plays.
- **The copies.** The scripted player and the network share 72,000 steps of
  play, and the network takes over more of them in each round. It learns the
  scripted player's action for every observation. No PPO update is made. The
  value network, which predicts the reward for PPO, stays untrained.
  [`studies/_copy.py`](../studies/_copy.py) has the recipe. It comes from the
  Appendix of [`repo_review_20261221.md`](repo_review_20261221.md).
- **Arms.** Each differs in one thing from the arm it is compared with.

| Arm | What it is | Compared with |
|---|---|---|
| `held` | `paddle-ppo/1`, started from the copy | its copy |
| `fresh` | `held` with `use_sde` false, so the noise is drawn at every step | its copy, `held` and `scratch` |
| `frozen` | `fresh` with the input scaling frozen at the copy's values | its copy, and `fresh` |
| `scratch` | `fresh` without the copy, so with a new network | `fresh` |

- **The noise switch changes three things at once.** The noise is no longer
  held for 64 steps. It starts at 0.37 instead of about 4.3. And its size is
  the same in every state, while with `use_sde` it depends on the state. The
  study cannot say which of them matters.
- **Seeds.** PPO uses 15031000 to 15038000 in steps of 1000, and the copies
  15041000 to 15048000. No study used them before.
- **Scoring.** A policy is saved every 122,880 steps, eight per run. Each
  plays 50 continuous episodes, without noise and without shaping, the small
  extra rewards of training. The seeds are 88000000-88000049, reserved for
  this, and the first server alternates. The copies before PPO and the
  scripted player play the same episodes. The first seven policies are saved
  just before that step's update. The eighth is the final one.
- **Measure.** Rally returns per episode. For a run, this is the average over
  its last four checkpoints, from 614,400 to 983,040 steps. No verdict rests
  on one policy, because the scores swing.

## Rule

It was fixed before the first run of the study.

- **An arm keeps the skill** if its measure is no more than 0.5 below its own
  copy in at least 7 of the 8 pairs. A pair whose copy makes fewer than 2.5
  rally returns does not count as kept, because such a copy has little to
  keep. That limit is the best of the six runs from scratch named above, 2.00,
  plus the 0.5.
- **The setup to train on from a copy** is `fresh` if it keeps the skill. It
  is `frozen` instead if `fresh` does not keep the skill and `frozen` does, or
  if both keep it and `frozen` is above `fresh` in at least 7 of 8 pairs. If
  neither keeps it, no setup is adopted.
- **A change helps** if the arm with it is above the arm without it in at least
  7 of 8 pairs. The noise is tested by `fresh` over `held`, the input scaling
  by `frozen` over `fresh`, and the copy by `fresh` over `scratch`.
- **An arm improves** if its measure is above its own copy in at least 7 of 8
  pairs. This is reported, but it decides nothing. There is little room: the
  scripted player makes about 4.45 rally returns and never more than 6.
- **An arm learned** if its training reward is higher in the last third of the
  run than in the first in at least 7 of 8 pairs. This decides nothing either.
  But if an arm keeps the skill without it, the results say that PPO may
  hardly have changed the copy.
- **A tie is not above.** The comparisons use whole numbers of rally returns,
  so rounding decides nothing.
- **No verdict before all 41 jobs are scored,** or have failed twice as
  described next. No pair is replaced or left out.
- **Failed jobs.** A job that crashes or is interrupted starts again with the
  same seed, and the rerun is noted here. If a copy has to be made again, its
  runs start again too. If a job fails twice in the same way, its pair counts
  as a miss in every comparison that needs the job, and this is noted here.

**How far to trust it.** If an arm had an even chance in each pair, it would
reach 7 or more of 8 in 3.5% of studies. Two arms can be adopted, so one of
them would be in about 7%. An arm that stays within 0.5 with a chance of 95%
per pair passes 94% of the time, and with a chance of 80% only half of the
time. So a missed verdict is no proof of a loss. And if only one of two arms
keeps the skill, that does not show that it is the better one. Two equally good
arms often end like that.

**Also reported, without a rule:**

- the worst checkpoint of every run;
- first shots in and second hits by role, serving or receiving. A second hit
  means that the policy touches the ball a second time in a point;
- the real noise, which is the measured spread of the actions in training;
- `approx_kl`, the size of an update, and the explained variance, which says
  how well the value network predicts the reward (1 is perfect);
- the training reward. It is about the noisy play that PPO really trains.

The six published `paddle-ppo/1` runs named above are a reference for
`scratch`. They have other seeds and other scored episodes, so there is no
rule for that comparison.

## What each outcome means

| Outcome | What it means | What it does not show |
|---|---|---|
| `fresh` or `frozen` keeps the skill | PPO can hold a rally skill that is given to it. The next step is harder play from there | That PPO finds rallies by itself. It does not count toward the goal of second hits from scratch |
| `frozen` is adopted, not `fresh` | `frozen` is the setup that is shown to keep the skill | That moving input scaling is part of the problem. Only the test of that change can show it |
| The noise or the input scaling helps | That change saves rallies after a copy | That it is enough to keep the skill, or that it helps from scratch |
| `held` keeps the skill | The pilot was wrong about the noise. The rule can still name `fresh` or `frozen`, but keeping the skill does not need the change | That held noise is as good from scratch |
| No arm keeps the skill | Neither change is shown to be enough to stay within 0.5 of the copy. How much each one saves is in the test of the changes | That it is impossible. The learning rate and the number of steps per update are untested |
| The copy helps | Starting from a copy gives more rallies than the same steps from scratch | How many more steps from scratch would do the same |
| The copy is not shown to help | From scratch may get as far with this noise | That the copy is useless. The rule misses small gains |

The study says nothing about other opponents, other tasks, or training for
more than 983,040 steps.

## Run it

A PPO run takes about 41 minutes with one CPU thread: 26 for the training and
15 for the scoring. A copy takes about 4 minutes, and the scripted player one.
Together this is about 22 hours of CPU time. The times per job were measured on
scratch seeds, on a machine with 4 cores that also had other work. With four
jobs at a time the study should take about 6 hours. That is calculated, and it
needs four free cores. A job needs up to 550 MB of memory, and a finished PPO
run 20 MB of disk.

Use Python 3.13.18 on Ubuntu 24.04. If you do not have this Python, first read
[`paddle_december_runs.md`](paddle_december_runs.md). The clone must stay
untouched until the last job has started. The runs used commit `d7d3f68`. A
later commit has the published evidence, and then the kit refuses to run.

```bash
git clone https://github.com/kuds/courtside-dynamics.git && cd courtside-dynamics
git checkout d7d3f68
python3.13 -m venv ../study-venv && . ../study-venv/bin/activate
python -m pip install -r constraints/studies-2026-12.txt
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=$PWD/src

# First the scripted player and the copies, four at a time:
printf '%s\n' scripted copy-{1..8} | xargs -P 4 -I{} sh -c \
  'python -m studies.copy_start run ../copy-jobs {} || echo "{} stopped early"'
# Then the 32 PPO runs. Each needs the scored copy of its pair:
printf '%s\n' {held,fresh,frozen,scratch}-{1..8} | xargs -P 4 -I{} sh -c \
  'python -m studies.copy_start run ../copy-jobs {} || echo "{} stopped early"'

python -m studies.copy_start report ../copy-jobs          # the tables so far
python -m studies.copy_start report ../copy-jobs --write  # after the last job
```

- **A run refuses to start** without its copy, or when a file of the copy has
  changed since the copy was scored.
- **If a job dies,** the list says which one stopped early and goes on with the
  rest. Wait until no job is running and start the same list again. It skips
  every job that it calls already scored. It then prints `stopped early` for
  that job too, which you can ignore. A job that died while it was scored goes
  on from there. If a job says that it is unfinished, delete its folder and
  start the list once more.
- **Compare a repeat by its tables.** An exact repeat prints the same tables as
  below. The evidence file is different every time, because it also holds run
  times and hashes of files that contain the time of saving. For a copy,
  `weights_sha256` in its `score.json` should be the same too. After the study
  `copy-1` and the scripted player ran again from a fresh clone on the same
  machine, with the same weights and the same scores. The first 122,880 steps
  of `fresh-1` and `frozen-1`, run with the code that has this page, gave the
  same policies again. No full PPO run was repeated.

## Results

Run on 2026-12-24 at commit `d7d3f68`. All 41 jobs finished in about 6 hours,
with no crash or rerun. Each policy played 50 episodes. These scores are in
[`paddle_copy_evidence.json`](paddle_copy_evidence.json).

| Arm | Pairs that keep the skill | Verdict | Pairs above their copy | Above its copy | Average change from the copy | Pairs whose training reward rose |
|---|---|---|---|---|---|---|
| held | 0 of 8 | **DOES NOT KEEP** | 0 of 8 | not shown | -4.29 | 8 of 8 |
| fresh | 3 of 8 | **DOES NOT KEEP** | 1 of 8 | not shown | -0.87 | 8 of 8 |
| frozen | 3 of 8 | **DOES NOT KEEP** | 1 of 8 | not shown | -0.64 | 8 of 8 |

The setup to train on from a copy: **NOTHING**

| Change | Compared | Pairs above | Verdict | Average difference |
|---|---|---|---|---|
| Noise drawn at every step | `fresh` over `held` | 8 of 8 | **HELPS** | +3.42 |
| Frozen input scaling | `frozen` over `fresh` | 3 of 8 | **NOT SHOWN TO HELP** | +0.23 |
| Start from the copy | `fresh` over `scratch` | 8 of 8 | **HELPS** | +3.44 |

- **No arm keeps the skill, by the rule.** `fresh` and `frozen` stay within 0.5
  of their copy in three of eight pairs each, and seven were needed. On average
  they still make 80% and 85% of the copies' rally returns.
- **`paddle-ppo/1` erases a copy.** After the first 122,880 steps all eight
  runs of `held` make 0.00 rally returns. In the second half of training the
  best one makes 0.73.
- **Noise drawn at every step helps after a copy.** `fresh` is above `held` in
  all eight pairs. The switch changes three things at once, and the study
  cannot say which of them matters.
- **Starting from the copy helps.** `fresh` is above `scratch` in all eight
  pairs, by 3.44 rally returns on average.
- **Frozen input scaling is not shown to help.** `frozen` is above `fresh` in
  three pairs, below it in four and equal in one. Its higher average comes from
  pairs 1 and 8.
- **No arm improves on its copy.** One pair in `fresh` and one in `frozen` end
  above their copy.
- **All three arms learned, by the rule.** Their training reward rose in all
  eight pairs. The average rally returns also rose after the first checkpoint,
  but they stayed below the copies. [The check below](#play-with-noise) looks at
  the difference between the two scores.
- **By the plan** no setup is adopted for training from a copy. `paddle-ppo/1`
  stays the setup for training from scratch.

### Noticed after the runs

The plan did not set out to test these points. They are not evidence of the
same strength.

- **The noise of `fresh` looks worse from scratch.** Only one of the eight
  `scratch` runs makes second hits on at least 10% of the points it receives
  at the end. With `paddle-ppo/1` all six runs of
  [`paddle_limit_runs.md`](paddle_limit_runs.md) did after the same number of
  steps. They have other seeds and other scored episodes. So the noise that
  saves more of a copied skill does not look like the better one for finding a
  skill.
- **`paddle-ppo/1` gained nothing from the copy.** At the end `held` averages
  0.11 rally returns. Those six runs from scratch average 0.60.
- **The first steps cost the most.** At 122,880 steps `fresh` averages 2.95
  rally returns and `frozen` 2.20. By 491,520 steps they are back at 4.01 and
  3.95. After that there is no lasting gain: both drop, to 3.21 and 3.57 at
  737,280 steps, and end at 3.87 and 3.70.
- **The first shot gets worse.** The copies land it in 94.7% of the points they
  receive, `fresh` in 76.2% and `frozen` in 82.1%. More than half of this loss
  is balls that they do not reach: the copies touch the ball in 97.5% of these
  points, `fresh` in 86.0% and `frozen` in 90.6%.

#### Play with noise

PPO learns while noise is added to its actions, but the study scores policies
without noise. To see what that does, the copies and the final policies played
the same 50 episodes again, with the noise of their training. Without noise the
replays give exactly the published scores.

| Rally returns per episode, average of the 8 pairs | Copy | `fresh` | `frozen` |
|---|---|---|---|
| Without noise | 4.39 | 3.87 | 3.70 |
| With the noise at the end of the run | 1.47 and 1.56 | 3.49 | 3.27 |
| With the noise at the start, 0.37 | 0.98 | – | – |

The copy has two numbers in the second row: with the final noise of `fresh`,
and with that of `frozen`. The table has the final policies only. The study's
measure is the average of the last four, which is 3.53 for `fresh` and 3.75 for
`frozen`.

- **The training noise breaks the copied play.** At the noise PPO starts with,
  a copy makes about one rally return per episode instead of more than four.
  The scripted player itself is no better: with this noise it makes 1.02
  instead of 4.52. So the copying is not the reason.
- **PPO got better at what it trains.** Each of the 16 final policies plays
  better with its own noise than its copy does with that same noise. Over the
  last four checkpoints this holds for 15 of the 16. The exception is `fresh`
  in pair 8.
- **Without noise most of them are below their copy.** In 14 of the 16 runs the
  final policy makes fewer rally returns than its copy. In five of the 14 the
  gap is less than 0.2, which can be chance with 50 episodes. Four of these
  five are in `fresh`, so at the end only pairs 2, 3 and 8 of that arm are
  clearly worse.

The reward itself does not prefer the new play. Without noise the copies also
earn more of the training reward, shaping included:

| Training reward per episode, average of the 8 pairs | Copy | `fresh` | `frozen` |
|---|---|---|---|
| Without noise | 13.99 | 12.66 | 12.43 |
| With the noise at the end of the run | 8.01 and 8.21 | 12.07 | 11.86 |

**But the runs do not simply trade one kind of play for the other.** The
training log has the play with noise at every step:

| Rally returns per episode, average of the 8 pairs | At the start | At 122,880 steps | At 491,520 | At 983,040 |
|---|---|---|---|---|
| `fresh`, scored without noise | 4.39 | 2.95 | 4.01 | 3.87 |
| `fresh`, in training, with noise | 1.05 | 1.41 | 2.81 | 3.25 |
| `frozen`, scored without noise | 4.39 | 2.20 | 3.95 | 3.70 |
| `frozen`, in training, with noise | 1.02 | 1.11 | 2.80 | 3.41 |

The rows with noise come from the training episodes of the last 24,576 steps
before each checkpoint, and at the start of the first 24,576. These episodes
have other serves than the scored ones.

Most of the loss came in the first 122,880 steps, when the play with noise had
hardly improved. After that both got better together. **So what damages the copy
at the start is not known.** The noise is one candidate. Others are the
untrained value network, the learning rate and the size of the updates. No run
here tests any of them.

How much noise a copy can take, as an average over the eight copies:

| Noise added to each action | none | 0.05 | 0.10 | 0.15 | 0.20 | 0.37 |
|---|---|---|---|---|---|---|
| Rally returns per episode | 4.39 | 4.11 | 3.73 | 3.15 | 2.58 | 0.98 |
| Lowest and highest copy | 4.14-4.60 | 3.96-4.34 | 3.52-3.88 | 3.02-3.28 | 2.32-2.78 | 0.92-1.04 |

Even a noise of 0.10 costs a copy about 0.7 rally returns, and 0.20 costs 1.8.
The eight final `fresh` policies hardly mind such noise. They make 3.87 rally
returns without noise, 3.92 at 0.10 and 3.73 at 0.20.

The script is in the [appendix](#appendix-play-with-noise).

### Every pair and every run

In the training tables, the first real noise is the one at 122,880 steps, not
at the start.

#### Rally returns of every pair (runs: average of the last 4 checkpoints)

| Pair | copy | held | fresh | frozen | scratch |
|---|---|---|---|---|---|
| 1 | 4.34 | 0.05 | 3.33 | 4.52 | 0.00 |
| 2 | 4.34 | 0.00 | 3.08 | 3.08 | 0.01 |
| 3 | 4.48 | 0.01 | 4.08 | 3.52 | 0.06 |
| 4 | 4.38 | 0.04 | 3.87 | 3.29 | 0.00 |
| 5 | 4.14 | 0.04 | 4.38 | 4.12 | 0.62 |
| 6 | 4.46 | 0.00 | 3.27 | 3.47 | 0.01 |
| 7 | 4.60 | 0.73 | 4.16 | 4.00 | 0.00 |
| 8 | 4.42 | 0.00 | 2.04 | 4.04 | 0.01 |
| average | 4.39 | 0.11 | 3.53 | 3.75 | 0.09 |

#### Shots by role, averages over the pairs (runs: last 4 checkpoints)

| Player | First shot in, receiving | Second hit, receiving | First shot in, serving | Second hit, serving | Shots landed per episode | Rally returns per episode |
|---|---|---|---|---|---|---|
| copy | 94.7% | 90.1% | 89.2% | 87.5% | 5.68 | 4.39 |
| held | 46.3% | 18.6% | 12.8% | 4.9% | 1.47 | 0.11 |
| fresh | 76.2% | 69.5% | 80.4% | 74.8% | 5.01 | 3.53 |
| frozen | 82.1% | 75.6% | 83.1% | 76.0% | 5.22 | 3.75 |
| scratch | 17.3% | 5.8% | 9.3% | 2.2% | 0.74 | 0.09 |
| scripted player | 91.7% | 83.3% | 93.8% | 87.5% | 5.78 | 4.52 |

#### `held`

| Pair, rally returns at step | 122,880 | 245,760 | 368,640 | 491,520 | 614,400 | 737,280 | 860,160 | 983,040 | Worst |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.00 | 0.00 | 0.02 | 0.00 | 0.06 | 0.06 | 0.04 | 0.04 | 0.00 |
| 2 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 3 | 0.00 | 0.00 | 0.00 | 0.00 | 0.02 | 0.00 | 0.00 | 0.00 | 0.00 |
| 4 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.04 | 0.08 | 0.06 | 0.00 |
| 5 | 0.00 | 0.00 | 0.00 | 0.02 | 0.04 | 0.02 | 0.04 | 0.06 | 0.00 |
| 6 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 7 | 0.00 | 0.00 | 0.00 | 0.10 | 0.34 | 0.72 | 1.14 | 0.74 | 0.00 |
| 8 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

| Pair, training | Real noise, first and last | `approx_kl`, each third | Explained variance, each third | Training reward, each third |
|---|---|---|---|---|
| 1 | 4.02 / 0.80 | 0.048 / 0.080 / 0.125 | 0.93 / 0.95 / 0.94 | -2.3 / -0.6 / 3.0 |
| 2 | 4.21 / 0.90 | 0.037 / 0.069 / 0.097 | 0.97 / 0.99 / 0.96 | -2.2 / -1.2 / 1.9 |
| 3 | 4.04 / 0.83 | 0.037 / 0.073 / 0.109 | 0.97 / 0.98 / 0.95 | -2.3 / -1.2 / 1.1 |
| 4 | 4.21 / 0.84 | 0.051 / 0.076 / 0.118 | 0.96 / 0.96 / 0.96 | -2.3 / -0.5 / 1.6 |
| 5 | 4.18 / 0.93 | 0.043 / 0.075 / 0.121 | 0.95 / 0.99 / 0.96 | -2.1 / -1.2 / 0.6 |
| 6 | 4.14 / 0.81 | 0.037 / 0.074 / 0.112 | 0.95 / 0.98 / 0.95 | -2.3 / -1.3 / 1.0 |
| 7 | 4.14 / 0.82 | 0.049 / 0.080 / 0.116 | 0.94 / 0.96 / 0.95 | -2.2 / 0.2 / 5.4 |
| 8 | 4.15 / 0.93 | 0.044 / 0.069 / 0.119 | 0.94 / 0.99 / 0.98 | -2.2 / -1.4 / -0.4 |

#### `fresh`

| Pair, rally returns at step | 122,880 | 245,760 | 368,640 | 491,520 | 614,400 | 737,280 | 860,160 | 983,040 | Worst |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 4.24 | 3.20 | 3.46 | 3.32 | 2.44 | 3.08 | 3.62 | 4.20 | 2.44 |
| 2 | 2.46 | 4.06 | 3.54 | 3.44 | 3.76 | 2.58 | 2.66 | 3.34 | 2.46 |
| 3 | 2.38 | 3.04 | 3.24 | 4.52 | 4.48 | 4.20 | 3.78 | 3.88 | 2.38 |
| 4 | 3.66 | 3.96 | 3.84 | 4.68 | 3.46 | 3.60 | 4.06 | 4.36 | 3.46 |
| 5 | 3.46 | 3.52 | 4.52 | 4.92 | 4.74 | 4.06 | 4.62 | 4.12 | 3.46 |
| 6 | 2.04 | 3.74 | 3.26 | 4.64 | 3.14 | 2.66 | 2.98 | 4.28 | 2.04 |
| 7 | 2.34 | 2.88 | 3.86 | 4.56 | 4.48 | 3.50 | 3.98 | 4.66 | 2.34 |
| 8 | 3.02 | 2.58 | 2.36 | 2.02 | 1.84 | 2.00 | 2.24 | 2.10 | 1.84 |

| Pair, training | Real noise, first and last | `approx_kl`, each third | Explained variance, each third | Training reward, each third |
|---|---|---|---|---|
| 1 | 0.36 / 0.28 | 0.010 / 0.012 / 0.013 | 0.89 / 0.94 / 0.94 | 8.1 / 9.9 / 10.4 |
| 2 | 0.37 / 0.30 | 0.011 / 0.012 / 0.013 | 0.90 / 0.93 / 0.94 | 7.4 / 10.2 / 11.3 |
| 3 | 0.35 / 0.26 | 0.011 / 0.012 / 0.013 | 0.90 / 0.95 / 0.95 | 7.3 / 11.5 / 11.7 |
| 4 | 0.35 / 0.30 | 0.011 / 0.011 / 0.012 | 0.87 / 0.95 / 0.95 | 8.0 / 10.6 / 11.5 |
| 5 | 0.35 / 0.27 | 0.011 / 0.011 / 0.013 | 0.89 / 0.96 / 0.97 | 7.7 / 11.2 / 12.0 |
| 6 | 0.35 / 0.29 | 0.011 / 0.012 / 0.013 | 0.88 / 0.96 / 0.96 | 6.4 / 10.9 / 12.2 |
| 7 | 0.35 / 0.28 | 0.011 / 0.012 / 0.013 | 0.90 / 0.94 / 0.95 | 7.8 / 11.6 / 11.7 |
| 8 | 0.36 / 0.27 | 0.011 / 0.011 / 0.013 | 0.88 / 0.95 / 0.97 | 7.2 / 8.7 / 8.6 |

#### `frozen`

| Pair, rally returns at step | 122,880 | 245,760 | 368,640 | 491,520 | 614,400 | 737,280 | 860,160 | 983,040 | Worst |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 1.42 | 2.64 | 4.20 | 4.10 | 4.10 | 4.64 | 4.70 | 4.64 | 1.42 |
| 2 | 3.12 | 2.82 | 3.72 | 3.80 | 4.12 | 2.40 | 2.86 | 2.96 | 2.40 |
| 3 | 2.42 | 3.50 | 2.72 | 3.02 | 3.76 | 4.20 | 2.96 | 3.14 | 2.42 |
| 4 | 2.92 | 3.14 | 3.96 | 4.10 | 4.10 | 2.54 | 3.42 | 3.08 | 2.54 |
| 5 | 2.76 | 3.86 | 4.06 | 4.82 | 4.58 | 3.72 | 4.42 | 3.76 | 2.76 |
| 6 | 1.66 | 3.22 | 4.28 | 3.58 | 3.42 | 3.36 | 3.46 | 3.64 | 1.66 |
| 7 | 2.46 | 3.92 | 3.28 | 4.14 | 3.84 | 3.70 | 4.02 | 4.46 | 2.46 |
| 8 | 0.84 | 3.62 | 4.28 | 4.06 | 3.96 | 4.02 | 4.22 | 3.94 | 0.84 |

| Pair, training | Real noise, first and last | `approx_kl`, each third | Explained variance, each third | Training reward, each third |
|---|---|---|---|---|
| 1 | 0.35 / 0.27 | 0.011 / 0.012 / 0.013 | 0.88 / 0.95 / 0.96 | 7.3 / 10.4 / 12.3 |
| 2 | 0.36 / 0.28 | 0.011 / 0.012 / 0.013 | 0.90 / 0.95 / 0.94 | 7.8 / 10.6 / 11.0 |
| 3 | 0.35 / 0.28 | 0.011 / 0.012 / 0.013 | 0.91 / 0.95 / 0.95 | 7.8 / 10.2 / 10.9 |
| 4 | 0.35 / 0.26 | 0.011 / 0.012 / 0.013 | 0.86 / 0.96 / 0.95 | 7.7 / 11.2 / 12.4 |
| 5 | 0.36 / 0.26 | 0.011 / 0.013 / 0.014 | 0.89 / 0.96 / 0.95 | 7.6 / 10.9 / 11.9 |
| 6 | 0.35 / 0.29 | 0.011 / 0.012 / 0.013 | 0.89 / 0.94 / 0.95 | 7.5 / 10.6 / 11.2 |
| 7 | 0.36 / 0.28 | 0.010 / 0.012 / 0.013 | 0.90 / 0.95 / 0.95 | 6.8 / 11.0 / 12.6 |
| 8 | 0.36 / 0.29 | 0.011 / 0.012 / 0.013 | 0.88 / 0.94 / 0.95 | 7.3 / 10.8 / 11.4 |

#### `scratch`

| Pair, rally returns at step | 122,880 | 245,760 | 368,640 | 491,520 | 614,400 | 737,280 | 860,160 | 983,040 | Worst |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 2 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.02 | 0.00 |
| 3 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.02 | 0.10 | 0.12 | 0.00 |
| 4 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 5 | 0.00 | 0.00 | 0.00 | 0.00 | 0.06 | 0.46 | 0.86 | 1.10 | 0.00 |
| 6 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.04 | 0.00 |
| 7 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 8 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.04 | 0.00 |

| Pair, training | Real noise, first and last | `approx_kl`, each third | Explained variance, each third | Training reward, each third |
|---|---|---|---|---|
| 1 | 0.35 / 0.25 | 0.009 / 0.012 / 0.014 | 0.95 / 1.00 / 0.99 | -3.5 / -2.7 / -2.3 |
| 2 | 0.35 / 0.24 | 0.009 / 0.011 / 0.014 | 0.95 / 0.99 / 0.98 | -3.5 / -2.6 / -1.5 |
| 3 | 0.35 / 0.25 | 0.009 / 0.013 / 0.013 | 0.96 / 0.98 / 0.94 | -3.7 / -1.9 / 1.3 |
| 4 | 0.37 / 0.24 | 0.009 / 0.012 / 0.013 | 0.95 / 0.99 / 0.99 | -3.5 / -2.6 / -2.1 |
| 5 | 0.37 / 0.25 | 0.009 / 0.011 / 0.012 | 0.94 / 0.96 / 0.95 | -3.5 / -0.8 / 4.5 |
| 6 | 0.35 / 0.25 | 0.009 / 0.011 / 0.013 | 0.93 / 1.00 / 0.97 | -3.5 / -2.4 / -1.4 |
| 7 | 0.35 / 0.23 | 0.009 / 0.011 / 0.014 | 0.93 / 1.00 / 1.00 | -3.9 / -2.7 / -2.1 |
| 8 | 0.35 / 0.25 | 0.009 / 0.011 / 0.013 | 0.94 / 0.98 / 0.95 | -3.5 / -2.3 / 0.4 |

## Appendix: play with noise

Exploratory, written after the results. Save it outside the clone as
`noisy_play.py`. Run it from the clone at `d7d3f68`, in the same environment as
above. Only `PYTHONPATH` changes:

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=$PWD/src:$PWD
python ../noisy_play.py ../copy-jobs copy-1:0             # without noise
python ../noisy_play.py ../copy-jobs copy-1:0.1           # with this much noise
python ../noisy_play.py ../copy-jobs scripted:0.1         # the scripted player
python ../noisy_play.py ../copy-jobs copy-1:own           # as PPO starts from it
python ../noisy_play.py ../copy-jobs copy-1:fresh         # as fresh-1 ends
python ../noisy_play.py ../copy-jobs fresh-1@983040:own   # as fresh-1 ends
```

It needs the policies of the runs, which are not in git. One call takes about
two minutes. The play during training is `episode_rally_returns_a` in
`train/metrics/monitor/` of each run.

```python
import sys
from pathlib import Path

import numpy as np

from courtside_dynamics.envs.paddle_tennis import PaddleTennisEnv
from courtside_dynamics.seed_ledger import COPY_START
from studies import _kit as kit

LAST = 983_040
jobs, (name, noise) = Path(sys.argv[1]), sys.argv[2].split(":")


def load(name):
    """The policy that the study scored as ``name``, and those scores."""
    job, _, step = name.partition("@")
    if not step:  # the form that `fresh` starts from; its network is the same
        (model,) = (jobs / job / "plain/snapshots").glob("snapshot_*_steps.zip")
    elif int(step) == LAST:
        model = jobs / job / "train/model/final_model.zip"
    else:
        model = jobs / job / f"train/snapshots/snapshot_{step}_steps.zip"
    saved = kit.records.resolve_checkpoint(model)
    score = kit.records.read_json_object(jobs / job / "score.json")
    policy = kit.CheckpointPolicy(saved, PaddleTennisEnv, algo="PPO")
    return policy, score["scores"][step or "0"]["episodes"]


def own_noise(policy):
    return np.exp(policy._model.policy.log_std.detach().numpy().astype(np.float64))


class Paid(PaddleTennisEnv):
    paid = 0.0

    def step(self, action):
        result = super().step(action)
        self.paid += result[1]
        return result


if name == "scripted":
    command = PaddleTennisEnv.scripted_player
    score = kit.records.read_json_object(jobs / name / "score.json")
    published = score["scores"]["0"]["episodes"]
else:
    policy, published = load(name)
    command = kit.Watched(policy).command
if noise == "own":
    std = own_noise(policy)
elif noise[0].isdigit():
    std = np.full(3, float(noise))
else:
    std = own_noise(load(f"{noise}-{name.split('@')[0][-1]}@{LAST}")[0])
rallies, reward = [], []
task = kit.get_protocol(kit.PROTOCOL).env_kwargs
shaping = {"reach_mode": "approach", "reach_shaping": 0.25, "contact_shaping": 0.25}
with Paid(**{**task, **shaping}) as env:
    for index, seed in enumerate(range(COPY_START[0], COPY_START[1] + 1)):
        rng = np.random.default_rng([seed, 1])

        def act(observation, rng=rng):
            return np.clip(command(observation) + std * rng.normal(size=3), -1, 1)

        env.paid = 0.0
        points, _ = kit.run_episode(env, act, seed, first_server="ab"[index % 2])
        rallies.append(points[-1].episode_rally_returns_a)
        reward.append(env.paid)
if not std.any():
    assert rallies == [episode["rally_returns"] for episode in published]
print(sys.argv[2], "rally returns", np.mean(rallies), "reward", round(np.mean(reward), 4))
```
