# PaddleTennis: PPO that trains on from a copy of the scripted player

Kind: **Planned**, 2026-12-24. The plan is committed before the first run.
There are no [results](#results) yet.

Can PPO train on from a copy of the scripted player without losing its
rallies, and what does it need for that?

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
- The input scaling keeps moving during training. Freezing it helped in the
  one pair of runs that tested it.
- Scores without noise swing a lot between checkpoints. One run made 0.97
  rally returns at one checkpoint and 4.47 at the next.

**Trial of the finished code.** It is exploratory too, with other copies and
other scratch seeds. It came after the plan was made and changed nothing in
it. Two pairs ran for 49,152 steps, with 20 episodes per policy:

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

## Plan

- **Task.** `paddle-tennis-ground/3`, with the setup
  [`paddle-ppo/1`](../src/courtside_dynamics/run_configs/paddle_tennis_ppo.toml)
  and its 983,040 steps.
- **Pairs.** Eight. Each pair has one copy, made with its own seed, and one
  PPO seed that all four arms share. Every copy is used, however well it
  plays.
- **The copies.** The scripted player and the network share 72,000 steps of
  play, and the network takes over more of them in each round. It learns the
  scripted player's action for every observation. No PPO update is made, and
  the value network stays untrained.
  [`studies/_copy.py`](../studies/_copy.py) has the recipe. It comes from the
  Appendix of [`repo_review_20261221.md`](repo_review_20261221.md).
- **Arms.** Each differs in one thing from the arm it is compared with.

| Arm | What it is | Compared with |
|---|---|---|
| `held` | `paddle-ppo/1`, started from the copy | its copy |
| `fresh` | `held` with `use_sde` false, so the noise is drawn at every step | its copy, and `scratch` |
| `frozen` | `fresh` with the input scaling frozen at the copy's values | its copy, and `fresh` |
| `scratch` | `fresh` without the copy, so with a new network | `fresh` |

- **The noise switch changes two things at once.** The noise is no longer
  held for 64 steps, and it starts at 0.37 instead of about 4.3. The study
  cannot say which of the two matters.
- **Seeds.** PPO uses 15031000 to 15038000 in steps of 1000, and the copies
  15041000 to 15048000. No study used them before.
- **Scoring.** A policy is saved every 122,880 steps, eight per run. Each
  plays 50 continuous episodes with shaping and noise off, on seeds
  88000000-88000049, reserved for this, with alternating first servers. The
  copies before PPO and the scripted player play the same episodes. The first
  seven policies are saved just before that step's update. The eighth is the
  final one.
- **Measure.** Rally returns per episode. For a run, this is the average over
  its last four checkpoints, from 614,400 to 983,040 steps. No verdict rests
  on one policy, because the scores swing.

## Rule

It was fixed before the first run.

- **An arm keeps the skill** if its measure is no more than 0.5 below its own
  copy in at least 7 of the 8 pairs.
- **The setup to train on from a copy** is `fresh` if it keeps the skill. It
  is `frozen` instead if `fresh` does not keep the skill and `frozen` does, or
  if both keep it and `frozen` is above `fresh` in at least 7 of 8 pairs. If
  neither keeps it, no setup is adopted.
- **The copy helps** if `fresh` is above `scratch` in at least 7 of 8 pairs.
- **An arm improves** if its measure is above its own copy in at least 7 of 8
  pairs. This is reported, but it decides nothing. There is little room: the
  scripted player makes about 4.45 rally returns and never more than 6.
- **A tie is not above.** The comparisons use whole numbers of rally returns,
  so rounding decides nothing.
- **No verdict before all 41 jobs are scored.** No pair is replaced or left
  out.
- **Failed jobs.** A job that crashes or is interrupted starts again with the
  same seed, and the rerun is noted here. If a copy has to be made again, its
  runs start again too.

**How far to trust it.** If an arm had an even chance in each pair, it would
reach 7 or more of 8 in 3.5% of studies. An arm that stays within 0.5 with a
chance of 95% per pair passes 94% of the time, and with a chance of 80% only
half of the time. So a missed verdict is no proof of a loss. A copy that
rallies little is also easy to keep, so read the verdicts together with the
copies' own numbers.

**Also reported, without a rule:** the worst checkpoint of every run, first
shots in and second hits by role, the real noise, `approx_kl`, explained
variance, and the training reward. The training reward is about the noisy play
that PPO really trains. The six published `paddle-ppo/1` runs named above are
a reference for `scratch`. They have other seeds and other scored episodes, so
there is no rule for that comparison.

## What each outcome means

| Outcome | What it means | What it does not show |
|---|---|---|
| `fresh` or `frozen` keeps the skill | PPO can hold a rally skill that is given to it. The next step is harder play from there | That PPO finds rallies by itself. It does not count toward the goal of second hits from scratch |
| `frozen` is adopted, not `fresh` | Moving input scaling is part of the problem | That freezing also helps from scratch |
| `held` keeps the skill | The pilot was wrong about the noise. The rule can still name `fresh` or `frozen`, but keeping the skill does not need the change | That held noise is as good from scratch |
| No arm keeps the skill | Noise and input scaling do not explain the loss | That it is impossible. The learning rate and the size of a rollout are untested |
| The copy helps | Starting from a copy gives more rallies than the same steps from scratch | How many more steps from scratch would do the same |
| The copy is not shown to help | From scratch may get as far with this noise | That the copy is useless. The rule misses small gains |

A small change can also come from hardly learning. Compare the training
reward early and late before calling it a success.

The study says nothing about other opponents, other tasks, or training for
more than 983,040 steps.

## Run it

A PPO run takes about 41 minutes with one CPU thread: 26 for the training and
15 for the scoring. A copy takes about 4 minutes, and the scripted player one.
Together this is about 22 hours of CPU time, or 6 hours with four jobs at a
time. This was measured on scratch seeds, on a machine with 4 cores that also
had other work. A job needs up to 520 MB of memory, and a finished PPO run
20 MB of disk.

Use Python 3.13.18 on Ubuntu 24.04 with the versions in
`constraints/studies-2026-12.txt`. If you do not have this Python, first read
[`paddle_december_runs.md`](paddle_december_runs.md). Run from a clean clone
that stays untouched until the last job has started.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=$PWD/src

# First the scripted player and the copies, four at a time:
printf '%s\n' scripted copy-{1..8} |
  xargs -P 4 -I{} python -m studies.copy_start run ../copy-jobs {}
# Then the 32 PPO runs. Each needs the scored copy of its pair:
printf '%s\n' {held,fresh,frozen,scratch}-{1..8} |
  xargs -P 4 -I{} python -m studies.copy_start run ../copy-jobs {}

python -m studies.copy_start report ../copy-jobs          # the tables so far
python -m studies.copy_start report ../copy-jobs --write  # after the last job
```

- **A run refuses to start** without its copy, or when a file of the copy has
  changed since the copy was scored.
- **If a job dies while it trains or copies,** delete its folder and run it
  again. If it dies while it scores, run it again as it is.

## Results

None yet.
