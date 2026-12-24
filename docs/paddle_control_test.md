# PaddleTennis: a training test of three forward controls

Kind: **Measured**, 2026-12-23. The plan was committed before the first run.

The next PaddleTennis version has a ball that bounces evenly and room to play
from behind the baseline
([`design_paddle_tennis_ground3.md`](design_paddle_tennis_ground3.md)). This
test decides what its forward command does. With today's control on the new
ball and court, holding "forward" swings far too hard, and only 3% of all
commands land a serve when they are held.

**The forward limit goes in.** With it, seven of eight PPO runs learned to
land their first shots when receiving, against two of eight with today's
control and four with the speed command. The rule needed three more than
today's control ([results](#results)). Two of the seven also rally, at 1.03
and 0.75 returns per episode. No earlier run from scratch had passed 0.31.

## The three controls

| Arm | What the forward command does |
|---|---|
| `position` | Today's control. It sets the position the paddle goes to |
| `limit` | The same, but the paddle never moves forward faster than 4.75 m/s |
| `speed` | It sets the paddle's speed. 0 stops the paddle, 1 and -1 move it at 5 m/s |

Each arm is the whole next version with that control, for both players. The
opponent is the scripted player that belongs to the control. The arms are the
environments in `courtside_dynamics.envs._paddle_trials`. Each has its own
task id, so no policy can move from one to another.

## Before the test: the pass marks

The [plan of the version](design_paddle_tennis_ground3.md#steps) asks each arm
to reach its marks before PPO trains on it. **All three do.** The scripted
player played both sides, 100 episodes on seeds 69000000-69000099. `today` is
the current task on the same seeds.

| | Mark | `today` | `position` | `limit` | `speed` |
|---|---|---|---|---|---|
| Rally returns per episode | at least 4.1, and not below `today` | 3.66 | 4.49 | 4.23 | 4.35 |
| First shot in, receiving | at least 85% | 84% | 99% | 90% | 89% |
| Second hit, receiving | at least 75% | 81% | 93% | 84% | 78% |
| Unsafe endings | 0 | 0 | 0 | 0 | 0 |
| Opponent's returns of 50 deep shots | at least 30 | 2 | 40 | 47 | 36 |
| Full forward held, 56 serves each, B then A serving | at least 54 and 52 in | – | – | 56 and 56 | 56 and 56 |
| Top forward speed without a ball, m/s | within 0.1 of 4.75 or 5 | – | – | 4.74 | 4.99 |
| Average rebound, share of the speed kept | 0.60-0.64 | 0.608 | 0.614 | 0.614 | 0.614 |
| Its largest spread over timing | at most 0.005 | 0.050 | 0.0044 | 0.0044 | 0.0044 |
| Simulation speed against `today` | at least 0.9 | – | 0.96 | 0.94 | 0.93 |

The scripted player does best with today's control. So these numbers do not
favour a new one. The data is in
[`paddle_task_marks.json`](paddle_task_marks.json), and
`tools/paddle_task_marks.py` measures it.

## Plan

**Question.** Does either new control get PPO going more often than today's?

- **Runs.** Eight training seeds for each arm, from scratch: the six of the
  [long runs](paddle_long_runs.md) and two new ones, 15010000 and 15011000.
  That makes 24 runs. Each seed is the same in all three arms.
- **Setup.** That of the long runs: tuned PPO, `reach_mode="approach"` and a
  noise floor of 0.2. Only the task and the budget differ.
- **Budget.** 983,040 steps. On today's task, one long run in six had learned
  by then.
- **Scoring.** The final policy plays 100 continuous episodes with shaping
  and noise off, on seeds 68000000-68000099, reserved for this, with
  alternating first servers. Only its score decides. The policies saved
  halfway and just before the last update are scored too. A run is marked
  borderline if its last two policies fall on different sides of the bar.
- **Primary measure.** First shots in when receiving: the share of points
  served by the opponent on which the policy's first hit lands in.
- **Bar.** A run has *learned* at 20% or more, the bar of the
  [command-cost test](paddle_bound_cost.md#plan).
- **Rule.** A new control can go in only if it has at least three more learned
  runs than today's control. If both do, the limit goes in, unless the speed
  command has at least two more learned runs than the limit. If neither does,
  today's control stays.
- **Failed jobs.** A job that crashes or is interrupted starts again from
  scratch with the same seed, and the rerun is noted here. No run is replaced
  because of its score, and no verdict is given before all 24 are scored.

**How far to trust it.** If all three controls are equally good, a new one
still gets in up to 18% of the time. If one new control helps two runs in
three to learn, the other two in five and today's one in six, the right one
is picked 80% of the time when it is the limit and 62% when it is the speed
command.

**What a pass means.** The control gets PPO going sooner. It does not show
that PPO ends up better.

**Also reported, without a rule:**

- how fast the paddle moves forward at the balls the policy has to return,
  and its mean forward command there, before clipping to -1 and 1;
- runs that never swing: the paddle reaches 0.5 m/s forward at fewer than 10%
  of these balls;
- second hits and rally returns;
- the spread of the paddle's speed at the first hit, and of the landing
  depth of first shots that land past the net, in or out. The limit gives
  about the same stroke for most commands, so this shows what it costs in
  control of pace.

The scripted player also plays these 100 episodes with each control, for
comparison only. `tools/paddle_control_test.py` ran, scored and reported the
jobs. [Reproduce](#reproduce) names the commits that have it.

## Results

Run on 2026-12-23 at commit `b37b59b`. All 24 jobs finished, with no crash or
rerun. Each policy played 100 episodes.

| Control | Runs that learned (20% or more) | Runs that never swing |
|---|---|---|
| position | 2 of 8 | 0 of 8 |
| limit | 7 of 8 | 0 of 8 |
| speed | 4 of 8 | 0 of 8 |

By the rule, the control that goes in is **limit**.

- **The limit passes and the speed command does not.** The limit has five
  more learned runs than today's control, and the speed command has two more.
- **The verdict does not hang on a close run.** With the limit, the seven
  learned runs landed 63-83% of their first shots when receiving, and the
  eighth 2.7%. The closest miss is seed 6 with today's control, at 15.5%.
  Counting it as learned would leave the limit four runs ahead. No run is
  borderline as the plan defines it.
- **How strong this is.** If the limit did nothing, chance alone would give a
  gap this large, seven against two, about 2% of the time (Fisher's exact
  test, one-sided). Between the limit and the speed command, seven against
  four is weak evidence (14%).
- **Two seeds that never got going before did so with the limit.** Seeds 3
  and 4 stood still when receiving on today's task, even after
  [3 million steps](paddle_long_runs.md#why-two-seeds-never-got-going). With
  the limit they landed 80% and 75% after 983,040. With today's control on
  the new ball and court they landed 1% and 0%.

Averages over the eight runs, final policies:

| | `position` | `limit` | `speed` |
|---|---|---|---|
| First shot in, receiving | 15.8% | 64.2% | 29.2% |
| Second hit, receiving | 5.8% | 33.8% | 8.5% |
| Runs with 10% second hits or more, receiving | 1 of 8 | 7 of 8 | 3 of 8 |
| Rally returns per episode | 0.00 | 0.26 | 0.00 |

- **Most failed runs with today's control swing much too hard.** In seeds 3,
  7 and 8 the paddle was at 12 m/s at the median first hit, and these shots
  landed 21-25 m past the net. The limit makes that impossible. In seeds 1
  and 4 the paddle had already stopped or was moving back at the hit. That
  is also how the one failed run with the limit misses.
- **The failed runs with the speed command mostly miss the ball.** Those four
  hit 30-57% of the balls they received. All other runs hit at least 77%.
- **The limit costs control of pace,** as the plan expected. Nearly every
  first hit is at 4.7 m/s. The shots of one policy still land over 1 to 3 m
  of depth.
- **These policies are not finished.** The real noise was still 0.8-1.1 at
  the end, about half the range of a command. The six long runs reached the
  floor of 0.2 only between 1.7 and 2 million steps.
- **The next problem is a ball that the opponent has returned.** The policy
  meets one as its first ball after its own serve and as its second ball when
  it receives. In 40 more episodes per run on seeds 77400000-77400039, outside
  every reserved block, two thirds of the finished points of the seven
  learned runs ended there. In about two of three of those cases the policy
  hit the ball but the shot failed, and in the rest it missed the ball. Seed 1
  lands 83% of its first shots against a serve and none against a return.

### Every run

The first table of each control has the shares of points over 100 episodes.
In the second, three numbers in a cell are the 10%, 50% and 90% points. The forward command is the mean over each ball, before clipping to -1 and 1. The landing depth counts every first shot when receiving that landed past the net, in or out.

#### `position`

| Seed | First shot in, receiving: halfway | One update before the end | **Final policy** | A hit the ball, receiving | Second hit, receiving | First shot in, serving | Second hit, serving | Rally returns |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.0% | 0.3% | 0.0% | 92.6% | 0.0% | 0.3% | 0.0% | 0.00 |
| 2 | 10.3% | 52.2% | 42.9% | 94.8% | 35.7% | 6.8% | 3.6% | 0.00 |
| 3 | 0.4% | 0.4% | 1.2% | 96.4% | 0.0% | 0.0% | 0.0% | 0.00 |
| 4 | 0.3% | 0.0% | 0.0% | 90.9% | 0.0% | 0.0% | 0.0% | 0.00 |
| 5 | 21.1% | 65.5% | 63.5% | 95.1% | 7.4% | 20.6% | 1.6% | 0.00 |
| 6 | 1.4% | 16.2% | 15.5% | 90.1% | 1.6% | 0.7% | 0.3% | 0.00 |
| 7 | 2.2% | 4.1% | 1.5% | 84.8% | 0.8% | 6.7% | 1.1% | 0.01 |
| 8 | 0.0% | 2.9% | 1.5% | 89.7% | 0.7% | 6.6% | 4.5% | 0.00 |
| scripted player |  |  | 94.3% | 97.7% | 88.5% | 85.2% | 79.0% | 4.51 |

| Seed | Balls it swings at | Top forward speed | Forward command | Paddle speed at the hit | Landing depth | Real noise |
|---|---|---|---|---|---|---|
| 1 | 100% | 11.2 / 12.2 / 12.4 | -11.3 / -7.0 / -3.7 | -2.2 / -0.4 / 4.1 | 7.5 / 7.5 / 7.5 | 0.94 |
| 2 | 100% | 11.4 / 12.3 / 12.4 | -3.0 / -0.3 / 1.8 | 2.1 / 5.1 / 8.4 | 2.3 / 5.1 / 9.0 | 0.95 |
| 3 | 100% | 11.2 / 12.2 / 12.4 | 3.2 / 5.5 / 8.4 | 10.7 / 12.0 / 12.3 | 19.4 / 23.6 / 27.4 | 0.93 |
| 4 | 99% | 9.2 / 12.1 / 12.4 | -5.8 / -4.0 / -1.4 | -0.8 / -0.2 / 2.0 | – | 0.89 |
| 5 | 95% | 5.1 / 9.9 / 12.2 | -3.0 / -0.3 / 0.6 | 2.7 / 4.8 / 6.9 | 2.1 / 4.0 / 7.1 | 0.96 |
| 6 | 100% | 11.8 / 12.3 / 12.4 | -8.1 / -3.4 / -0.8 | -0.2 / 5.0 / 12.2 | 2.1 / 7.5 / 16.0 | 0.91 |
| 7 | 100% | 10.7 / 11.9 / 12.4 | -1.1 / 1.2 / 5.7 | 11.0 / 12.0 / 12.3 | 19.3 / 21.1 / 25.1 | 0.90 |
| 8 | 100% | 11.9 / 12.3 / 12.4 | -0.7 / 2.8 / 5.2 | 8.4 / 12.2 / 12.4 | 14.3 / 25.2 / 30.1 | 0.90 |

#### `limit`

| Seed | First shot in, receiving: halfway | One update before the end | **Final policy** | A hit the ball, receiving | Second hit, receiving | First shot in, serving | Second hit, serving | Rally returns |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.3% | 73.7% | 82.9% | 94.1% | 53.6% | 0.0% | 0.0% | 0.00 |
| 2 | 50.0% | 59.4% | 63.1% | 77.5% | 41.2% | 46.0% | 30.2% | 1.03 |
| 3 | 61.9% | 82.2% | 79.6% | 94.9% | 18.5% | 38.7% | 0.9% | 0.01 |
| 4 | 0.0% | 74.2% | 74.7% | 86.8% | 35.2% | 61.8% | 19.7% | 0.75 |
| 5 | 14.1% | 69.2% | 69.9% | 85.4% | 57.3% | 6.6% | 4.1% | 0.01 |
| 6 | 2.1% | 67.1% | 65.6% | 85.9% | 23.8% | 25.9% | 2.2% | 0.17 |
| 7 | 52.4% | 72.6% | 74.7% | 82.7% | 40.5% | 4.6% | 0.0% | 0.08 |
| 8 | 0.0% | 2.0% | 2.7% | 81.9% | 0.0% | 0.0% | 0.0% | 0.00 |
| scripted player |  |  | 94.7% | 98.7% | 88.0% | 91.7% | 88.9% | 4.27 |

| Seed | Balls it swings at | Top forward speed | Forward command | Paddle speed at the hit | Landing depth | Real noise |
|---|---|---|---|---|---|---|
| 1 | 100% | 4.7 / 4.7 / 4.7 | -8.0 / -2.8 / 6.6 | 4.7 / 4.7 / 4.7 | 4.6 / 5.5 / 6.4 | 0.98 |
| 2 | 100% | 4.7 / 4.7 / 4.7 | 1.2 / 5.9 / 7.8 | 4.7 / 4.7 / 4.7 | 4.3 / 5.0 / 5.7 | 0.88 |
| 3 | 94% | 4.7 / 4.7 / 4.7 | -4.3 / 0.3 / 8.5 | 4.7 / 4.7 / 4.7 | 4.8 / 5.4 / 6.5 | 0.87 |
| 4 | 100% | 4.7 / 4.7 / 4.7 | 0.7 / 3.9 / 5.5 | 4.6 / 4.7 / 4.7 | 3.0 / 4.5 / 5.8 | 0.93 |
| 5 | 100% | 4.7 / 4.7 / 4.7 | -4.3 / -0.5 / 6.7 | 4.7 / 4.7 / 4.7 | 4.4 / 5.1 / 5.7 | 0.93 |
| 6 | 98% | 4.7 / 4.7 / 4.7 | -7.8 / 2.8 / 7.1 | 4.7 / 4.7 / 4.7 | 3.8 / 5.5 / 6.5 | 0.95 |
| 7 | 99% | 4.7 / 4.7 / 4.7 | -8.1 / -0.9 / 7.0 | 4.7 / 4.7 / 4.7 | 4.4 / 5.0 / 5.8 | 0.93 |
| 8 | 100% | 4.7 / 4.7 / 4.7 | -11.4 / -6.0 / -1.8 | -1.8 / -0.2 / 4.6 | 1.7 / 3.9 / 6.0 | 0.83 |

#### `speed`

| Seed | First shot in, receiving: halfway | One update before the end | **Final policy** | A hit the ball, receiving | Second hit, receiving | First shot in, serving | Second hit, serving | Rally returns |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.0% | 0.0% | 0.0% | 47.1% | 0.0% | 0.0% | 0.0% | 0.00 |
| 2 | 71.0% | 75.3% | 74.4% | 87.6% | 32.6% | 12.4% | 2.9% | 0.01 |
| 3 | 0.0% | 28.0% | 30.5% | 88.0% | 0.0% | 0.0% | 0.0% | 0.00 |
| 4 | 0.0% | 0.0% | 0.3% | 57.3% | 0.0% | 0.3% | 0.0% | 0.00 |
| 5 | 0.0% | 0.0% | 0.0% | 34.6% | 0.0% | 0.3% | 0.0% | 0.00 |
| 6 | 11.5% | 63.4% | 60.1% | 90.5% | 17.5% | 0.0% | 0.0% | 0.00 |
| 7 | 50.7% | 70.7% | 68.2% | 83.9% | 17.6% | 0.0% | 0.0% | 0.00 |
| 8 | 0.8% | 0.0% | 0.0% | 30.3% | 0.0% | 0.0% | 0.0% | 0.00 |
| scripted player |  |  | 93.7% | 96.2% | 83.5% | 85.4% | 78.0% | 4.37 |

| Seed | Balls it swings at | Top forward speed | Forward command | Paddle speed at the hit | Landing depth | Real noise |
|---|---|---|---|---|---|---|
| 1 | 91% | 1.6 / 5.0 / 5.0 | -7.1 / -5.7 / -2.9 | -1.1 / -0.1 / -0.0 | – | 0.96 |
| 2 | 97% | 5.0 / 5.0 / 5.0 | -1.2 / 1.6 / 5.8 | 5.0 / 5.0 / 5.0 | 4.0 / 5.1 / 6.1 | 0.95 |
| 3 | 72% | 0.0 / 5.0 / 5.0 | -4.6 / -0.2 / 6.0 | 2.3 / 5.0 / 5.0 | 3.0 / 6.7 / 8.4 | 1.07 |
| 4 | 95% | 0.9 / 4.5 / 5.0 | -1.4 / -0.6 / 0.7 | -2.1 / -0.6 / 1.3 | 4.8 / 4.8 / 4.8 | 0.90 |
| 5 | 97% | 3.3 / 5.0 / 5.0 | -2.6 / -1.2 / -0.1 | -0.4 / -0.0 / 1.0 | – | 0.93 |
| 6 | 94% | 4.4 / 5.0 / 5.0 | -3.9 / -0.4 / 6.8 | 4.9 / 5.0 / 5.0 | 5.1 / 6.0 / 7.2 | 0.93 |
| 7 | 100% | 5.0 / 5.0 / 5.0 | -3.3 / -0.2 / 6.3 | 5.0 / 5.0 / 5.0 | 3.1 / 5.3 / 6.0 | 0.88 |
| 8 | 27% | 0.0 / 0.0 / 5.0 | -4.5 / -2.8 / -1.3 | -0.1 / 0.0 / 0.0 | – | 0.98 |

### What comes next

- The limit becomes the control of `paddle-tennis-ground/3`, and the other
  two are removed (step 4 of the
  [plan](design_paddle_tennis_ground3.md#steps)).
- Longer runs with the limit on new seeds, with
  [their own plan](paddle_limit_runs.md).

## Reproduce

The 24 runs trained for 0.3 to 0.4 hours each on one CPU thread, 9.0 hours in
all. Scoring took about 10 more minutes per run. Use Python 3.13.18 on Ubuntu
24.04. If you do not have this Python, or if you already have the clone from
another study, first read [`paddle_december_runs.md`](paddle_december_runs.md).
It also says what was checked.

```bash
git clone https://github.com/kuds/courtside-dynamics.git && cd courtside-dynamics
python3.13 -m venv ../study-venv && . ../study-venv/bin/activate
python -m pip install -r constraints/studies-2026-12.txt
git checkout b37b59b
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=$PWD/src

# One job:
python tools/paddle_control_test.py run ../control-jobs limit-1
# Or all 27 jobs, four at a time:
printf '%s\n' {position,limit,speed}-{scripted,{1..8}} |
  xargs -P 4 -I{} python tools/paddle_control_test.py run ../control-jobs {}

# After the last job, collect the scores and compare them with the published file:
git checkout dfe644a
python tools/paddle_control_test.py report ../control-jobs --write ../control.json
cmp ../control.json docs/paddle_control_evidence.json && echo equal

# The tables alone, from the published scores:
git checkout dfe644a
python tools/paddle_control_test.py report --read docs/paddle_control_evidence.json
```

- **Jobs.** The names are control and seed. The three `scripted` jobs only
  score the scripted player. A job directory is used once, so remove it before
  you repeat a job.
- **Compare with**
  [`paddle_control_evidence.json`](paddle_control_evidence.json), which holds
  the published scores. An exact repeat gives the same file.
- **The trained policies are not in git.** The owner holds them. Their hashes
  are in [`paddle_december_runs.jsonl`](paddle_december_runs.jsonl).
