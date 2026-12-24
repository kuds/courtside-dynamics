# PaddleTennis: a cost on commands beyond their limits

Two of the six long PPO runs never learned to swing at the balls they
receive. PPO's forward command was far beyond its limits there. The reward
does not change with a command beyond the limits, so nothing pulls it back,
and exploration noise may not reach the commands inside
([`paddle_long_runs.md`](paddle_long_runs.md#why-two-seeds-never-got-going)).
Does a cost on such commands get these two seeds going?

**No weight works, by the rule set before the runs.** A run counts as freed
if its final policy lands its first shot on at least 20% of the points it
receives. The plan calls this *unstuck*. A weight had to free each seed in
at least two of three runs. The largest, 0.1, freed seed 3 in all three runs
and seed 4 in one. Without the cost no run was freed ([results](#results)).
So the cost stays off by default, and the six runs from scratch that would
have followed a pass are not started. The paddle speed control is next
([recommendation](#recommendation)).

## The option

`action_bound_cost = w` adds a cost to PPO's loss. It is off by default.

- **What it charges.** Each command is the policy's own output, before noise
  and before clipping. It is measured from the middle of its range in half
  ranges, so the limits are at -1 and 1. The cost is `w` times the squared
  distance beyond -1.1 or 1.1, summed over the three commands and averaged
  over the minibatch. This is the "bounds loss" of the `rl_games` library.
- **`action_bound_ramp_steps = n`** raises the weight in a straight line
  from 0 over the first `n` steps. The [plan](#plan) says why this test
  needs it.
- **What it logs.** `train/action_bound_cost` is the cost before the weight.
  With `w = 0` nothing else changes. SB3's own `train/loss` leaves the cost
  out.

It changes the training only, so the task keeps its version.

## Plan

Written and committed before the first run.

**Question.** Does the cost free seeds 3 and 4, and at which weight?

- **Start.** Seeds 3 and 4 of the long runs, from the policies they saved at
  983,040 steps. Each keeps its policy, its noise and its observation
  statistics. The optimizer starts afresh, so the runs without the cost are
  not an exact continuation of the long runs. The snapshot was saved just
  before that step's update.
- **Arms.** Weights 0, 0.01, 0.03 and 0.1. Nothing else differs. Three
  training seeds per weight and starting policy (15007000, 15008000 and
  15009000, the same in every arm) make 24 runs.
- **Setup.** That of the long runs, with the noise floor at 0.2.
- **Gradual start.** The weight rises over the first 131,072 steps, which is
  16 updates. In these two policies each command is already beyond 1.1 on
  about 70-99% of all steps. In short trials, a weight of 0.03 or 0.1 from the
  first step replaced the policy instead of correcting it. The first
  update's `approx_kl`, which measures how far one update moves the policy,
  was 30-47, against about 0.1 without the cost. Within four updates 26-58%
  of the committed commands (beyond half the range) changed sign. After
  98,304 steps at a constant 0.1, seed 4 hit only 7 of 67 received balls in
  training. With a gradual start it hit 24 of 68 there, and `approx_kl`
  stayed below 5. The gradual start is gentler, not harmless: by the end of
  the rise seed 3 went from 57 of 62 hits to 31 of 67 in training, and about
  a third of its committed commands had changed sign.
- **Budget.** 983,040 more steps, so each policy has 1,966,080 in all. That
  is the budget of the six runs from scratch that would come next. In three
  of the four seeds that learned, first shots in rose most over this
  stretch. Seed 5 had learned before it.
- **Scoring.** The final policy plays 100 continuous episodes with shaping
  and noise off, on seeds 67000000-67000099, reserved for this, with
  alternating first servers. Only its score decides. The policies saved
  halfway and just before the last update are scored too. A run is marked
  borderline if its last two policies fall on different sides of the bar.
  The two starting policies play the same episodes, for comparison only.
- **Primary measure.** First shots in when receiving. The policy plays side
  A against the scripted player on side B. The measure is the share of
  points served by B on which A's first hit lands in.
- **Bar.** A run is *unstuck* at 20% or more. Without the cost, seeds 3 and
  4 were at 7% or less in every score from 983,040 steps on, including one
  continued run. The other four seeds were at 21% or more at every scored
  step from 1,474,560 on. So 20% separates the stuck runs from the others.
  It is just above the 19% that seed 4 reached in both earlier runs with the
  cost, so those would not have counted.
- **Rule.** A weight *works* if at least two of its three runs are unstuck
  from seed 3, and at least two of three from seed 4, and it has at least
  three more unstuck runs than weight 0, over all six. If several work, the
  smallest is chosen. If none works, a weight *helps one policy* if at least
  two of its three runs from that policy are unstuck, and at least two more
  than at weight 0. That does not count as working.
- **What it decides.** If a weight works, the next step is six seeds from
  scratch with it. If none does, those runs are not started.
- **If shots do not land.** The cost can do its job and the shots still
  miss, because the policy swings too hard. In the long runs 60% of hits at
  2-8 m/s landed in and 3% of those at 8 m/s or more. So first hits when
  receiving are counted by paddle speed, with the shots that landed. If no
  weight works, but in most runs of some weight the median forward command
  at these hits is between -1.1 and 1.1 and more than half of the hits are
  at 8 m/s or more, then the cost brought the commands back and paddle speed
  is the next problem. The verdict stays the same, and the runs from scratch
  are not started.
- **Also reported.** The forward command at these hits, how often each
  command is beyond 1.1, points with a hit, second hits when receiving,
  shots in when serving, rally returns, the real noise, the cost at the end,
  and the largest `approx_kl` of the first 16 updates.
- **No changes on the way.** No job is extended, dropped or replaced because
  of its score. A job that crashes is rerun with the same seed, and the
  rerun is noted here.
- **Limits.** A pass means that the cost frees these two policies. It would
  not show that the cost leaves good seeds alone, or that it does not slow
  the start from scratch, where three short runs suggested it might. The
  weight that is best here need not be best from scratch, where commands
  start inside the limits. A fail would not show that the cost cannot
  prevent the problem from scratch.

**What was already known.** First shots in when receiving, from the long
runs' [scores](paddle_long_evidence.json):

| Seed | 983,040 steps | 1,966,080 steps |
|---|---|---|
| 1 | 15.9% | 59.5% |
| 2 | 7.1% | 46.5% |
| **3** | 0.0% | 2.0% |
| **4** | 1.0% | 2.5% |
| 5 | 60.7% | 52.9% |
| 6 | 10.9% | 46.2% |

An earlier [trial](paddle_long_runs.md#why-two-seeds-never-got-going) used a
constant weight of 0.01. After about 540,000 more steps, seed 4 landed 19%
in both runs with the cost and 7% in the one run without it. Seed 3 was
still at 0% after 1.1 million.

The short trials for this plan ran for up to 254,000 steps, with one or two
runs per setting, on training and evaluation seeds that are not used here:

- At a constant weight of 0.1, seed 4 landed 11 of 112 (10%).
- At a constant weight of 1, seed 3 landed none of 127. It swung (moved the
  paddle forward at 0.5 m/s or more) at every ball it hit, mostly at 8 m/s or
  more.
- With the gradual start to 0.1 that this plan uses, seed 3 had landed none
  of 125 when the rise ended. It hit 108 of them and swung at 17.

`tools/paddle_bound_cost.py` ran, scored and reported the jobs.
[Reproduce](#reproduce) names the commits that have it.

## Results

Run on 2026-12-22 at commit `673ef00`. All 24 jobs finished, with no crash,
rerun or change. Each policy played 100 episodes, 482-690 points.

**No weight works.** Runs with at least 20% of first shots in when
receiving, and each run's share:

| Weight | Seed 3 | Seed 4 | Seed 3, each run | Seed 4, each run |
|---|---|---|---|---|
| 0 | 0 of 3 | 0 of 3 | 1.0%, 3.2%, 4.0% | 1.7%, 2.1%, 1.4% |
| 0.01 | 0 of 3 | 1 of 3 | 4.5%, 1.5%, 0.9% | 26.6%, 5.5%, 0.9% |
| 0.03 | 2 of 3 | 0 of 3 | 22.3%, 1.0%, 40.7% | 7.2%, 7.1%, 3.6% |
| 0.1 | **3 of 3** | 1 of 3 | 44.7%, 23.5%, 27.6% | 38.7%, 10.0%, 14.1% |

- **0.1 and 0.03 help one policy,** seed 3, as the plan defined it. That does
  not count as working. No weight helps seed 4 by that definition.
- **Chance in the scoring does not explain the failure.** The two seed 4 runs
  that missed the bar at 0.1 are 6 and 10 points below it. The standard error
  of one run's share is 2 to 3 points. The closest pass is seed 3 at 0.03,
  where the 22.3% is about one standard error above the bar. No run was
  borderline as the plan defines it.
- **Chance in the training could matter.** The same policy and weight gave
  1% and 41% with different training seeds. A weight that frees seed 4 in 60%
  of runs would still free at most one of three about a third of the time.
- **The other explanation in the plan does not apply.** It needed most runs
  of a weight to make more than half of their hits at 8 m/s or more. No run
  did. The highest share was 41%.

First hits when receiving that landed in, by forward paddle speed, over the
six runs of each weight:

| Weight | No swing (below 0.5 m/s) | 0.5-2 m/s | 2-8 m/s | 8 m/s or more |
|---|---|---|---|---|
| 0 | 39 of 1436 | 0 of 25 | 1 of 29 | 0 of 0 |
| 0.01 | 6 of 839 | 19 of 130 | 91 of 340 | 0 of 21 |
| 0.03 | 1 of 430 | 24 of 135 | 203 of 594 | 0 of 214 |
| 0.1 | 3 of 103 | 23 of 130 | 403 of 1018 | 4 of 100 |

- **Without the cost nothing changes.** The commands stay far out, and the
  swing stays missing, after 983,040 more steps.
- **0.1 brings the commands back and the swing with them.** The median forward
  command at these hits was between -0.53 and -0.74 in all six runs. They
  swung at 92% of these balls, against 4% without the cost.
- **For seed 3, the far-out command seems to be what held it back.** The arms
  differ only in the cost. All five runs whose median command came back
  inside the limits passed the bar, and none of the other seven did.
- **For seed 4, bringing the command back is not enough.** It came back in
  eight of the nine runs with the cost, and only two of those passed. So
  something else also holds seed 4 back. This test does not show what.
- **0.01 is too weak for seed 3.** The median command stayed beyond -1.1 in
  all three runs. For seed 4 it came back in two of three runs, and one was
  freed.
- **Freed is not yet good.** The four seeds that learned from scratch landed
  46-60% after the same 1,966,080 steps. The best run here landed 44.7%. All
  six runs at 0.1 landed more at the end than halfway, 26% against 12% on
  average, so they may not have finished improving. The budget was fixed in
  advance, so this does not change the verdict.
- **PPO still does not rally.** The best run made 0.23 rally returns per
  episode, and no other made more than 0.05. The scripted player makes 3.91.
- **Where the cost did not free a policy, it often cost hits.** The 11 such
  runs hit 71% of received balls on average. The six runs without the cost
  hit 83%, and the seven freed runs 84%.
- **The start was rougher than in the trial.** At 0.1 the largest early
  `approx_kl` was between 2.8 and 17, and in the trial it had stayed below
  5. It always came in the first three updates. So 0.1 also shook up the
  policy, and that may be part of its effect.

### Every run

Each row is one run. *Start* is the policy that the runs continued from, with
its score in the final policy column. Training seeds 1, 2 and 3 are 15007000,
15008000 and 15009000.

- **First table of each seed.** The first three columns are the main measure:
  for the policies saved halfway and one update before the end, and for the
  final one. The other columns are for the final policy.
- **Second table.** All columns up to *Past the limits* are for the final
  policy. The first five are A's first hits when receiving: shots in by
  forward paddle speed, and the median forward command. *Past the limits* is
  the share of all steps with a command beyond -1.1 or 1.1. The last three
  columns come from the training: the cost before the weight and the real
  noise (the measured standard deviation of the commands), both at the last
  update, and the largest `approx_kl` of the first 16 updates.

#### Seed 3

| Weight, training seed | First shot in, receiving: halfway | One update before the end | **Final policy** | A hit the ball, receiving | Second hit, receiving | First shot in, serving | A hit the ball, all points | Rally returns |
|---|---|---|---|---|---|---|---|---|
| start |  |  | 0.0% | 90.2% | 0.0% | 0.0% | 80.6% | 0.00 |
| 0, 1 | 4.6% | 2.6% | 1.0% | 79.8% | 0.3% | 0.0% | 68.6% | 0.00 |
| 0, 2 | 1.3% | 2.3% | 3.2% | 85.3% | 0.3% | 0.0% | 76.4% | 0.00 |
| 0, 3 | 0.6% | 1.6% | 4.0% | 84.6% | 1.0% | 0.3% | 77.3% | 0.00 |
| 0.01, 1 | 0.6% | 4.8% | 4.5% | 84.1% | 0.3% | 8.7% | 78.6% | 0.00 |
| 0.01, 2 | 0.0% | 0.3% | 1.5% | 70.4% | 0.3% | 0.0% | 66.5% | 0.00 |
| 0.01, 3 | 1.2% | 0.6% | 0.9% | 66.2% | 0.6% | 0.0% | 63.7% | 0.00 |
| 0.03, 1 | 1.5% | 21.4% | 22.3% | 81.6% | 4.9% | 7.9% | 71.7% | 0.02 |
| 0.03, 2 | 7.2% | 2.9% | 1.0% | 78.4% | 0.7% | 6.8% | 71.5% | 0.00 |
| 0.03, 3 | 19.3% | 38.6% | 40.7% | 84.4% | 8.0% | 14.6% | 72.1% | 0.05 |
| 0.1, 1 | 12.8% | 53.1% | 44.7% | 87.0% | 23.2% | 27.6% | 79.6% | 0.23 |
| 0.1, 2 | 8.7% | 27.6% | 23.5% | 84.6% | 9.6% | 9.7% | 70.6% | 0.02 |
| 0.1, 3 | 19.7% | 30.1% | 27.6% | 83.6% | 3.7% | 20.1% | 68.9% | 0.01 |

| Weight, training seed | In, of hits below 0.5 m/s | 0.5-2 m/s | 2-8 m/s | 8 m/s or more | Forward command, median | Past the limits: forward / side / height | Cost at the end | Real noise | Largest early KL |
|---|---|---|---|---|---|---|---|---|---|
| start | 0 of 286 | 0 of 0 | 0 of 0 | 0 of 0 | -7.90 | 99% / 75% / 85% |  |  |  |
| 0, 1 | 3 of 245 | 0 of 0 | 0 of 0 | 0 of 0 | -7.01 | 99% / 73% / 89% | 66.19 | 0.20 | 0.2 |
| 0, 2 | 10 of 266 | 0 of 0 | 0 of 0 | 0 of 0 | -8.64 | 99% / 81% / 88% | 66.80 | 0.20 | 0.18 |
| 0, 3 | 12 of 252 | 0 of 0 | 0 of 0 | 0 of 0 | -7.55 | 99% / 76% / 88% | 62.46 | 0.20 | 0.18 |
| 0.01, 1 | 1 of 173 | 0 of 25 | 12 of 43 | 0 of 2 | -1.18 | 48% / 27% / 36% | 0.59 | 0.20 | 0.47 |
| 0.01, 2 | 0 of 181 | 0 of 12 | 5 of 37 | 0 of 6 | -1.80 | 56% / 24% / 39% | 0.49 | 0.20 | 0.34 |
| 0.01, 3 | 0 of 203 | 0 of 3 | 3 of 9 | 0 of 6 | -2.07 | 56% / 30% / 41% | 0.72 | 0.20 | 0.36 |
| 0.03, 1 | 1 of 43 | 7 of 28 | 55 of 157 | 0 of 3 | -0.82 | 30% / 16% / 19% | 0.18 | 0.20 | 2.2 |
| 0.03, 2 | 0 of 164 | 0 of 3 | 3 of 20 | 0 of 52 | -1.32 | 42% / 12% / 19% | 0.13 | 0.20 | 1.2 |
| 0.03, 3 | 0 of 14 | 8 of 31 | 99 of 177 | 0 of 0 | -0.73 | 34% / 14% / 24% | 0.17 | 0.20 | 1.1 |
| 0.1, 1 | 0 of 4 | 4 of 12 | 106 of 197 | 0 of 1 | -0.68 | 29% / 6% / 12% | 0.04 | 0.20 | 2.8 |
| 0.1, 2 | 1 of 15 | 10 of 50 | 57 of 155 | 1 of 28 | -0.74 | 23% / 6% / 10% | 0.03 | 0.20 | 13 |
| 0.1, 3 | 0 of 12 | 2 of 8 | 72 of 181 | 0 of 23 | -0.72 | 18% / 5% / 9% | 0.04 | 0.20 | 17 |

#### Seed 4

| Weight, training seed | First shot in, receiving: halfway | One update before the end | **Final policy** | A hit the ball, receiving | Second hit, receiving | First shot in, serving | A hit the ball, all points | Rally returns |
|---|---|---|---|---|---|---|---|---|
| start |  |  | 1.3% | 86.6% | 0.0% | 0.0% | 81.5% | 0.00 |
| 0, 1 | 2.5% | 0.0% | 1.7% | 86.0% | 0.0% | 0.3% | 70.6% | 0.00 |
| 0, 2 | 1.4% | 2.4% | 2.1% | 82.2% | 0.0% | 0.3% | 77.9% | 0.00 |
| 0, 3 | 2.5% | 2.8% | 1.4% | 82.0% | 0.0% | 1.4% | 67.9% | 0.00 |
| 0.01, 1 | 14.2% | 28.7% | 26.6% | 81.6% | 0.0% | 13.0% | 66.8% | 0.00 |
| 0.01, 2 | 0.6% | 7.3% | 5.5% | 62.5% | 0.0% | 0.6% | 54.4% | 0.00 |
| 0.01, 3 | 1.6% | 0.6% | 0.9% | 65.3% | 0.0% | 0.0% | 65.2% | 0.00 |
| 0.03, 1 | 5.3% | 7.6% | 7.2% | 81.2% | 0.3% | 1.3% | 70.6% | 0.00 |
| 0.03, 2 | 6.5% | 7.9% | 7.1% | 62.5% | 0.3% | 7.7% | 62.4% | 0.00 |
| 0.03, 3 | 1.2% | 3.9% | 3.6% | 74.7% | 0.0% | 0.3% | 66.9% | 0.00 |
| 0.1, 1 | 13.9% | 41.7% | 38.7% | 85.8% | 4.0% | 8.9% | 76.3% | 0.00 |
| 0.1, 2 | 2.8% | 10.6% | 10.0% | 74.8% | 0.0% | 7.0% | 63.7% | 0.00 |
| 0.1, 3 | 11.6% | 16.4% | 14.1% | 65.0% | 0.0% | 21.2% | 62.1% | 0.00 |

| Weight, training seed | In, of hits below 0.5 m/s | 0.5-2 m/s | 2-8 m/s | 8 m/s or more | Forward command, median | Past the limits: forward / side / height | Cost at the end | Real noise | Largest early KL |
|---|---|---|---|---|---|---|---|---|---|
| start | 3 of 241 | 0 of 14 | 1 of 9 | 0 of 0 | -4.29 | 92% / 70% / 92% |  |  |  |
| 0, 1 | 5 of 216 | 0 of 14 | 0 of 16 | 0 of 0 | -4.85 | 93% / 70% / 96% | 72.59 | 0.20 | 0.2 |
| 0, 2 | 6 of 240 | 0 of 0 | 0 of 0 | 0 of 0 | -6.53 | 96% / 70% / 94% | 65.49 | 0.20 | 0.23 |
| 0, 3 | 3 of 217 | 0 of 11 | 1 of 13 | 0 of 0 | -5.76 | 93% / 75% / 94% | 67.64 | 0.20 | 0.25 |
| 0.01, 1 | 3 of 40 | 12 of 36 | 60 of 153 | 0 of 1 | -0.82 | 48% / 31% / 35% | 0.54 | 0.20 | 1.4 |
| 0.01, 2 | 1 of 63 | 7 of 44 | 9 of 86 | 0 of 0 | -0.99 | 47% / 27% / 41% | 0.64 | 0.20 | 0.98 |
| 0.01, 3 | 1 of 179 | 0 of 10 | 2 of 12 | 0 of 6 | -2.37 | 53% / 28% / 46% | 0.61 | 0.20 | 0.58 |
| 0.03, 1 | 0 of 4 | 0 of 15 | 21 of 121 | 0 of 97 | 0.22 | 28% / 15% / 32% | 0.17 | 0.20 | 2.1 |
| 0.03, 2 | 0 of 59 | 7 of 26 | 15 of 55 | 0 of 53 | -0.79 | 30% / 18% / 29% | 0.17 | 0.20 | 1.5 |
| 0.03, 3 | 0 of 146 | 2 of 32 | 10 of 64 | 0 of 9 | -0.98 | 36% / 15% / 23% | 0.13 | 0.20 | 1.6 |
| 0.1, 1 | 0 of 7 | 2 of 13 | 102 of 207 | 2 of 8 | -0.72 | 24% / 8% / 12% | 0.04 | 0.20 | 8.2 |
| 0.1, 2 | 1 of 41 | 1 of 10 | 28 of 141 | 1 of 39 | -0.53 | 22% / 5% / 12% | 0.04 | 0.20 | 6.3 |
| 0.1, 3 | 1 of 24 | 4 of 37 | 38 of 137 | 0 of 1 | -0.67 | 12% / 8% / 10% | 0.03 | 0.20 | 3.6 |

Without the cost, commands past the limits on most steps are normal, also in
the seeds that learned. What sets seeds 3 and 4 apart is the forward command
at received balls.

### Noticed after the runs: how seed 4's shots miss

The plan did not set out to test this. Each final policy played 24 more
episodes on seeds 73000000-73000023, which are outside every reserved block.
The table has the swings at received balls. "The seeds that learned" are
seeds 1, 2, 5 and 6 of the long runs at 1,966,080 steps. The script and its
output are not in the repository, so the evidence file below does not cover
this.

| Policies | Received balls hit | Swings | Median speed | Landed in | Fell short | Hit the net | Went out | Other |
|---|---|---|---|---|---|---|---|---|
| The seeds that learned | 88% | 209 | 4.2 m/s | 57% | 11% | 4% | 15% | 12% |
| Seed 3 at 0.1, run 1 (freed) | 81% | 45 | 5.2 m/s | 64% | 11% | 7% | 16% | 2% |
| Seed 3 at 0.1, run 2 (freed) | 83% | 58 | 3.3 m/s | 33% | 28% | 10% | 16% | 14% |
| Seed 3 at 0.1, run 3 (freed) | 85% | 48 | 5.3 m/s | 29% | 8% | 2% | 50% | 10% |
| Seed 4 at 0.1, run 1 (freed) | 88% | 54 | 4.4 m/s | 48% | 4% | 19% | 20% | 9% |
| Seed 4 at 0.1, run 2 | 84% | 55 | 6.3 m/s | 11% | 22% | 11% | 47% | 9% |
| Seed 4 at 0.1, run 3 | 61% | 40 | 3.5 m/s | 22% | 42% | 10% | 2% | 22% |

"Other" is points cut off by the end of the episode, and other faults.

The two failed runs swing, but they miss in different ways. Run 2 swings
harder than run 1 and most often hits too long. Run 3 swings more softly,
most often falls short, and reaches fewer balls. Speed is not all of it: at
3-6 m/s these two runs landed 3 of 17 and 5 of 19, against 18 of 32 for run
1. The misses are not special to seed 4, because one freed seed 3 run sent
half of its swings out. These are few shots, and they do not show what else
is wrong.

### Recommendation

- **Keep the cost as an option, off by default.** It does not belong in the
  recipe on this evidence.
- **Do not start the six runs from scratch with this task.** That was the
  rule. The cost might still prevent the problem from scratch, which this
  test cannot show.
- **Next, the paddle speed control** (M1 in the
  [review](repo_review_20261221.md)), as the
  [long-run page](paddle_long_runs.md#recommendation) already planned. This
  test adds little evidence for it. At 0.1 only 7% of the first hits when
  receiving were at 8 m/s or more, and two thirds of the misses came at
  2-8 m/s. The case for it is the review's own check: holding one forward
  command landed 21 of 24 serves when the command set a speed, and at best 6
  of 24 when it set a position. It is not a sure fix. Of the review's two PPO
  runs with it, one landed 71% of first shots when receiving and the other
  none. It needs a new task version, which retires today's checkpoints. The
  [plan for that version](design_paddle_tennis_ground3.md) proposes a test
  of it first.
- **In those runs, check the forward command at received balls,** as this
  test does. The logged cost alone cannot show a stuck run, because without
  the cost every seed has its commands far out on most steps. If a run does
  not swing at received balls and its forward command is far out there, 0.1
  with the gradual start is the setting to try. It has not been tried with
  the speed control.

## Reproduce

The 24 runs trained for 0.5 to 0.6 hours each on one CPU thread, 13.5 hours in
all. Scoring took about 12 more minutes per run. Use Python 3.13.18 on Ubuntu
24.04. If you do not have this Python, or if you already have the clone from
another study, first read [`paddle_december_runs.md`](paddle_december_runs.md).
It also says what was checked.

**This study needs two policies that are not in git:** those of the long runs
`seed-3` and `seed-4` at 983,040 steps. The owner has them. Put the folders
`seed-3` and `seed-4` in `../long-jobs`.

**Without them, train these two jobs first.** Follow the commands in
[`paddle_long_runs.md`](paddle_long_runs.md#reproduce) up to "One job", and run
that line with `seed-3` and with `seed-4` instead of `seed-1`. When both have
finished, skip the first three lines below: in the clone, run
`. ../study-venv/bin/activate` and go on with `git checkout 673ef00`.

```bash
git clone https://github.com/kuds/courtside-dynamics.git && cd courtside-dynamics
python3.13 -m venv ../study-venv && . ../study-venv/bin/activate
python -m pip install -r constraints/studies-2026-12.txt
git checkout 673ef00
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=$PWD/src

# One job:
python tools/paddle_bound_cost.py run ../bound-jobs s3-w0.1-1 --long ../long-jobs
# Or all 26 jobs, four at a time:
printf '%s\n' s{3,4}-start s{3,4}-w{0,0.01,0.03,0.1}-{1,2,3} |
  xargs -P 4 -I{} python tools/paddle_bound_cost.py run ../bound-jobs {} --long ../long-jobs

# After the last job, collect the scores and compare them with the published file:
git checkout dfe644a
python tools/paddle_bound_cost.py report ../bound-jobs --write ../bound.json
cmp ../bound.json docs/paddle_bound_evidence.json && echo equal

# The tables alone, from the published scores:
git checkout dfe644a
python tools/paddle_bound_cost.py report --read docs/paddle_bound_evidence.json
```

- **Jobs.** The names are the seed of the long run that is continued, the
  weight of the cost and the training seed. `s3-start` and `s4-start` only
  score the policies that the runs start from. A job directory is used once, so
  remove it before you repeat a job.
- **Compare with** [`paddle_bound_evidence.json`](paddle_bound_evidence.json),
  which holds the published scores. An exact repeat gives the same file. If you
  trained the two long runs yourself, only the first hash under each `source`
  should differ, because a saved model contains the time of saving. That was
  not tried.
- **The trained policies are not in git.** The owner holds them. Their hashes
  are in [`paddle_december_runs.jsonl`](paddle_december_runs.jsonl).
