# PaddleTennis: a cost on commands beyond their limits

Two of the six long PPO runs never learned to swing at the balls they
receive. PPO's forward command was far beyond its limits there. The reward
does not change with a command beyond the limits, so nothing pulls it back,
and exploration noise may not reach the commands inside
([`paddle_long_runs.md`](paddle_long_runs.md#why-two-seeds-never-got-going)).
Does a cost on such commands get these two seeds going?

**Not run yet.** This page holds the plan.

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

`tools/paddle_bound_cost.py` runs, scores and reports the jobs.
