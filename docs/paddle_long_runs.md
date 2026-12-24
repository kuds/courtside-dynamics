# PaddleTennis: 3 million PPO steps on six seeds

Does PPO learn to rally from scratch if it trains for longer? This follows
the recommendation in
[`paddle_shot_reward.md`](paddle_shot_reward.md#recommendation). Six runs
of the same setup stopped at 983,040 steps. One made second hits on 32.7%
of the points it received, one on 6.4%, and the other four on almost none.

**More seeds make second hits, but not reliably, and PPO still does not
rally.** Three of the six seeds hit the ball at least twice on 10% or more
of the points they received at 3 million steps, against one at 983,040. The
rule set before the runs needs five to call the setup reliable. Rally
returns averaged 0.05 per episode both times, and the scripted player makes
3.91. The averages did not rise after 2 million steps, and the best early
run got worse ([results](#results)). Two seeds never learned to swing when
they receive. For at least one of them, that looks like a fault in the
training setup rather than too little training.

## Plan

Written and committed before the first run.

**Question.** With three times the budget, do the slow seeds catch up?

- **Setup.** The *control* arm of
  [`paddle_shot_reward.md`](paddle_shot_reward.md): the approach reach
  reward and the tuned PPO settings, trained from scratch.
- **Two changes.** The budget is 3,006,464 steps, and `action_noise_floor`
  is 0.2. At the rate the noise was falling, it would reach 0.2 after about
  1.7 million steps and be about 0.02 by the end without a floor.
- **Seeds.** All six training seeds that have run this setup: 15001000,
  15002000 and 15003000 from the reach comparison (seeds 1-3 here), and
  15004000, 15005000 and 15006000 from the shot comparison (seeds 4-6).
  Leaving any out would mean choosing by known results.
- **Scoring.** The policies at 983,040 and 1,966,080 steps and the final
  model each play 100 continuous episodes with shaping off, on seeds
  66000000-66000099, reserved for this, with alternating first servers. The
  first two are saved just before that step's update.
- **Primary measure.** Second hits when receiving (receiving k=2) at the
  end: the share of points served by side B on which A hits the ball at
  least twice.
- **Rule.** *Reliable* if at least five of the six seeds reach 10%, the bar
  the [ladder design](design_env_ladder_and_structure_20261016.md) sets for
  a claim about k=2. Otherwise *not reliable*. This is stricter than the 5%
  bar in the review. Passing is not the ladder's claim itself, which needs
  held-out seeds, and one of these six seeds had already passed.
- **What it decides.** If reliable, this setup becomes the from-scratch
  baseline. If not, 3 million steps of it are not enough for one. The
  number of seeds that reach 10% is reported either way. If it is no higher
  than the one at 983,040 steps, more steps alone are not the answer. If it
  is higher but below five, longer training helps but is not reliable.
- **What comes next.** The paddle speed control in either case, as the
  recommendation says. If k=2 is still flat, a teacher start (step 5 of the
  [review](repo_review_20261221.md)) moves ahead of it.
- **Also reported.** Second hits when serving, first shots in and over the
  net, points with a hit, A's returns, rally returns, the real noise and
  when it reached the floor.
- **Check on the setup.** Until the floor acts, each run should repeat its
  earlier run exactly. The training logs are compared up to 983,040 steps.
  The scores at 983,040 steps will still differ from the table below, which
  has the earlier final models, one update later, on other evaluation seeds.
- **No changes on the way.** No job is extended, dropped or replaced
  because of its score. A job that crashes is rerun with the same seed, and
  the rerun is noted here.
- **Limits.** One setup and one budget, with nothing to compare it with. No
  run trains this long without the floor, so the results cannot show
  whether the floor helped.

**What was already known.** Scores at 983,040 steps, on each comparison's
own evaluation seeds:

| Seed | Second hit, receiving | Second hit, serving | First shot in |
|---|---|---|---|
| 1 | 6.4% | 0.3% | 8.8% |
| 2 | 0.3% | 0.0% | 6.1% |
| 3 | 0.0% | 0.0% | 0.2% |
| 4 | 0.0% | 0.0% | 1.2% |
| 5 | 32.7% | 22.8% | 47.0% |
| 6 | 0.3% | 0.3% | 7.4% |

`tools/paddle_long_runs.py` ran, scored and reported the jobs.
[Reproduce](#reproduce) names the commits that have it.

## Results

Run on 2026-12-22 at commit `b7ba000`. Each trained policy played 100
episodes, 415-634 points.

**Not reliable.** Share of receiving points with a second hit:

| Seed | 983,040 steps | 1,966,080 steps | 3,006,464 steps |
|---|---|---|---|
| 1 | 5.1% | 28.4% | 36.1% |
| 2 | 1.4% | 3.1% | 11.9% |
| 3 | 0.0% | 0.0% | 0.3% |
| 4 | 0.3% | 0.0% | 0.0% |
| 5 | 42.2% | 36.4% | 17.7% |
| 6 | 0.3% | 10.2% | 5.6% |
| Mean | 8.2% | 13.0% | 11.9% |
| **Seeds at 10% or more** | 1 | 3 | 3 |

At 3,006,464 steps:

| Seed | Second hit, receiving | Second hit, serving | First shot in | First shot crossed | A hit the ball | A's returns | Rally returns | Real noise |
|---|---|---|---|---|---|---|---|---|
| 1 | 36.1% | 0.0% | 27.9% | 35.8% | 73.6% | 1.49 | 0.00 | 0.20 |
| 2 | 11.9% | 2.0% | 38.0% | 50.8% | 74.6% | 1.93 | 0.06 | 0.20 |
| 3 | 0.3% | 0.0% | 1.8% | 2.7% | 73.9% | 0.11 | 0.00 | 0.20 |
| 4 | 0.0% | 0.0% | 1.5% | 7.0% | 59.5% | 0.09 | 0.00 | 0.20 |
| 5 | 17.7% | 19.3% | 33.1% | 55.4% | 75.1% | 1.88 | 0.23 | 0.20 |
| 6 | 5.6% | 0.4% | 27.0% | 49.4% | 75.8% | 1.48 | 0.01 | 0.20 |
| scripted player | 74.2% | 70.7% | 83.7% | 85.7% | 92.3% | 5.55 | 3.91 |  |

- **Longer training helps but is not reliable,** as the plan defined it:
  three seeds reached 10% instead of one, and five were needed.
- **The setup check passed.** All six training logs match the earlier runs
  exactly on every shared value, up to the last update before 983,040
  steps.
- **The noise floor worked.** Real noise, the measured standard deviation of
  the commands, reached 0.2 between 1,712,128 and 1,974,272 steps and stayed
  there. Whether that helped is unknown.
- **One restart.** The first launch was stopped after about 11 minutes and
  300,000 steps, before any scoring, because it would have run into a
  two-hour limit on the job. All jobs then started again from scratch with
  the same seeds. None failed.

### Noticed after the runs

The plan did not set out to test these points. Some use policies saved
between the scored steps. Those played 100 episodes on seeds
70850000-70850099, which are outside every reserved block.

- **On average, the gain came by 2 million steps.** From there to
  3 million, the mean share of second hits went from 13.0% to 11.9%, and of
  first shots in from 23.5% to 21.6%. Single seeds still moved: seed 2
  passed 10% only after 2 million steps, and seed 6 passed there and then
  fell back.
- **The best early run got worse.** Seed 5 landed 50.8% of its first shots
  at 983,040 steps. The next four saved policies and the final one landed
  48.2%, 44.9%, 34.6%, 27.4% and 33.1%.
- **Second hits can jump between nearby policies.** Seed 1 went from 17.2%
  to 29.7% over the last 57,344 steps, which is eight updates. Both
  policies played the same 100 extra episodes, and the 95% interval of the
  change is 6 to 19 points. That was the largest change of the six. The
  others were between -2 and +6 points, none clearly more than chance. One
  final score can therefore be a rough measure of a run.
- **Late updates are very large.** `approx_kl` measures how far one update
  moves the policy. Its mean was about 0.05 over the first 491,520 steps
  and 0.58-0.83 after 2.5 million. The trainer warns above 0.05. The
  learning rate is constant, so the same change in the output counts for
  much more once the noise is small. This may be why scores jump and seed 5
  declined, but it has not been tested.
- **A second hit is not a rally.** It only has to touch the ball. Seed 1
  made one on 36.1% of receiving points and no rally returns at all. Over
  the six seeds, rally returns per episode averaged 0.05 at 983,040 steps
  and 0.05 at the end, and the best seed went from 0.31 to 0.23. Policies
  that first copied the scripted player made 1.57 to 3.50.

### Why two seeds never got going

These checks also came after the runs. They use seeds outside every reserved
block, and their scripts are not in the repository.

**Seeds 3 and 4 almost never swing when they receive.** They wait at the
back edge of the paddle's range (x = -6.4 m) and let the ball bounce off a
paddle that is not moving forward. Count a forward paddle speed of 0.5 m/s
or more at the hit as a swing. In 20 episodes per seed (70800000-70800019),
seed 3 swung at none of its 53 first hits when receiving and seed 4 at 2 of
51. The other four seeds swung at 171 of 173.

On their own serves the two differ. Seed 3 does not swing there either (0 of
38). Seed 4 swings at 11 of 20, and 8 of those swings are at 8 m/s or more.
Two of the 11 landed, both slower than that. Seed 1, the best run on second
hits, swings at the first ball it receives but at only 1 of 28 serves and at
none of 17 second balls.

Without a swing the ball falls short. Over all six seeds, the 477 hits
whose outcome was known:

| Forward paddle speed at the hit | Hits | Landed in | Fell short | Went out |
|---|---|---|---|---|
| Below 0.5 m/s, no swing | 190 | 2% | 92% | 1% |
| 0.5-2 m/s | 23 | 39% | 30% | 0% |
| 2-8 m/s | 226 | 60% | 9% | 21% |
| 8 m/s or more | 38 | 3% | 24% | 66% |

The rest hit the net or were double hits.

**Adding a swing gets many more shots in.** In one test a script moved the
paddle forward as the received ball came close, and the policy still chose
the sideways and height commands. With the best of three swings tried, seed
3 landed 12 of 38 first hits and seed 4 landed 19 of 32, against 2 of 61 and
2 of 53 on their own (16-24 episodes each). The other two swings landed 4 to
10 of 33-36. The four seeds that swing landed 91 of 173. So the missing
swing is a large part of the gap, but how it is made matters too.

**When they receive, their forward command is far outside its limits.** The
environment clips each command to between -1 and 1, where -1 already means
the back edge. PPO's own output has no limit. Its median forward command at
hits when receiving (12 episodes each, seeds 70800000-70800011) was:

| Seed | 491,520 steps | 983,040 steps | 1,966,080 steps | 3,006,464 steps |
|---|---|---|---|---|
| 1 | -2.0 | -0.6 | -0.8 | -0.8 |
| 2 | 2.0 | 0.2 | -0.7 | -0.8 |
| **3** | **-6.5** | **-7.9** | **-5.8** | **-6.0** |
| **4** | **-4.9** | **-4.7** | **-6.4** | **-7.4** |
| 5 | 0.1 | -0.5 | -0.7 | -0.5 |
| 6 | -3.5 | 0.1 | -1.0 | -0.9 |

Away from these hits, every seed does this. In 77-99% of all steps, the
final policy's forward command is more than two standard deviations past a
limit. Seeds 3 and 4 differ in being that far out when they should swing at
a received ball.

**In seed 3, exploration no longer reaches a swing.** From -6, noise of 0.2
cannot bring the command back inside the limits. With the training noise on,
these first hits when receiving were swings (60-110 episodes each, seeds
70900100-70900159 and 70970000-70970049):

| Seed | 491,520 steps | 983,040 steps | 1,966,080 steps | 3,006,464 steps |
|---|---|---|---|---|
| 3 | 8 of 191 | 0 of 259 | 0 of 132 | 0 of 217 |
| 4 | 39 of 178 | 32 of 269 | 12 of 243 | 11 of 257 |

Seed 3 did not swing once from 983,040 steps on, so it could not learn that
a swing pays. Seed 4 is different. It still tried swings, but only 1 of
those 94 shots landed. So the far-out command can explain seed 3, and only
part of seed 4.

**A first trial of a fix helped seed 4 but not seed 3.** Training continued
from the policies at 983,040 steps with an added cost on commands beyond
-1.1 or 1.1, as in the `rl_games` library's "bounds loss" (weight 0.01).
Each new policy played 50 episodes on seeds 70970000-70970049:

| Continued from 983,040 steps | Extra steps | First shots in, receiving |
|---|---|---|
| Seed 4, no cost | 540,672 | 8 of 119 (7%) |
| Seed 4, with the cost, same random seed as the row above | 540,672 | 24 of 129 (19%) |
| Seed 4, with the cost, another random seed | 532,480 | 25 of 130 (19%) |
| Seed 3, with the cost | 1,114,112 | 0 of 141 (0%) |

Seed 3's command at receiving hits came back only to about -1.7, and swings
stayed rare. Once the noise had fallen to 0.2, it swung at 18 of its 166
hits when receiving in training, and none of those landed. It did start to
swing at its own serves. With one cost weight and one run per row, this
shows that the idea can work, not that it does.

**From scratch, the cost may slow the start.** Three short runs were counted
over their first 360,448 training steps. Two with the cost hit the ball 19
and 29 times. One without it, on the same random seed as the first, hit it
57 times. The cost did keep the command near its limits.

### Recommendation

**Update, 2026-12-22.** The small test below is done:
[`paddle_bound_cost.md`](paddle_bound_cost.md). No weight passed. The largest
got seed 3 to land its first shot on at least 20% of received points in all
three runs, but seed 4 in only one of three. So the six seeds from scratch
were not started, and the paddle speed control is next.

- **Do not train this setup for longer.** If it is run again, stop at
  2 million steps. On average the last million added nothing.
- **Next, keep PPO's commands near their limits.** Add the cost as a
  default-off training option. It changes the training only, so the task
  keeps its version.
  - *First, a small test.* Continue seeds 3 and 4 from their policies at
    983,040 steps, without the cost and with several weights, on a few
    training seeds each. Check that they swing and land shots when
    receiving. The policies are not in the repository, but rerunning the
    training recreates them as snapshots. Continuing from a snapshot also
    needs new code: `warm_start` takes only a run's best checkpoint, which
    for seed 3 is a later one, and it resets the optimizer. *The cost and
    the start from a snapshot now exist, and
    [`paddle_bound_cost.md`](paddle_bound_cost.md) has the test. The
    optimizer still starts afresh.*
  - *Then six seeds from scratch* for 1,966,080 steps. Six are too few to
    compare average scores. Count how many swing when they receive, against
    four here, and write that rule down first. Even six of six would be weak
    evidence: with no real effect it would still happen about 9% of the
    time. Rely on the small test for whether the cost works.
  - *Watch for harm.* The cost acts on every seed, so check that the good
    ones do not get worse. It may also slow down finding the ball, as in
    the short runs above, because a far-out command keeps the paddle still
    against the loud starting noise. With seeds 3 and 4 held inside the
    limits at 983,040 steps and their training noise on, they hit about 40%
    of received balls instead of 83-89%.
- **Then the paddle speed control** (M1 in the review). The plan put it
  next. It comes second now because it needs a new task version and the cost
  does not. In the review, the two runs with speed control were the best and
  the worst at 983,040 steps, with 71% and 0% of first shots in when
  receiving. So it may help a lot, but it did not stop a run from getting
  stuck. The speed table above supports it, because hits at 8 m/s or more
  rarely land.
- **Judge a run by first shots in and rally returns as well,** not only by
  second hits.

## Reproduce

The six runs trained for about 1.8 hours each on one CPU thread, 10.9 hours in
all. Scoring took about 12 more minutes per run. Use Python 3.13.18 on Ubuntu
24.04. If you do not have this Python, or if you already have the clone from
another study, first read [`paddle_december_runs.md`](paddle_december_runs.md).
It also says what was checked.

```bash
git clone https://github.com/kuds/courtside-dynamics.git && cd courtside-dynamics
python3.13 -m venv ../study-venv && . ../study-venv/bin/activate
python -m pip install -r constraints/studies-2026-12.txt
git checkout b7ba000
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=$PWD/src

# One job:
python tools/paddle_long_runs.py run ../long-jobs seed-1
# Or all 7 jobs, four at a time:
printf '%s\n' scripted seed-{1..6} |
  xargs -P 4 -I{} python tools/paddle_long_runs.py run ../long-jobs {}

# After the last job, collect the scores and compare them with the published file:
git checkout dfe644a
python tools/paddle_long_runs.py report ../long-jobs --write ../long.json
cmp ../long.json docs/paddle_long_evidence.json && echo equal

# The tables alone, from the published scores:
git checkout dfe644a
python tools/paddle_long_runs.py report --read docs/paddle_long_evidence.json
```

- **Jobs.** There is one job for each seed. `scripted` only scores the scripted
  player. A job directory is used once, so remove it before you repeat a job.
- **Compare with** [`paddle_long_evidence.json`](paddle_long_evidence.json),
  which holds the published scores. An exact repeat gives the same file.
- **The trained policies are not in git.** The owner holds them. Their hashes
  are in [`paddle_december_runs.jsonl`](paddle_december_runs.jsonl).
