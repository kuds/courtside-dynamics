# PaddleTennis: 3 million PPO steps on six seeds

Does PPO learn to rally from scratch if it trains for longer? This follows
the recommendation in
[`paddle_shot_reward.md`](paddle_shot_reward.md#recommendation). Six runs
of the same setup stopped at 983,040 steps. One made second hits on 32.7%
of the points it received, one on 6.4%, and the other four on almost none.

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

`tools/paddle_long_runs.py` runs, scores and reports the jobs.
