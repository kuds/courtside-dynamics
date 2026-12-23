# PaddleTennis: PPO without the labels "serve" and "return"

Kind: **Plan**, 2026-12-23, committed before the first run. The results will
be added here.

PPO lands far fewer of the balls that the opponent returns than of its
serves. In the [control test](paddle_control_test.md#results) two thirds of
the finished points of the learned runs ended on a returned ball. Does PPO
do better if it cannot tell the two apart?

## Why the labels are suspected

**The balls are much alike.** Over six trained policies, the ball bounces a
median 4.4 m from the net after a serve and 4.7 m after a return, at 8.3
and 8.8 m/s. The main difference is width. One return in ten lands more than
2.4 m from the middle, and one serve in ten more than 0.6 m.

**The observation labels them.** Ten of its 48 values say in which phase the
rally is, who served, whether the serve or the return has crossed the net,
how long the rally is and whether the opponent just touched the ball. Until
the bounce they differ between a serve and a return.

**Some policies follow the label.** Trained policies played 30 episodes
twice on the same scratch seeds. The second time, a returned ball carried
the flags of a serve. The ball and the rules were the same. Each cell is the
share of balls on which the policy's shot landed in.

| Policy | Served balls | Returned balls | Returned balls, labelled as serves |
|---|---|---|---|
| Control test, limit, seed 1 | 87% of 61 | **0% of 103** | **39% of 115** |
| Control test, limit, seed 2 | 69% of 51 | 50% of 113 | 52% of 111 |
| Control test, limit, seed 4 | 83% of 48 | 47% of 116 | 49% of 115 |
| [Limit runs](paddle_limit_runs.md), `constant` 1, 2M steps | 73% of 52 | 36% of 118 | 60% of 121 |
| `constant` 1, 3M steps | 58% of 60 | 31% of 102 | 18% of 112 |
| `constant` 2, 3M steps | 46% of 72 | **0% of 89** | **20% of 99** |

Two policies never land a returned ball and start to when only the label
changes. Two do about the same, one does better and one worse. So the label
explains part of the gap in some runs. This test cannot say what training
without the labels does, because a trained policy has built its positioning
around them. The scripted player does not use these flags.

The test ran on seeds 77500000-77500029 with scratch scripts, on the trial of
the task at `eb0d433`.

## Plan

- **View.** `PlainViewEnv` in
  `src/courtside_dynamics/envs/_paddle_plain_view.py` sets the ten values to
  0 for the policy. Three flags stay: whether the ball is the policy's to
  return, whether it is on its side, and how often it has bounced. The
  scripted player uses only these three besides the physics. The game, the
  rules, the reward and the opponent do not change.
- **Arms.** `plain` trains on this view. `flags` is the `constant` arm of the
  [limit runs](paddle_limit_runs.md), which is not trained again. Its runs
  saved a policy at the step compared here.
- **Setup.** That of `constant`: the same six training seeds, tuned PPO from
  scratch, the same reward and noise floor. Only the view differs. That makes
  six runs.
- **Budget.** 1,966,080 steps, because there is no time for 3 million tonight.
  The first two `constant` runs reached the noise floor before that step.
- **Scoring.** The policies saved at 983,040 and 1,966,080 steps, just before
  that step's update, as in the other arm. Each plays the 100 episodes that
  the `constant` policies played, on seeds 83000000-83000099, with shaping
  and noise off. The verdict uses only the later policy.
- **Rule.** An arm is *better* if it makes more rally returns per episode than
  the other in at least five of the six pairs of runs with the same seed. A
  tie counts for neither. Otherwise there is no clear difference.
- **What it decides.** If `plain` is better, the next runs use it, and it is
  proposed as the observation of the task. Otherwise the observation stays.
- **Failed jobs.** A job that crashes or is interrupted starts again from
  scratch with the same seed, and the rerun is noted here. No run is replaced
  because of its score. No verdict is given before all six are scored.

**How far to trust it.** Without any real difference, the rule still names
`plain` 11% of the time, and `flags` as often. Six pairs find only a large
effect. The scores of `constant` seeds 1 and 2 were known when this was
written. The other four pairs were not.

**Also reported, without a rule:** A's returns per episode, second hits, the
real noise, and the share of first shots that land in for served and for
returned balls. The first ball that the policy meets after its own serve is
always a returned one, so the scores already have both.

**What this cannot show.** If `plain` helps, it does not say which of the ten
values was in the way. The rally count is a candidate of its own, because it
is not scaled and grows with the rally.

`tools/paddle_plain_view.py` runs, scores and reports the jobs.
