# PaddleTennis shot reward and PPO noise floor

Two options that are off by default. `crossing_shaping` pays for getting
the ball over the net, graded by where it lands (finding T2 of
[`repo_review_20261221.md`](repo_review_20261221.md)).
`action_noise_floor` keeps PPO's exploration from dying out (T4). They
follow [`paddle_reach_reward.md`](paddle_reach_reward.md), where PPO
learned to reach the ball but hit most shots out or short.

## The net-crossing reward

`PaddleTennisEnv` pays side A once per shot, on the step the ball lands:

| Where A's shot ends | Pay |
|---|---|
| Lands in on side B | `crossing_shaping` |
| Crosses the net and lands out | `crossing_shaping * max(0, 1 - d / crossing_shaping_radius)` |
| Hits the net, falls short or never lands | 0 |

`d` is the horizontal distance from the landing to the court's lines, in
metres, measured to the corner when the ball is both long and wide.

- **It is never refunded,** unlike the contact reward, which is taken back
  unless the shot lands in. A shot that goes out therefore still says how
  far out it was.
- **The default radius is 12 m** because that is the size of the misses.
  Two of the three tuned policies trained with the new reach reward got
  shots over the net: 18 and 28 of 59 each, nearly all when receiving. The
  ones that went out landed a median of 5.2 m and 10.3 m past the lines
  (12 episodes each, seeds 70700000-70700011). A small radius would pay
  most of those shots nothing.
- **Under the old `volley_rule = "legal"`, a shot that side B volleys
  counts as in,** even if it was going out. `return_reward` works the same
  way. Under the default rule a volley ends the point and pays nothing.
- **Evaluation never uses it.** The recipe turns it off there, so
  evaluation is still `paddle-npoint@v4`.
- **The step info gains `rew_crossing`** when the option is on. The reward
  is still the sum of its `rew_` terms.

```toml
[env]
crossing_shaping = 0.5
```

## The noise floor

`action_noise_floor` is a training option for PPO and other on-policy
algorithms. After every update it measures the standard deviation of each
action on 512 states from the last rollout. If an action's median is below
the floor, that action's noise is scaled up to it. Everything else is left
alone. It logs the smallest of the three as `train/action_std`, and `0`
only logs.

```toml
[train.algo.ppo]
action_noise_floor = 0.2
```

**It does not use the `std` that SB3 logs.** With the recipe's
state-dependent exploration, that number is the average weight of the
noise, not its size. The real noise adds those weights up over the last
hidden layer, so it is several times larger, and the two can move in
opposite directions.

## Can the crossing reward be farmed?

Five scripted players show what it pays, over 60 continuous episodes each
(seeds 70200000-70200059, contact reward 0.25, approach reach reward 0.25,
`crossing_shaping` 0.5):

| Player | Legal hits per episode | Crossing pay per episode | Total reward without it | Total reward with it |
|---|---|---|---|---|
| Stands still at home | 0.00 | 0.00 | -4.16 | -4.16 |
| Parks near the landing spot | 0.02 | 0.00 | -2.36 | -2.36 |
| Shadows the ball 0.6 m to the side | 0.15 | 0.04 | -1.74 | -1.70 |
| Hits hard, mostly out | 4.98 | 1.83 | -1.00 | 0.84 |
| Scripted player | 6.37 | 2.80 | 13.08 | 15.88 |

- **The order of the players does not change.**
- **Hitting out becomes slightly profitable.** Side A also earns 1 when
  side B returns A's serve, and the reach pay is kept. With the crossing
  pay, a shot that goes out ends up about 0.73 ahead on A's serve and 0.35
  behind on B's. Without it, that pair of points loses about 0.4.
- **Landing shots still pays far more,** 15.88 against 0.84 per episode. A
  policy could settle for hitting out all the same. The comparison below
  would show that as many shots over the net and few in.

## Comparison plan

Written and committed before the first run.

**Question.** With everything else equal, does either option get more of
PPO's shots in?

- **Arms.** Two changes, each on or off: `crossing_shaping` 0.5, and
  quieter noise. *Quiet* starts from `log_std_init` -3 instead of -1 and
  sets `action_noise_floor` 0.2. That lowers the real starting noise from
  about 3.0 to 0.4 per action, on actions limited to ±1. The other arms
  only log the real noise.
- **Why the floor is tested this way.** With the loud start, real noise was
  still 0.75 or more after 983,040 steps, so a floor of 0.2 would do
  nothing. The comparison therefore cannot separate the floor from the
  lower start.
- **Everything else** is the tuned PPO setup with the approach reach reward
  from [`paddle_reach_reward.md`](paddle_reach_reward.md).
- **Jobs.** Twelve runs from scratch, 983,040 steps each: four arms and
  three new training seeds (15004000, 15005000 and 15006000).
- **Scoring.** The final model of each run plays 100 continuous episodes
  with shaping off, on seeds 65000000-65000099, reserved for this
  comparison, with alternating first servers. The policy at 491,520 steps
  is scored too, as a description only.
- **Primary measure.** First shots in: the share of all points, serving and
  receiving, on which A's first shot lands in. The scripted player's share
  is the practical ceiling.
- **Rule, per arm against the control.** Supported if it is higher on all
  three seeds and the mean gain is at least 10 percentage points. The
  crossing arm is the main question.
- **Also reported.** First shots in, serving and receiving separately, so
  that a gain in only one role shows. Points with a hit, first shots that
  crossed, A's returns, rally returns, the real noise and when it reached
  the floor.
- **No changes on the way.** No job is extended, dropped or replaced
  because of its score. A job that crashes is rerun with the same seed, and
  the rerun is noted here.
- **Limits.** Three seeds, PPO only, one budget, one value of each option.
  It does not test SAC. Training seeds differ a lot and the pilot's gain
  was close to the bar, so *not supported* would not show that an option
  has no effect.

**What was already known.** One pilot seed per arm (training seed 70900000,
30 episodes on seeds 70710000-70710029) shaped this plan. Its *quiet* run
had no floor:

| Pilot run | A hit the ball | First shot crossed | First shot in | Real noise at the end |
|---|---|---|---|---|
| control | 84.0% | 3.2% | 0.5% | 0.85 |
| crossing | 80.8% | 20.9% | 12.4% | 0.88 |
| quiet, no floor | 77.8% | 71.3% | 1.8% | 0.13 |
| both | 65.2% | 41.0% | 5.1% | 0.20 |

- With the floor, the real noise reached 0.2 at 712,704 steps and stayed
  there.
- The crossing run's gain was all on receiving: 23.9% of first shots in,
  against 1.1% when serving.
- The pilot's control seed was a poor one. The reach comparison had already
  run the same setup on three other seeds. They had 8.8%, 6.1% and 0.2% of
  first shots in, and 29.1%, 41.2% and 0.2% over the net.

`tools/paddle_shot_comparison.py` runs, scores and reports the jobs.
