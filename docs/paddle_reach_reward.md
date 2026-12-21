# PaddleTennis reach reward: bounce spot or approach

`PaddleTennisEnv` has two ways to pay `reach_shaping`, chosen by
`reach_mode`. This page describes the new one and holds the plan and
results of a comparison between them. It follows finding T1 of
[`repo_review_20261221.md`](repo_review_20261221.md).

| | `reach_mode="bounce"` (default) | `reach_mode="approach"` |
|---|---|---|
| When it pays | Once, at side A's live first bounce | Every step from that bounce until A's legal hit or the end of the point |
| What it measures | Horizontal distance from the paddle to the bounce spot | 3D distance between the ball's and the paddle head's centres |
| Amount | `reach_shaping * max(0, 1 - d / reach_shaping_radius)` | The same formula, paying only the increase over the closest approach so far |
| At a legal hit | Keeps what it paid | Pays the rest, so the ball totals exactly `reach_shaping` |
| Without a legal hit | Refunded in full | Keeps what it paid, always less than a hit |

The default is unchanged. The env records `reach_mode` only when it
differs from the default, so existing runs, stream digests and the
`paddle-npoint@v4` fingerprint stay the same. Evaluation turns reach
shaping off in both modes. To train with the new mode, use a run file:

```toml
[env]
reach_mode = "approach"
```

## Can it be farmed?

Keeping pay after a miss means that standing near the ball earns
something. Five scripted players show how much, over 60 continuous
episodes each (seeds 70200000-70200059, contact and reach shaping 0.25):

| Player | Legal hits per episode | Reach pay per episode, bounce | Reach pay per episode, approach | Total reward, bounce | Total reward, approach |
|---|---|---|---|---|---|
| Stands still at home | 0.00 | 0.00 | 0.14 | -4.30 | -4.16 |
| Parks near the landing spot | 0.02 | 0.00 | 0.83 | -3.18 | -2.36 |
| Shadows the ball 0.6 m to the side | 0.15 | 0.03 | 1.27 | -2.99 | -1.74 |
| Hits hard, mostly out | 4.98 | 0.88 | 1.26 | -1.38 | -1.00 |
| Scripted player | 6.37 | 1.12 | 1.61 | 12.59 | 13.08 |

- **The order of the players does not change.** Playing still pays far
  more than anything else.
- **It cannot be collected without limit.** One incoming ball pays at most
  0.25. Another ball needs either a new point, which costs 1, or a full
  exchange, which earns 2.
- **Shadowing is the behaviour to watch.** It keeps about 80% of the full
  pay per ball. A policy could settle there if hitting were hard to find.
  The comparison below would show that as low receiving k=1.

## Comparison plan

Written and committed before the first run.

**Question.** With everything else equal, does `approach` get PPO to the
ball on incoming serves more often than `bounce`?

- **Jobs.** Twelve PPO runs from scratch, 983,040 steps each: two reward
  modes, three training seeds (15001000, 15002000 and 15003000) and two
  sets of PPO settings. Both modes at one seed start from the same network.
- **PPO settings.** `tuned` is the review's: no KL stop, gamma 0.995,
  batch 1,024, 256×256 layers, orthogonal initialisation and
  `log_std_init` -1. `recipe` is the shipped PaddleTennis PPO profile.
  Everything else is the shipped recipe, contact shaping included.
- **Scoring.** The final model of each run, not the best one, plays 100
  continuous episodes with shaping off. All use seeds
  64000000-64000099, reserved for this comparison, with alternating first
  servers. The policy saved at 491,520 steps is scored too, as a
  description only.
- **Primary measure.** Receiving k=1: the share of side B's serves on which
  A makes at least one legal hit, partial points included.
- **Rule, per set of settings.** `approach` is supported if it is higher on
  all three seeds and the mean gain is at least 20 percentage points.
  `tuned` is the main comparison. `recipe` shows whether the shipped
  profile benefits as well.
- **Also reported.** First receiving shot over the net and in, receiving
  k=2, serving k=1, A's returns and rally returns. The first-shot numbers
  are shares of all receiving points, not of the points with a hit.
- **No changes on the way.** No job is extended, dropped or replaced
  because of its score. A job that crashes is rerun with the same seed, and
  the rerun is noted here.
- **Limits.** Three seeds, PPO only, one budget. The two modes differ in
  height, dense pay and refund together, so this cannot say which one
  matters. It does not test SAC. The closest approach so far is not in the
  observation, so a policy cannot fully predict this pay. The current
  escrow is also hidden from it.

`tools/paddle_reach_comparison.py` runs, scores and reports the jobs.

## Results

Not run yet.
