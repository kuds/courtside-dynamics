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
