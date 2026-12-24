# PaddleTennis shot reward and PPO noise floor

Two options that are off by default. `crossing_shaping` pays for getting
the ball over the net, graded by where it lands (finding T2 of
[`repo_review_20261221.md`](repo_review_20261221.md)).
`action_noise_floor` keeps PPO's exploration from dying out (T4). They
follow [`paddle_reach_reward.md`](paddle_reach_reward.md), where PPO
learned to reach the ball but hit most shots out or short.

**In a three-seed comparison neither the crossing reward nor quieter noise
(a lower start plus the floor) got more shots in, alone or together**
([results](#results)). Runs with the same settings differed so much that
even a large gain could have been missed. Both options stay off. The floor
has not been tested by itself.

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

`tools/paddle_shot_comparison.py` ran, scored and reported the jobs.
[Reproduce](#reproduce) names the commits that have it.

## Results

Run on 2026-12-22 at commit `7b028c9`. All twelve jobs finished on the first
attempt. Each trained policy played 100 episodes, about 430-690 points.

**No arm passes the rule.** The best run of all was a baseline with neither
option.

| Arm against the control | Gain in first shots in, seeds 1 / 2 / 3 | Mean | Rule |
|---|---|---|---|
| crossing | -1.2 / -43.7 / +14.2 points | -10.2 | Not supported |
| quiet, with floor | +1.5 / -24.3 / -5.5 points | -9.4 | Not supported |
| both | +4.7 / -45.1 / -6.1 points | -15.5 | Not supported |

Final models:

| Arm, seed | A hit the ball | First shot crossed | First shot in | In, receiving | In, serving | A's returns | Rally returns | Real noise |
|---|---|---|---|---|---|---|---|---|
| control 1 | 83.7% | 1.8% | 1.2% | 2.0% | 0.3% | 0.07 | 0.00 | 0.87 |
| control 2 | 87.7% | 77.4% | 47.0% | 51.2% | 42.9% | 2.27 | 0.25 | 0.92 |
| control 3 | 74.2% | 44.4% | 7.4% | 11.8% | 3.0% | 0.45 | 0.00 | 0.92 |
| crossing 1 | 70.8% | 0.3% | 0.0% | 0.0% | 0.0% | 0.00 | 0.00 | 0.77 |
| crossing 2 | 79.3% | 31.8% | 3.3% | 6.6% | 0.0% | 0.20 | 0.00 | 0.88 |
| crossing 3 | 82.0% | 33.9% | 21.6% | 42.1% | 0.7% | 1.20 | 0.00 | 0.92 |
| quiet 1 | 68.3% | 20.6% | 2.7% | 0.6% | 4.7% | 0.17 | 0.00 | 0.20 |
| quiet 2 | 72.2% | 36.2% | 22.7% | 27.5% | 17.9% | 1.29 | 0.01 | 0.20 |
| quiet 3 | 47.8% | 41.5% | 1.9% | 3.9% | 0.0% | 0.12 | 0.00 | 0.20 |
| both 1 | 78.0% | 20.7% | 5.9% | 12.0% | 0.0% | 0.38 | 0.00 | 0.20 |
| both 2 | 75.5% | 66.0% | 1.9% | 0.7% | 3.0% | 0.11 | 0.00 | 0.20 |
| both 3 | 37.5% | 14.3% | 1.3% | 2.6% | 0.0% | 0.09 | 0.00 | 0.20 |
| scripted player | 91.0% | 86.5% | 85.7% | 89.1% | 82.3% | 5.36 | 3.45 |  |

### What this means

- **Most of the difference is between training seeds.** The reach
  comparison ran the control's settings on three other seeds. Over the six
  runs, first shots in were 0.2%, 1.2%, 6.1%, 7.4%, 8.8% and 47.0%. The
  negative means above come mostly from the one very good control run, so
  they do not show that the options do harm.
- **This plan was too small to rule much out.** Drawing pairs of runs at
  random from those six, a true gain of 10 points would pass the rule
  about 46% of the time, and one of 20-30 points about 64%. At this spread
  a dependable test of 10 points needs about 50 seeds per arm.
- **The floor works as designed.** All six quiet runs reached 0.2 between
  696,320 and 737,280 steps and stayed there. This does not show whether
  holding the noise there helps.
- **The approach reach reward held up on new seeds.** The three control
  runs hit 88-93% of side B's serves, against 82-89% before.

The next points were noticed after the runs. The plan did not set out to
test them, and they rest on three seeds.

- **One from-scratch run makes second hits.** Control seed 2 hit the ball
  at least twice on 32.7% of receiving points and 22.8% of serving points
  (k=2 in the review). The bar is 5%, and the best from-scratch run in the
  review had 13% when receiving. Quiet seed 2 had 7.4% and 4.3%. The other
  ten runs had 2.5% or less. Only one of the six runs with the control's
  settings did this well.
- **That run also rallies a little,** with 0.25 rally returns per episode.
  The best earlier PPO policy trained without a teacher made 0.01. Policies
  that first copied the scripted player made 1.57 to 3.50, and the scripted
  player makes 3.45 here.
- **The crossing reward did not get more shots over the net.** With loud
  noise, fewer first shots crossed with the pay than without it on all
  three seeds. With quiet noise the change was 0.0, +29.9 and -27.2 points.
  On seed 1 with loud noise, a likely reason is that a policy earns nothing
  from the pay until a shot crosses. That does not explain the other runs,
  which already got 4-35% over halfway through.
- **Serves did worst with the crossing reward.** No run with it got more
  than about 3% of first shots in on its own serve, where hitting out is
  slightly profitable. Without it, the six runs had 0-43%.
- **It is not clear that any run settled for hitting out.** *Both* seed 2
  looks like it, with 66.0% over and 1.9% in. But *quiet* seed 3 had 41.5%
  over and 1.9% in with no crossing pay.
- **Quieter noise was slower to find the ball.** Halfway through, each
  quiet run hit the ball on fewer points than the loud run with the same
  seed and reward, in all six pairs: 3-49% against 26-78%. The average gap
  shrank from 41 to 16 points by the end, but on seed 3 it was still 26 and
  44 points.
- **Most runs were still improving.** Training reward was higher in the
  last quarter than in the quarter before in all twelve. But *control* seed
  3, *quiet* seed 1 and *crossing* seed 2 were level over the last 200,000
  steps, and *both* seed 2 nearly so. Falling noise may explain some of the
  rise in the loud runs.

### Recommendation

**Update, 2026-12-22.** The longer run is done:
[`paddle_long_runs.md`](paddle_long_runs.md). Three of six seeds made second
hits on at least 10% of receiving points, which is not reliable. Two never
learned to swing when they receive. A cost on commands beyond their limits
was tried on those two and did not pass its test
([`paddle_bound_cost.md`](paddle_bound_cost.md)). The speed control is next.

- **Keep both options off by default, and keep the loud start**
  (`log_std_init` -1) for from-scratch runs, because the quiet runs were
  slower to find the ball.
- **Next, train the control setup for 3 million steps on at least three
  seeds,** and measure second hits and first shots in. The question is
  whether the slow seeds catch up with control seed 2.
- **Set `action_noise_floor = 0.2` for that longer run.** It would change
  nothing for about the first 1.7 million steps. Without it, noise falling
  at the present rate would be down to about 0.02 by 3 million, and a slow
  seed would have little left to explore with.
- **Then try the paddle speed control** (M1 in the review), which has not
  been run with the crossing pay. It comes second because it changes the
  actions and so needs a new task version. Longer training does not.
- **To compare options, start every arm from the same trained policy.**
  From scratch, the spread between seeds hides all but very large effects.

## Reproduce

The 12 runs trained for about 0.3 hours each on one CPU thread, 3.9 hours in
all. Scoring took about 5 more minutes per run. Use Python 3.13.18 on Ubuntu
24.04. If you do not have this Python, or if you already have the clone from
another study, first read [`paddle_december_runs.md`](paddle_december_runs.md).
It also says what was checked.

```bash
git clone https://github.com/kuds/courtside-dynamics.git && cd courtside-dynamics
python3.13 -m venv ../study-venv && . ../study-venv/bin/activate
python -m pip install -r constraints/studies-2026-12.txt
git checkout 7b028c9
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=$PWD/src

# One job:
python tools/paddle_shot_comparison.py run ../shot-jobs crossing-1
# Or all 13 jobs, four at a time:
printf '%s\n' scripted {control,crossing,quiet,both}-{1,2,3} |
  xargs -P 4 -I{} python tools/paddle_shot_comparison.py run ../shot-jobs {}

# After the last job, collect the scores and compare them with the published file:
git checkout dfe644a
python tools/paddle_shot_comparison.py report ../shot-jobs --write ../shot.json
cmp ../shot.json docs/paddle_shot_evidence.json && echo equal

# The tables alone, from the published scores:
git checkout dfe644a
python tools/paddle_shot_comparison.py report --read docs/paddle_shot_evidence.json
```

- **Jobs.** The names are arm and seed. `scripted` only scores the scripted
  player. A job directory is used once, so remove it before you repeat a job.
- **Compare with** [`paddle_shot_evidence.json`](paddle_shot_evidence.json),
  which holds the published scores. An exact repeat gives the same file. The
  printed tables also have the policies saved at 491,520 steps.
- **The trained policies are not in git.** The owner holds them. Their hashes
  are in [`paddle_december_runs.jsonl`](paddle_december_runs.jsonl).
