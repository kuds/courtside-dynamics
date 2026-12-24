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

`tools/paddle_reach_comparison.py` ran, scored and reported the jobs.
[Reproduce](#reproduce) names the commits that have it.

## Results

Run on 2026-12-21 and 2026-12-22 at commit `08f9f3c`. All twelve jobs
finished on the first attempt. Each trained policy played 100 episodes,
about 300-370 points in each role. The scripted player's rallies last
longer, so it played about 100.

**With the tuned PPO settings, the new reward passes the rule. With the
shipped settings it does not.** The gain is in reaching the ball, not yet
in playing it. The reward stays off by default.

| PPO settings | Gain in receiving k=1, seeds 1 / 2 / 3 | Mean | Rule |
|---|---|---|---|
| tuned | +57.5 / +26.5 / +89.0 points | +57.7 | Supported |
| recipe | -24.0 / +21.9 / +39.5 points | +12.5 | Not supported |

Each gain's 95% interval, which covers the evaluation episodes only,
excludes zero. The spread between training seeds is much larger than those
intervals.

Final models, tuned settings:

| Reward, seed, steps | Receiving k=1 | First shot crossed | First shot in | Receiving k=2 | Serving k=1 | Serving, first shot crossed | A's returns | Rally returns |
|---|---|---|---|---|---|---|---|---|
| bounce 1, 983,040 | 24.5% | 16.9% | 0.0% | 0.0% | 0.0% | 0.0% | 0.00 | 0.00 |
| bounce 2, 983,040 | 59.9% | 51.3% | 0.0% | 0.0% | 29.7% | 23.0% | 0.00 | 0.00 |
| bounce 3, 983,040 | 0.3% | 0.3% | 0.0% | 0.0% | 0.6% | 0.0% | 0.00 | 0.00 |
| approach 1, 983,040 | 81.9% | 57.2% | 17.1% | 6.4% | 78.5% | 1.3% | 0.53 | 0.00 |
| approach 2, 983,040 | 86.4% | 76.9% | 7.8% | 0.3% | 54.2% | 6.0% | 0.36 | 0.00 |
| approach 3, 983,040 | 89.3% | 0.3% | 0.3% | 0.0% | 74.9% | 0.0% | 0.01 | 0.00 |
| scripted player | 97.1% | 93.1% | 92.2% | 83.3% | 89.4% | 80.8% | 5.51 | 3.75 |

Final models, recipe settings:

| Reward, seed, steps | Receiving k=1 | First shot crossed | First shot in | Receiving k=2 | Serving k=1 | Serving, first shot crossed | A's returns | Rally returns |
|---|---|---|---|---|---|---|---|---|
| bounce 1, 983,040 | 24.3% | 0.0% | 0.0% | 0.0% | 12.5% | 0.0% | 0.00 | 0.00 |
| bounce 2, 983,040 | 13.7% | 9.1% | 1.7% | 0.6% | 6.6% | 5.5% | 0.06 | 0.00 |
| bounce 3, 983,040 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.00 | 0.00 |
| approach 1, 983,040 | 0.3% | 0.0% | 0.0% | 0.0% | 16.4% | 0.0% | 0.00 | 0.00 |
| approach 2, 983,040 | 35.6% | 30.2% | 1.2% | 0.0% | 32.6% | 23.0% | 0.08 | 0.00 |
| approach 3, 983,040 | 39.5% | 24.8% | 10.9% | 0.3% | 28.7% | 20.6% | 0.52 | 0.00 |
| scripted player | 97.1% | 93.1% | 92.2% | 83.3% | 89.4% | 80.8% | 5.51 | 3.75 |

### What this means

- **The reward and the PPO settings work together.** Mean receiving k=1 is
  13% with neither change, 25% with the reward alone, 28% with the settings
  alone and 86% with both. The plan did not set out to compare the two sets
  of settings. They differ in six ways, so this does not show which one
  matters.
- **More contact did not always mean more shots over the net.** Counting
  both roles, first shots that crossed rose from 8% to 29% of points on
  tuned seed 1 and from 37% to 41% on seed 2. On seed 3 they stayed near
  zero: that policy touched 89% of serves and got one over in 318 points.
  On A's own serves, the tuned runs with the new reward hit 54-78% but
  crossed on 0-6%.
- **Shots that cross mostly go out.** On tuned seeds 1 and 2, 57% and 77%
  of receiving points had a first shot over the net, and 17% and 8% had one
  in. No run made a rally return.
- **The tuned settings are not a finished profile.** All six tuned runs
  ended with the trainer's warnings for large updates (KL about 0.11,
  clip fraction 0.54-0.60). The shipped settings have the opposite problem:
  their KL limit ends most updates within the first of ten epochs. The
  review removed only that limit, on one seed with the current reward, and
  it did not help.
- **Correction, 2026-12-22: the tuned runs did not run out of exploration.**
  This page first said they had, because the logged `train/std` fell from
  0.36 to about 0.07. That number is not the size of the action noise. In
  the three tuned runs with the new reward, the real noise was 2.2-2.7
  halfway and 0.75-1.25 at the end, on actions limited to ±1. They had
  plenty of noise left. Starting with less did not help either:
  [`paddle_shot_reward.md`](paddle_shot_reward.md).
- **The current reward can also work, but not reliably.** With the tuned
  settings it reached 60% on one seed, and 24% and 0% on the others.

**A check made after the results.** Each final model played 16 more
episodes (seeds 70500000-70500015) to see how close it came to the serves
it missed. These distances are not in the evidence file.

| Recipe settings, new reward | Median closest distance on missed serves |
|---|---|
| Seed 1 | 1.40 m |
| Seed 2 | 0.52 m |
| Seed 3 | 0.43 m |
| For comparison: recipe settings, current reward, seed 1 | 0.46 m |
| For comparison: standing still | 3.37 m |

Seed 1 had only partly learned to close in when its budget ended. Seeds 2
and 3 come as close as the shadowing player above, which keeps most of the
reach pay. A run with the current reward misses by as little, so this may
be plain inaccuracy. Shadowing is not ruled out.

### Recommendation

- **Keep `reach_mode="bounce"` as the default.** PaddleTennis trains with
  SAC by default, and this comparison did not test SAC.
- **For PPO, use the new reward together with the tuned settings.** The
  short example at the top of this page trains SAC, or PPO with the shipped
  settings. This run file, with `algo="PPO"`, gives the tuned setup:

```toml
[train.algo.ppo.model_kwargs]
target_kl = "none"  # leaving it out keeps the recipe's 0.02
gamma = 0.995
batch_size = 1024

[train.algo.ppo.model_kwargs.policy_kwargs]
log_std_init = -1.0
ortho_init = true
net_arch = [256, 256]

[env]
reach_mode = "approach"
```

- **Next, work on the shot.** Pay for crossing the net, graded by where
  the ball lands (T2 in the review), was tried next and did not get more
  shots in over three seeds ([`paddle_shot_reward.md`](paddle_shot_reward.md)).
  Longer training of this setup with the noise floor on was tried after that
  and was not reliable. What comes next is in
  [`paddle_long_runs.md`](paddle_long_runs.md#recommendation).
- **Still open:** which of the reward's three changes matters.

## Reproduce

The 12 runs trained for 0.2 to 0.3 hours each on one CPU thread, 3.1 hours in
all. Scoring took about 5 more minutes per run. Use Python 3.13.18 on Ubuntu
24.04. If you do not have this Python, or if you already have the clone from
another study, first read [`paddle_december_runs.md`](paddle_december_runs.md).
It also says what was checked.

```bash
git clone https://github.com/kuds/courtside-dynamics.git && cd courtside-dynamics
python3.13 -m venv ../study-venv && . ../study-venv/bin/activate
python -m pip install -r constraints/studies-2026-12.txt
git checkout 08f9f3c
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=$PWD/src

# One job:
python tools/paddle_reach_comparison.py run ../reach-jobs tuned-approach-1
# Or all 13 jobs, four at a time:
printf '%s\n' scripted {tuned,recipe}-{bounce,approach}-{1,2,3} |
  xargs -P 4 -I{} python tools/paddle_reach_comparison.py run ../reach-jobs {}

# After the last job, collect the scores and compare them with the published file:
git checkout dfe644a
python tools/paddle_reach_comparison.py report ../reach-jobs --write ../reach.json
cmp ../reach.json docs/paddle_reach_evidence.json && echo equal

# The tables alone, from the published scores:
git checkout dfe644a
python tools/paddle_reach_comparison.py report --read docs/paddle_reach_evidence.json
```

- **Jobs.** The names are PPO settings, reward and seed. `scripted` only scores
  the scripted player. A job directory is used once, so remove it before you
  repeat a job.
- **Compare with** [`paddle_reach_evidence.json`](paddle_reach_evidence.json),
  which holds the published scores. An exact repeat gives the same file. The
  printed tables also have the policies saved at 491,520 steps.
- **The trained policies are not in git.** The owner holds them. Their hashes
  are in [`paddle_december_runs.jsonl`](paddle_december_runs.jsonl).
