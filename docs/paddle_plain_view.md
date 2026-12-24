# PaddleTennis: PPO without the labels "serve" and "return"

Kind: **Measured**, 2026-12-23. The plan was committed before the first run.

**No clear difference, so the observation stays as it is.** Without the
labels, PPO landed more returned balls in four of six pairs of runs, and the
rule needs five. In the other two pairs it landed no shot at all. The
[results](#results) are below the plan.

PPO lands far fewer of the balls that the opponent returns than of its
serves. In the [control test](paddle_control_test.md#results) two thirds of
the finished points of the learned runs ended on a returned ball. The
observation labels the two kinds of ball. Does PPO do better without these
labels?

## Why the labels are suspected

**The balls travel much alike.** Over the six policies in the table below,
the ball bounces a median 4.4 m from the net after a serve and 4.7 m after a
return, at 10.2 and 10.5 m/s. Two things differ. Returns are wider: one in
ten lands more than 2.4 m from the middle, against 0.6 m for serves. And
returns spin before the bounce, at about 17-60 rad/s. Serves do not.

**The observation labels them.** Ten of its 48 values say in which phase the
rally is, who served, whether the serve or the return has crossed the net,
how long the rally is and whether the opponent just touched the ball. Until
the bounce the phase and crossing flags differ between a serve and a return.
The rally count still differs after it, and so does who served, in points
that the policy served.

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
around them.

Changing only who served and the rally count was tried on the two policies
at 3M steps. It gave 12% of 101 for `constant` 1 and 18% of 97 for
`constant` 2, much like all the flags together.

Only balls that bounced in are counted, without those cut off by the end of
an episode. A ball that the policy touched before the bounce, which is a
fault, is missing. That happened mainly to seed 2 with serve labels, where
counting them would give about 48%. The test ran on seeds
77500000-77500029 with scratch scripts, on the trial of the task at
`eb0d433`.

## Plan

- **View.** `PlainViewEnv`, in
  `src/courtside_dynamics/envs/_paddle_plain_view.py` at the same commits as
  the tool, sets the ten values to 0 for the policy.
  Among the values that stay are the three that the rules
  need: whether the ball is the policy's to return, whether it is on its
  side, and how often it has bounced. The scripted player uses only these
  three besides the physics. The time left and the contacts of the policy's
  paddle, the court and the net stay too. The game, the rules, the reward and
  the opponent do not change.
- **Arms.** `plain` trains on this view. `flags` is the `constant` arm of the
  [limit runs](paddle_limit_runs.md), which is not trained again. Two of its
  six runs are finished, two are training and two have not started. Each
  saves a policy at the step compared here.
- **Setup.** That of `constant`: the same six training seeds, tuned PPO from
  scratch, the same reward, and a floor of 0.2 under the spread of PPO's
  exploration noise. Only the view differs. That makes six new runs.
- **Budget.** 3,006,464 steps, as in `constant`.
- **Scoring.** The policies saved at 983,040 and 1,966,080 steps, just before
  that step's update, and the final one, as in the other arm. Each plays the
  100 episodes that the `constant` policies played, on seeds
  83000000-83000099, with only the task's own reward and without noise.
- **Step of the verdict.** 1,966,080. The first two `constant` runs reached
  the noise floor before that step. The final policies are reported without
  a rule.
- **Measure.** Returned balls landed per episode: the shots that the policy
  lands on a ball that the opponent returned, so not on its serve.
- **Rule.** An arm is *better* if it has more of them than the other in at
  least five of the six pairs of runs with the same seed. A tie counts for
  neither. Otherwise there is no clear difference.
- **What it decides.** If `plain` is better, the next runs use it, and it is
  proposed as the observation of the task. Otherwise the observation stays.
- **Failed jobs.** A job that crashes or is interrupted starts again from
  scratch with the same seed, and the rerun is noted here. No run is replaced
  because of its score. No verdict is given before all six runs of both arms
  are scored.

**How far to trust it.** With six open pairs and no real difference, the rule
would name each arm at most 11% of the time. But the scores of `constant` 1
and 2 were known when this was written: 1.40 and 0.00. `flags` cannot win the
second pair. Chance therefore names `plain` more often, up to 19% of the
time, and `flags` about 3-5%. Six pairs find only a large effect.

**Also reported, without a rule:**

- rally returns, the measure of the limit runs: shots that the policy lands
  after its first one in the same point. They leave out the first ball after
  its own serve, which is a returned one, so they do not decide here;
- the share of points on which the policy's first shot lands in, against a
  serve and after its own serve;
- second hits: points in which it touches the ball a second time when it
  receives;
- the measured exploration noise, in the evidence file.

**What this cannot show.** The spin and the opponent's position still tell
the two kinds of ball apart, so this tests the labels and not whether PPO can
tell the difference. If `plain` helps, it does not say which of the ten
values was in the way. Who served and the rally count are the first
candidates. The count is also not scaled and grows with the rally.

`tools/paddle_plain_view.py` ran, scored and reported the jobs.
[Reproduce](#reproduce) names the commits that have it.

**Changed before the first run.** The first version of this plan, at
`b552529`, decided by rally returns. A review pointed out that they skip the
first returned ball, so the measure changed. The rule stayed the same. The
runs were also to stop at 1,966,080 steps for lack of time. They run faster
than expected, so they now get the full budget, and the verdict stays at that
step.

## Results

Run on 2026-12-23 at commit `f142b50`. All six jobs finished, with no crash or
rerun.

More returned balls landed at 2M, by the rule: **NO CLEAR DIFFERENCE**

At 1,966,080 steps, the step of the verdict:

| Seed | Returned balls landed: `flags` | `plain` | Shots landed: `flags` | `plain` | First shot in, against a serve: `flags` | `plain` | First shot in, after its own serve: `flags` | `plain` |
|---|---|---|---|---|---|---|---|---|
| 1 | 1.40 | **2.37** | 2.80 | 3.17 | 71.4% | 45.7% | 41.0% | 59.3% |
| 2 | 0.00 | **0.26** | 1.17 | 0.41 | 44.2% | 5.2% | 0.0% | 8.1% |
| 3 | **2.13** | 0.00 | 3.19 | 0.00 | 62.7% | 0.0% | 64.4% | 0.0% |
| 4 | **2.85** | 0.00 | 3.89 | 0.00 | 74.8% | 0.0% | 67.8% | 0.0% |
| 5 | 0.01 | **0.94** | 1.93 | 2.59 | 86.1% | 77.5% | 0.0% | 24.1% |
| 6 | 1.19 | **2.04** | 2.25 | 3.21 | 48.2% | 71.3% | 40.0% | 53.4% |
| Average | 1.26 | 0.93 | 2.54 | 1.56 | 64.6% | 33.3% | 35.5% | 24.1% |

- **By the rule there is no clear difference.** `plain` is ahead in four pairs
  and `flags` in two. The observation of the task does not change.
- **One of the four wins is small.** In seed 2 `plain` lands 0.26 returned
  balls against none, but only 0.41 shots in all against 1.17.
- **Over all balls `plain` lands fewer shots,** 1.56 per episode against 2.54.
  It is ahead in seeds 1, 5 and 6.
- **`plain` fails completely in two seeds.** Seeds 3 and 4 hit 83% and 85% of
  the balls they receive, but no shot lands in. With the labels these are the
  two best seeds.
- **In the other four pairs `plain` lands more returned balls.** It is already
  ahead in them at 983,040 steps. The labels may therefore help PPO to learn
  the serves and still get in the way on returned balls. The plan did not set
  out to test that, and four pairs picked after the fact are no evidence for
  it.

The verdict was first published from copies of the saved policies, about 60
minutes before the jobs ended. The jobs then scored the same policies again
and got exactly the same results.

**The final policies** were reported without a rule. They show the same
picture:

- `plain` lands more returned balls in the same four pairs, and seeds 3 and 4
  still land no shot.
- Three of the six `plain` seeds make a second hit on 10% or more of the points
  they receive: 50%, 34% and 43% in seeds 1, 5 and 6. With the labels all six
  do.
- Over all balls `plain` lands 1.51 shots per episode against 2.36.

**Two more replays,** made at 11:15 UTC on the same scratch seeds as the table
at the top. The final `constant` 5 policy lands 4% of 99 returned balls and
80% of 64 served ones. In 89% of its hits on a returned ball the paddle moves
forward at less than 0.5 m/s. Labelled as serves, 11% of 107 land and that
share falls to 13%. So it does not swing at returned balls, as the two
policies that never land one. The final `constant` 6 policy lands 35% of 102
and misses 32%. It was not replayed with the other labels.

### Every run

#### `flags`

| Seed | Returned balls landed per episode: 1M | 2M | 3M | Rally returns: 1M | 2M | 3M | First shot in, against a serve: 1M | 2M | 3M | First shot in, after its own serve: 1M | 2M | 3M |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.53 | 1.40 | 1.28 | 0.29 | 0.60 | 0.36 | 78.1% | 71.4% | 56.3% | 11.0% | 41.0% | 42.8% |
| 2 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 60.7% | 44.2% | 42.4% | 0.0% | 0.0% | 0.0% |
| 3 | 2.18 | 2.13 | 2.09 | 1.15 | 1.01 | 0.95 | 68.7% | 62.7% | 56.2% | 62.0% | 64.4% | 60.6% |
| 4 | 2.90 | 2.85 | 1.95 | 2.00 | 1.84 | 0.99 | 83.0% | 74.8% | 73.7% | 65.7% | 67.8% | 52.5% |
| 5 | 0.00 | 0.01 | 0.04 | 0.00 | 0.01 | 0.02 | 74.3% | 86.1% | 76.1% | 0.0% | 0.0% | 0.8% |
| 6 | 0.72 | 1.19 | 1.34 | 0.16 | 0.31 | 0.47 | 61.8% | 48.2% | 47.2% | 24.3% | 40.0% | 39.5% |

#### `plain`

| Seed | Returned balls landed per episode: 1M | 2M | 3M | Rally returns: 1M | 2M | 3M | First shot in, against a serve: 1M | 2M | 3M | First shot in, after its own serve: 1M | 2M | 3M |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 2.19 | 2.37 | 2.78 | 0.97 | 1.29 | 1.73 | 14.2% | 45.7% | 65.3% | 57.0% | 59.3% | 69.1% |
| 2 | 0.15 | 0.26 | 0.34 | 0.00 | 0.02 | 0.04 | 2.2% | 5.2% | 6.8% | 4.6% | 8.1% | 10.5% |
| 3 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| 4 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| 5 | 0.35 | 0.94 | 0.99 | 0.01 | 0.43 | 0.47 | 1.6% | 77.5% | 50.0% | 10.8% | 24.1% | 21.9% |
| 6 | 1.64 | 2.04 | 1.60 | 0.62 | 1.17 | 0.88 | 38.2% | 71.3% | 56.7% | 47.9% | 53.4% | 36.4% |

#### Averages

| Average | Returned balls landed per episode | Rally returns | First shot in, against a serve | First shot in, after its own serve | Second hit, receiving |
|---|---|---|---|---|---|
| flags, 1M | 1.05 | 0.60 | 71.1% | 27.2% | 39.3% |
| plain, 1M | 0.72 | 0.27 | 9.4% | 20.1% | 6.0% |
| flags, 2M | 1.26 | 0.63 | 64.6% | 35.5% | 41.3% |
| plain, 2M | 0.93 | 0.49 | 33.3% | 24.1% | 23.8% |
| flags, 3M | 1.12 | 0.47 | 58.7% | 32.7% | 32.5% |
| plain, 3M | 0.95 | 0.52 | 29.8% | 23.0% | 21.5% |

## Reproduce

The six runs trained for 1.9 to 2.0 hours each on one CPU thread, 11.6 hours in
all. Scoring took about 19 more minutes per run. Use Python 3.13.18 on Ubuntu
24.04. If you do not have this Python, or if you already have the clone from
another study, first read [`paddle_december_runs.md`](paddle_december_runs.md).
It also says what was checked.

```bash
git clone https://github.com/kuds/courtside-dynamics.git && cd courtside-dynamics
python3.13 -m venv ../study-venv && . ../study-venv/bin/activate
python -m pip install -r constraints/studies-2026-12.txt
git checkout f142b50
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=$PWD/src

# One job:
python tools/paddle_plain_view.py run ../plain-jobs plain-1
# Or all 6 jobs, four at a time:
printf '%s\n' plain-{1..6} |
  xargs -P 4 -I{} python tools/paddle_plain_view.py run ../plain-jobs {}

# After the last job, collect the scores and compare them with the published file:
git checkout dfe644a
python tools/paddle_plain_view.py report ../plain-jobs --write ../plain.json
cmp ../plain.json docs/paddle_plain_evidence.json && echo equal

# The tables alone, from the published scores:
git checkout dfe644a
python tools/paddle_plain_view.py report --read docs/paddle_plain_evidence.json
```

- **Jobs.** There is one job for each seed. The `flags` runs are the `constant`
  runs of [`paddle_limit_runs.md`](paddle_limit_runs.md#reproduce). A job
  directory is used once, so remove it before you repeat a job.
- **Compare with** [`paddle_plain_evidence.json`](paddle_plain_evidence.json),
  which holds the published scores. An exact repeat gives the same file.
- **The trained policies are not in git.** The owner holds them. Their hashes
  are in [`paddle_december_runs.jsonl`](paddle_december_runs.jsonl).
