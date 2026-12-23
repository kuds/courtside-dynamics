# PaddleTennis: a learning rate that falls after 1 million steps

Kind: **Plan**, 2026-12-23, committed before the first run. The results will
be added here.

With the forward limit and a constant learning rate, PPO learns PaddleTennis
fast, but half of the runs then get worse. With a rate that falls from the
first step, two of the four runs that learn clearly improve after 1 million
steps and none gets clearly worse, but two runs never learn to land a shot.
Does it help to keep the rate for the first million steps and lower it after
that?

## Why

The [limit runs](paddle_limit_runs.md#results) compare a constant rate with
one that falls from the start:

| Shots landed per episode | 1M | 2M | 3M |
|---|---|---|---|
| constant 1 | 2.31 | 2.80 | 2.53 |
| constant 2 | 1.53 | 1.17 | 1.15 |
| constant 3 | 3.32 | 3.19 | 3.08 |
| constant 4 | 4.02 | 3.89 | 3.21 |
| constant 5 | 1.82 | 1.93 | 1.85 |
| constant 6 | 2.08 | 2.25 | 2.37 |
| **constant, average** | 2.51 | 2.54 | 2.36 |
| falling 1 | 0.11 | 0.06 | 0.02 |
| falling 2 | 0.00 | 0.00 | 0.00 |
| falling 3 | 1.51 | 1.67 | 1.63 |
| falling 4 | 1.97 | 2.74 | 3.25 |
| falling 5 | 3.13 | 3.58 | 3.85 |
| falling 6 | 1.34 | 1.88 | 1.44 |

- **Constant: the last 2 million steps bring nothing on average.** From 1
  million steps to the end seeds 1 and 6 improve, seeds 2, 3 and 4 get worse
  and seed 5 stays the same. Against serves five of six got worse: on average
  71% of first shots land in at 1 million steps and 59% at the end.
- **Falling: four of six learned to land shots.** From 1 million steps to the
  end seeds 4 and 5 clearly improve. Seeds 3 and 6 end about where they were.

The plan was written when seeds 1 to 4 were finished. Three of those four
constant runs had got worse. Seeds 5 and 6 then landed slightly more at the
end, which makes the reason for this test weaker. They came in before any
`late` run started, and changed no rule.

The [long runs](paddle_long_runs.md) on the version before do not show whether
this is special to the forward limit. Five of the six landed more at 3 million
steps than at 1 million, but those five had landed at most 0.48 shots per
episode at 1 million. The only one that had learned by then fell from 2.42 to
1.88.

The exploration noise shrinks to its floor by about 1.9 million steps and
stays there. Most of the average drop in landed shots comes after that. The
same change of the policy then counts for more, so `approx_kl`, the size of an
update measured against the noise, grows from an average of 0.08 over the
first third of a run to 0.6 over the last. That is a plausible cause of the
decline, not a shown one.

## Plan

- **Arms.** `late` keeps the rate at 3e-4 for the first 983,040 steps and then
  lowers it in a straight line to 0 at the last step. `constant` is not
  trained again. Up to that step both arms are the same run, so they share
  the policy saved there, and any difference comes from what follows.
- **View.** The observation that wins the
  [plain-view runs](paddle_plain_view.md): `plain` if it is better there,
  otherwise the one with the labels. The other arm is the runs with that view
  and a constant rate. No job starts before that verdict is on its page. (It
  came on 2026-12-23: no clear difference, so the runs use the labels.)
- **Setup.** Otherwise that of the other arm: the same six training seeds,
  tuned PPO from scratch and 3,006,464 steps. That makes six new runs.
- **Scoring.** As in the other arm: the policies saved at 983,040 and
  1,966,080 steps and the final one play the same 100 episodes, on seeds
  83000000-83000099.
- **Check before any verdict.** The scores at 983,040 steps must be equal in
  both arms. If they are not, the runs differ in more than the rate. Then
  there is no verdict, and nothing is decided until the cause is found.
- **Measure.** Shots landed per episode by the final policy, against serves
  and returned balls together.
- **First rule.** An arm is *better* if it lands more than the other in at
  least five of the six pairs of runs with the same seed. A tie counts for
  neither. Otherwise there is no clear difference.
- **Second rule, for each arm alone.** The arm *gains after 1 million steps*
  if its final policy lands more than the shared policy at 983,040 steps in at
  least five of the six seeds.
- **What they decide.** The next runs use `late` if it is better, and the
  constant rate otherwise. If the arm they use does not gain after 1 million
  steps, they stop at 983,040 steps, because the rest of the training costs
  twice as much again and has not shown its worth.
- **Failed jobs.** A job that crashes or is interrupted starts again from
  scratch with the same seed, and the rerun is noted here. No run is replaced
  because of its score. No verdict is given before all six are scored.

**How far to trust it.**

- Without any real difference the first rule names `late` 11% of the time, if
  every pair is open. With the labels it can be more or less, because the
  scores of all six `constant` runs are known. Seeds 2, 3 and 4 ended low, so
  chance beats them more easily, and seeds 1 and 6 ended high.
- The scores at 1 million steps may be high by chance too. That works against
  both arms in the second rule. With the labels that rule is already decided
  for `constant`: it lands more at the end in only three of six seeds, so it
  does not gain. If `late` is not better there, the next runs stop at 983,040
  steps.
- If `plain` is chosen because its runs were high, that works against `late`.
- Six pairs show only a large effect. If `late` really wins 80% of all pairs,
  the first rule finds it 66% of the time.

**Also reported, without a rule:** landed shots from returned balls, rally
returns, second hits, the noise and `approx_kl`.

`tools/paddle_late_fall.py` runs, scores and reports the jobs. The schedule
is `HoldThenFall` in `src/courtside_dynamics/training/schedules.py`.
