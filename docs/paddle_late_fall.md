# PaddleTennis: a learning rate that falls after 1 million steps

Kind: **Plan**, 2026-12-23, committed before the first run. The results will
be added here.

With a constant learning rate, PPO learns fast on PaddleTennis and then gets
worse. With a rate that falls from the first step it keeps improving, but
often does not get going. Does it help to keep the rate for the first
million steps and lower it after that?

## Why

The [limit runs](paddle_limit_runs.md) compare a constant rate with one that
falls from the start. When this was written, seeds 1 to 4 of the six were
finished:

- **Constant: all four got worse between 1 and 3 million steps.** The share
  of first shots that land in against a serve fell from 78% to 56%, 61% to
  42%, 69% to 56% and 83% to 74%. Second hits fell in all four too.
- **Falling: two of four learned to land shots at all.** Those two improved
  at every scored step, from 61% to 71% and from 63% to 80%.

In between, the exploration noise shrinks to its floor. The same change of
the policy then counts for more, so `approx_kl`, the size of an update
measured against the noise, grows from about 0.08 to 0.6. That is a
plausible cause of the decline, not a shown one. In the old logs, a larger
update does not go with a worse next stretch of training.

## Plan

- **Arms.** `late` keeps the rate at 3e-4 for the first 983,040 steps and then
  lowers it in a straight line to 0 at the last step. `constant` is not
  trained again. Up to that step both arms are the same run, so they share
  the policy saved there, and any difference comes from what follows.
- **View.** The observation that wins the
  [plain-view runs](paddle_plain_view.md): `plain` if it is better there,
  otherwise the one with the labels. The other arm is the runs with that view
  and a constant rate.
- **Setup.** Otherwise that of the other arm: the same six training seeds,
  tuned PPO from scratch and 3,006,464 steps. That makes six new runs.
- **Scoring.** As in the other arm: the policies saved at 983,040 and
  1,966,080 steps and the final one play the same 100 episodes, on seeds
  83000000-83000099.
- **Check before any verdict.** The scores at 983,040 steps must be equal in
  both arms. If they are not, the runs differ in more than the rate, and
  there is no verdict.
- **Measure.** Shots landed per episode by the final policy, against serves
  and returned balls together.
- **Rule.** An arm is *better* if it lands more than the other in at least
  five of the six pairs of runs with the same seed. A tie counts for neither.
  Otherwise there is no clear difference.
- **What it decides.** If `late` is better, and lands more on average than the
  shared policies at 983,040 steps, the next runs use it. If it is better but
  does not beat those, training simply stops earlier. Otherwise the rate stays
  constant.
- **Failed jobs.** A job that crashes or is interrupted starts again from
  scratch with the same seed, and the rerun is noted here. No run is replaced
  because of its score. No verdict is given before all six are scored.

**How far to trust it.** Without any real difference the rule names `late` 11%
of the time. The final scores of four `constant` runs with the labels were
known when this was written, and they are the reason for this test. If these
runs ended low by chance, `late` looks better than it is.

**Also reported, without a rule:** landed shots from returned balls, rally
returns, second hits, the noise and `approx_kl`.

`tools/paddle_late_fall.py` runs, scores and reports the jobs. The schedule
is `HoldThenFall` in `src/courtside_dynamics/training/schedules.py`.
