# PaddleTennis training serve results

**Keep the standard training serve.** Removing lateral angle noise produced
more receiving contacts in both pairs, but most were illegal volleys.
None of the four selected policies landed a first return in bounds when
receiving. This experiment gives no reason to adopt the simpler serve or
increase the training budget.

## What transferred to standard serves?

Each comparison used the same training seed in both arms. Each selected
policy played 30 new, full-variation episodes. The table counts all
B-served points, including partial ones. The difference is the straight
arm's legal hit rate minus the standard arm's rate in percentage points.

| Training seed | Standard ±4° | Straight 0° | Difference (95% interval) |
|---|---:|---:|---:|
| 12001000 | 0/113 | 0/105 | 0.0 (0.0 to 0.0) |
| 12002000 | 0/108 | 3/104 | +2.9 (0.0 to 6.1) |

Intervals resample matched episodes 10,000 times within each pair.
The first pair had no observed legal hits, so every resample returned
zero. This does not rule out rare hits. Two training seeds cannot
establish a reliable effect across training runs.

- **First pair.** The straight arm made nine receiving contacts. All
  nine were volleys before the required bounce. The standard arm made
  no receiving contacts.
- **Second pair.** The straight arm made four receiving contacts. One
  was an illegal volley. Of the three legal hits, one failed to cross,
  one point ended in a double hit and one shot crossed but was still in
  flight at timeout. The standard arm made no receiving contacts.
- **Serving is different.** With A serving, the second straight policy
  made a legal hit on 24/110 points and landed six first shots in bounds.
  The other three policies had no legal hit on A-served points.
  No selected policy made a second legal hit on any fresh point.

The [full score tables](paddle_serve_evidence/report.md) show counts,
partial points, checkpoint steps and both server splits. The
[point records](paddle_serve_evidence/) distinguish an unfinished shot
from a recorded miss. The [earlier calibration](paddle_first_returns.md)
used different policies and seeds and is excluded from this comparison.

## What to investigate next

Check how the reward and selection rule value a legal, playable first
return. Across all 120 scheduled selection batches, only one recorded
a second-or-later confirmed A return. At step 753,664 in the second
straight run, one of 30 episodes reached that milestone. The separate
confirmation batch and fresh block both recorded zero. The task score
also rewards the opponent's confirmed returns and penalizes completed
points, so a longer point can improve the score without a legal A hit.

For Phase 5C, use identical feeds to compare waiting, an early volley,
a legal shot out and an in-bounds return. Break down both training and
task reward, including refunds, before changing either reward or selection.
Keep the serving and receiving results separate.

## Audit

The [registered comparison](paddle_serves.md) ran at
[`9233972`](https://github.com/kuds/courtside-dynamics/commit/9233972007a0ae3d5a38b4d3f6aa25ac2ad18704).
All four jobs completed, with 983,040 training transitions each and
3,932,160 total. The 120 scheduled evaluations, 34 confirmations,
closing evaluations and fresh scoring are additional. Recorded cost
was 10,296.499 job seconds, about 2.86 job hours. Concurrent jobs
overlapped. The protected holdout remains sealed. No extension ran.

The code of this study is no longer in `main`. For the evidence test below,
check out commit `a614266`. The audit of `paddle-phase5.zip` needs commit
`9233972`, because it compares the code with the plan. It also needs the
Python, glibc and library versions in the plan.

The [frozen plan](paddle_serve_evidence/plan.json) and
[verified report](paddle_serve_evidence/report.json) link to the four
sets of training records, manifests, selection traces and fresh points.
Run `python -m pytest -q tests/test_paddle_serve_evidence.py` to verify
the committed evidence and regenerate the comparisons in memory.
For the complete model and normalizer audit, extract the separate
`paddle-phase5.zip` archive. Run `sha256sum -c SHA256SUMS` inside the
extracted directory, then use the [read-only command](paddle_serves.md#run-and-audit)
with `study=study` and the producing training environment.
