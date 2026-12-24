# PaddleTennis swing depth results

**Keep the original controls.** Halving the forward travel A requested
after the bounce preserved every legal receiving hit, but yielded just
one additional in-bounds return in 98 matched opportunities. When A
served, the same change lost 22 of the original 37 legal hits. In
continuous play the policy earned fewer confirmed returns overall at
every reduced setting.

## Same approach, different forward target

The [primary comparison](paddle_swing.md) was 50% versus the original
100% on **receiving points**. The in-bounds rate rose from 2/98 to
3/98, a difference of **+1.0 percentage point** with a 95% paired
bootstrap interval of **−2.1 to +4.2**. These data are consistent with
both a small loss and a small gain.

Each row uses all original points in that role, including unfinished
ones. A hit is a legal A contact. The in-bounds column counts first
shots that landed inside B's half. Depth is the median distance from
the net for shots with a recorded landing, including shots out. The
baseline is 6.5 m from the net. Travel is the fraction of the requested forward distance retained
at each eligible control step.

| A's role | Travel | Points | Legal hits | Crossed | In bounds | Median depth (samples) |
|---|---:|---:|---:|---:|---:|---:|
| Receiving | 100% | 98 | 23 | 16 | 2 | 13.24 m (14) |
| Receiving | 75% | 98 | 24 | 15 | 1 | 12.43 m (13) |
| Receiving | 50% | 98 | 24 | 16 | 3 | 9.92 m (14) |
| Receiving | 25% | 98 | 25 | 11 | 6 | 5.14 m (10) |
| Serving | 100% | 99 | 37 | 24 | 10 | 6.88 m (22) |
| Serving | 75% | 99 | 28 | 15 | 4 | 7.30 m (13) |
| Serving | 50% | 99 | 21 | 12 | 5 | 6.00 m (10) |
| Serving | 25% | 99 | 10 | 3 | 2 | 3.34 m (2) |

### What happened to the long shots?

On the original 12 long receiving shots, 50% travel brought one in and
left 11 long. At 25%, four came in, three stayed long and five ended
in double hits. The smaller median depth at 25% describes only ten
observed landings. Both original in-bounds shots were lost at that
setting. The six that landed in came from different opportunities.

A smaller target adjustment need not produce the same reduction in
speed. On the 23 legal receiving hits retained at 50%, the median
within-shot change in forward speed was only −0.02 m/s. At 25%, the
median was −3.15 m/s across 22 retained hits. Speed is sampled just
before the contact step.

### Why the two roles differ

On receiving points, A kept all 23 original legal hits at 50% and
gained one. On serving points, A retained 15 hits, lost 22 and gained
six. **All 22 lost hits ended at the second bounce.** The serving
legal hit rate fell by 16.2 percentage points (95% interval −27.2 to
−5.7).

A review of the original serving hits helps explain that difference.
On the 22 lost hits the median horizontal gap from paddle to first
bounce was 2.23 m, versus 1.70 m on the 15 retained hits. The original
median times from bounce to hit were 194 ms and 126 ms respectively.
This exploratory split suggests that slowing the forward approach
can put a distant ball out of reach.

## Continuous play on a separate diagnostic block

Each setting also ran for 30 complete 1,500-step episodes. Subsequent
points can diverge after a changed swing. The denominators below are
therefore specific to each setting. The last column counts all A
confirmations, including later returns, across both roles.

| Travel | Receiving in bounds | Serving in bounds | All A confirmations |
|---|---:|---:|---:|
| 100% | 1/92 | 15/96 | 16 |
| 75% | 1/93 | 13/99 | 14 |
| 50% | 4/97 | 8/103 | 12 |
| 25% | 14/98 | 0/106 | 15 |

At 25%, receiving landings improved by 13.2 percentage points (95%
interval +7.6 to +19.5), while serving landings fell by 15.6 points
(−21.7 to −10.0). One receiving point at 25% earned a second confirmed
return. The comparison used one checkpoint and calibration seeds.
The 25% result is exploratory.

**Next experiment.** Test 25% travel only when A receives, leaving
serving points unchanged. Compare against the original policy on new
paired episodes. Check serving outcomes too, since earlier shots can
change the start of a later point. Track double hits and second returns
before considering a training change.

## Audit

The [frozen plan](paddle_swing_evidence/plan.json) was recorded at
[`c348a95`](https://github.com/kuds/courtside-dynamics/commit/c348a956c12b5d564c368f882f48f5b7cc148ffd)
for the [straight-2 checkpoint at step 983,040](paddle_selection_results.md).
On seeds 5200–5229, 175 of 197 points contained a forward command that
could change. All three alternatives replayed those points independently,
giving 525 replays. The other 22 points kept the original outcome.
Seeds 5230–5259 supplied the 120 continuous episodes. Both blocks used
diagnosis seeds. No new training ran and no protected holdout was used.

During simulation the runner checked every original observation through
the first changed command. It kept those action and observation sequences
in memory. The [saved measurements](paddle_swing_evidence/trials.json)
record the point outcomes, first changed steps and action counts.
The [full report](paddle_swing_evidence/report.json) includes per-role
differences, paired resampling intervals and hit transitions.

The code of this study is no longer in `main`. For the commands below, check
out commit `a614266`.

Run the following from the repository root to verify the file digests
and recompute the report without inference. To check the physical
approaches again, use the [simulation instructions](paddle_swing.md#reproduction)
with the archived training run. The separate `paddle-phase5e.zip`
contains this run and the measured comparison. Verify the extracted
files with `sha256sum -c SHA256SUMS` before use.

```bash
python -m courtside_dynamics.experiments.paddle_swing recount docs/paddle_swing_evidence
```
