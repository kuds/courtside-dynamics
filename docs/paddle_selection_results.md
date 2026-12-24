# PaddleTennis checkpoint selection results

**Keep the current selection rule for now.** Using A's own confirmed
returns as the last tiebreaker changed all four winners. In three runs
it kept the earliest checkpoint, and neither rule produced a legal hit
on fresh points. In the fourth run it found a later policy that reached
the ball much more often. That policy landed only one receiving return
in 97 points. None of the eight policies made a second legal hit on a
single point.

## Did more first shots land in bounds?

The primary comparison is **A receiving**. Each cell shows first shots
in bounds over all points in that role, including unfinished points.
Within each row the two winners faced the same 30 new episode seeds
and initial servers. Different point lengths led to different point
counts. Differences are the returns rule minus the reward rule, in
percentage points.

| Run | A's role | Reward rule | Returns rule | Difference (95% interval) |
|---|---|---:|---:|---:|
| full-1 | Receiving | 0/108 | 0/123 | 0.0 [0.0, 0.0] |
| straight-1 | Receiving | 0/107 | 0/129 | 0.0 [0.0, 0.0] |
| full-2 | Receiving | 0/107 | 0/111 | 0.0 [0.0, 0.0] |
| straight-2 | Receiving | 0/107 | 1/97 | +1.0 [0.0, 3.2] |
| full-1 | Serving | 0/111 | 0/124 | 0.0 [0.0, 0.0] |
| straight-1 | Serving | 0/113 | 0/130 | 0.0 [0.0, 0.0] |
| full-2 | Serving | 0/111 | 0/115 | 0.0 [0.0, 0.0] |
| straight-2 | Serving | 3/108 | 13/100 | +10.2 [3.2, 17.7] |

The intervals use 10,000 paired whole-episode resamples per comparison.
Every draw had points for both policies. Zero-width intervals arise
when no observed episode contains a landing. They cannot rule out rare
returns. These four runs represent two training seeds that helped motivate
the comparison. The serving improvement occurred in just one run.

## Where did the extra contacts go?

In the first three runs the returns rule selected policies that touched
more incoming serves. All 42 of those receiving contacts were illegal
volleys. In straight-2, both policies made legal hits. The later policy
improved the receiving legal hit rate by 17.7 percentage points
(95% interval 10.2 to 25.6).

| straight-2 | Points | Partial | Contacts | Legal hits | Crossed | Landed in |
|---|---:|---:|---:|---:|---:|---:|
| Receiving, reward | 107 | 14 | 6 | 2 | 0 | 0 |
| Receiving, returns | 97 | 12 | 20 | 19 | 14 | 1 |
| Serving, reward | 108 | 16 | 19 | 16 | 6 | 3 |
| Serving, returns | 100 | 17 | 30 | 29 | 23 | 13 |

Of the 19 legal receiving shots at step 983,040, **12 went long**,
four failed to cross, two were still in flight at timeout and one
landed in. The 12 long shots landed a median 13.5 m from the net,
well beyond the 6.5 m baseline. All were inside the sidelines.
The [point records](paddle_selection_evidence/fresh/straight-2-983040.json)
distinguish shots still in flight from misses.

**Next experiment.** On diagnostic feeds, replay that policy with a
smaller forward swing after the first bounce. Keep its approach and
the task fixed. Measure whether shorter shots preserve legal contact
and convert more crossings into in-bounds returns before changing
training or the selection rule.

## Why did the selected checkpoints change?

Both rules used the same 120 standard evaluations from the four
[Phase 5B runs](paddle_serve_results.md). Both prioritized second or
later A returns and then success rate. The last comparison required a
gain greater than 0.25 per episode on each block. The only change was
replacing mean task reward with mean confirmed A returns in that last
comparison. All 34 original confirmation batches reproduced their seven
archived metrics exactly. Two additional batches were needed.

| Run | Reward step | Returns step | Reward batches | Returns batches | Distinct confirmations |
|---|---:|---:|---:|---:|---:|
| full-1 | 196,608 | 32,768 | 26 | 1 | 26 |
| straight-1 | 131,072 | 32,768 | 3 | 1 | 3 |
| full-2 | 262,144 | 32,768 | 2 | 1 | 2 |
| straight-2 | 753,664 | 983,040 | 3 | 4 | 5 |

Batch counts include the first confirmation for each rule. On the first
three runs, A landed no confirmed return in any standard evaluation.
Every checkpoint tied on the three criteria under the returns rule.
The rule therefore retained the earliest checkpoint. Lowering the
threshold alone would leave these ties intact.

### What happened in straight-2?

The two selectors kept separate incumbents. The returns rule compared
each of the following candidates with step 32,768, which had zero A
returns on both blocks. Counts below sum over 30 episodes per block.

| Candidate step | Standard A returns | Confirmation A returns | Returns rule |
|---|---:|---:|---|
| 753,664 | 6 | 6 | Rejected on confirmation |
| 917,504 | 8 | 6 | Rejected on confirmation |
| 983,040 | 16 | 19 | Accepted on both blocks |

Step 753,664 had one second return in its standard batch, so both rules
proposed it. That rally did not repeat on confirmation. The reward rule
accepted it on task reward. Six confirmed A returns fell short of the
eight needed by the returns rule. The later candidates had no second
return and lost to 753,664 on the reward rule's first criterion. Only
the returns rule proposed them. Their new confirmations resolve the
question left open by the [reward audit](paddle_rewards.md).

## Evidence and verification

The [preregistered comparison](paddle_selection.md) ran on
[`40d2fbe`](https://github.com/kuds/courtside-dynamics/commit/40d2fbeea11a1cd7854a54ff432063fb457efffa).
The [frozen plan](paddle_selection_evidence/plan.json) binds the
original study, evaluation metrics, selection criteria, software and
fresh seeds. The [selection history](paddle_selection_evidence/selection.json)
records both decisions at every scheduled step. The
[report](paddle_selection_evidence/report.json) links the measurements
to the [eight point ledgers](paddle_selection_evidence/fresh/) by digest.
There were 36 distinct confirmation batches and eight fresh batches,
each of 30 episodes. No new PPO training ran. The protected holdout
remains sealed.

The code of this study is no longer in `main`. For the commands below, check
out commit `a614266`.

From the repository root with the training dependencies installed, run
the following to replay the choices and recompute the paired results
without loading a model.

```bash
python -m courtside_dynamics.experiments.paddle_selection recount docs/paddle_selection_evidence
```

For full simulation the separate `paddle-phase5d.zip` includes the
training runs and their snapshots. Check `sha256sum -c SHA256SUMS` in
the extracted directory. Use the extracted `study` directory as the
input to the [reproduction commands](paddle_selection.md#reproduction).
