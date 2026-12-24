# PaddleTennis receiving-only swing results

**A shorter swing improved first returns on incoming serves.** On 240
new episode pairs, A landed its first return on 53 of 755 receiving points with
25% forward travel, up from 12 of 759 with the original policy.
The gain was **5.44 percentage points** (95% paired interval **+3.42 to
+7.54**). A also committed more double hits. Both versions earned just
three confirmed returns beyond the first across all points.

Keep the current training and control defaults. The next experiment
should test whether moving the paddle away immediately after contact
prevents double hits while retaining the gain on incoming serves.

## Results by role

The [registered comparison](paddle_receiving.md) used the same straight-2
policy at step 983,040 in both arms. The adjustment shortened the forward
target after the bounce and before A's first hit on B serves. It changed
38,940 commands across 698 receiving points. On A serves, the metrics
describe A's first shot after B plays the serve.

| A's role | Outcome | Original | Receiving only | Change in percentage points (95% interval) |
|---|---|---:|---:|---:|
| Receiving | **First shot in bounds** | **12/759 (1.58%)** | **53/755 (7.02%)** | **+5.44 (+3.42 to +7.54)** |
| Receiving | Legal first hit | 138/759 (18.18%) | 159/755 (21.06%) | +2.88 (+1.24 to +4.59) |
| Receiving | A double hit | 5/759 (0.66%) | 28/755 (3.71%) | +3.05 (+1.72 to +4.48) |
| Receiving | Second confirmed return | 0/759 | 1/755 | +0.13 (0.00 to +0.41) |
| Serving | First shot in bounds | 107/793 (13.49%) | 100/786 (12.72%) | −0.77 (−1.79 to +0.19) |
| Serving | Legal first hit | 306/793 (38.59%) | 294/786 (37.40%) | −1.18 (−2.37 to −0.02) |
| Serving | A double hit | 14/793 (1.77%) | 12/786 (1.53%) | −0.24 (−0.87 to +0.38) |
| Serving | Second confirmed return | 3/793 | 2/786 | −0.12 (−0.38 to +0.01) |

All 120 opening A-served points matched exactly, and the adjustment
changed zero serving commands. Serving outcomes still warrant caution.
A made fewer legal first hits on serving points, and the interval for
in-bounds shots allows a decline. Earlier receiving shots can change
subsequent feeds and the time left to play. These data do not establish
equivalent serving performance.

Each arm includes all points started, including 240 unfinished points.
The intervals resample whole episode pairs 10,000 times. Only the first
row was the primary outcome. The other intervals are descriptive and
have no adjustment for multiple comparisons. They describe feed
variation for one trained checkpoint.

## First returns account for the entire gain

A earned 122 confirmed returns with the original policy and 156 with the
adjustment. Per 1,500-step episode that is **0.508 to 0.650**, a gain of
**0.142** (95% interval +0.075 to +0.208). There were 41 additional first
landings when receiving and seven fewer when serving.

A made a second legal hit on seven points originally and 12 with the
adjustment. Only three in each arm became confirmed second returns.
The change in mean later returns per episode was zero (95% interval
−0.0125 to +0.0125). Longer rallies remain rare.

## Why investigate double hits next?

An exploratory check uses just the **first B serve in each episode**.
All 240 pairs reached this opportunity before any earlier adjustment,
so the approaches match. Later receiving points cannot be paired this way.

- All seven original in-bounds shots became A double hits.
- The adjusted policy landed 21 other shots. Twelve originally went
  beyond the 6.5 m baseline and nine originally had no legal A hit.

This split shows why a higher overall landing rate can hide lost shots.
A follow-up should compare the receiving-only controller with and without
a brief withdrawal after contact, tracking which existing landings survive.

## Audit and reproduction

The [plan](paddle_receiving_evidence/plan.json) pins the
[producing revision](https://github.com/kuds/courtside-dynamics/commit/88648be30d3bc169c28afedc148609791e21cc63),
policy and observation normalizer. Both arms completed every seed from
63,000,000 through 63,000,239. The simulator checked exact observations
and raw policy commands through the first changed command. It saved
[point records](paddle_receiving_evidence/pairs.jsonl) and the
[report](paddle_receiving_evidence/report.json). The exploratory split
is checked in `tests/test_paddle_receiving_evidence.py`.

The code of this study is no longer in `main`. For the commands below, check
out commit `a614266`.

From the repository root, verify the digests and recompute all registered
estimates without running the simulator.

```bash
python -m courtside_dynamics.experiments.paddle_receiving recount docs/paddle_receiving_evidence
```

For a simulation replay, follow the [reproduction steps](paddle_receiving.md#reproduce).
The separate `paddle-phase5f.zip` includes the original training archive
and this comparison. Run `sha256sum -c SHA256SUMS` in the extracted folder.
