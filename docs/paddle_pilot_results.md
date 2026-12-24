# PaddleTennis PPO pilot results

**Stop before replication.** The [registered protocol](paddle_ppo_pilot.md)
requires a legal first hit on at least 50% of receiving points in each of
two runs. Both missed. A third pilot was reserved for a split result.
No replication or larger campaign ran. The 4100–4199 holdout remains sealed.

## Fresh results

Each selected policy played 30 new, unshaped episodes with alternating first
servers. A is the policy. Counts include points still in progress at timeout.
Intervals resample whole episodes 10,000 times within each training seed.

| Training seed | Selected step | A receiving, ≥1 hit (95% interval) | A serving, ≥1 hit (95% interval) | Partial points, receiving / serving |
|---|---:|---:|---:|---:|
| 8001000 | 688,128 | 9/105 · 8.6% (2.9–15.0%) | 2/106 · 1.9% (0.0–4.7%) | 14 / 16 |
| 8002000 | 884,736 | 23/101 · 22.8% (15.0–31.4%) | 19/103 · 18.4% (11.1–27.0%) | 13 / 17 |

Neither policy made two legal hits on any point. Both averaged zero
second-or-later confirmed A returns per episode, with zero successful
episodes. The [score tables](paddle_pilot_evidence/report.md) show all
denominators. Intervals of zero width reflect the observed sample.
Two runs give little information about variation across training seeds.

## Where play broke down

Among 206 receiving points, 153 ended on the second bounce without a legal
hit. Of the 26 completed points with a legal hit, 24 shots went out and two
failed to cross the net. The remaining 27 points timed out, 21 before a hit
and six after one. This leaves two problems to measure separately, reaching
the ball and keeping the first shot in play.

All 60 scheduled evaluations tied at zero on the two rally metrics, leaving
task reward to distinguish checkpoints. From first to selected evaluation,
mean reward rose from −4.10 to −3.20 and from −4.73 to −2.93. Smaller
point-ending penalties accounted for 0.77 and 1.43 of those gains. Return
credit includes both players. Training pays for proximity when A goes on to
hit legally, while a shot needs confirmation to keep its contact bonus.
The [scripted controls](paddle_validation.md) also show how a weak stroke
can tie a stationary paddle on task reward. A higher score alone gives
little evidence of better rallies.

PPO used a learning rate of 0.0003 and a KL target of 0.02. With early
stopping inside each update, it recorded 134 and 150 epochs across 120
rollouts per run, out of a possible 1,200. Adam took 2,129 and 2,720 steps.
These observations cannot establish which setting limited learning.

## Recommendation

Keep the verified physics fixes. In a separate matched experiment, vary
only the training serve's lateral angle noise, comparing the default 4°
with 0°. Keep rewards, optimizer and budget fixed. Evaluate both on new
full-variation serves and record first contact, legal hit, net clearance
and in-bounds landing separately. This would test whether simpler feeds
help the policy reach the ball and whether that transfers to useful shots.

## Cost and audit

The benchmark used 32,768 transitions. Each pilot trained for 983,040,
with 30 scheduled evaluations and respectively 17 and seven confirmations.
All three jobs completed without failed attempts or unsafe endings.
Recorded time totaled 1.345 job hours including the benchmark and fresh
scoring. The two pilots overlapped. See the [evidence and replay
instructions](paddle_pilot_evidence/README.md) for the frozen settings,
per-job timing, manifests and point records.

The code of this study is no longer in `main`, so the commands in those
instructions need an old commit. For the evidence test, check out `a614266`.
The audit of `pilot.zip` needs `cdb9eda`, because it compares the code with the
plan. It also needs the Python, glibc and library versions in the
[plan](paddle_pilot_evidence/plan.json).
