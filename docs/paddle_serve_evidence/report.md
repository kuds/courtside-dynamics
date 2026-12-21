# PaddleTennis serve comparison · COMPLETE

Inspect both matched pairs. This comparison cannot authorize scaling.

Frozen plan `e98b14e61ae019bcf232d55c4127e15da7164da17abb8960e15b7f1d1944f976`

Recorded time across attempts is at least 2.860 job hours. Concurrent jobs overlap.

| Job | Status | Seed | Selected step | Adam steps | Confirmations | Job seconds |
|---|---|---:|---:|---:|---:|---:|
| full-1 | COMPLETE | 12001000 | 196608 | 537 | 26 | 3186.713 |
| straight-1 | COMPLETE | 12001000 | 131072 | 235 | 3 | 2355.004 |
| full-2 | COMPLETE | 12002000 | 262144 | 542 | 2 | 2354.58 |
| straight-2 | COMPLETE | 12002000 | 753664 | 1886 | 3 | 2400.202 |

## Fresh evaluation on full-variation serves

The primary measure is the share of B-served points with a legal A hit (k=1). Each rate includes all points in its row, even unfinished points. Contact includes illegal touches. Crossing and landing refer to the first legal A shot. A second legal A hit on the same point counts toward k=2.

| Job | A role | Points | Partial | k=1 | Contact | Crossed | Landed in | k=2 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| full-1 | receiving | 113 | 15 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| full-1 | serving | 113 | 15 | 0 (0.0%) | 9 (8.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| straight-1 | receiving | 105 | 4 | 0 (0.0%) | 9 (8.6%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| straight-1 | serving | 115 | 25 | 0 (0.0%) | 2 (1.7%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| full-2 | receiving | 108 | 12 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| full-2 | serving | 110 | 17 | 0 (0.0%) | 5 (4.5%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| straight-2 | receiving | 104 | 9 | 3 (2.9%) | 4 (3.8%) | 1 (1.0%) | 0 (0.0%) | 0 (0.0%) |
| straight-2 | serving | 110 | 21 | 24 (21.8%) | 29 (26.4%) | 9 (8.2%) | 6 (5.5%) | 0 (0.0%) |

## Paired differences in percentage points

Each difference is the 0° arm's rate minus the 4° arm's rate for the same training seed. Both arms faced 4° lateral angle noise in evaluation. Brackets show 95% intervals from resampling whole matched episodes. These intervals describe uncertainty within each pair. Two training seeds cannot establish superiority across training runs.

| Pair | A role | Valid draws | k=1 | Contact | Crossed | Landed in | k=2 |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 | receiving | 10000 | +0.0 [0.0, 0.0] | +8.6 [3.8, 14.2] | +0.0 [0.0, 0.0] | +0.0 [0.0, 0.0] | +0.0 [0.0, 0.0] |
| 1 | serving | 10000 | +0.0 [0.0, 0.0] | -6.2 [-11.9, -0.9] | +0.0 [0.0, 0.0] | +0.0 [0.0, 0.0] | +0.0 [0.0, 0.0] |
| 2 | receiving | 10000 | +2.9 [0.0, 6.1] | +3.8 [0.9, 7.7] | +1.0 [0.0, 3.0] | +0.0 [0.0, 0.0] | +0.0 [0.0, 0.0] |
| 2 | serving | 10000 | +21.8 [14.8, 29.5] | +21.8 [14.1, 30.0] | +8.2 [3.5, 14.0] | +5.5 [1.8, 9.9] | +0.0 [0.0, 0.0] |
