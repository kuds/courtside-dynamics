# PaddleTennis PPO decision · STOP

Fewer than two pilots reached receiving k=1. Inspect first-hit traces, reward gradients and PPO settings before another experiment.

Frozen plan `5f2de4facbab642d3f5cd66fd5450c9b196d44d939d24b95e15beeb9d0f5f294`

Recorded time across attempts is at least 1.345 job hours. Concurrent jobs overlap.

| Job | Status | Seed | Selected step | Adam steps | Confirmations | Job seconds |
|---|---|---:|---:|---:|---:|---:|
| benchmark | COMPLETE | 8000000 | 32768 | 25 | 1 | 134.857 |
| pilot-1 | COMPLETE | 8001000 | 688128 | 1658 | 17 | 2517.202 |
| pilot-2 | COMPLETE | 8002000 | 884736 | 2483 | 7 | 2190.494 |

## Fresh evaluation

Partial points count toward both rates. The headline is mean second-or-later confirmed A returns per episode. Brackets show 95% episode bootstrap intervals within each seed.

| Job | A role | Partial | k=1 | k=2 | Headline |
|---|---|---:|---|---|---|
| pilot-1 | receiving | 14 | 9/105 8.6% [2.9%, 15.0%] | 0/105 0.0% [0.0%, 0.0%] | 0.000 [0.000, 0.000] |
| pilot-1 | serving | 16 | 2/106 1.9% [0.0%, 4.7%] | 0/106 0.0% [0.0%, 0.0%] | — |
| pilot-2 | receiving | 13 | 23/101 22.8% [15.0%, 31.4%] | 0/101 0.0% [0.0%, 0.0%] | 0.000 [0.000, 0.000] |
| pilot-2 | serving | 17 | 19/103 18.4% [11.1%, 27.0%] | 0/103 0.0% [0.0%, 0.0%] | — |

The pilot requires receiving k=1 of at least 50% on two seeds. Replication requires receiving k=2 of at least 10% on each of three new seeds. These few seeds give limited precision across training runs.
