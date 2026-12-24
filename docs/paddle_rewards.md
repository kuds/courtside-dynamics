# Does PaddleTennis reward a delayed fault?

**Yes. A legal shot out can score better than waiting, even when neither
lands a return.** On all 52 matched feeds, the two actions tied on
undiscounted task reward. The shot out earned more training reward and
delayed the penalty. A return in bounds earned more than the shot out on
all 52 feeds, with and without shaping or discounting.

These scripted controls isolate an incentive. They cannot establish that a
trained policy learned to stall. Keep the current settings while testing
whether selection can recognize a policy's own first returns more reliably.

## One point on the same feed

A is the policy and B is the scripted opponent. On each of 30 calibration
seeds per role, A waited off center, charged into an illegal volley, or
tried one of two ground strokes. The strokes shared their approach and
aimed 40 cm (hard) or 10 cm (soft) forward. A moved clear after its first
confirmed return. B could still earn another return.

The table compares only feeds on which **all four** intended outcomes
occurred. Each value is a mean per point. Task reward pays one per
confirmed return by either player and charges one per completed point.
Training reward adds shaping and its refunds. Unsafe and hold terms were
zero throughout.

| A's role | Observed outcome | Steps | Task | Training | Discounted task | Discounted training |
|---|---|---:|---:|---:|---:|---:|
| Receiving, 27 feeds | Wait | 166 | −1.000 | −1.000 | −0.192 | −0.185 |
| | Early volley | 57 | −1.000 | −1.000 | −0.568 | −0.568 |
| | Legal shot out | 224 | −1.000 | −0.824 | −0.106 | +0.031 |
| | Return in | 379 | +0.926 | +1.352 | +0.133 | +0.297 |
| Serving, 25 feeds | Wait | 288 | 0.000 | 0.000 | +0.062 | +0.065 |
| | Early volley | 181 | −1.000 | −1.000 | −0.164 | −0.164 |
| | Legal shot out | 334 | 0.000 | +0.175 | +0.083 | +0.123 |
| | Return in | 489 | +2.000 | +2.425 | +0.166 | +0.214 |

- **Reach.** A earns proximity credit on the first bounce. Waiting gave
  back the entire advance (mean 0.034 receiving and 0.037 serving).
  A legal hit kept it even when the ball went out (0.176 and 0.175).
- **Contact.** Each legal shot out earned 0.25 at contact and repaid it
  in full at the boundary. Discounting reduced the weight of the later
  refund, leaving +0.067 receiving and +0.019 serving on average.
- **Opponent credit.** When A served and waited or hit out, B's first
  confirmed return offset the point penalty. An early volley interrupted
  B's shot before confirmation.

Discounted columns sum observed payments from reset with weight
`0.99 ** (step - 1)`, using the Phase 5B PPO discount with reward
normalization off. Actual PPO advantages also depend on the critic,
advantage estimation and value bootstrapping at time limits.

The [machine-readable report](paddle_reward_report.json) also gives
unfiltered means, realized outcomes and matched seeds. While receiving,
both strokes missed twice. The hard stroke also landed one return and
the soft stroke hit the net once. When A served, B missed twice and hit
the net once before A could play. The soft stroke hit the net on two
additional feeds. All trials remain in the evidence.

## What changes when the clock runs out?

For each feed, replay the hard stroke with the clock set to the length
of the waiting point. The physical observations matched the original
shot through that step. Among the 27 feeds per role where waiting missed
and the hard stroke ultimately went out, **all 54** shorter runs ended
before the fault. Compared with letting the same shot finish, both task
and training totals rose by exactly one. The contact advance was still
fully refunded. This test isolates the omitted penalty with an artificial
clock. It needs only two matching outcomes, so it includes two more feeds
than the four-way comparison.

### Continuous play at the standard 1,500 steps

Each controller ran 30 episodes with alternating initial server and
normal relaunches. The opening feeds match across controllers. Subsequent
points can differ. Means include the final partial point and every
unintended outcome. The report also splits totals by actual point server.

| Controller | A returns | B returns | Completed points | Task | Training | Discounted training |
|---|---:|---:|---:|---:|---:|---:|
| Wait | 0.000 | 3.000 | 6.133 | −3.133 | −3.133 | −0.086 |
| Early volley | 0.000 | 0.033 | 12.233 | −12.200 | −12.200 | −0.501 |
| Hard stroke | 0.100 | 2.433 | 4.900 | −2.367 | −1.465 | +0.056 |
| Soft stroke | 3.133 | 4.533 | 3.167 | +4.500 | +5.925 | +0.225 |

The hard stroke landed just three A returns in 30 episodes. Its task
score still beat waiting by 0.767 per episode. It lost 0.467 combined
returns but incurred 1.233 fewer point penalties on average. The soft
stroke led on both A returns and task reward.

## What decided the checkpoint comparisons?

Replaying the [Phase 5B study](paddle_serve_results.md) with its registered
rule reproduced all four checkpoint choices. The rule compares second or
later confirmed A returns, then success rate, then task reward. The
standard evaluation batches pool both roles. B credit is total return
credit minus A credit. The archived confirmations contain the ranking
metrics without a component breakdown.

| Job | Batches with zero A returns | Selected step | Mean A returns | Mean B returns | Point penalty | Task, first → selected |
|---|---:|---:|---:|---:|---:|---:|
| full-1 | 30/30 | 196,608 | 0.000 | 2.900 | −6.467 | −4.867 → −3.567 |
| straight-1 | 30/30 | 131,072 | 0.000 | 3.000 | −6.367 | −5.233 → −3.367 |
| full-2 | 30/30 | 262,144 | 0.000 | 2.900 | −6.267 | −3.767 → −3.367 |
| straight-2 | 17/30 | 753,664 | 0.200 | 2.967 | −5.967 | −3.567 → −2.800 |

A earned zero credit in **107 of 120** scheduled batches. Excluding
the four initial selections, task reward decided 40 standard comparisons,
rally returns decided eight and 68 fell within tolerance. Of 30 challengers
that reached confirmation, 23 tied within tolerance. All seven replacements
won confirmation on task reward. Six also won the standard comparison on
task reward.

The last scheduled straight-2 checkpoint averaged 0.533 A returns but
zero second or later returns. It lost to the selected checkpoint's one
second return in 30 episodes and received no confirmation. Its performance
under a different selection rule remains unknown.

**Next experiment.** Keep training and the two rally criteria fixed.
Compare the current final tiebreaker with A's confirmed returns. Collect
paired confirmations for candidates proposed by either rule and compare
the selected policies on fresh feeds, reporting the two roles separately.
The archive alone cannot supply the missing confirmations.

## Reproduce or recount

The [producing revision](https://github.com/kuds/courtside-dynamics/commit/03a1b7cc15c389fad3e40200f4d3b4e0634142e0)
used Python 3.12.16, MuJoCo 3.15.0 and NumPy 2.5.5. Seeds 1000–1029
were used to calibrate the controls. This audit ran no training and
used no new evaluation or protected seeds.

The 240 one-point trials, 60 trials with a shorter clock and 120
continuous episodes each ran under both `paddle-npoint@v4` and `paddle-shaped@v4`.
The audit compares physical observation sequences, counts returns from
rule events and checks all nine reward terms at every step. The two
complete runs produced identical `controls.json` files.

The code of this study is no longer in `main`. For the commands below, check
out commit `a614266`.

From the repository root with the `train` extra installed, use a new
output directory. Omit `--serve-study` on both commands to run the
controls alone. For the full audit, point it at the extracted `study`
directory containing the four original `<job>/train/metrics/eval_info.csv`
files. The audit checks the files and selection records against the
[published manifests](paddle_serve_evidence/).

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MKL_CBWR=COMPATIBLE
python -m courtside_dynamics.experiments.paddle_rewards runs/reward-audit \
  --workers 4 --serve-study /path/to/study
python -m courtside_dynamics.experiments.paddle_rewards runs/reward-audit \
  --recount --serve-study /path/to/study
```

The separate `paddle-phase5c.zip` contains the original CSVs, sparse
payment events, point outcomes and summary. Run `sha256sum -c SHA256SUMS`
inside the extracted directory. To check that evidence without simulation,
run the second command from the repository root using the extracted
`audit` and `study` paths. Compare `audit/report.json` with the
[committed report](paddle_reward_report.json).
