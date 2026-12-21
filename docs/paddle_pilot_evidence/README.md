# Auditing the PaddleTennis pilot

The [recommendation](../paddle_pilot_results.md) uses the
[preregistration](../paddle_ppo_pilot.md) and producing commit
`cdb9eda04fa1916ef703d0c0b3bb5e2836f8a2d1`. The [plan](plan.json)
records settings, seed ranges and the registration digest.
[The report](report.json) links each job to its manifest and, for each
pilot, its fresh evidence. Each job folder contains the original run
record, manifest and selection trace copied from the training directory.
The two fresh files include all points, including unfinished points.

Run the following from the repository root with test dependencies installed.
It checks the evidence hashes, selected steps and policy identities, then
recomputes the scores and stopping decision from the recorded episodes.

```bash
python -m pytest -q tests/test_paddle_pilot_evidence.py
```

The full study is delivered separately as `pilot.zip` with SHA-256
`fce58d0a60e4dc746b14a07404150ddee3b954513b12c6ae161d50b0e158a217`.
It includes the trainer outputs, checkpoints, normalizers, attempt records
and original directory hierarchy. To verify all files and regenerate the
decision, extract it in an empty directory and run the following there with
the training package and dependency versions from the plan installed.

```bash
sha256sum -c SHA256SUMS
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MKL_CBWR=COMPATIBLE
python -m courtside_dynamics.experiments.paddle_pilot report bounded-ppo --read-only
```

To check the reward breakdown, use each pilot's
`train/metrics/eval_info.csv` at step 32768 and its selected step.
Compare `episode_reward_mean` with the sum of `rew_fault_ep_sum_mean`
and `rew_return_ep_sum_mean`. For the receiving breakdown, group points
with `server == "B"` in each `fresh.json` by `legal_hits_a` and `ender`.
