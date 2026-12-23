# PaddleTennis: 3 million PPO steps with the forward limit

Kind: **Plan**, 2026-12-23, committed before the first run. The results will
be added here.

The [control test](paddle_control_test.md#results) chose a limit on forward
speed for the next PaddleTennis version. Seven of eight PPO runs learned to
land first shots with it in 983,040 steps, and two of them began to rally.
None of the eight was finished: the exploration noise was still high when
they stopped. Two questions follow.

1. Does PPO now learn second hits reliably from scratch? The same test on
   today's task [failed](paddle_long_runs.md), with three seeds of six.
2. Does lowering PPO's learning rate during training keep it improving? In
   those long runs each late update moved the policy about ten times as far as
   an early one. The averages stopped rising after 2 million steps, and the
   best early run got worse.

## Plan

- **Task.** The next version with the forward limit. The runs use its trial
  copy, `LimitTrialEnv`, at commit `eb0d433`. It has since shipped as
  `paddle-tennis-ground/3`, which [plays exactly the
  same](DECISIONS.md) but refuses policies trained on the trial.
- **Setup.** That of the long runs: tuned PPO from scratch,
  `reach_mode="approach"`, a noise floor of 0.2 and 3,006,464 steps.
- **Arms.** `constant` keeps the learning rate at 3e-4, as before. `falling`
  lowers it in a straight line from 3e-4 to 0 at the last step. Nothing else
  differs.
- **Seeds.** Six new training seeds, 15012000 to 15017000 in steps of 1000,
  the same in both arms. That makes 12 runs.
- **Scoring.** The policies at 983,040 and 1,966,080 steps and the final one
  each play 100 continuous episodes with shaping and noise off, on seeds
  83000000-83000099, reserved for this, with alternating first servers. The
  first two are saved just before that step's update. Verdicts use only the
  final policy.
- **First rule, for each arm alone.** The rule of the long runs. The arm is
  *reliable* if at least five of the six seeds make a second hit on 10% or
  more of the points they receive. The first question is about `constant`,
  which is the setup the plan of the version asks for.
- **Second rule.** An arm is *better* if it makes more rally returns per
  episode than the other in at least five of the six pairs of runs with the
  same seed. A tie counts for neither. Otherwise there is no clear difference.
- **What it decides.** If `constant` is reliable, the version has a
  from-scratch baseline. If `falling` is better, the next runs use it. If
  neither is better, the learning rate stays constant, because that is the
  simpler setup.
- **Failed jobs.** A job that crashes or is interrupted starts again from
  scratch with the same seed, and the rerun is noted here. No run is replaced
  because of its score. No verdict is given before all 12 are scored.

**How far to trust it.** The first rule passes 83% of the time if seven
seeds in eight reach the bar, as in the control test, and 11% of the time if
half of them do. Without any real difference, the second rule still names
`falling` 11% of the time, and `constant` as often. A second hit only has to
touch the ball, so rally returns are the better measure of play. The first
rule keeps second hits so that it compares with the long runs.

**Also reported, without a rule:** the scores at 983,040 and 1,966,080 steps,
first shots in and second hits in both roles, the real noise, and
`approx_kl`, which measures how far an update moves the policy.

**What this cannot show.** The long runs were on today's ball, court and
control, so a better result here does not say which of the three helped. Both
arms have the noise floor, so its effect stays unknown.

`tools/paddle_limit_runs.py` runs, scores and reports the jobs. The scripted
player plays the same 100 episodes, for comparison only.
