# PaddleTennis: a training test of three forward controls

Kind: **Plan**, 2026-12-23, committed before the first run. The results will
be added here.

The next PaddleTennis version has a ball that bounces evenly and room to play
from behind the baseline
([`design_paddle_tennis_ground3.md`](design_paddle_tennis_ground3.md)). This
test decides what its forward command does. With today's control on the new
ball and court, holding "forward" swings far too hard, and only 3% of all
commands land a serve when they are held.

## The three controls

| Arm | What the forward command does |
|---|---|
| `position` | Today's control. It sets the position the paddle goes to |
| `limit` | The same, but the paddle never moves forward faster than 4.75 m/s |
| `speed` | It sets the paddle's speed. 0 stops the paddle, 1 and -1 move it at 5 m/s |

Each arm is the whole next version with that control, for both players. The
opponent is the scripted player that belongs to the control. The arms are the
environments in `courtside_dynamics.envs._paddle_trials`. Each has its own
task id, so no policy can move from one to another.

## Before the test: the pass marks

The [plan of the version](design_paddle_tennis_ground3.md#steps) asks each arm
to reach its marks before PPO trains on it. **All three do.** The scripted
player played both sides, 100 episodes on seeds 69000000-69000099. `today` is
the current task on the same seeds.

| | Mark | `today` | `position` | `limit` | `speed` |
|---|---|---|---|---|---|
| Rally returns per episode | at least 4.1, and not below `today` | 3.66 | 4.49 | 4.23 | 4.35 |
| First shot in, receiving | at least 85% | 84% | 99% | 90% | 89% |
| Second hit, receiving | at least 75% | 81% | 93% | 84% | 78% |
| Unsafe endings | 0 | 0 | 0 | 0 | 0 |
| Opponent's returns of 50 deep shots | at least 30 | 2 | 40 | 47 | 36 |
| Full forward held, 56 serves each, B then A serving | at least 54 and 52 in | – | – | 56 and 56 | 56 and 56 |
| Top forward speed without a ball, m/s | within 0.1 of 4.75 or 5 | – | – | 4.74 | 4.99 |
| Average rebound, share of the speed kept | 0.60-0.64 | 0.608 | 0.614 | 0.614 | 0.614 |
| Its largest spread over timing | at most 0.005 | 0.050 | 0.0044 | 0.0044 | 0.0044 |
| Simulation speed against `today` | at least 0.9 | – | 0.96 | 0.94 | 0.93 |

The scripted player does best with today's control. So these numbers do not
favour a new one. The data is in
[`paddle_task_marks.json`](paddle_task_marks.json), and
`tools/paddle_task_marks.py` measures it.

## Plan

**Question.** Does either new control get PPO going more often than today's?

- **Runs.** Eight training seeds for each arm, from scratch: the six of the
  [long runs](paddle_long_runs.md) and two new ones, 15010000 and 15011000.
  That makes 24 runs. Each seed is the same in all three arms.
- **Setup.** That of the long runs: tuned PPO, `reach_mode="approach"` and a
  noise floor of 0.2. Only the task and the budget differ.
- **Budget.** 983,040 steps. On today's task, one long run in six had learned
  by then.
- **Scoring.** The final policy plays 100 continuous episodes with shaping
  and noise off, on seeds 68000000-68000099, reserved for this, with
  alternating first servers. Only its score decides. The policies saved
  halfway and just before the last update are scored too. A run is marked
  borderline if its last two policies fall on different sides of the bar.
- **Primary measure.** First shots in when receiving: the share of points
  served by the opponent on which the policy's first hit lands in.
- **Bar.** A run has *learned* at 20% or more, the bar of the
  [command-cost test](paddle_bound_cost.md#plan).
- **Rule.** A new control can go in only if it has at least three more learned
  runs than today's control. If both do, the limit goes in, unless the speed
  command has at least two more learned runs than the limit. If neither does,
  today's control stays.
- **Failed jobs.** A job that crashes or is interrupted starts again from
  scratch with the same seed, and the rerun is noted here. No run is replaced
  because of its score, and no verdict is given before all 24 are scored.

**How far to trust it.** If all three controls are equally good, a new one
still gets in up to 18% of the time. If one new control helps two runs in
three to learn, the other two in five and today's one in six, the right one
is picked 80% of the time when it is the limit and 62% when it is the speed
command.

**What a pass means.** The control gets PPO going sooner. It does not show
that PPO ends up better.

**Also reported, without a rule:**

- how fast the paddle moves forward at the balls the policy has to return,
  and its mean forward command there, before clipping to -1 and 1;
- runs that never swing: the paddle reaches 0.5 m/s forward at fewer than 10%
  of these balls;
- second hits and rally returns;
- the spread of the paddle's speed at the first hit, and of the landing
  depth of first shots that land past the net, in or out. The limit gives
  about the same stroke for most commands, so this shows what it costs in
  control of pace.

The scripted player also plays these 100 episodes with each control, for
comparison only. `tools/paddle_control_test.py` runs, scores and reports the
jobs.
