# PaddleTennis: plan for the next task version

Kind: **Implemented plan**, 2026-12-23, written against `42c0a15` and approved
the same day. All five steps are done, and PaddleTennis is
`paddle-tennis-ground/3` now. The old task is at commit `a614266`, which is part
of `main`, so the tag planned below was not needed.
The [control test](paddle_control_test.md#results) chose the forward limit.
Seven of eight runs learned with it, against two with the old control and
four with the speed command. The final task passes the
[pass marks](#to-adapt). Nine have exactly the numbers of the trial with the
limit, and the simulation speed was timed separately
([DECISIONS](DECISIONS.md)). The notebooks pin `2c41fc4`, the merge of steps 1
to 4. Below, "today" means before step 4.

The new version, `paddle-tennis-ground/3`, would replace today's
`paddle-tennis-ground/2`. M1 to M6 are the gaps listed in the
[review](repo_review_20261221.md#4-paddletennis-mechanics). The summary and
the next section are enough to decide. The rest is the detail behind them.

- **Two fixes are ready:** a ball that bounces evenly, and room to play from
  behind the baseline.
- **Speed control was the request. This plan tests it before choosing it.**
  Making the forward command a speed does stop the over-hard swing. A simpler
  change does too: the command stays a position, but the paddle moves forward
  at no more than 4.75 m/s. With this limit, a good swing is much easier to
  find by chance. PPO has never trained with it, so 24 training runs decide,
  by a rule fixed in advance. If neither clearly beats today's control, the
  control stays as it is.
- **Today's trained policies stop working with the task.** They stay usable
  from a git tag.

## What needs approval

1. **The ball and the back edge change together,** so policies are retired
   once. DECISIONS asks for one change at a time.
2. **A training test of three forward controls,** about five hours of
   computing. If the two new controls do about equally well, the limit wins.
3. **Today's task is replaced,** and a git tag, `paddle-tennis-ground-2-final`,
   marks its last commit. The
   [ladder design](design_env_ladder_and_structure_20261016.md) says old
   versions stay registered. That would mean keeping two copies of the court,
   the scripted player and the reference results.
4. **Air drag and three items of the ladder design are left out**
   ([below](#what-stays-out)).
5. **The bar for second hits (k=2) stays at 10%, and seeds 4100-4199 stay
   sealed,** although the new task is easier. The scripted player makes a
   second hit on 83-90% of the points it receives, depending on the control,
   against 73% today. So scores do not compare across versions.

## What goes in

All numbers come from throwaway prototypes and scripted players, unless a
line says PPO. "±" is a standard error.

**An even bounce (M2).** Today the same drop rebounds at 0.55 to 0.75 of its
speed, depending on where it falls inside a physics step.

- *Change.* Ball contact `solref="0.0133 0.18" solimp="0.01 0.99 0.01"`, with
  `integrator="implicitfast"`, `timestep="0.0005"` and `frame_skip=20`. Events
  are still read every 2 ms.
- *Effect.* The average rebound stays at about 0.62. Its spread over timing
  falls from 0.054 to 0.002. The landing spread of identical strokes falls
  from 0.62 to 0.07 m, and over a whole serve and return from about 0.6 to
  0.2 m. The simulation runs about as fast as before.
- *Not the review's value.* `solref="0.02 0.12"` only gets the spread to 0.031.

**Room behind the baseline (M4 and half of M3).** The back edge of both
paddles moves from 6.4 m to 7.5 m.

| | Edge at 6.4 m | Edge at 7.5 m |
|---|---|---|
| Median time to play a serve after its bounce | 272 ms | 430 ms |
| Serves out of reach within 150 ms | 23% | 0.7% |
| Opponent's returns of 50 shots landing past 6 m, near the centre | 2 | 41 |

- An edge at 8 m, the review's example, adds only 70 ms on serves.
- Shots wider than 3 m stay unreturnable. The opponent could reach them with
  more room, but its paddle cannot turn sideways, so the ball goes out. PPO
  landed 3 such shots in 236.
- Reports will show how often the opponent failed after a legal return,
  beside the second-hit rate.

Together the two changes give the scripted player 0.67 ± 0.12 more rally
returns per episode (240 paired episodes). Almost all of that comes from the
ball.

## The control test (M1)

Today, holding "forward" swings far too hard. The candidates:

- **Forward limit.** Every 10 ms, the forward target is moved to at most
  4.75 × 0.0917 m ahead of the paddle, so it never goes faster than 4.75 m/s.
  Moving back, sideways and up stays as it is.
- **Speed command.** Every 10 ms, the forward target is set to the paddle's
  position plus command × 5 × 0.0917 m, inside the paddle's range. So 0 stops
  the paddle, and 1 and -1 move it at 5 m/s. The review's 6 m/s is too fast:
  on today's ball, full forward lands 34% and 56% of serves (B and A serving),
  against 84% and 98% at 5.

Both apply to both players and need no new observation. On the new ball and
court:

| | Today's control | Forward limit | Speed command |
|---|---|---|---|
| Serves landed by holding full forward (of 112) | 0 | 112 | 111 |
| Share of all commands that land when held | 3% | 77% | 20% |
| Shots landed by chance, paddle told to hold its place (of 144) | 17 | 76 | 34 |
| The same, told to wait at the back edge (of 144) | 9 | 62 | 4 |
| Scripted player's rally returns per episode | 4.52 | 4.36 | 4.41 |

The chance rows add noise of 0.9 to the forward command, about what PPO still
has at the end of these runs. At 0.2, a level it reaches only later, the
three land 27, 68 and 0 when holding their place, and 6, 9 and 0 at the back
edge.

**These numbers do not settle it.** The scripted player gains nothing from
either new control, and nobody has shown that the other rows predict what PPO
learns. The only PPO evidence is the review's two runs with a speed command,
at 6 m/s on today's ball and court. One landed 71% of its first shots when
receiving. The other landed none, because it stood at the back edge and never
swung. Neither control should be expected to free a policy that is stuck like
that.

**The test**

- **Runs.** Eight seeds for each control, from scratch, with the settings of
  the [long runs](paddle_long_runs.md) and 983,040 steps. Each arm is the
  whole version as it would ship with that control.
- **Measure.** First shots in when receiving, over 100 new episodes. A run has
  *learned* at 20% or more, the bar of the
  [command-cost test](paddle_bound_cost.md#plan).
- **Rule.** A new control can go in only if it has at least three more learned
  runs than today's control. If both do, the limit goes in, unless the speed
  command has at least two more learned runs than the limit. If neither does,
  today's control stays.
- **What a pass means.** The control gets PPO going sooner. It does not show
  that PPO ends up better. On today's task, one seed in six has learned by
  this step and four in six by twice as many.
- **How far to trust it.** If all three are equally good, a new control still
  gets in up to 18% of the time. If one of the new controls helps two runs in
  three to learn, the other two in five and today's one in six, the right one
  is picked 80% of the time when it is the limit and 62% when it is the speed
  command.

The full plan of the test has [its own page](paddle_control_test.md),
committed before the first run.

## What stays out

| Idea | Why not now |
|---|---|
| Air drag (M6) | The range of paddle speeds that lands gets wider but moves up as much, so it is no easier to hit. It also needs a faster serve, a new scripted stroke and another speed limit |
| The humanoid court's smaller ball | 23% less area to hit and a narrower speed range. The ladder design brings in that ball two rungs later (P3) |
| More sideways reach (rest of M3) | The opponent still returns no more of the wide shots |
| Speed control for sideways and up | No measured problem |
| 50 decisions per second (M5) | No measured gain. It is a training option and needs no new version |
| New observations, no reward at time-outs, one time convention | The ladder design planned these for this version. The review found that the observation is not the limit. The design says the other two bias training, but nobody has measured by how much. Making any of them standard later needs another version |
| Reward and PPO defaults | They retire no policies, so they can change separately |

## Steps

| # | Step | Check before going on |
|---|---|---|
| 1 | Tag today's task, with the library versions in the tag's message. Write today's protocol values into the old study code, because step 4 removes those protocols. Test that the XML and the Python code agree on the court's limits | `tools/verify_refactor.py` shows no change in any task |
| 2 | On a branch that merges after step 4, build the ball, the edge, the opponent-failure report and the three controls, each control under its own trial id. Adapt the scripted players | Pass marks, for each control |
| 3 | Run the control test | Its rule |
| 4 | Remove the controls that lost. Set the final task id and the v5 protocols, record new reference results and update the docs | Pass marks again. WallBall and the humanoid tasks are unchanged, and old policies are refused |
| 5 | Point the notebooks at the new version | Notebook tests |

Published results stay as they are, and their tables can still be recounted.
Old study commands that train will refuse to run on the new task.

### To adapt

The scripted player, the bounce-to-hit time and the deep shots change in step
2. The two test players stay with today's task, so they change with it in
step 4.

- *Scripted player.* With the limit it sends full forward from the bounce to
  the hit. With the speed command it swings at a steady 4.5 m/s and otherwise
  sends (target - paddle) / (5 × 0.0917), clipped to -1 and 1. With its old
  stroke and the limit, its rallies collapse to 0.3 returns.
- *"Hard slam" test player.* It stands for a bad policy, but with either new
  control it rallies. A player that blocks without swinging replaces it.
- *Two values that would go wrong without an error.* The bounce-to-hit time in
  `paddle_diagnosis.py` must count 2 ms per event reading. The reach-camper
  test player must stay at x = -4.55 m: its forward command goes from -0.61 to
  -0.491, and with the speed command it has to steer there.
- *The 50 deep shots.* Step 2 commits the prototype's set, so the check below
  uses the same shots.

**Pass marks,** over 100 new episodes with the scripted player on both sides:

| Check | Mark | Prototype: today's control / limit / speed command |
|---|---|---|
| Rally returns per episode | at least 4.1, and not below today's task on the same seeds | 4.52 / 4.36 / 4.41 |
| First shot in, receiving | at least 85% | 91 / 95 / 94% |
| Second hit, receiving | at least 75% | 87 / 90 / 83% |
| Unsafe endings | 0 | 0 / 0 / 0 |
| Opponent's returns of the 50 deep shots | at least 30 | 40 / 47 / 36 |
| Full forward held, new controls only (56 serves each, B then A serving) | at least 54 and 52 in | – / 56 and 56 / 55 and 56 |
| Top forward speed without a ball | within 0.1 m/s of 4.75 or 5 | – / 4.74 / 4.99 |
| Average rebound, 6 heights × 20 timings | 0.60-0.64 | 0.618 |
| Standard deviation of the rebound over timing, each height | at most 0.005 | at most 0.0044 |
| Simulation speed | at least 0.9 of today's | 0.94 with the limit |

The first use of the finished version is a repeat of the long runs on six new
seeds, with the same rule: at least 10% second hits when receiving on five of
six. It needs its own plan. (Done on 2026-12-23, and it
[passed](paddle_limit_runs.md#results) with six of six.)

## Risks

- **PPO may gain nothing from the ball and the edge.** Four existing policies
  scored about the same on the new ball. The control test has no arm on
  today's ball and court, so it cannot show their effect.
- **The limit leaves little control of pace.** Above about -0.3 every forward
  command gives the same stroke. That could make placing shots harder later.
  The test reports hit speed and landing depth.
- **A stuck policy has further to come.** If runs get stuck at the new back
  edge, try the [command cost](paddle_bound_cost.md) at 0.1 with its gradual
  start next.
- **The prototypes are not committed.** Their numbers support this plan, and
  the pass marks measure the real code again.
