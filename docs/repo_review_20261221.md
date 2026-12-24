# Repository review: PaddleTennis, reporting and structure (2026-12-21)

Kind: **Review snapshot**, pinned to `main`@`2df2f21` (the merge of PR
#107). It changes no code. It follows
[`repo_review_20261127.md`](repo_review_20261127.md) and does not repeat
that review's open items unless something new was measured.

**Update, 2026-12-24.** The teacher start, next step 5, has its first study on
the current version: [`paddle_copy_start.md`](paddle_copy_start.md). PPO started
from copies of the scripted player, without a value warm-up. No tested setup kept
enough of the copied skill. The humanoid environment stays: section 6 calls it
retired and step 5 of section 7 archives it, and neither holds any more.

**Update, 2026-12-23.** Section 7 is replaced by
[`repo_review_20261223.md`](repo_review_20261223.md). It tried this
section's plan and advises deleting finished studies instead of moving them,
and not splitting `experiments/`.

**Update, 2026-12-22.** The first part of next step 2 is done: the new
reach reward is an option, compared over three seeds in
[`paddle_reach_reward.md`](paddle_reach_reward.md). It holds up with the
PPO settings used here, but not with the shipped ones. Point 2 below and
the first finding of section 3.2 give the reward too much of the credit:
the reward and the PPO settings helped by similar amounts alone, and far
more together. The current reward also reached 60% receiving k=1 on one of
three seeds by 983k steps. Step 4 should therefore fix its PPO settings as
well as its reward.

The graded pay for crossing the net (T2) and the noise floor (T4) are
options too. Neither the pay nor quieter noise (a lower start plus the
floor) got more shots in over three seeds:
[`paddle_shot_reward.md`](paddle_shot_reward.md). One run with neither
option reached 32.7% receiving k=2 from scratch at 983k steps, but the
other five with its settings had 0-6%. So k=2 from scratch is possible but
not reliable. With three million steps and the noise floor on, three seeds
of six reached 10% ([`paddle_long_runs.md`](paddle_long_runs.md)). Two seeds
never learned to swing when they receive. A likely cause, at least in one of
them, is a forward command far outside its limits. A cost on such commands
was tried next and did not pass its test: its largest weight got one of the
two seeds going in all three runs, and the other in only one of three
([`paddle_bound_cost.md`](paddle_bound_cost.md)).
Step 3's speed control is next, before step 5's teacher start. The
[plan for the next task version](design_paddle_tennis_ground3.md) covers it
and step 6. It changes several values proposed in section 4, and it finds
that ±6 m/s is too fast. The noise values in section 3.2 are SB3's logged
`std`, which is several times smaller than the real action noise.

## 1. Bottom line

1. **PaddleTennis is learnable as it stands.** A network trained for four
   minutes to copy the scripted player makes 2.7 and 3.5 rally returns per
   episode (two seeds). The best studied PPO policy makes 0.01. The
   observation, action space and network are not the limit.
2. **The reach reward is the main thing keeping PPO from the ball.** It
   pays most for standing on the bounce spot, where a still paddle never
   makes a legal hit. Replacing it raised legal first hits on incoming
   serves from 1% and 15% to 67% and 83% at 524k steps, and to over 90%
   by 983k (two seeds).
3. **Landing the shot is next.** The forward control turns most commands
   into swings that are too hard, and nothing rewards getting the ball
   over the net. Second returns from scratch remain unsolved.
4. **The ball's bounce is not reliable.** Rebound speed varies between
   0.54 and 0.72 of impact speed depending on timing inside a physics
   step. Fix it in the next task version.
5. **The published numbers are right, but two reporting gaps can cost a
   run,** and three study results need a note (sections 3.4 and 5).
6. **Pause the studies on frozen checkpoints.** They examine policies that
   the old reward kept away from the ball.
7. **Finish the structure design you already adopted.** The new problem is
   22 single-use study modules inside the library. Move them to a
   top-level `studies/` folder (section 7).

## 2. Method

- **Reviewers.** Five scoped reviewers covered mechanics, training,
  PaddleTennis analytics, shared reporting and the other environments.
  Each ran scratch scripts against the real code. Four skeptics then
  tried to refute the first four scopes. The other-environment claims
  used here were rechecked separately.
- **Training runs.** Two imitation runs, one PPO fine-tuning run and eight
  from-scratch PPO runs were trained for this review (setup in the
  appendix). They use the recipe's training environment, alternate the
  first server and skip in-loop evaluation.
- **Scoring.** Every policy below played 30 continuous episodes on the
  diagnosis calibration block (seeds 5200-5229) with shaping off, through
  the repository's own `run_player` and `diagnosis_record`. "k=1" and
  "k=2" are the share of points on which side A makes at least one or two
  legal hits, as in the campaign bars. The sealed block 4100-4199 was not
  touched.
- **Gates at this commit.** 2,469 tests pass and 1 is skipped (no GL
  context). `ruff` and `mypy` are clean.
- **Limits.** Training results are one or two seeds per run on a shared
  4-core CPU. They are diagnostic, not registered evidence.

## 3. PaddleTennis: what limits training

### 3.1 The task is learnable; finding the first good hit is the hard part

A 256×256 network with the shipped observation and action was trained to
copy the scripted player (`scripted_ground_opponent`, playing side A).
Copying means supervised learning on 72,000 steps, with the network
gradually taking over control. It took about four minutes on one core.

| Player | Receiving: k=1 / first shot in / k=2 | Serving: k=1 / k=2 | A's returns per episode | Rally returns per episode |
|---|---|---|---|---|
| Scripted player | 96% / 93% / 75% | 91% / 59% | 5.67 | 3.90 |
| **Copy, seed 1** | 90% / 69% / 28% | 86% / 77% | 4.83 | 2.73 |
| **Copy, seed 2** | 94% / 83% / 69% | 88% / 72% | 5.37 | 3.50 |
| Copy 1 after 458k more PPO steps | 96% / 80% / 55% | 79% / 47% | 4.07 | 1.57 |
| Best studied PPO policy (straight-2 at 983,040; 240 episodes from the receiving study) | 18% / 1.6% / 0% | 39% / 1% | 0.51 | 0.01 |

- **The observation, action space and network are good enough for
  k=2.** The archive's best learned k=2 is 1.6% on fresh seeds, after
  about 25M SAC steps. The copies reach 28-77%.
- **PPO keeps most of the skill.** After 458,000 further steps k=2 is still
  47-55%, far above the 5% bar, but rally returns fell from 2.73 to 1.57.
  Fine-tuning needs its own tuning.
- **This is a teacher result.** It locates the problem in exploration and
  credit. It does not show that PPO or SAC can find the skill alone.

### 3.2 From-scratch PPO, one change at a time

The six runs in the table share one set of PPO settings, with two seeds
per arm. The settings differ from the recipe: no KL stop, gamma 0.995,
batch 1024, a 256x256 network and more starting noise. *New reach
reward* replaces the reach term with pay for the closest 3D approach to
the ball after the bounce (T1). *Speed control* also makes the x action
a paddle speed (M1).

| Run | Steps | Receiving k=1 (two seeds) | First receiving shot in | Serving k=1 | A's returns per episode |
|---|---|---|---|---|---|
| Control: current reward | 524k | 1% / 15% | 0% / 0% | 9% / 5% | 0 / 0 |
| **New reach reward** | 524k | **67% / 83%** | 4% / 7% | 56% / 66% | 0.13 / 0.27 |
| New reach reward + speed control | 524k | 85% / 88% | 0% / 37% | 63% / 85% | 0.03 / 1.73 |
| **New reach reward** | 983k | **91% / 93%** | 20% / 13% | 76% / 76% | 0.60 / 0.60 |
| New reach reward + speed control | 983k | 92% / 92% | 0% / **71%** | 84% / 73% | 0.00 / **2.57** |
| The two published pilots, for reference | 983k | 9% / 23% | | | |

- **The reach reward is what keeps PPO from the ball.** With everything
  else equal, replacing it lifts receiving contact from 1-15% to 67-83%.
  Both seeds clear the pilot's 50% bar in half its budget. The new term
  changes three things at once (height, dense pay, no refund), so which
  one matters is still open.
- **Landing is the next obstacle.** Three of the four finished runs mostly
  touch the ball without sending it over the net. Speed control gave the
  best run (71% in) and the worst (none), so it needs a reward for
  crossing the net before it can be judged.
- **k=2 is still unsolved from scratch.** Receiving k=2 at 983k is 13%, 0%,
  0% and 5%, and no run made a rally return.
- **Two other changes did not help** (one seed each, 0% receiving contact).
  These two runs kept the recipe's own PPO settings and current reward.
  Removing only the KL stop let the noise collapse from 0.135 to 0.018 by
  524k steps. Also holding each action for four steps gave no legal hit
  in 214 points at 983k.
- The control runs were stopped after the 524k score, at about 720k and
  590k steps, with their training curves still near zero.

### 3.3 Training gaps, most important first

| # | Gap | Evidence | Fix |
|---|---|---|---|
| T1 | **The reach reward ignores paddle height, peaks where a still paddle never hits, and is refunded without a hit.** It pays once, by horizontal distance to the bounce spot (`paddle_tennis.py:957`) | On the spot: full pay, no legal hit at any height (40 serves each). Standing 0.9 m behind it, low: 70% of full pay, 40 of 40 hits. One run above parked 0.67 m from the bounce and hit 0 of 214. SAC did learn contact with this term, so it slows learning rather than blocking it | Pay for the closest 3D ball-paddle approach after the bounce, without a refund. Then test height, density and refund separately |
| T2 | **Nothing rewards getting the ball over the net.** Contact pay is refunded in full unless the return lands | With T1 fixed, 95, 66 and 136 points per 30 episodes ended in a failure to cross, in three of four runs | Keep part of the contact pay when the ball crosses, graded by where it lands |
| T3 | **The planned reference run never happened.** The pilot used the recipe's untested PPO settings, although the November review (section 10.1, item 3a) said not to. The registered 10M-step reference waits in PR #88, open since 2026-12-11 | The recipe stops each update after less than one pass over its data. Its two pilots (8.6% and 22.8% k=1) would have read MIDDLE and PASS on SAC's 1M gate. The design reads PPO at 3M | Record that the STOP covers one PPO profile. Run the reference with T1 fixed as a second arm |
| T4 | **Exploration alone does not find the ball** | No legal hit in 218 points with the starting noise, or in 119 with about three times as much | Fix T1, or start from the teacher. Add a noise floor before relaxing the KL stop |
| T5 | **Evaluation takes 62-74% of the wall clock** while the headline metric is zero in 179 of 180 scheduled evaluations | 1.86 evaluation steps per training step across six runs | Evaluate about every 250k steps until k=1 passes |
| T6 | **One lucky point can choose the best checkpoint.** A single second return in 30 episodes wins the first selection key and blocks later checkpoints without one (`select.py:85`) | In straight-2 it kept step 753,664 over 983,040. On fresh points the later one made 19 of 97 legal receiving hits, against 2 of 107. The rule was kept on purpose; that one event flips it is new | Require two or three events, or rank A's landed returns ahead of reward |
| T7 | **Shaping, reach radius and drill fraction cannot change during a run,** and no drill starts near the bounce | The linear schedule sends floats, which both of the numeric live settings reject | Low priority. Allow changes at point launch |
| T8 | **About 75% of each step is Python, not physics** | Prefiltering the safety scan saves 12-15% with identical output. Caching names and a lighter opponent observation bring it to 26% | Apply behind the golden digests. Helps PPO and evaluation, not SAC |

### 3.4 What this means for the study series

Pause the paired studies on frozen checkpoints, including the planned
"withdraw after contact" test. Their arithmetic is right, but the policies
they examine land under 2% of receiving shots and almost never reach a
second hit, so they cannot inform k=2.

Three published readings need a note:

- **Serve study.** "No reason to increase the training budget" does not
  follow. Three of its four scored checkpoints came from the first 27% of
  training, and straight-2 was still improving at its last evaluation.
- **Swing study.** On receiving points, halving the forward target left 15
  of 23 strokes at the same speed, because the force was already
  saturated. The null result there says little about softer swings. The
  serving result stands. Define the next treatment as a maximum speed.
- **Receiving study.** The 25% cap ends at contact, which may cause the
  extra double hits. Below 4 m/s, 24 of 75 treated hits became double
  hits, against 4 of 50 for the original policy (found after the fact).

## 4. PaddleTennis: mechanics

Rules and events are sound. 49,500 steps of random and chasing play
found no stuck point, false double hit or missed ending.

| # | Gap | Evidence | Fix |
|---|---|---|---|
| M1 | **The forward control makes most swings too hard.** The x action is a target position, so stroke speed depends on how far ahead the target is. Force saturates 1.08 m ahead (`_paddle.py:273`) | Shots land in at paddle speeds of roughly 3-7 m/s, out of 0-12.5. Holding one x command from the bounce lands at best 6 of 24 serves. The same axis read as a speed lands 21 of 24. In the receiving data, untouched arm, 62 of 127 hits at 3.5-5 m/s land in, and 1 of 98 at 8 m/s or more | Make x a speed command of about ±6 m/s. The scripted player loses nothing (18 paired episodes). Section 3.2 shows the effect on PPO |
| M2 | **Bounce height depends on timing inside a 2 ms physics step.** Contact lasts only two or three steps | Identical drops rebound at 0.54-0.72 of their speed (mean 0.61). The documented 0.71 comes from one drop height. Identical strokes land 0.75 m apart (standard deviation), against 0.2 m at a 0.5 ms step, and the policy cannot see why | At 2 ms, `solref="0.02 0.12"` gives 0.67-0.77. A finer step narrows it further. Test the spread over many heights |
| M3 | **The scripted opponent cannot return deep or wide shots** | From its real position it returned 0 of 80 legal shots landing past 6 m or wider than 3 m, and about 90% of soft central ones. A then nets 0 and loses its chance of a second hit. In the recorded policy this ended 47 of 272 points after a landed return | Extend B's reach before rewarding depth. Report B's failures separately from k=2 |
| M4 | **The paddle stops at x = -6.4 m,** inside the 6.5 m baseline (known) | 99% of serves leave A's reach before the second bounce, after a median 0.26 s. An edge at -8 m gives 0.48 s. The scripted player still returns 97-99% | Extend both sides in the same task version |
| M5 | **Decisions are finer than needed** | Holding each action for two steps costs the scripted player nothing. A's hits are 212 steps apart, so at gamma 0.99 the next one is worth 0.12 | Test 50 Hz decisions as an alternative to gamma 0.995 |
| M6 | **No air drag,** although the humanoid court models it | Drag widens the usable speed window by about 14% | Decide in the same task version |

**Face pitch is tied to the control choice.** At the shipped 10°, a
full-force swing lands 0 of 20 serves. At 45° it lands 14 of 20 as short
lobs, but the scripted player then stops working. Fix the speed control
first and leave the pitch alone.

M1, M2, M3, M4 and M6 change the task, so they need a new version. Ship
them together, so checkpoints are invalidated once.

## 5. Reporting and analytics

**The published numbers are right.** Reviewers recomputed the pilot,
serve, reward, selection, swing and receiving tables from the committed
evidence and found no mismatch. An independent rollout of a small
PaddleTennis run reproduced the metrics in `eval_info.csv`, and offline
re-scoring matched the in-run diagnosis. The problems are in which
checkpoint gets reported, what a plot refuses to show, and how a line is
labelled.

| Finding | Severity | Fix |
|---|---|---|
| **A killed run cannot be scored or resumed from.** `sync_manifest.json` is written only when training ends, so after a Colab disconnect every checkpoint reader refuses the run, even with `allow_legacy` (`records.py:1254`). The files are intact. Runs with `LOCAL_THEN_SYNC` on are not affected, but it is off in both training notebooks | Medium | Add a "seal as aborted" command and turn the sync on by default |
| **A registered 3M run can lose its verdict to early stopping.** Nothing pins `early_stop_patience`. With the recipe's 20, a run whose best came at 2.4M stops at 2.9M and reads REVIEW. The August run had exactly that best step | Medium | Set it to none in `make_leg_config` and check it in the plan |
| **The serve, swing and receiving results need the notes in section 3.4** | Medium | Edit the results pages and DECISIONS |
| A stop after 1M steps can overturn the LS1 gate, which should use only the first million | Low | Decide LS1 from its own window |
| The campaign plot refuses valid k-rate histories for PPO runs and 2M legs, and blames the data (`campaign_report.py:37`) | Low | Block only on missing or inconsistent probes. Draw it in `sb3_training.ipynb` too |
| `_ep_max`, `_ep_min` and percentile columns become separate one-line panels: 12 of 62 on a PaddleTennis run (`notebook_utils.py:564`) | Low | Teach `_split_eval_metric` those suffixes |
| `stage_summary.txt` prints the training episode length, unlabelled, under the final evaluation. PaddleTennis training returns also include 2-3 points of shaping that evaluation strips, and nothing says so | Low | Label both |
| Intervals cannot cross zero when one arm has no events, for example the published 0.00 to +0.41 for second returns | Low | Report a score interval in that case |
| The receiving table omits crossings, which fell by 1.5 points in both roles | Low | Add the rows |
| The endings table does not say who failed to cross | Low | Attribute it to the last hitter or the feed |
| The run index still lists each `stage_bests` folder as an aborted run (known, `index.py:255`) | Low | Do not descend into a run's own folders |
| The Phase 5 archives have no recorded location or hash. The policies look regenerable: the first 65k steps of straight-2 reproduced the recorded counters exactly | Low | Record both |

## 6. Environments and goals

| Environment | Goal | Does the metric measure it? | Status |
|---|---|---|---|
| BallBalance | Keep a ball on a tray for 750 steps | Yes, but doing nothing already scores 465 of 750, and the env reports no ending reason or success flag | Done; useful as a pipeline check |
| BallBounce | Repeated bounces on a paddle | Yes. Zero action scores 0, a script 11.4 | Done; useful as a pipeline check |
| WallBall family (8 recipes) | Sustained wall rally | Yes, except that `WallBall` and `WallBallVolley` count one exchange as success | Chapter closed 2026-08-02 |
| **PaddleTennis** | Side A returns more than once per rally | Yes (`episode_rally_returns_a`) | **Active; sections 3 and 4** |
| HumanoidTennisCoop (4 recipes) | Two humanoids rally | Stage success works; zero action never passes | Scripted players only. Retired by the ladder design, still shipped |

- **The path from PaddleTennis to humanoid doubles exists only on
  paper.** The R0 sanity tasks, rungs P2 to P6 and H0 to H4 have no code,
  and the GPU spike S1 has not run.
- **The two courts use different balls.** The PaddleTennis ball has 2.1
  times the radius of the humanoid ball, no air drag and a lower bounce
  (mean 0.61 against 0.76). Shot timing learned on one will not carry
  over unchanged. If the contact fix in section 4 ships as a new task
  version, decide on the ball in the same version so checkpoints are
  invalidated once.
- **The README describes the old route.** It calls `WallBallTrueBaseline`
  the current task, spends about 105 lines on the humanoid curriculum
  that the design no longer trains, and never mentions the adopted
  ladder.
- **BallBounce recordings use the wrong axes.** `ball_velocity` comes
  from a velocimeter mounted on the ball (`ball_bounce.xml:44`), so its
  axes rotate with the ball. Once the ball tilts, the vertical-velocity
  column can be wrong by up to 4 m/s. Training is not affected.

## 7. Structure

**There is already a good adopted design** (`design_campaign_structure`
L0-L9 and `design_env_ladder_and_structure` M0-M12). Finish it instead of
designing another. What it does not cover is what happened since: five
studies in two days added 22 single-use modules to the library.

| Problem | Evidence |
|---|---|
| `experiments/` holds two different things | 14 modules are run infrastructure (records, sync, protocols, harness). 22 modules, 4,090 lines, are one-off studies. They import each other's helpers: 11 modules import `pilot_analysis` |
| `training/` and `experiments/` import each other | `training` uses 7 `experiments` modules, `experiments` uses 5 `training` modules |
| Finished or failed ideas stay in live code | Post-swing hold, k=2 drill and demo replay, command spectrum, WallBall depth ladder: about 8,000 lines with tests |
| 14 of 15 recipes are closed, retired or sanity checks | Only the prose descriptions say so |
| `docs/` is flat | 72 Markdown files in one folder, 32 of them `paddle_*`; `DECISIONS.md` is 3,391 lines |

**Target layout:**

```
src/courtside_dynamics/
  envs/         physics, rules, observations
  runs/         records, sync, snapshots, seeds, index, verify   (imports nothing above it)
  evaluation/   protocols, select, harness, probe, rescore, paddle_diagnosis
  training/     train, algos, artifacts, teacher
  recipes.py    each recipe gets status = active | sanity | closed | retired
studies/        NOT in the package
  _shared/      pairing, bootstrap, study CLI
  2026-12-21-paddle-receiving/   plan.md  run.py  results.md  evidence/  test_evidence.py
docs/
  README.md     one screen: status table, then links
  DECISIONS.md  live rules only
  specs/  designs/  reviews/  archive/
```

**Order.** Each step is one pull request that changes no behaviour, with
the golden digests as the gate.

1. **Start now: new studies go in `studies/`.** One folder per study,
   with the plan, code, results, evidence and tests together.
2. **Move the 22 study modules, their tests and the evidence folders
   there.** Outside the studies only `tools/paddle_control_check.py`
   imports one, so the risk is low. Update the reproduce commands in the
   results documents, or tag the current commit and point to the tag.
3. **Split `experiments/` into `runs/` and `evaluation/`.** This removes
   the import cycle.
4. **Tag, then delete the retired levers** (design steps L6-L7). Keep the
   demo path until section 8's teacher step is decided.
5. **Add `status` to recipes and carry out M8** (archive the centralised
   humanoid env, four recipes and 19 MB of meshes).
6. **Sort `docs/` into folders** and move closed chapters out of
   `DECISIONS.md`.

Leave the large splits (`train.py`, 4,922 lines; `notebook_utils.py`,
3,210) until a change needs them. Do not start steps 3 to 6 before the
training runs in section 8 are in flight: the October design and the
November review both found that infrastructure work was displacing
training.

## 8. Next steps

Two decisions are yours, because they set the goal rather than the method:

- **Does a teacher-started policy count for the k=2 bar?** If yes, the
  copies already clear the bar on calibration seeds, and confirming on
  held-out seeds would finish it. If the aim is skill learned from
  scratch, use the teacher only as a diagnostic and as the opponent.
- **Will you accept a new task version now?** The mechanics fixes need
  one, and it retires today's checkpoints.

| # | Step | Size |
|---|---|---|
| 1 | Pause the frozen-checkpoint studies and add the three notes in section 3.4 | An hour |
| 2 | Add the new reach reward (T1) as a default-off option and slow the evaluation cadence (T5). Run 3 seeds against the current reward, then split its three changes | One pull request. A million training steps takes about 15 minutes on a free core |
| 3 | Add pay for crossing the net (T2), with and without the speed control (M1) | One pull request |
| 4 | Update PR #88 and run its PPO reference with the winning reward, plus SAC on the current task, against one k=1 bar | CPU hours |
| 5 | If k=2 is still flat, add a teacher start: imitation, value warm-up, then normal training. The ladder design lists it as M13, conditional on a result like this | One pull request |
| 6 | Design the next task version: M1 to M4, drag and the ball choice together. Gate it on the scripted player's rally band | Two or three pull requests |
| 7 | Fix the two medium reporting gaps (killed runs, patience) before the next long run | One pull request |
| 8 | Put the next experiment in `studies/`, then do the moves in section 7 | As time allows |

## Appendix. How to repeat the training runs

The scripts were scratch files and are not committed. All runs use 8
copies of the recipe's PaddleTennis training environment with alternating
first servers and the recipe's selective normalizer.

**Imitation** (seeds 70010000 and 70004000).

- 12 rounds of 750 steps per environment. In round 0 the scripted player
  acts. In round *n* it acts with probability 0.5^*n*, otherwise the
  network does. Actions carry Gaussian noise of 0.05.
- After each round, 6 passes over all data so far: batch 512, Adam at
  1e-3, smooth-L1 loss (beta 0.05) between the network's mean action and
  the scripted player's action on the same observation.
- The network is an SB3 PPO `MlpPolicy` with 256×256 layers, so the result
  loads as a normal PPO model.
- Fine-tuning: PPO at learning rate 1e-4, batch 1024, 5 epochs, gamma
  0.995, no KL stop. The first 65,536 steps train only the value network.

**From-scratch PPO** (seeds 70001000 and 70002000).

- *Base settings:* the recipe with `target_kl=None`, gamma 0.995, batch
  1024, `log_std_init=-1`, 256×256 layers and orthogonal initialisation.
- *New reach reward:* `reach_shaping=0`. From A's live first bounce until
  A's legal hit or the end of the point, pay each increase of
  0.25 · max(0, 1 − *d*/3 m), where *d* is the 3D distance between ball
  and paddle. A legal hit tops the total up to 0.2425. Nothing is
  refunded, so a point pays at most 0.25.
- *The two single-change runs* keep the recipe's PPO settings (gamma 0.99,
  batch 256, 64×64 layers, `log_std_init=-2`) with `target_kl=None`. The
  second also repeats each action for four steps, with 512-step rollouts
  to match.
- *Speed control:* the x servo target is the paddle's x plus
  6 · *a* · 26/300 m, for action *a* in [−1, 1]. The y and z actions are
  unchanged.
