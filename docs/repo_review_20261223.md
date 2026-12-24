# Repository review: environments, experiments and shared code (2026-12-23)

Kind: **Review snapshot**, pinned to `main`@`dfe644a` (the merge of PR
#109). It changes no code. It answers three questions: which environments to
close, how to organise environments and experiments, and which code to
centralise. It replaces section 7 of
[`repo_review_20261221.md`](repo_review_20261221.md).

**Decisions, 2026-12-24.** The owner approved changes 1, 2, 3 and 6 of section
7, and a study that starts PPO from a copy of the scripted player. **All five
are done,** see below. **The humanoid environment stays as it is,** robot files
included, and is refactored when it is needed, so **change 4 is off. Change 5 is
not decided** and stays open.

The rest of this page was written before these decisions. Sections 1 to 3 and
6 to 8 still remove the humanoid environment, and their numbers count that.
**Do not follow them there:** the environment, its recipes, its notebook and
the robot files stay.

**Change 1 is done.** Sections 1, 4 and 5 describe the state before it. The
gaps it lists in section 7 are closed: see [`experiments.md`](experiments.md)
and [`paddle_december_runs.md`](paddle_december_runs.md). Two points of section
5 stay open. A run with the defaults of the recipe or the notebooks can still
end early, and no rerun on another machine was tried.

**Change 2 is done.** The forward-limit study stays in `studies/` as the
example. The code of all other studies finished by then is at `dfe644a`. Two
files went that this page does not name: `tools/paddle_control_check.py`, which
imported two of the deleted modules and already refused the current task, and
the environment of the plain-view study. The six policies of that study can now
be played only at an old commit.

**Change 3 is done.** WallBall's code is at `dfe644a`. More went than the review
lists. `config.json` lost three fields, the paddle's movable range, fence, home
and damping went because only WallBall set them, and environments no longer say
which settings may change during training. The files of an old run can still
be read, but the package refuses to play or train it.

**Change 6 is done.** The October plans are closed in one
[entry of `DECISIONS.md`](DECISIONS.md#close-the-plans-of-october-2026),
which says what stays open and where it is tracked. Each plan has the state of
its steps at the top. `DECISIONS.md` has the seven missing studies,
[`README.md`](README.md) has one row for every page, and a test checks the rows
and the commits of the studies. Two things differ from section 6. One part of
M10 was already built, the shared serve draw. And MuJoCo's cap cannot go with
the humanoid environment, so it waits until that environment's scripted player
and the golden digests are recalibrated.

**The study from section 8, question 2, is done.** PPO started from copies of
the scripted player on the current version. No tested setup kept enough of the
copied skill: see [`paddle_copy_start.md`](paddle_copy_start.md#results). The
study tested the noise and the input scaling. It did not test the critic warm-up
or the gentler learning rate that section 8 asks for.

Six reviewers each measured one part of the repository in scratch copies.
Four more then attacked their claims, and one of the four carried out the
removals together and ran the full test suite. Numbers come from commands run
at this commit unless a document is named.

## 1. Answers

1. **Close two of the five environments.** WallBall reached its goal and
   nothing planned needs it. The humanoid environment was barely tried, and
   the plan for humanoid doubles does not use it (closing it is **off, see the
   note at the top**). Keep PaddleTennis as the one active task, and BallBalance
   and BallBounce as cheap checks.
2. **There is a better structure, and it is small.** Give each open study one
   short file in `studies/` and one page in `docs/`. When its question is
   answered, delete the code and keep the page. The core code can stay as it
   is. Finished work left in live code is the problem: version 3 of
   PaddleTennis touched 51 files, and 19 of them belonged to finished studies.
   A rehearsal of the closures removed 31% of the Python, and every remaining
   test passed.
3. **Centralise two things: the training setup and the study code.** The best
   PPO settings exist only inside a chain of study tools. Eight study tools
   copy the same run, score and report code, and the copies have already lost
   checks.
4. **Fix three reproducibility gaps before the next study.** The number of CPU
   threads can change training results and is not recorded. A killed run cannot
   be scored. The study pages do not say which library versions they used.
5. **Close the October plans.** Four of their steps are still worth doing, and
   one waits for the next change of the observations. The rest are done,
   overtaken or not worth their cost.

None of this teaches PaddleTennis to rally. Only change 1 in section 7, and
the code for the study you choose in section 8, should come before the next
training study. The other changes can happen while it trains, if the training
uses its own clone.

**Words used below**

- *Second hit:* the policy touches the ball again in the same point. The shot
  need not land.
- *Rally return:* a shot that lands after the policy's first one in a point.
- *Forward-limit study:* 12 PPO runs of 3 million steps with a limit on
  forward paddle speed, which is now part of version 3
  ([`paddle_limit_runs.md`](paddle_limit_runs.md)).
- *Approach reward:* pays the paddle for closing in on the ball.
- *Noise floor:* keeps PPO's action noise from falling below 0.2.
- *Hold and crossing shaping:* extra pay for holding position after a swing,
  and for shots that cross the net.
- *Drill:* a switched-off option that starts points with a returned ball.
- *Golden digest:* a stored fingerprint of fixed test episodes. A test fails
  if anything in them changes. One golden file holds them all.
- *Protocol:* a fixed, numbered way to score a policy.
- *Performance gate, ladder certification, attribute schedules:* code that
  moves a WallBall run through harder stages.
- *Sealed seeds:* test episodes 4100 to 4199, which no policy has played.

## 2. Environments

| Environment | State | Verdict |
|---|---|---|
| PaddleTennis | The active task. After 983,040 steps from scratch, PPO makes 0.60 rally returns per episode on average over six seeds. The scripted player makes 4.45 | **Active** |
| BallBalance | PPO solved it: 750 of 750 on 20 held-out seeds (`DECISIONS.md`). Doing nothing scores 477. About 9 times as fast per step as PaddleTennis | **Keep** as the check that training works |
| BallBounce | A script makes 10.9 bounces, doing nothing makes 0. The README shows a trained agent, but no score or run of it is on record. One PPO run of 85 seconds reached 2.05 | **Keep** as the cheap contact check, with no further work |
| WallBall, 8 recipes | Rally goal met on 2 of 3 seeds. Last run 2026-08-01. Closed because a wall never returns a deep ball | **Close**, delete the code |
| HumanoidTennisCoop, 4 recipes | One training run of 25,000 steps in July, 1 success in 177 episodes. Scripts solve the first two stages | **Off, see the note at the top.** Close, delete the environment, its recipes and its notebook. Keep the robot and the court |

**One active environment is the right number.** PaddleTennis already accepts a
trained policy as its opponent, so self-play needs no new environment.
Doubles does: the referee knows two sides, not four players. Start that
environment when the rally goal is met, and keep PaddleTennis as its check.

### WallBall

- **All eight recipes can go.** One is solved and superseded, three were tried
  without success, two were never trained, and the last two are the finished
  campaign. No PPO run of any of them is on record.
- **They keep a lot of shared code alive:** the performance gate, ladder
  certification and attribute schedules in the trainer (2,161 lines), and
  about a quarter of `notebook_utils.py`. No planned step uses these.
  PaddleTennis refuses live changes to the settings a practice schedule would
  need.
- **Keeping the code does not keep the August policies usable.** The normal
  loading paths refuse them. Loading them by hand works silently and feeds
  them changed spin values. The commits that trained them still run on
  today's libraries: `5f38c82` for the goal rally, `877ca53` and `f8886e2`
  for the full baseline. Record those in the run index.
- **Keeping one recipe as a compromise is not worth it.** It would still need
  the 2,098-line environment, the gate and the certification.

### Humanoid tennis

- **Say "barely tried", not "failed".** The training profile was changed after
  that one run and never used again.
- **The strongest reason to keep it is weaker than it looks.** Humanoid
  doubles will need a CPU court with robots, a referee and contact events, and
  this is the only environment that joins them, with two robots. But the
  court, the referee, the contact sampler, the robot and its racket all stay,
  and so does the GPU speed test that nobody has run yet. What goes is the
  environment that ties them together, with its joint policy (58 actions),
  stages, promotion code, notebook and scripted exchange.
- **The 19.7 MB of robot shell files do not affect the physics.** Motion is
  identical without them. Videos then need the collision shapes made visible
  and opaque, which gives a plain grey mannequin.
- **The front page promises more than the plan.** About 106 lines of the
  README describe a training route that the project dropped in October.

## 3. Structure

The rule that would have prevented most of this: **when a question is
answered, its code leaves and its page stays.** Git keeps the code. Commit
`dfe644a` holds everything removed below. No tag is needed, as long as `main`
is never rewritten and pull requests are merged with merge commits.

```
src/courtside_dynamics/
  envs/          PaddleTennis, BallBalance, BallBounce, shared court and referee code
  run_configs/   one file per recipe, plus paddle_tennis_ppo.toml = "paddle-ppo/1"
  experiments/   run records, protocols, scoring (14 modules, no studies)
  training/      same place, without the WallBall staging and humanoid code
studies/         one short file per open study, and the shared kit
tools/           checks that are run again and again: golden digests, pass marks, probes
notebooks/       training, the campaign, re-scoring and the GPU speed test
docs/            one page per study with its evidence; docs/README.md lists every page
```

| Kind of work | Where it goes |
|---|---|
| A new study | `studies/<name>.py` and `docs/<name>.md`, with the plan committed before the first run |
| A change to the task that is only being tried | A small subclass of the environment, beside the study |
| A change that won | A new task version. One live version, older ones by commit |
| An option that lost | Deleted, not left switched off |
| A new measurement | The study's scoring or `paddle_diagnosis.py`. One new info key in the environment breaks 14 golden digests |

**Tried or checked, and not recommended:**

- **Splitting `experiments/` into `runs/` and `evaluation/`.** The December 21
  review proposed it to remove import cycles. Tried: 97 files change, four
  cycles stay, and `.gitignore` would hide a folder named `runs/`.
- **Moving the old study modules to `studies/`.** The same review proposed
  that. Moved code still has to be kept loading at every task version.
- **Splitting `train.py` (5,014 lines).** No recent change was hard because of
  its size.
- **The October experiment system** of TOML specs, a task registry and a
  verdict engine. Three of the eight December studies changed a class or a
  function, which such a file cannot hold. None used the planned statistics.
- **Moving closed documents to an archive folder,** or generating the index. A
  21-line test that every page has a row in `docs/README.md` finds a forgotten
  page, and the generator did not.

## 4. What to centralise

### The training setup

`run_configs/paddle_tennis_ppo.toml`, named `paddle-ppo/1`, holds the settings
of the six constant-rate runs in the forward-limit study: tuned PPO, the
approach reward and the noise floor. Its length is 983,040 steps, as the
[late-fall study](paddle_late_fall.md) decided, not the 3 million of those
runs. All 24 configurations of the last three studies were rebuilt from this
one file with no difference in any field.

- **Today the settings are spread over five study tools.** The PaddleTennis
  recipe trains SAC by default. Its PPO profile is described as "not yet
  probed", although it was tested on the previous task version and lost.
- **Do not make it the recipe default yet.** That breaks at least 44 tests,
  changes 13 golden digests, gives SAC a reward it was never tested with, and
  stops the campaign notebook at its first leg once the notebook points at the
  new code. A separate file costs one line in one test.
- **It needs `algo="PPO"`.** Without that, the file trains SAC and gives no
  warning. Change 1 should turn that into an error.
- **Its evidence is narrow:** six seeds on one task version, all with second
  hits on at least 10% of receiving points.

### The study code

`studies/_kit.py` (441 lines) holds what the study tools repeat: running,
scoring, seeds, rules, tables and the command line. A new study then
describes only its arms, seeds and rule.

| | December tools | On the kit |
|---|---|---|
| Study code | 218 to 375 lines | 97 for the forward-limit study (285 before), 50 in a simple example |
| Its own tests | 163 to 342 lines | none for the standard parts |

- **It reproduces a published result.** The report of the forward-limit study
  is byte-identical to the original.
- **It was run for real, but only in short runs** of about 24,576 steps. They
  and related checks found five faults in the first version. All five are
  fixed, and the fixed kit then ran from training to report.
- **One of those faults is in all eight December tools too:** a study file
  that was never added to git counts as clean, so evidence could name a commit
  without the study in it. It did no harm. Each study's commit contains its
  tool.
- **It saves fewer measurements than the old tools.** Ball count, swings,
  hitting depth, top speed, hit speed and commands are missing. Change 1
  should add them back, because the next study is about returned balls. Never
  write over a published evidence file with the kit.
- **It needs a clone of the repository.** The Colab notebooks install only the
  package, so they can use the PPO file but not the kit.
- **Scores from studies and from the protocols agree.** Two policies scored
  the same both ways on the same episodes. Compare numbers only on the same
  seeds.

## 5. Reproducibility

**What already works.** A December run was restarted from a clean copy of its
commit, on the same machine with the same libraries. It matched the original
log exactly for its first 57,344 steps, apart from the timing columns. Two
others matched as far as they were run. Replayed episodes equal the published
scores. All 102 run records are complete and come from clean commits.

| Gap | Fix |
|---|---|
| In the one run tried, two CPU threads instead of one changed the logged values slightly from the first policy update on. The effect on final scores was not measured. No run record says how many were used | Refuse a study run unless it uses one thread, and record the number |
| A killed run cannot be scored | A small command that calls `records.write_sync_manifest`, which makes the snapshots usable again, and marks the run as crashed |
| A run can end early without anyone choosing that: the recipe's patience, and a second guard that can act from 360,448 PPO steps | `paddle-ppo/1` has both switched off. The recipe and the notebooks still have them on, so do not use their defaults for a registered run |
| None of the eight newest study pages gives library versions or run time | A short "Reproduce" block on each page, a run ledger (102 rows, 80 kB) and a file with the exact versions. That file must name the CPU build of PyTorch and Ubuntu 24.04, because a newer system library changes some results |
| The policies existed only on a temporary machine | Sent to the owner on 2026-12-23 with scores, logs and settings. They stay out of git. Only the six late-fall runs load in the current PaddleTennis. The six plain-view runs load until change 2 removes their view. All others, the forward-limit runs included, need the commit named in `runs.jsonl` |
| Nothing runs the check that PPO still learns BallBalance | Add it to the weekly CI run. It took about 6 minutes when last recorded |

A rerun on another machine or with other library versions was not tried.

## 6. The October plans

The two designs of 2026-10-16 have 24 steps, M0 to M13 and L0 to L9.

| Status | Steps |
|---|---|
| Done | M0 to M3, L0 to L3 and, as change 6 found, the serve draw of M10 |
| Still worth doing | M8 (retire the humanoid environment: **off, see the note at the top**), L7 (delete finished options: change 5, open), M13 (start PPO from a teacher: **first study done, see the note at the top**) with M9's critic warm-up (open) |
| Only with the next observation change | M5 (named observations) |
| Dropped or overtaken | M4, M6, M7, the rest of M10, M11, M12, L4, L5, L6, L8, L9 |

**Keep these open questions from the dropped steps:** two time conventions and
a reward paid at time-outs still bias training by an unknown amount, and
Colab's golden digests were never recorded.

**Keep these rules:** one parent and one change per study. The rule for the
verdict is fixed before the first run. Compare only within one task version.
Never judge on the seeds used for selection. Open the sealed seeds once. Train
no humanoid on CPU.

## 7. Recommended order

Each row is one pull request. "Rehearsed" means that commits exist on top of
`dfe644a`, in `cleanup_rehearsal.zip`, which was sent to the owner with the
policies. The full test suite passed after changes 2, 3 and 4 together. It was
not run after change 2 or 3 alone, so every pull request needs its own full
run.

| # | Change | What it gives | State |
|---|---|---|---|
| 1 | The PPO file, the kit with its missing measurements, the one-thread check, the command for killed runs and the weekly BallBalance check. The ledger, the versions and the "Reproduce" blocks | The next study starts from one setup and can be repeated | **Done.** Before it: kit and file written, 138 targeted tests pass. The full suite was not run with them. The rest is small |
| — | **Write and start the next training study** | Progress on rallies | **Done:** the [copy study](paddle_copy_start.md). Before it: needs the choice in section 8. A start from a copy also needs new code, as one more pull request |
| 2 | Delete the finished studies: 23 modules in `experiments/` and the December tools. The forward-limit study stays, on the kit | 19 of the 51 files that version 3 touched are gone | **Done.** Before it: only after change 1, because the run commands are written only in the tools that go. Rehearsed with an earlier kit that still held the plain-view and late-fall studies |
| 3 | Delete WallBall and its staging code. README and the training notebook stop pointing at it | 8 recipes and 2,161 lines of trainer code nobody uses are gone | **Done** |
| 4 | **Off, see the note at the top.** Delete the humanoid environment and drop the robot shells. README, `index.html` and the package description call humanoid tennis the long-term goal, not something the package contains | With changes 2 and 3, the package shrinks from 9.35 to 0.46 MB. A cap on the MuJoCo version can be reviewed | Rehearsed, except the text |
| 5 | **Open, not decided.** Delete finished PaddleTennis options: hold shaping, crossing shaping, demonstration SAC and five one-off tools | A smaller task to carry into the next version | Rehearsed. 16 golden tests fail until the golden file is recorded again, and nothing else fails |
| 6 | Close the October plans in writing. Add the seven missing studies to `DECISIONS.md` and the test for the index | One place that says what was tried | **Done** |

**Measured effect of changes 2 to 4 together,** as rehearsed:

| | Before | After |
|---|---|---|
| Python lines | 115,664 | 79,537 |
| Tests | 2,751 | 1,872 |
| Recipes | 15 | 3 |
| Environments | 5 | 3 |
| Tracked files | 37.0 MB | 15.5 MB |
| Full test suite | 2,750 passed, 1 skipped | 1,871 passed, 1 skipped |

No golden digest was re-recorded, and short SAC and PPO training gave
identical results before and after. Tests of shared code moved to the
environments that stay. **Do not expect faster tests:** the saving was 14% in
one paired run, less than the difference between two runs of the same code.

## 8. Decisions for the owner

1. **Approve changes 1 to 4 and 6?** Recommended: yes, with change 1 first.
   - *Removed from `main`* (the humanoid part is **off, see the note at the
     top**): two environments, 12 recipes, the notebook
     `humanoid_tennis_training.ipynb`, 23 study modules and the eight December
     tools. The forward-limit study stays, rewritten on the kit.
   - *Changed:* `sb3_training.ipynb` starts with BallBalance.
   - *Kept:* all pages and evidence files. The deleted code stays at commit
     `dfe644a`.
   - *Your part:* merge each pull request with a merge commit, not a squash.

2. **What comes next for rallies?** This also decides whether the drill stays.
   - *Start PPO from a copy of the scripted player.* **Done, see the note at the
     top.** This was written before the study. Recommended, because the copies
     rally far better than anything trained from scratch. On the previous
     version two copies made 2.73 and 3.50 rally returns per episode, against
     0.31 for the best run from scratch. On the current version the best run
     from scratch makes 2.00 at 983,040 steps, so the lead may be
     smaller, and no copy has been made on it yet. **PPO then made the first
     copy worse:** 458,000 more steps took it from 2.73 to 1.57. The study must
     therefore test whether a critic warm-up or a gentler learning rate keeps
     the skill. I would not count these runs toward the goal of second hits
     from scratch.
   - *Practise points that start with a returned ball.* The drill stays. A
     similar idea in WallBall was learned but did not carry over to the serve.

3. **Approve one new recording of the golden file for change 5?** Recommended:
   yes, but after decision 2, so the file changes once. Hold shaping failed in
   August, crossing shaping did not help in December, and no recorded run used
   demonstration SAC. If you approve:
   - Two info values that are always zero disappear. With them left out on
     both sides, all 11 remaining PaddleTennis digests are equal.
   - The scoring protocols are renamed from v5 to v6. They play the same
     episodes, so their scores compare directly.
   - A saved run that used a removed option needs commit `dfe644a`.
   - Three more things belong in the same change, or the file changes again:
     whether the drill goes, whether the old rule that lets volleys count goes,
     and whether to replace three `np.hypot` calls. The last one makes the
     digests equal on Ubuntu 26.04 too. None of the three was rehearsed.
   - Added after change 2: whether the command-limit cost of PPO goes
     (`action_bound_cost` and `action_bound_ramp_steps`). Only a deleted tool
     set it, no weight passed its test, and the golden recipe file names it.

**Left over from the overnight report.**

- **The tag is no longer needed.** `paddle-tennis-ground-2-final` was meant to
  mark commit `a614266`, which is part of `main`. Change 6 put the commit in
  the docs instead.
- **The final check on the sealed seeds is still open.** If you want it, its
  plan should be written before change 5 and name the protocol.

## 9. Not checked

- Full-length training through the new kit, and any of this in GitHub's CI or
  on Colab.
- The full test suite with the final kit, alone or together with the rehearsed
  removals. Deleting the plain-view and late-fall studies was not tried.
- MuJoCo 3.16 or newer, and running the removals on Python 3.11 or 3.12.
- The August policies themselves. A stand-in saved with the August code was
  used.
- Whether SAC learns on `paddle-tennis-ground/3`.
- Whether today's PPO settings could learn any humanoid stage.
