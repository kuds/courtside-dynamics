# Overnight report: PaddleTennis, 2026-12-23

Written for 7 a.m. CST (13:00 UTC). Everything is on the branch
`claude/loving-fermi-dd8gyk`. Nothing is merged into `main`, and no pull
request is open for this branch. Updated at 16:31 UTC with the last two results,
the runs without labels and the learning rate that falls later, and with
corrections from a second review.

**Later the same day** the branch was merged as #108, and the notebooks then
moved to the new version. The rest of this page is as it was before that.

**2026-12-24:** the tag in point 1 below is no longer needed. Commit `a614266`
is part of `main` and keeps the old version. The test that step 3 of the
[next steps](#next-steps) suggests is done: PPO started from copies of the
scripted player, and no tested setup kept enough of their skill
([`paddle_copy_start.md`](paddle_copy_start.md)). A gentler learning rate was not
part of it.

## In short

- **PPO now makes second hits reliably from scratch.** A second hit means that
  the policy touches the ball a second time in a point. All six training seeds
  do this on 15-48% of the points they receive. The bar is 10%, and the rule
  needed five seeds. The version before managed three of six. Second hits are
  also easier now, so this does not prove that PPO learns better.
- **It still rallies very little.** A second hit need not land, and two of the
  six policies almost never land one. On average they land 0.47 shots per
  episode after the first one in the same point (rally returns). The scripted
  player lands 4.45.
- **The new version is finished:** `paddle-tennis-ground/3`, with an even
  bounce, more room behind the baseline and a limit on forward speed. It is on
  the branch, and the full test suite passes here.
- **Balls that the opponent returns are the next problem.** Two of the six
  policies almost never land one. They hold the paddle still when they hit it.
  Hiding the inputs that tell a serve from a return gave no clear improvement,
  so they stay.
- **The next runs from scratch stop at about 1 million steps,** by a rule set
  before the test. More training did not reliably improve play, with a constant
  learning rate or one that falls later. With the later fall three of six seeds
  did improve a lot, so longer runs may still turn out to be worth it.

## What needs you

1. **Please push the tag for the old version,** before the branch is merged and
   deleted. GitHub refused it from here (403). Policies trained on the old
   version work only with code from before the change, and the tag keeps that
   code.

   ```
   git fetch origin claude/loving-fermi-dd8gyk
   git tag -a paddle-tennis-ground-2-final a614266 -m "Last version of PaddleTennis as paddle-tennis-ground/2" -m "Tested with Python 3.13.18, MuJoCo 3.15.0, NumPy 2.5.5, Gymnasium 1.4.0, Stable-Baselines3 2.9.2 and PyTorch 2.16.0 (CPU)."
   git push origin paddle-tennis-ground-2-final
   ```

2. **May I open a pull request for this branch?** I recommend it. CI does not
   start by itself on a branch without one, so it has not checked any of this
   yet. You could also start it by hand from the Actions page. The pull request
   would hold every commit since #107, and merging it replaces the old version
   of the task. The last step of the approved plan, pointing the notebooks at
   the new version, waits for that merge. Please merge it with a merge commit,
   as the earlier ones, and not a squash. The study pages name commits of this
   branch, and a squash would lose them when the branch is deleted.
3. **When should the sealed seeds 4100-4199 be used?** These are test episodes
   that no policy has played, kept for one final check. Now that all six runs
   pass the bar on other episodes, a final run with a fixed plan makes sense.
   They already passed it after about 1 million steps, with 20-74%, so it can
   be that short. It needs new training (see [Limits](#limits-and-problems)).
   I would run it with last night's tools, which switch early stopping off. In
   the normal recipe early stopping can still cost such a run its verdict.
4. **Does a policy that starts as a copy of the scripted player count toward
   the second-hit goal?** This is less pressing now that PPO gets there from
   scratch. I would count only runs from scratch, and use copies as a tool to
   get to rallies.

## Results

### Forward control: the limit went in

24 runs of about 1 million steps, eight seeds for each control. A run
*learned* if at least 20% of its first shots land in when it receives.

| Forward control | Runs that learned | First shots in, receiving | Second hits, receiving | Rally returns per episode |
|---|---|---|---|---|
| Position, as before | 2 of 8 | 15.8% | 5.8% | 0.00 |
| **Speed limit of 4.75 m/s (chosen)** | **7 of 8** | 64.2% | 33.8% | 0.26 |
| Speed command | 4 of 8 | 29.2% | 8.5% | 0.00 |

Details: [`paddle_control_test.md`](paddle_control_test.md).

### Long runs: second hits are reliable with a constant learning rate

12 runs of 3 million steps on the new version, six new seeds for each
learning rate.

| Learning rate | Seeds with 10% second hits or more | Verdict | Shots landed per episode, 1M / 2M / 3M | Rally returns per episode, 3M |
|---|---|---|---|---|
| **Constant** | 6 of 6 | **Reliable** | 2.51 / 2.54 / 2.36 | 0.47 |
| Falling from the start | 4 of 6 | Not reliable | 1.34 / 1.66 / 1.70 | 0.38 |
| Scripted player | – | – | 5.74 | 4.45 |

- **Neither rate clearly makes more rally returns,** so the simpler constant
  rate stays.
- **With the constant rate the last 2 million steps bring no gain in landed
  shots on average.** Against serves, five of six seeds get worse. On returned
  balls two seeds clearly improve and one gets clearly worse.
- **With the falling rate two seeds never learn to land a shot.** Of the four
  that learn, two clearly improve after 1 million steps and two stay about the
  same.

Details: [`paddle_limit_runs.md`](paddle_limit_runs.md).

### Returned balls: two ways to fail

I replayed eight trained policies ball by ball, 30 episodes each. They come
from seven runs, one of them at two stages.

- **Some do not swing.** Three policies land 0-4% of the returned balls. In
  79-100% of their hits the paddle is almost still or moving back, although
  they swing at every serve that they hit.
- **Others miss the ball or arrive late.** The other five miss 28-46% of the
  returned balls. They land most of those that they hit within 0.2 seconds of
  the bounce.

The observation tells the policy whether a ball is a serve or a return. I
labelled returned balls as serves for seven of the policies. The three that
hardly land one went from 0%, 0% and 4% to 39%, 20% and 11%. Of the other four
one did better, one did worse and two stayed about the same. So the label
decides part of what some policies do. Most of these replays led to the next
experiment.

### Playing without the labels: no clear difference

Six more runs repeat the six constant-rate runs with the same seeds, but
without the ten inputs that label a ball. The plan compares them at 2 million
steps by the returned balls landed per episode.

| Seed | 1 | 2 | 3 | 4 | 5 | 6 | Average |
|---|---|---|---|---|---|---|---|
| With the labels | 1.40 | 0.00 | 2.13 | 2.85 | 0.01 | 1.19 | 1.26 |
| Without them | 2.37 | 0.26 | 0.00 | 0.00 | 0.94 | 2.04 | 0.93 |

- **By the rule there is no clear difference:** PPO without the labels is ahead
  in four pairs, and five were needed. The labels stay.
- **One of the four wins is small.** In seed 2 it lands more returned balls but
  far fewer shots in all, 0.41 per episode against 1.17. Over all six seeds it
  also lands fewer shots, 1.56 against 2.54.
- **Without the labels two seeds land no shot at all.** With them, those two
  seeds are the best.
- **At 3 million steps the picture is the same.** Without the labels only three
  of six seeds pass the bar for second hits. With them all six do.

Details: [`paddle_plain_view.md`](paddle_plain_view.md).

### A learning rate that falls later: better, but the extra steps are unproven

Six runs repeat the constant-rate runs, and lower the rate to 0 only after the
first million steps. Up to there both arms are the same runs.

| Shots landed per episode, average of six seeds | 1M steps | 3M steps |
|---|---|---|
| Constant rate | 2.51 | 2.36 |
| Falls after 1M | 2.51 | **2.75** |

- **The later fall is better by the rule:** it lands more in five of the six
  pairs. With six open pairs chance alone does that 11% of the time.
- **The extra steps have not shown their worth.** Three of the six seeds land
  clearly more at 3 million steps than at 1 million, and three land a little
  less. The rule needed five. The average is higher, but six seeds cannot
  settle that.
- **The next runs therefore stop at about 1 million steps** (983,040), a third
  of the cost. A run that goes on for a reason should lower its rate.
- **Two seeds never learn to land a returned ball.** They land serves, but no
  returned ball at 1 million steps and none at the end.

Details: [`paddle_late_fall.md`](paddle_late_fall.md).

## Checks

- **New version:** the full test suite passed when I added it to this branch
  (2,719 tests). Two independent reviewers compared it with the trial version
  used for training. Under the normal rules they found no difference in about
  226,000 recorded steps. One optional rule set, which no run here uses,
  gives the scripted opponent more room.
- **Studies:** every plan was committed before its first run. Reviewers
  checked both follow-up plans before launch and recomputed the published
  long-run results. They found all numbers right and several sentences too
  strong, which I corrected. Another reviewer did the same for the first version
  of this report. The last two results were checked in the same way after the
  update: one average was off by 0.01, and I corrected several sentences.
- **Everything together:** the full suite ran again after the last results, on
  a clean copy of commit `dee5fe9`. 2,750 tests pass and one is skipped, because
  it needs a graphics context. The type and style checks pass too.

## Limits and problems

- **Scores do not compare between the two versions of the task.** The ball,
  the court and the control changed together, so the gain cannot be credited
  to one of them.
- **The policies of the control test and the 12 long runs do not load in the new
  version.** They were trained on a trial copy that plays the same but has
  another name, and need commit `eb0d433`. The 12 later runs used the new
  version itself.
- **Only the scores of last night's runs are in the repository.** The policy
  files are in this machine's temporary folder and are lost with it, but the
  same seeds recreate them.
- **Six seeds find only large effects.** "No clear difference" does not mean
  "no difference".
- **One CI job may show red, and it does not block the merge.** The job "golden
  digests (ubuntu-latest canary)" replays short episodes on GitHub's newest
  Linux image, where a newer C library changes some results slightly. The new
  version changed which cases differ, so I updated its list from a test here.
  Only a real CI run can confirm it.
- **My first launch of the long runs was refused before training** because of
  an import order. I fixed it, and no run was lost.

## Next steps

1. **Merge the branch** once CI passes, then point the notebooks at the new
   version.
2. **Stop new runs with this setup at about 1 million steps,** as the plan
   decided. I suggest using the time for more seeds when two setups are
   compared, because six pairs miss many real differences. Longer runs, with a
   rate that falls late, still make sense for a setup that learns slowly.
3. **Then work on rallies.** I suggest starting PPO from a copy of the scripted
   player on the new version. On the old version such copies made 2.73 and 3.50
   rally returns per episode, against 0.31 for the best run from scratch. More
   training with PPO then wore one of them down to 1.57, so the test must show
   whether a gentler learning rate keeps the skill.
4. **Or let some training points start with a returned ball,** so that PPO
   practises them more. The task already has a switched-off option for that, on
   points that the policy receives. It needs newly recorded situations, because
   the new version refuses the old files. I found no training run that has used
   it.
5. **Fix the two larger reporting gaps** from the review of the whole
   repository: a run that is killed cannot be scored, and early stopping can
   cost a registered run its verdict. The first one got in my way tonight.
