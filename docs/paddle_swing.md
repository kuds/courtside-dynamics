# Does a shorter forward swing improve first returns?

In the [checkpoint comparison](paddle_selection_results.md) the later
straight-2 policy reached 19 of 97 incoming serves legally, yet 12 of
those shots went long. Phase 5E tests whether reducing the requested
forward travel after a playable bounce can preserve contact and improve
placement. It uses the scheduled snapshot at **983,040** and its matched
observation statistics. No training or environment changes are involved.

## Intervention fixed before the diagnostic run

Play deterministic PPO on the standard, full-variation, unshaped
`paddle-npoint@v4` task. A is the policy. B is the scripted opponent.
Compare the original commands with **75%, 50% and 25%** of requested
forward travel. The primary comparison is **50% minus original** for
the share of B-served points where A's first legal shot lands in bounds.
The other two settings explore how sensitive that result is to swing size.

On the first incoming ball of each point, wait for one bounce on A's
side with A still expected to return. Until A hits or the point ends,
map the policy's x command to its physical target. If that target is
ahead of the observed paddle position, apply the following adjustment
at each control step.

```text
new target x = observed x + fraction × (original target x − observed x)
```

Respect the workspace and invert the action mapping around the home
position. Preserve retreat commands, lateral and vertical targets, and
all later exchanges. This changes commanded distance. The paddle's
speed and the policy's responses to new observations can still vary.

## Two ways to measure the effect

1. **Same approach, seeds 5200–5229.** Record all original observations,
   actions and point boundaries. For each point with a forward command
   in the eligible window, reset the episode to the same seed and first
   server. Replay the original actions up to that command. Require exact
   agreement with every observation through the first intervention.
   Apply one treatment to that point and let the policy respond to the
   altered state. Stop recording at the point's own end or the original
   episode horizon. Repeat for every treatment. Points without a changed
   action keep their original outcome. These replays are separate
   alternatives for each opportunity. Their end times do not form a new
   continuous episode.
2. **Continuous play, seeds 5230–5259.** Run each setting throughout all
   30 episodes on a separate block. Pair by seed and initial server.
   A changed shot can affect the next feed and how many points fit in
   the episode. Use each setting's own point total.

Both blocks use designated diagnosis seeds and alternate initial servers
A then B. Preserve the 1,500-step clock. Count all points, including
unplayable and unfinished ones, and split the two roles. Check first
landings against the environment's confirmation counters. Report legal
hits, crossings, landings, second hits and how many original long shots
turn into landings or misses. A long shot lands beyond the 6.5 m baseline.
A shot still in flight at timeout has no landing.

For rate differences resample whole matched episode indices 10,000 times
with NumPy seed 732. Pool counts before division and use the 2.5th and
97.5th percentiles of valid differences. These intervals describe one
checkpoint on calibration feeds. They cannot establish improvement on
independent runs. The experiment does not select a new default.

## Reproduction

The code of this study is no longer in `main`. For the commands below, check
out commit `a614266`.

Use a clean checkout with the training dependencies and the original
evaluation software versions. From the repository root use the extracted
`study` directory from `paddle-phase5e.zip` or the earlier `paddle-phase5d.zip`.
Choose a new output path.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MKL_CBWR=COMPATIBLE
module=courtside_dynamics.experiments.paddle_swing
study=/path/to/study
out=runs/paddle-swing
python -m "$module" freeze "$out" --study "$study"
python -m "$module" run "$out" --study "$study" --workers 4
python -m "$module" recount "$out"
```

Freeze checks the archived selection, run manifest, model and normalizer.
Run verifies the registration again before simulation and preserves the
first attempt. Recount reads the recorded point data, verifies the input
digests and recalculates the results without loading the policy.
