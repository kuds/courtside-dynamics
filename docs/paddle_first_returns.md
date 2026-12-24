# Where the first PaddleTennis return fails

The [PPO pilot](paddle_pilot_results.md) left two questions. Does the
paddle get close enough to the incoming ball, and what happens to shots
that start with a legal hit? The diagnosis CLI and scheduled probes now
record each point's `first_return` and the same role totals in
`first_returns`. Physics, training reward and selection are unchanged.

## Calibration on the two selected policies

I replayed the verified pilot checkpoints and a scripted control on
diagnosis seeds 5200–5229. Each played 30 continuous 1,500-step episodes,
alternating first server A then B. This is a calibration block, separate
from the pilot's fresh evaluation. More successful rallies leave time
for fewer points, so the number of receiving opportunities differs.

| A receiving | B serves (partial) | Contact | Legal hit | Crossed toward B | Landed in B |
|---|---:|---:|---:|---:|---:|
| Pilot 1 at 688,128 | 105 (14) | 11 | 11 | 7 | 0 |
| Pilot 2 at 884,736 | 102 (16) | 21 | 21 | 19 | 0 |
| Scripted control | 28 (11) | 27 | 27 | 27 | 26 |

| Median on B serves | Closest gap on second-bounce misses | Bounce to hit | Approach angle | Paddle speed toward B | Landing depth |
|---|---:|---:|---:|---:|---:|
| Pilot 1 | 1.12 m (81) | 110 ms | 32.1° | 12.15 m/s | 16.99 m (6) |
| Pilot 2 | 0.59 m (65) | 108 ms | 38.4° | 11.87 m/s | 19.77 m (19) |
| Scripted control | No samples | 72 ms | 23.7° | 5.07 m/s | 3.86 m (27) |

Timing, incidence and speed use the first legal hits in the first table.
Of 32 legal first hits by the learned policies, six failed to cross, one
was still in flight at timeout, and **all 25 recorded landings were beyond
the 6.5 m baseline**. Some shots were also wide. The timing and speed
differences suggest checking stroke control separately from positioning.
They do not establish a cause. The face was fixed at 10° for all players.

## Read a point

- **Contact** counts a rules-processed racket event for A, including a fault.
  A legal hit requires credit from the rules engine. Only the first legal
  A shot can earn the crossing and landing flags. Later shots cannot
  overwrite them. Both server splits include partial points. A shot still
  in flight has outcome `open`, with no landing credited.
- **Position** uses the horizontal gap between the first playable bounce
  and the paddle head at the end of its control step. A relaunch nudge
  uses the prior pose. The closest gap measures 3D center distance on
  available 10 ms control boundaries after that bounce and before contact
  or point end. It excludes relaunches. This sampled distance does not
  measure surface clearance.
- **Timing** uses the difference between bounce and hit physics substeps.
  **Approach angle** uses the ball velocity relative to the paddle just
  before the hit's control step. Zero degrees means head-on against the
  face normal. Positive forward velocity moves toward B. The paddle has
  three translation controls. Its pitch is fixed by the model.
- **Landing** records depth from the net into B's half and signed lateral
  position in metres. Each median includes its own sample count in JSON.
  Missing measurements are null. The text report omits empty groups.

## Reproduce the comparison

`main` has a newer version of the task and gives other numbers. For the
commands below, check out commit `a614266`.

Use the training dependencies and the extracted Phase 4 pilot archive.
The CLI checks the saved policy and observation statistics. Omit `--json`
for a text summary.

```bash
probe=tools/paddle_tennis_diagnosis_probe.py
args=(--alternate-first-serve --seed-start 5200 --episodes 30 --json)
python "$probe" --oracle "${args[@]}" > oracle.json
for job in pilot-1 pilot-2; do
    python "$probe" --model "bounded-ppo/$job/train/model/best_model.zip" \
        "${args[@]}" > "$job.json"
done
```
