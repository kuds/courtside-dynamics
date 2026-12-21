# PaddleTennis validation before the PPO pilot

**The corrected task and reporting path passed the engineering checks.**
These short training runs do not establish learning. Neither checkpoint
met the historical campaign bars. The registered campaign decision stays
under review because these budgets do not supply its scheduled history.

## Reproduce the checks

Use [c1006a0](https://github.com/kuds/courtside-dynamics/tree/c1006a0eb166ca8f23d1a88239a78ff6fa54328b)
with the training and media dependencies. The measured Linux CPU run
used Python 3.12.16, MuJoCo 3.15.0, NumPy 2.5.5 and EGL.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MKL_CBWR=COMPATIBLE MUJOCO_GL=egl PYTHONPATH="$PWD/src"
out="$(mktemp -d)"
python tools/paddle_control_check.py \
  --reference tests/fixtures/paddle_controls_4629d55.jsonl > "$out/controls.jsonl"
python tools/paddle_pipeline_check.py "$out/runs"
python tools/paddle_pipeline_check.py "$out/runs" --resume
python tools/paddle_pipeline_check.py "$out/runs" --recheck
```

The first pipeline command trains and scores both algorithms. Resume
enters the campaign at scoring and regenerates the artifacts of a
completed leg. The last command verifies the result without writing.

## Reconcile the scoreboard with the events

The [original reference](../tests/fixtures/paddle_controls_4629d55.jsonl)
was measured on [4629d55](https://github.com/kuds/courtside-dynamics/tree/4629d551a36d652933660840903047e63e1d8466).
The v4 audit checks the same seeds 1000–1005, three first serves per
side. Every control ran six episodes of 1,500 steps. Each had a partial
point at the horizon. The point ledger includes those partial points
and distinguishes legal hits from returns confirmed by a landing.
All nine reward components reconcile with each step and episode.

| Controller | Legal A hits | Confirmed A / B | Second or later A | Successes | Completed faults | Task reward |
|---|---:|---:|---:|---:|---:|---:|
| Scripted | 41 | 34 / 36 | 24 | 6/6 | 4 | 66 |
| Zero | 0 | 0 / 18 | 0 | 0/6 | 41 | −23 |
| Parked | 0 | 0 / 18 | 0 | 0/6 | 36 | −18 |
| Random | 0 | 0 / 17 | 0 | 0/6 | 44 | −27 |

All stored reference episode fields and checked aggregates matched.
The scripted controls ignore spin, and random actions have their own
generator. With training aids enabled, the scripted reward was
81.692644. Parked play still earned −18, with no retained advance.
The first-server field increases the metric count from 132 to 133.
Its mean is 0.5. The final point can start with a different server.

### One-point B feeds

Six identical openings per control isolate the effect of making contact.
Weak and full swings both stay on the centerline. Weak uses half the
commanded forward stroke.

| Controller | Legal A hits | Confirmed A | Mean training reward | Mean task reward |
|---|---:|---:|---:|---:|
| Parked | 0 | 0 | −1.000000 | −1.000000 |
| Weak | 4 | 0 | −0.883336 | −1.000000 |
| Full | 6 | 4 | 0.508086 | 0.166667 |
| Scripted | 30 | 28 | 9.877286 | 7.833333 |

The training rewards increase in that order. The task score ties the
first two controls because neither produced a confirmed return.
Halving only the 10 cm follow-through instead of the forward stroke
yielded 0.675074 training and 0.333333 task reward, above the full
swing on this small block. The ranking depends on stroke definition.

## Verify each saved policy and its normalization statistics

All four snapshots matched every one of their 133 in-loop metrics on
offline replay. Each confirmation block contained the same metric
keys. Training seed 17 used separate selection and confirmation starts
of 1,000,017 and 1,100,017. Three diagnostic episodes starting at 5200
were used for reporting only. Means below are rounded.

| Algorithm | Step | Updates at evaluation | Episodes per block | Selection reward | Confirmation reward | Selected |
|---|---:|---:|---:|---:|---:|---|
| SAC | 3,072 | 2,944 | 30 | −3.3333 | −3.1333 | Yes |
| SAC | 6,144 | 6,016 | 30 | −3.5000 | −3.4000 | No |
| PPO | 2,048 | 1 | 3 | −6.0000 | −5.3333 | No |
| PPO | 4,096 | 5 | 3 | −4.0000 | −4.0000 | Yes |

SAC finished at 6,144 gradient steps and PPO at eight optimization
epochs. The final update happened after the last evaluation. The
checker verified model and normalizer bindings, selection and
confirmation, run manifests, progress, CSV, NPZ, TensorBoard,
diagnostic records and reports. It decoded the training and
selected-policy videos. Fresh execution, resume and read-only
recheck selected the same steps for runs `SAC-07abae1f` and
`PPO-70880811`.
