# PaddleTennis: the 102 training runs of December 2026

Kind: **Run ledger**, 2026-12-24. It lists runs that are finished and does not
change.

**Eight studies trained 102 PPO policies between 2026-12-21 and 2026-12-23.
This page and the two files below hold what is needed to train them again from
this repository.** The one exception is the command-limit cost study, which
continues two policies that are not in git.

- [`paddle_december_runs.jsonl`](paddle_december_runs.jsonl) has one line per
  run.
- [`constraints/studies-2026-12.txt`](../constraints/studies-2026-12.txt) has
  the exact library versions, with the CPU build of PyTorch.

The commands are at the end of each study page.

| Study | Repeat it | Commit | Runs | Steps per run | Hours per run | Hours in all |
|---|---|---|---|---|---|---|
| Reach reward, `reach` | [`paddle_reach_reward.md`](paddle_reach_reward.md#reproduce) | `08f9f3c` | 12 | 983,040 | 0.2-0.3 | 3.1 |
| Shot reward and noise floor, `shot` | [`paddle_shot_reward.md`](paddle_shot_reward.md#reproduce) | `7b028c9` | 12 | 983,040 | 0.3 | 3.9 |
| Long runs, `long` | [`paddle_long_runs.md`](paddle_long_runs.md#reproduce) | `b7ba000` | 6 | 3,006,464 | 1.8 | 10.9 |
| Command-limit cost, `bound` | [`paddle_bound_cost.md`](paddle_bound_cost.md#reproduce) | `673ef00` | 24 | 983,040 | 0.5-0.6 | 13.5 |
| Forward controls, `control` | [`paddle_control_test.md`](paddle_control_test.md#reproduce) | `b37b59b` | 24 | 983,040 | 0.3-0.4 | 9.0 |
| Forward limit, `limit` | [`paddle_limit_runs.md`](paddle_limit_runs.md#reproduce) | `eb0d433` | 12 | 3,006,464 | 1.2-1.8 | 17.0 |
| Plain view, `plain` | [`paddle_plain_view.md`](paddle_plain_view.md#reproduce) | `f142b50` | 6 | 3,006,464 | 1.9-2.0 | 11.6 |
| Late fall of the learning rate, `late` | [`paddle_late_fall.md`](paddle_late_fall.md#reproduce) | `16e376c` | 6 | 3,006,464 | 1.9-2.0 | 11.6 |

The hours are training time. Scoring took 4 to 19 minutes more per run, read
from file times and not in the ledger. The computer had four cores. Up to four
jobs ran at once, and up to six in the last two studies.

## What a line says

| Field | Meaning |
|---|---|
| `study`, `job` | The study and the name of the job in its tool |
| `commit` | The code that ran. All 102 runs came from a clean clone |
| `seed`, `steps` | Training seed and environment steps |
| `start` | The policy the run continued from, or `null` for a start from scratch |
| `threads`, `threads_source` | CPU threads, and [how that is known](#one-cpu-thread) |
| `started`, `seconds` | Start in UTC, and training time |
| `task_id`, `env_class` | The task version and the environment class |
| `run_id`, `versions` | As in the run's own record |
| `config_sha256`, `final_model_sha256`, `final_vec_normalize_sha256` | SHA-256 of `config.json`, `final_model.zip` and `vec_normalize.pkl` |
| `snapshot_983040_sha256` | SHA-256 of the policy file saved at 983,040 steps of this run, just before that step's update |
| `final_weights_sha256` | SHA-256 of `policy.pth` inside `final_model.zip` |

The trained policies are not in git, and the owner holds them. That is the
final policy of every run. Of the policies at 983,040 steps the owner has those
of the forward-limit, plain-view and late-fall runs and of the long runs
`seed-3` and `seed-4`.

## One CPU thread

The number of CPU threads can change training results, and **no run recorded
it.** The run folders and logs do not say how many were used. The ledger says 1
for these reasons:

- The instructions in each tool set `OMP_NUM_THREADS=1` and
  `MKL_NUM_THREADS=1`.
- So did all eight scripts that started the jobs, and each was written before
  its study's first run. They are not in the repository.
- Ten runs, at least one from each study, were started again with one thread,
  and all ten gave [the same log](#what-was-checked). With two threads, the two
  runs tried already differed after the first policy update.

So the number is checked for these ten runs and inferred for the other 92.

## How to compare a repeat

- **By scores.** Each page ends with a `cmp` against the published evidence. An
  exact repeat gives the same file.
- **By weights.** This gives `final_weights_sha256`:
  `unzip -p JOB/train/model/final_model.zip policy.pth | sha256sum`. In
  December, 12 pairs of runs trained in the same way for their first 983,040
  steps. Each pair had equal weights there, although it ran at two commits.
- **Not by the other hashes.** A saved model contains the time of saving, and
  `config.json` the folder of the run, so their hashes are new each time. They
  only identify the original files.

## What was checked

On 2026-12-24, with the libraries and the system version of the December runs:

- **The start of ten runs.** Each was stopped after about 75 seconds, at
  49,152 or 57,344 steps. Every logged value but the timings equals the
  original log. One of them used a new environment built only from the version
  file, with packages from a local cache.
- **One job to its end.** `s3-start`, which scores a policy and trains nothing,
  gave a score file identical to the original.
- **The commands on the pages.** The job names they give are the published
  ones, and the part after the last job was run as written.
- **All eight reports.** From the original job folders, each tool at `dfe644a`
  writes exactly the published evidence file. It does so at the study's own
  commit too. The pages use `dfe644a` because there the reach tool prints the
  published tables and the plain-view tool finds the scores it compares with.
- **The files of all 102 runs** against their hashes.

**Not checked:** a full-length repeat of any run, another kind of computer, and
the download of the listed versions from the internet.
