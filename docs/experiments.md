# Run records, manifests, the run index and offline re-scoring

Living reference for `courtside_dynamics.experiments` (design L1 to L3
in [`design_campaign_structure_20261016.md`](design_campaign_structure_20261016.md),
M3 in [`design_env_ladder_and_structure_20261016.md`](design_env_ladder_and_structure_20261016.md)).
Records, manifests, verification, the index, snapshot indexes, score
files and `select()` need neither Stable-Baselines3 nor torch, so they
run without the `train` extra; scoring a model (the harness, `rescore`,
`probe`) loads the training stack.

**The rule:** each run directory's own files are the source of truth.
The index is derived from them and regenerated whole, never appended to
(two Colab sessions co-appending one Drive file is how an index goes
wrong).

## What a run directory says about itself

| File | Written | Says |
|---|---|---|
| `run_record.json` | By `train()` at start (`running`), rewritten on every terminal path | What ran and how it ended (`courtside-run-record/2`): status `completed`, `early_stop`, `interrupted` or `crashed` with a `stop_reason`; budget; algorithm; task fingerprints; comparability key (its `eval_protocol` with the device the in-loop evaluation ran on); seeds; git; versions; CPU threads; warm start; selection (on both selection paths), checked against `best_model_meta.json`'s sha256 bindings and the saves `train()` committed; the evaluation `snapshots`, unindexed files named; wall clock |
| `sync_manifest.json` | Last, after the final record | Path, size and sha256 of every other file (`courtside-sync-manifest/1`) |

A directory is **complete** when its manifest verifies, the record it
lists is terminal, and every file the manifest does not list is a
post-training file (below). Complete means "exactly what `train()`
left", a crashed run included; it does not mean the run succeeded. A
complete directory is **clean** when its record reports nothing wrong
with the files it seals (an unbound best model, snapshot files the
snapshot index does not bind); the verify CLI fails one that is not,
unless told to accept it.
Without a manifest (still training, killed, a dead runtime, or older
than run records) a directory is incomplete by definition. A failure
while the run closes after it ended (an env or the TensorBoard flush
raising after a completed run) makes `train()` raise and the record
read `crashed`, its stop reason quoting the outcome the run had
reached.

On both selection paths the best-model files (`best_model.zip`,
`best_vec_normalize.pkl` and `best_model_meta.json`, which binds the
pair by sha256 and records the step it holds) are written under
temporary names and renamed into place, the meta last: an interrupt (a
stopped Colab cell) inside a write leaves the previous best whole. A
reward-selected run's meta reads `"selected_by": "reward"`, with SB3's
`mean_reward` as its one selection key; it is what says which
evaluation `best_model.zip` holds, since SB3 appends an evaluation to
`evaluations.npz` before its new-best save runs, so after an interrupt
inside that save the series' best is a step no file holds (an older
reward-selected run with no meta has no verified best step). An
interrupt that lands
between two renames leaves files of two saves: a meta whose sha256s no
longer bind the files beside it, or, where no meta is on disk yet (a
first save interrupted before its meta's rename), a model beside no
normalizer. `train()` keeps the sha256s of every best-model save it
committed (`records.BestSaveLedger`) and checks the files on disk
against them when it seals the record, as well as the meta's bindings.
Either check failing makes the record say so: `selection.bindings` is
`unbound` with an `unbound_reason` naming which save each file is
from, its timestep and values are `null` (never the previous best's),
and the best-model files are left out of `artifacts`.
`stage_summary.txt` says the same (its Artifacts section flags the
files) and suggests no deploy, `train()` prints a warning, `verify`
fails the directory as not clean, the index flags the row, and the
loaders (`verify_best_checkpoint_pair`) and the harness refuse the
pair. Otherwise `bindings` is `verified` (`not_checked` in rows the
index backfills), with the step the files hold; a reward-selected
run's keys are `["mean_reward"]`. The summary's best evaluation and
Best Checkpoint Evaluation section, the notebooks' best-checkpoint
marker and the harness's best step all read the bound meta's step.

### CPU threads

`config.json` and `run_record.json` hold a `cpu_threads` block: the
number of threads torch used (`torch`), and `OMP_NUM_THREADS` and
`MKL_NUM_THREADS` as they were set. A variable that was not set is
`null`. A run from before this block has none. Its record still
verifies and its policies still score.

The number matters because it can change a run. Two PaddleTennis PPO
runs with the same seed and one thread logged the same values. With two
threads the values differed from the first policy update on. With the
study setup `paddle-ppo/1`, most of them then differed in the third to
fifth digit. The effect on final scores was not measured. So compare
runs only at the same number of threads. `train()` records the number
and refuses nothing.

### Closing a killed run

A run that is killed from outside (SIGKILL, out of memory, a power cut)
keeps a record that says `running` and gets no `sync_manifest.json`.
Every reader then refuses its files, good snapshots included. If the
directory is still there, close it with

```bash
python -m courtside_dynamics.experiments.seal <run_dir>
# Only if the first refuses because a file changed in the last 15 minutes,
# and you know that the process is gone:
python -m courtside_dynamics.experiments.seal --dead <run_dir>
```

The command marks the run as `crashed` in `run_record.json`, with a
`stop_reason` that names the command, and then writes the manifest. It
changes and deletes nothing else. `finished_at` is the time of the last
write to the run, or of the copy, if the copy did not keep file times.
The number of steps trained stays `null`, because only the dead process
knew it. The snapshots, the best model and the periodic checkpoints can
then be loaded and scored like those of any other run. The command needs
the `train` extra.

It refuses, and writes nothing, when

- the record says that the run ended, or a manifest exists already. A
  mirror that `sync_dir` keeps has one. Its files can be scored as they
  are, unless the process died while it was copying. Then close the local
  directory and copy it again with `sync_run_dir`;
- the run was sealed before and its files have changed since. That is how
  an unfinished or damaged copy looks. Copy it again from the original;
- a process on this machine has a file of the run open for writing. This
  check works on Linux only. Stop that process first;
- a file of the run changed in the last 15 minutes. Pass `--dead` if you
  know that the process is gone. Think of other machines too: the
  command cannot see a process there.

If the command itself is stopped halfway, for example by a full disk, run
it again. It then only adds the manifest.

A process that dies while it writes a snapshot leaves one of two things.
Neither is ever scored:

- **A temporary file** (`.snapshot_<N>_steps.zip.tmp-<pid>`). It is left
  out of the manifest and named in the output. `verify` calls the
  directory incomplete until you delete that file.
- **A snapshot that `snapshots/index.json` does not name.** The record
  lists it, and `verify` calls the directory not clean.

`rescore` refuses the whole run when one file that it would score is
damaged. `seal` warns about damaged snapshots, best-model files and
checkpoint zips. Leave the damaged file out: `--steps` takes the steps of
the good snapshots and checkpoints, and `--which` the kinds to score, for
example `--which best,snapshots`.

### Reading training reports

A timestep counts environment transitions. A callback can finish the
sample budget while the optimizer still has zero updates. Read both
numbers in the stage summary. SAC counts gradient steps and PPO counts
optimization epochs. A warm start with zero updates retains the source
policy. Selection may precede the final update at the same timestep.

Each scheduled evaluation publishes its actual step and episode count
to the logger after the active streams finish. Filter progress.csv to
rows with a nonempty eval/mean_reward before comparing to evaluations.npz
and TensorBoard. Other rows can carry training measurements at the same
step. Each NPZ row contains the individual returns and episode lengths.
With a curriculum, check which stream owns the NPZ before comparing its
values with the matched-stage or final-task CSV.

The periodic reward maximum, selected model and fresh closing evaluation
are separate observations. A selection depends on verified artifacts.
The closing evaluation uses new episodes. Run configuration records the
software revision and selection rule. Pin all four notebook drivers to
the same tested revision. The campaign fingerprint and score cache
include the imported revision, so a changed installation requires a new
campaign or a fresh rescore.

### Loading a checkpoint

Use `experiments.records.resolve_best_checkpoint(run_dir)` for the selected
save or `resolve_checkpoint(model_path)` for an exact checkpoint. These
return a `VerifiedCheckpoint` with the model path, optional normalizer,
digests, recorded step, config, run ID and verification status. Pass
`normalizer_path=` to check an explicit path. A best model can only use
its matching best statistics. The final statistics belong to the final
policy. Runs trained on raw observations need no observation normalizer.

For a modern run keep `config.json`, `run_record.json`, `sync_manifest.json`
and the files for the requested save together. The reader verifies the
run ID, selected files and provenance against the manifest. It checks
the recorded selection against the best metadata, or the evaluation
snapshot against `snapshots/index.json`, and compares the step to the
model's own counter. Unrelated output such as videos can be absent.
For a partial sync, restore the original files from the producer before
retrying. Creating a replacement manifest from the damaged copy would
erase evidence of the mismatch. A killed run never had a manifest:
[close it](#closing-a-killed-run) first.

The checkpoint reader requires `courtside-run-record/2` for runs with a
record. Use the producing revision to inspect a version 1 run. Changing
the schema tag cannot restore the missing worker history. The explicit
legacy option applies only to runs without a record.

Some historical runs have binding best metadata but no run record.
Those digests are still checked. For trusted historical files that
lack producer bindings, explicitly set `allow_legacy=True` on the loader,
`WarmStartConfig` or scoring call, or pass `--allow-legacy` on the CLI.
These pairs are marked unverified. The option cannot override damaged
metadata, a conflicting hash, an unbound selection or a missing modern
manifest. Only load policies and pickles from a source you trust.

The end-of-run `final_model.zip` and `vec_normalize.pkl` (the completed
path's and both salvage paths') and every periodic checkpoint in
`checkpoints/` are written the same way, a temporary renamed into place
(a checkpoint's normalizer before its model), so an interrupt inside a
write seals no torn file: the file is absent, and the record, which
lists only what is on disk, says so.

```bash
python -m courtside_dynamics.experiments.verify <run_dir> [<run_dir> ...]
python -m courtside_dynamics.experiments.verify --strict --json <run_dir>
python -m courtside_dynamics.experiments.verify --allow-warnings <run_dir>
```

Exit 0 only when every directory is complete and clean; 1 when one is
incomplete; 2 when every one is complete but one is not clean. Every
file the manifest does not list is reported. Those at the post-training locations (the
notebooks' plots, audits and gate reports under `reports/`, the
harness's `scores/`, and the replay video `media/best_model.mp4`) fail
only `--strict`; any other fails the directory. A writer's temporary leftover (`.x.tmp-<pid>`,
`.x.sync-tmp`, `x.tmp.npz`, `x.tmp`) anywhere fails it too, whether
or not the manifest lists it: one listed was already there when the run
was sealed. The writers remove their temporaries when a write fails or
is interrupted. What the sealed record reports wrong inside a complete
directory (an unbound best model, snapshot files the index does not
bind) makes it complete but not clean: it prints as `NOT CLEAN` with
the damage listed (`warnings` and `"clean": false` in `--json`) and
exits 2, so a script or CI step that checks the exit code never passes
an unbound best. The directory is still exactly what `train()` left:
`--allow-warnings` accepts it (the damage prints as `WARNING` lines,
exit 0), for checking that a Drive copy of a damaged run is faithful,
and `--strict` counts it as incomplete (exit 1). The Python API keeps
the structured verdict (`RunDirVerification.complete`, `.clean`,
`.warnings`), and the index's `verification` block carries `clean`
too. A directory whose record is terminal but which has no
manifest was never sealed: a mirror pass that did not finish (re-run
`sync_run_dir`) or a run that died while sealing itself.

With `TrainConfig.sync_dir` (the notebooks' `LOCAL_THEN_SYNC`), a run
trains on local disk and mirrors itself to Drive at every checkpoint and
at the end; the mirror gets its own manifest only after every copied
file re-hashes, so a partial mirror never verifies. `sync_dir` is
resolved once (`~` expanded) before any output, and that directory is
the one mirrored and recorded. The final pass must reproduce the local
manifest's files exactly, or it is redone without the change cache.

`experiments.sync.sync_run_dir(local_run_dir, mirror_dir)` re-runs a
mirror by hand (the notebooks' last step). It never deletes or
overwrites a file it cannot prove is this run's (one it copied, one the
mirror's manifest for this run id lists, or one byte-identical to the
local file): a destination holding anything else, or another run's
mirror, is refused before anything is written, so a slip in the path
(the Drive root) costs nothing.

## The run index

```bash
python -m courtside_dynamics.experiments.index --root <training_runs>
python -m courtside_dynamics.experiments.index --root <training_runs> \
    --out runs.jsonl --legacy-levers my_map.toml --skip-verify
```

Writes `<root>/index/runs.jsonl` (or `--out`): one JSON object per run
directory, sorted by its path under the root, keys sorted. Running it
twice over unchanged directories gives the same bytes. It prints how
many rows came from run records and how many were backfilled, how many
are aborted, how many run records still say `running`, how many rows
are stubs, how many joined the campaign map, every skipped directory
with its reason, and a `WARNING` per row problem.

Every row has the run record's keys plus two:

- `index`: `path` (relative to the root), `source` (`run_record` or
  `legacy`), `version_inferred`, `inferred` (the fields derived rather
  than copied), `stub`, `verification` (the manifest verdict of a
  run-record directory), `files` (which model files exist, the
  checkpoint count and latest step, the periodic video count, and
  `best_model_video` for the replay, at the root of a pre-0.14 run),
  `run_config` (the TOML's basename and sha256), `summary` (the parsed
  head of `stage_summary.txt`) and `problems`.
- `campaign`: the curated map's entry for this run id, or `null`.

**What becomes a row.**

- A directory with `run_record.json`: the record as written, plus its
  manifest verdict. `--skip-verify` leaves the verdict `not_checked`
  (verifying re-reads every checkpoint, slow on a Drive mount). A
  record that still says `running` gets a problem either way: without
  a manifest the run is still training or died (a killed VM), with one
  it is a mid-run mirror snapshot. It is a stub when no final model
  exists, like a backfilled launch.
- A directory with a courtside `config.json` and no record (every run
  before run records): backfilled into the record's shape. Algorithm,
  recipe, task fingerprints, seeds, git, versions, warm start and budget
  come from `config.json` through the same code `train()` uses; status,
  stop reason and steps trained from `stage_summary.txt`; the selection
  from `best_model_meta.json`. The summary says `completed` for an early
  stop too: its `X of Y budget (stopped early)` line makes the row
  `early_stop`. A stop reason on a run that trained its whole budget
  (the train-3 label) becomes `completed` with a `full_budget: ...`
  reason, as `train()` records it now.
- No `stage_summary.txt`: the run never reached a terminal path.
  Status `aborted`; a **stub** when no final model was saved either. A
  summary that exists but cannot be read leaves the status `null`,
  with a problem: the run may have finished.
- A run-named directory (`YYYYMMDD_HHMMSS`) whose `config.json` cannot
  be read or is not a courtside config (a zero-byte file from a partial
  sync): a row without the config's fields, the problem recorded.
  A UTF-8 byte-order mark and an integral float budget (`1e6`) are
  read as written.
- A directory named like a run with no `config.json`: an aborted stub
  when it is empty or holds a courtside launch file, `run_config.toml`
  (written a fraction of a second before `config.json`) or the 0.14
  layout's `metrics/`: a launch that died before writing `config.json`.
- A field of `config.json` or `best_model_meta.json` with an
  unexpected type (a string where an object belongs) is read as
  missing and named in the row's problems; it never fails the index.
  What a run record reports wrong (an `unbound` selection, unindexed
  snapshot files: what makes `verify` call a directory not clean) is a
  problem too.

Anything else is never parsed as a run: a directory holding files but
no run marker, a `config.json` without a courtside `train_config`
outside a run-named directory, or a run-named directory of another
layout (TennisWall's `run_config.json` runs) is listed as skipped. A
run (or skipped) directory is searched further only when a
subdirectory holds a run marker; then the nested runs get rows of
their own and the outer row or skip names them, so a stray
`config.json` in a recipe folder hides nothing.

A backfilled row holds no machine path. The warm start is named by its
source directory's basename, the run config by its basename, and every
problem names files relative to the run directory.

**The campaign map.** `experiments/legacy_levers.toml` (package data)
maps each pre-spec run id to `campaign`, `lever`, `verdict`, `doc` and
an optional `note`. Every PaddleTennis run directory maps to one lever,
`baseline` or `infra`. WallBall runs map to their recipe era
(`era/<name>`). A run named by no doc has a `note` saying so. Runs
written by the spec system will carry their lever in the record's own
`experiment` block.

## Snapshots, protocols and re-scoring

**Snapshots.** With `TrainConfig.snapshot_evals` (on in the
PaddleTennis recipe), `train()` saves the policy and its
`VecNormalize` statistics at every evaluation, before any evaluator
runs at that step: `snapshots/snapshot_<N>_steps.zip` and
`snapshot_vecnormalize_<N>_steps.pkl`, the format of `best_model.zip`
and `best_vec_normalize.pkl` (no replay buffer), each pair bound by
sha256 in `snapshots/index.json` (`courtside-snapshots/1`) and written
like the best model (temporaries, then renames, the index last). The
run record's `snapshots` block lists their steps and any that failed
(a disk error is listed and training continues), and names in
`unindexed` the files the index does not bind: an interrupt between a
snapshot's renames leaves complete files outside the index (at the
first snapshot, no index at all, which the block reports as a
`problem`). `verify` fails the directory as not clean for them and the
harness refuses to score them, never skipping them silently. A snapshot
that failed to save is a gap the rescore names, not a problem (below). The manifest hashes every file.
Saving reads the model only: the trainer digest's training components
are unchanged. A PaddleTennis SAC snapshot is about 3.5 MB. A new run can
start from one with `WarmStartConfig(source_run_dir, snapshot_step=N)`.

### Training and evaluation seeds

`config.json` keeps the requested `seed`, `eval_seed` and worker counts
under `train_config`. Its `seed_plan` is the same allocation used to build
the model and environments. Version 2 of the run record places the two
seed inputs under `seeds.requested` and copies the plan into
`seeds.effective`. An unseeded RNG has a null seed. A backfilled index
entry without a plan has a null `effective` field.

Read `seed_plan.streams` in place of the retired `evaluation_seeding`
object. A missing stream means that evaluator was disabled. A null value
means it ran unpaired. The recorded episode count gives the exact
width of each paired block, even when the closing evaluation is longer.
Both the WallBall audit and in-loop reconstruction require this plan.
The audit also excludes every recorded training and helper seed.
Each worker has one initialization seed, including unpaired workers.

- The trainer and the first training worker use the master seed. Each
  additional training worker increments it by one. Helper environments
  follow that block. The reward and closing evaluations share one worker.
- For paired evaluation, `streams.eval_info` gives the first reset seed
  and `info_episodes` gives the count. Each episode adds its index to
  that seed, regardless of which worker runs it. If confirmation is enabled,
  `streams.eval_info_confirmation` gives the first seed of its own batch.
  The initial seeds in `info_workers` describe worker construction.
- An unpaired evaluation uses one worker and continues its RNG between
  episodes. Increasing `eval_n_envs` only affects paired evaluations.
  The final task evaluation stays unpaired. A stochastic policy also
  needs one active worker so its random draws stay in episode order.
  Standard and confirmation batches must have disjoint paired seeds.
  The WallBall startup certification reserves seeds 30000–30029.

**Protocols.** A protocol (`experiments.protocols.EvalProtocol`) fixes
everything an evaluation batch measures besides the policy: the eval
env (class and every constructor argument), episodes, the paired seed
block and reset options, the info keys and aggregates, the selection
keys and per-key deltas, the confirmation block, and the device (every
registered protocol pins CPU; float32 kernels differ by device). Its
fingerprint is the sha256 of that content. A paired protocol uses the
recorded paired block when available. Applying a paired protocol to an
unpaired run creates a fresh measurement on `seed + run_seed_offset`,
normally `seed + 1,000,000`. The score row records the source of the
block. Unpaired replay requires the recorded worker seed or an explicit
`seed_start`. `inloop` rebuilds the run's own evaluation from `config.json`
and checks the batch length and confirmation settings against its plan.

**A performance-gated run has no protocol.** The gate writes each
stage's env attributes into its in-loop evaluator's env (stage 0 at
training start, the next at every advance), stamps the stage index into
every `eval_info.csv` row, and resets the selection at each advance.
No protocol reproduces that, so the five gated recipes
(`protocols.GATED_RECIPES`: WallBallBootstrap, WallBallDepthCurriculum,
WallBallDepthCurriculumAligned, WallBallGoalRally,
WallBallTrueBaseline) register none, `inloop` refuses a gated run, and
a gated run records `{"id": null, "fingerprint": null, "reason":
"performance_gate"}`. Its artifacts can still be scored under an
explicit protocol (a probe derived with a stage's env overrides, say),
which is not its in-loop evaluation.

| Protocol | What it is |
|---|---|
| `paddle-npoint@v5` | The PaddleTennis recipe on `paddle-tennis-ground/3`: 30 paired 1,500-step episodes with alternating serves on the run's block, selected on the k≥2 headline (`episode_rally_returns_a_ep_mean`), `success_rate` and reward (deltas 1/60, 1/60, 0.25), confirmed on the block 100,000 on. The eval env has `contact_shaping`, `reach_shaping` and `hold_shaping` at 0, so the reward is task reward only |
| `paddle-shaped@v5` | The same task and evaluation with contact and reach shaping enabled |
| `<recipe>-inloop@v2` | Every other ungated recipe's in-loop info-dict evaluator, derived from the recipe and pinned to its registration fingerprint (a recipe change makes it refuse to load: declare the old version literally, never re-pin) |

The v4 protocols scored `paddle-tennis-ground/2` and are no longer
registered. Use commit `a614266` for them. Given the same policy
and seeds, toggling shaping leaves the actions, k≥2 headline and success rate
unchanged. The reward tie-break can change. The [spin migration
guide](paddle_tennis_world_spin.md) explains how to work with earlier runs.

The evaluation fingerprint includes `task_id` and `observation_id`. These
also appear in the training and evaluation profiles, comparability key
and run record. The selection rule version is recorded separately.

**What a run records.** `config.json`'s `comparability_key.eval_protocol`
(and the run record's `task.eval_protocol`, copied from it) is
`{"id", "fingerprint", "device"}`: the fingerprint of the run's in-loop
selection protocol, the one `--protocol inloop` rebuilds from
`config.json`, on the device the in-loop evaluation runs the policy on
(the model's: SB3's `"auto"` is CUDA on a GPU runtime), and the id of
the registered protocol of the run's recipe with that fingerprint. A
stock PaddleTennis run on CPU records `paddle-npoint@v5`; one whose
`[eval_env]` table restores the escrows records `paddle-shaped@v5`. A
run that evaluates on CUDA (a Colab GPU SAC run) is no registered
protocol's, since each pins CPU: it records `id: null` with its CUDA
fingerprint, `"nearest": "paddle-npoint@v5"` and `"differs":
["device"]`, and its comparable number is a CPU re-score under
`nearest`. A CPU protocol also pins the CPU numerics: the package
sets `MKL_CBWR=COMPATIBLE` at import, so torch's MKL gives the same
bits on AVX2 and AVX-512 hosts. A CPU run trained with MKL unpinned
records `id: null` with `"differs": ["cpu_numerics"]`, and the harness
refuses to score under a CPU protocol while MKL is unpinned (see
`docs/DECISIONS.md`, "CPU scores pin MKL's numerics"). A quick test,
or a run file that changes the evaluation episodes or env, records
`id: null` too, naming the nearest registered
protocol and the fields that differ (`["env_kwargs", "n_episodes"]`),
so two runs compare only when both id and fingerprint match. For compatible runs
without an explicit evaluation device, the harness uses `resolved_model.device`. A performance-gated
run records both as `null`, with `"reason": "performance_gate"`.
`eval_protocol` is `null` for a run without an info-dict evaluator and
for runs recorded before 2026-10-17. A run file's `[env]` contact,
reach or hold shaping stays out of a PaddleTennis evaluation (the
recipe's @v5 overrides sit above `[env]`); an `[eval_env]` table, which
sits above them, restores it, and the run then records the protocol it
evaluates under.

**Re-scoring.**

```bash
python -m courtside_dynamics.experiments.rescore --protocol paddle-npoint@v5 <run_dir> ...
python -m courtside_dynamics.experiments.rescore --protocol inloop --which snapshots <run_dir>
python -m courtside_dynamics.experiments.rescore --protocol paddle-npoint@v5 --out <dir> <run_dir> ...
python -m courtside_dynamics.experiments.rescore --protocol paddle-npoint@v5 \
    --which best,checkpoints --steps 100000,1000000,2000000 <run_dir>
```

The CLI checks each run independently. It verifies checkpoint bindings,
ZIP integrity, algorithm family and snapshot inventory. A missing model
listed in the manifest invalidates the requested series even if another
kind of save exists at the same step. A refusal names the run and the
problem. Other runs finish, and the CLI returns status 2 if any failed.
The Python function `harness.rescore()` validates the requested batch
together. Call it once per run to isolate failures.

By default the CLI writes `<run_dir>/scores/<protocol>.jsonl`. With
`--out` it publishes one combined file for all successful runs, rejecting
duplicate run IDs. Choose a separate output directory for a partial
query. `--steps` filters periodic checkpoints and evaluation snapshots
and leaves a requested best model in the result. `--blocks standard`
lets you inspect one block of a confirming protocol without selecting
a winner. Use `--allow-legacy` only for trusted archives that lack
producer bindings. Their rows have `bindings_verified` set to false.

**Checking a cached result.** Each `courtside-score/2` row records the
run, artifact type, step, update count, model and normalizer paths and
SHA-256 digests, effective algorithm, protocol ID and fingerprint, device,
software versions and numerical settings. `n_episodes` applies to each
requested block. `seed_start`, `seed_source` and `confirm_seed_start`
identify the resets used for `metrics` and `confirm_metrics`.

Use `harness.validated_scores()` on a single run's file before reusing it.
Supply the original protocol, artifact kinds and any step, block, device
or seed overrides. The function rechecks the run and every expected
row in order, including the required metrics and any additional
`required_metrics` for plots. A mismatch requires rescoring from the
verified source. Reading a JSON file alone only checks its format.

```python
from courtside_dynamics.experiments.harness import rescore, validated_scores
from courtside_dynamics.experiments.protocols import protocol_for_run

protocol = protocol_for_run(run_dir)
kinds = ("best", "snapshots")
[path] = rescore([run_dir], protocol, which=kinds, out_dir=output_dir)
rows = validated_scores(path, run_dir, protocol, which=kinds)
```

The harness uses the live evaluator's `collect_episode_metrics`. On the
same device with matching numerical settings, an `inloop` snapshot score
reproduces every paired evaluation and only the first unpaired evaluation.
An unpaired run continues its random stream across evaluations. Independent
offline resets cannot reconstruct that stream. Performance-gated runs
require an explicit protocol because promotion changes the task.

**Drive rescoring.** `notebooks/rescore_runs.ipynb` indexes
`training_runs/PaddleTennis/sac` and writes outside the training archive,
under `rescores/PaddleTennis/sac/<protocol>/<run id>/<series>/scores/`.
By default it picks scorable runs with matching task and observation IDs.
It validates new scores, cached runs and earlier sessions' sibling runs
with the same checks. A stale selected run is rescored when possible.
A refused sibling stays out of the curves and decisions until rescored.
The notebook rebuilds `verdicts.json` from checked files for both
`checkpoints` and `snapshots`. It keeps refusal reasons and compares the
chosen step with the saved best evaluated under the same protocol.
A quick sample, filtered steps, gaps in a snapshot series or unverified
bindings permit a **preview only**. A preview leaves `select` empty.
The CPU notebook requires the project's pinned MKL settings.

**Selecting.** The live callback and `experiments.select.select` share
`courtside-selection/2`. They compare finite metrics in priority order
with the protocol's per-key tolerances. In paired confirmation, the first
best and every replacement must qualify on both blocks. Each challenger
faces the incumbent on the corresponding block. Live evaluation rolls
confirmation only for a qualifying challenger. Persisted offline scores
must contain both blocks for every candidate. A missing or nonfinite
required value invalidates the offline series. `in_loop_select()` uses
the same rule and refuses unpaired confirmation replay. Reward-only
training records `sb3-mean-reward/1`. Both paths write the rule version
to the best-model metadata and the run record.

### Replaying a PaddleTennis campaign

With checkpoint diagnosis enabled, `reports/diagnosis/diagnosis_probe_<step>.json`
holds the scheduled `courtside-paddle-diagnosis/1` measurement. Its episode
and point records include seeds, serving side, legal hits, post-bounce
opportunities and touches, partial points and unsafe endings. Each rate
has its denominator. A stop between probes belongs to the run record.
The matching text and the diagnosis plot use the same measurements.

```bash
python tools/paddle_tennis_diagnosis_probe.py --model <run_dir>/model/best_model.zip --json
```

The CLI reconstructs the saved evaluation task and uses its recorded
diagnosis schedule by default. `--one-point` produces a separate reading.
A CLI reading cannot fill a gap in the original scheduled history.

```python
from courtside_dynamics.experiments.campaign_report import campaign_report
from courtside_dynamics.experiments.records import resolve_best_checkpoint

best = resolve_best_checkpoint(run_dir)
history = campaign_report(run_dir, run_id=best.run_id)
print(history["verdict"], history["issues"])
print(history["registered_verdict"], history["registered_issues"])
```

The [registered rules](paddle_tennis_registered_run_prereg_20260816.md)
use `paddle-registered-20260816/1`. A campaign report keeps the
`checkpoint_reading` separate from `campaign`. Replay verifies each
input against the producing manifest and records the digests it used.
The from-scratch SAC gate uses 100k-step probes through 1M, each with
30 continuous 1,500-step episodes on seeds 5200–5229. LS-C needs 10%
touches by 500k. A guard abort before 500k fails LS-C. LS-K1 needs 10%
receiving survival by 1M and fails if the peak stays at or below 2%.
LS-G is diagnostic. A missing, inconsistent or unsafe history yields
`REVIEW`. Both `REVIEW` and `MIDDLE` stop automatic routing.

The separate 3M decision needs the full series and all 120 scheduled
25k evaluations for M. RE3 requires two consecutive qualifying probes
after 500k. Exactly 50% positive evaluations meets both written M
boundaries, so the result requires review. A qualifying decision ends
at `HELD_OUT_REQUIRED`. Replay never evaluates the held-out seeds.

The campaign notebook rechecks the recorded decision and source on
resume. Continuing pins the model and normalizer digests from the gate.
A failed gate stops unless a verified fallback is explicitly configured.
`FORCE_BRANCH` records a manual decision. A quick run, PPO cadence or
two separate legs cannot stand in for the registered 3M history.

**Probing.** `python -m courtside_dynamics.experiments.probe --recipe
PaddleTennis --policy zero|random|oracle|camper|<model.zip>
[--normalizer ...] --protocol <id> [--episodes N] [--seed-start S]
[--env KEY=VALUE ...]` prints a policy's metrics under a protocol. The
witnesses are the golden digests' definitions; `--env` and `--episodes`
derive an unregistered protocol whose fingerprint is printed with the
result. The installed [seed ledger](../src/courtside_dynamics/seed_ledger.py)
protects reserved and previously consumed seeds. Training, probes and
rescoring check every requested range after applying offsets, including
confirmation. A paired batch uses one seed per episode. An unpaired
batch seeds one stream at its first reset. Only the named instruments
can reproduce their own calibration blocks, such as diagnosis on
5200–5299. The registered-result gate at 4100–4199 stays sealed.

This example uses the RS1 one-point, reach-only settings on free seeds.

```bash
python -m courtside_dynamics.experiments.probe --recipe PaddleTennis --policy oracle \
  --protocol paddle-shaped@v5 --env points_per_episode=1 --env contact_shaping=0.0 \
  --episodes 100 --seed-start 6500
```

The same witness under `--protocol paddle-npoint@v5` scores the bare
task. The lever "audit mode" (a reward term logged but not paid)
arrives with the levers (design L6).

## Adding a PaddleTennis study

[`studies/_kit.py`](../studies/_kit.py) trains, scores and reports PPO runs.
A study file only names its arms, its seeds and its rule. Every arm starts
from the setup `paddle-ppo/1`, which is the file
[`paddle_tennis_ppo.toml`](../src/courtside_dynamics/run_configs/paddle_tennis_ppo.toml).
The kit needs a clone of the repository, because the installed package does
not have `studies/`.

1. **Write the plan** in `docs/paddle_start_noise.md`: the question, the arms,
   the seeds, the budget and the rule for the verdict. Add its row to
   `docs/README.md`.
2. **Reserve the evaluation seeds.** Add a constant and a row for a new block
   to [`seed_ledger.py`](../src/courtside_dynamics/seed_ledger.py), as
   `LIMIT_RUNS` has. Pick training seeds that no other study used.
3. **Write the study** as `studies/start_noise.py`:

```python
"""PPO that starts with more exploration noise.

The plan, its decision rule and the results are in docs/paddle_start_noise.md.
"""

from __future__ import annotations

import dataclasses

from courtside_dynamics.seed_ledger import START_NOISE
from courtside_dynamics.training import TrainConfig
from studies import _kit as kit


def loud(base: TrainConfig) -> TrainConfig:
    policy = {**base.model_kwargs["policy_kwargs"], "log_std_init": -0.5}
    return dataclasses.replace(
        base, model_kwargs={**base.model_kwargs, "policy_kwargs": policy}
    )


STUDY = kit.Study(
    name="start_noise",
    page=kit.DOCS / "paddle_start_noise.md",
    evidence=kit.DOCS / "paddle_start_noise.json",
    schema="paddle-start-noise/1",
    arms={"base": kit.Arm(), "loud": kit.Arm(loud)},
    seeds={"1": 15_021_000, "2": 15_022_000, "3": 15_023_000},
    score_seeds=START_NOISE,
)
COLUMNS = [
    ("First hit, receiving", "receiving_k1", ".1%"),
    ("First shot in", "receiving_landed", ".1%"),
    ("Shots landed per episode", "returns", ".2f"),
    ("Real noise", "noise", ".2f"),
]


def report(results: kit.Results) -> list[str]:
    better = kit.pair_rule(results, "returns", kit.FIRST, enough=3)
    return [
        *kit.seed_table(results, "base", COLUMNS, updates=True),
        *kit.seed_table(results, "loud", COLUMNS, updates=True),
        *kit.average_table(results, COLUMNS),
        f"More shots landed, by the rule: **{better}**",
    ]


if __name__ == "__main__":
    kit.main(STUDY, report)
```

4. **Test and commit.** `pytest tests/test_studies.py` finds the new file by
   itself. It also runs the report on invented scores. While runs are missing,
   the verdict must say `INCOMPLETE`, as `pair_rule` does. Commit the plan and
   the code before the first run.
5. **Run every job** from a clean clone, one CPU thread each:

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=$PWD/src
python -m studies.start_noise run DIR base-1
python -m studies.start_noise report DIR          # the tables so far
python -m studies.start_noise report DIR --write  # after the last job
```

6. **Publish.** `--write` saves the scores in the study's evidence file. It
   never replaces one. Copy the printed report to the page. You can add text
   before a heading, but not between a heading and its tables. The test
   compares the page with the evidence file. From then on `run` refuses, so
   name the commit of the runs on the page and put `git checkout COMMIT` before
   its run commands. When the question is answered, delete the study's code and
   keep the page and the evidence.

A job is called arm, hyphen, number. An arm's name may have hyphens too, but
the numbers in `seeds` may not.

**An arm can start from a policy that another job made.**
[`studies/copy_start.py`](../studies/copy_start.py) is the example. Its `copy`
arm has `make=_copy.make`. Such a job copies the scripted player without PPO
and is scored once, as step 0. Its `forms` are the run folders that it writes,
and `shift` gives it a seed of its own. An arm starts from it when its change
sets `warm_start=WarmStartConfig("copy/plain", reset_log_std=True)`: the arm,
then the form. The kit takes the copy of the same pair and pins the sha256 of
its files. It refuses a copy that is missing, not scored yet, from another
commit, or changed since it was scored.

**A verdict can use several checkpoints.** `Results.average` gives each pair's
number over all episodes at the steps you name. It is an exact fraction, so
rounding never decides a comparison.

`run` refuses to start when torch uses more than one CPU thread, when code is
not committed, when the setup no longer gives `paddle-ppo/1`, or when no
policy would be saved at a scored step. Two threads give other results than
one, from the first policy update on. It also refuses a setting without a
name, such as a lambda as the learning rate. Use SB3's `LinearSchedule`. It
does not score a folder that another study trained with other settings, so
give each study its own `DIR`.

If a job dies while it trains, delete its folder and run it again. The kit
does not accept a run that was closed with `seal`. Closing it only lets you
score its snapshots by hand (see [Closing a killed run](#closing-a-killed-run)).
If a job dies while it scores, run it again as it is.

**Compare the numbers of studies and protocols only on the same seeds.** A
study plays the episodes of `paddle-npoint@v5` and counts them the same way,
but on seeds of its own. An arm can also reuse the published runs of another
study: `kit.Arm(source=(kit.DOCS / "paddle_limit_evidence.json", "constant"))`.
Then use that study's training seeds, evaluation seeds, scored steps and
budget. The kit refuses anything else before the first run.

The evidence has one row per scored policy:

| Field | What it holds |
|---|---|
| `returns`, `rally_returns` | Shots landed per episode, and those after the first of a point |
| `receiving`, `serving` | Points in that role. Then the points with a hit, with a first shot over the net, with one that landed in, and with a second hit |
| `balls`, `swings` | Balls the policy had to play, and those at which the paddle moved forward at 0.5 m/s or more |
| `top_speed`, `command` | For each of these balls: the paddle's top forward speed in m/s, and the mean forward command before it is clipped to -1 and 1 |
| `hit_speed`, `depth` | For the first shot of each receiving point: the paddle's forward speed at the hit, and how many metres past the net it landed, in or out |

`top_speed`, `command`, `hit_speed` and `depth` each hold three numbers: the
10%, 50% and 90% points. The scripted player has only the first two rows of
this table. Each trained job also has its setup, protocol, seed, library
versions, number of CPU threads and the sha256 of its policies. Its `noise` is
the real action noise at each scored step. Its `updates` have the mean of each
third of training for `approx_kl`, the clip fraction, explained variance and
the training reward.

## On Colab

```python
from courtside_dynamics.notebook_utils import mount_drive
mount_drive()
RUNS = "/content/drive/MyDrive/<your folder>/courtside-dynamics/training_runs"
!python -m courtside_dynamics.experiments.verify "{RUNS}/PaddleTennis/sac/<run_id>"
!python -m courtside_dynamics.experiments.index --root "{RUNS}" --skip-verify

import json
import pandas as pd
with open(f"{RUNS}/index/runs.jsonl") as rows:
    runs = pd.json_normalize([json.loads(row) for row in rows])
runs[["run_id", "status", "campaign.lever", "budget.trained_timesteps"]]
```

Run the index from one session at a time: it rewrites the file
atomically, but two sessions writing it concurrently would race.
