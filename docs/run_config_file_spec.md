# Spec: TOML run-configuration files

Status: implemented (v1.3). Decisions: `warm_start` deferred to v2; one
file per experiment. v1 required the config path to always be explicit
(never auto-discovered); v1.1 (0.13.0) softens this to
*assisted-explicit* for the notebook only: `CONFIG_FILE = "auto"` calls
`notebook_utils.resolve_run_config_file`, which materializes the
recipe's packaged starter into the Drive `configs/` root on first use,
reuses the user's edited copy afterwards, and prints the resolved path +
sha256 every run. `build_train_config` itself still never discovers
anything -- it only receives the path the notebook visibly resolved.
v1.2 (PPO plan Step 2, 2026-10-17) adds per-algorithm-family tables,
`[train.algo.sac]` and `[train.algo.ppo]` (see Format and Merge
semantics). The section "Per-family settings" (PPO plan Step 14) lists
what belongs in each. v1.3 (2026-12-24) adds the optional key
`requires_algo` (see Format).

## Motivation

Run hyperparameters currently live in three places with sharp edges:

1. **Recipe defaults** (`src/courtside_dynamics/recipes.py`) — versioned and
   calibrated, but editing them means editing package code.
2. **Notebook cell arguments** to `build_train_config(...)` — convenient, but
   explicit arguments *replace* recipe values wholesale. The
   `WallBallBootstrap` recipe made this a live footgun: a stale
   `model_kwargs=MODEL_KWARGS` cell silently replaces the recipe's entire
   exploration package (auto-entropy, `learning_starts`, buffer size) with
   old values, and nothing warns.
3. **`config.json`** — records what ran, but only after the fact.

A user-editable configuration file gives experiments a durable, diffable
home that is neither package code nor notebook state, with merge semantics
designed so "tweak one hyperparameter" cannot silently discard a calibrated
bundle.

## Format

TOML, read with the standard library's `tomllib` (Python ≥ 3.11, which the
package already requires — **no new dependency**). One file describes one
run configuration. Three optional top-level tables:

```toml
# wall_ball_bootstrap.toml — everything is optional; omit what the
# recipe already gets right.

[train]                      # TrainConfig fields
total_timesteps = 1_500_000
n_envs = 8
early_stop_patience = 20

[train.model_kwargs]         # DEEP-MERGED onto the recipe's model_kwargs
gamma = 0.995                # shared by both algorithm families

[train.algo.sac.model_kwargs]  # SAC and DemoSAC runs only
ent_coef = "auto_0.05"       # tweak one key; the recipe's learning_starts,
                             # buffer_size, gamma etc. survive untouched

[train.algo.ppo]             # PPO runs only; any [train] field
eval_freq = 32_768

[env]                        # merged into the recipe's env_kwargs
serve_vy_max = 1.1

[eval_env]                   # merged into recipe env_kwargs + the recipe's
                             # eval_env_overrides (this layer wins)
```

- `requires_algo = "PPO"`, above the first table, says that the file is for
  one algorithm only. `build_train_config` then refuses every other one, and
  the recipe's default too when it is another one. A file cannot choose the
  algorithm, so the caller still passes `algo=`. Without the key a file works
  with any algorithm. Use it for a file whose budget or reward was tuned for
  one algorithm, as in `paddle_tennis_ppo.toml`.
- `[train]` keys must be `TrainConfig` field names. Callable-valued,
  runtime-only, and builder-owned fields are **rejected**: `env_fn`,
  `eval_env_fn`, `extra_callbacks`, `info_row_fn`, `warm_start` (v1; see
  Open questions), `run_config_file`, `seed` (the notebook/caller
  always passes it explicitly, which would silently beat a file value),
  and `algo` / `log_dir` /
  `recipe_name` (written into the kwargs before the file merges, so a
  file value would silently invert the "file < explicit arguments"
  precedence and falsify provenance — pass them to
  `build_train_config` instead), and `reuse_log_dir` / `sync_dir` (pass
  them alongside `log_dir`: whether a run may overwrite an earlier
  attempt's directory, and where its directory is mirrored, belong to
  the caller and its machine, not to the experiment).
- The caller supplies the training seed through `seed=`. A second
  `seed` in `[train.model_kwargs]`, in any
  `[train.algo.<family>.model_kwargs]` table, or in a Python
  `model_kwargs` override is an error. To pair evaluation independently,
  set `eval_seed`. Explicit `eval_reset_options` in the active family
  table have the same pairing requirement as flat settings.
- `[env]` / `[eval_env]` keys are environment constructor kwargs. TOML has
  no `None`: a kwarg whose meaning requires `None` (e.g.
  `early_touch_penalty = None` for the legacy terminal rule) uses the
  sentinel string `"none"`, which the loader converts **recursively**
  through nested tables (with two exceptions: `phase_labels` values are
  display text and stay verbatim — and must be strings — and any
  `[train]` key whose `TrainConfig` field is not Optional (`n_envs`,
  `model_kwargs`, `record_video`, ...) rejects the sentinel outright —
  the smuggled `None` would only crash mid-`train()` or silently
  disable a falsy-checked feature; Optional fields like `phase_labels`,
  `performance_gate`, `ladder_certification`, `normalize_reward`, and
  `early_stop_patience` do accept `"none"` as a disable). The quoted strings
  `"true"`/`"false"` are rejected recursively everywhere except
  phase-label values — as Python strings both are truthy, silently
  enabling exactly what the file tried to disable. TOML arrays map to
  Python lists; env constructors already accept sequences where tuples
  are documented.
- Nested tables under `[train]` (e.g. `performance_gate`) follow the merge
  rules below.
- `[train.algo.<family>]` tables hold `[train]` fields for one algorithm
  family (`training.algos.algo_family`): `sac` for SAC and DemoSAC, `ppo`
  for PPO. Each is validated exactly like `[train]` (same rejected keys,
  sentinels and nested-table checks). `algo` itself stays builder-owned:
  a scalar `algo = "PPO"` is rejected as before, and an unknown family
  table (`[train.algo.demosac]`, `[train.algo.td3]`) is rejected rather
  than silently never matching.

## Precedence

From weakest to strongest, later layers override earlier ones:

```
recipe defaults  <  TOML file  <  quick_test presets  <  explicit
                                                         build_train_config
                                                         keyword arguments
```

Within a layer, the family-specific part wins: the recipe's `extra_cfg`,
then its `algo_cfg[<family>]` block; the file's `[train]` table, then
its `[train.algo.<family>]` table for the run's family. The other
family's table is ignored, so one file can carry both profiles.

Rationale: `quick_test=True` is an explicit in-code declaration of "smoke
test" and must shrink whatever the file asked for; explicit keyword
arguments remain the strongest layer because they are the most deliberate
(and today's behavior — no existing call site changes meaning). The
existing rule that an explicit `total_timesteps=` beats `quick_test` is
unchanged.

## Merge semantics

The layer-vs-layer footgun is *replacement*; the file layer fixes it:

| Value kind | TOML-over-recipe behavior |
|---|---|
| Scalars, strings, arrays | Replace |
| Mapping-valued `TrainConfig` fields (`model_kwargs`, `phase_labels`, `info_eval_survival_thresholds`) | **Deep-merge, one level**: file keys override recipe keys, unmentioned recipe keys survive |
| `performance_gate` | Replace **wholesale** — stage ladders are ordered lists whose element-wise merging would be ambiguous; a file that touches the gate must state the whole gate |
| `ladder_certification` | Replace **wholesale**, same reasoning (`oracle_probes` is stage-ordered). A file that replaces the gate with fewer stages should also restate matching probes — or set `ladder_certification = "none"`; a probe/stage count mismatch at startup records a skipped certification report rather than training uncertified silently |
| `[env]` / `[eval_env]` tables | `[env]` merges into the kwargs of **both** the training and evaluation environments (a physics tweak must not silently split the two); the recipe's `eval_env_overrides` then re-assert the canonical evaluation setup, and `[eval_env]` wins last for evaluation |
| `[train.algo.<family>]` | Merged after `[train]` with the same rules, for runs of that family only |

A flat `model_kwargs` key that SAC and PPO both accept but read
differently (`algos.DIVERGENT_SHARED_KWARGS`: `n_steps`, `batch_size`,
`ent_coef`, `use_sde`, `sde_sample_freq`) is written for the recipe's
default family. In the recipe's `extra_cfg` or the file's
`[train.model_kwargs]`, such a key is **refused** when the run's family
is not the recipe default's (`build_train_config`); put it in the
family's table instead. An explicit `model_kwargs=` argument is exempt,
since it replaces the whole merged bundle anyway.

Explicit keyword arguments keep today's replace-wholesale semantics (no
behavior change for existing code); the file is the recommended layer for
partial tweaks precisely because it merges.

## Per-family settings

`[train.algo.sac]` (SAC and DemoSAC runs) and `[train.algo.ppo]` (PPO
runs) accept any `[train]` field. The settings below mean something to
one family only, or something different to each, so they belong in the
family's table: a file then carries both profiles and each run reads
its own.

**`model_kwargs`** (`[train.algo.<family>.model_kwargs]`):

| Setting | SAC family | PPO |
|---|---|---|
| `n_steps` | n-step returns (DemoSAC refuses more than 1 with a demo library) | rollout length per worker: one update consumes `n_steps × n_envs` env steps |
| `batch_size` | replay sample per gradient step | minibatch; must divide `n_steps × n_envs` |
| `ent_coef` | `"auto"` / `"auto_<init>"` (a tuned temperature) or a fixed float | a fixed entropy-loss weight; numbers only |
| `use_sde`, `sde_sample_freq` | gSDE noise drawn at each `train_freq` collection (and every `sde_sample_freq` steps within it) | gSDE noise drawn at each rollout start (and every `sde_sample_freq` steps within it) |
| Only this family (the main ones) | `buffer_size`, `learning_starts`, `train_freq`, `gradient_steps`, `tau`, `target_entropy`, `target_update_interval`, `use_sde_at_warmup`; DemoSAC's `demo_*` keys | `n_epochs`, `gae_lambda`, `clip_range`, `clip_range_vf`, `vf_coef`, `max_grad_norm`, `normalize_advantage`, `target_kl`; the policy's `log_std_init` and `ortho_init` (`policy_kwargs`) |

The first four rows are `algos.DIVERGENT_SHARED_KWARGS`: a flat one (in
the recipe's `extra_cfg` or the file's `[train.model_kwargs]`) is
refused under the family the recipe does not default to. A key the
run's algorithm does not accept is refused for every run
(`algos.validate_model_kwargs`, `algos.validate_policy_kwargs`).

**`TrainConfig` fields:**

| Field | SAC family | PPO |
|---|---|---|
| `eval_freq`, `checkpoint_freq` | any env-step count | whole rollouts, with `eval_freq // n_envs >= n_steps`; anything else is refused, naming the nearest whole-rollout value |
| `total_timesteps` | the budget | the budget, at least one rollout; PPO trains whole rollouts, so the last can run past it (the summary says by how much) |
| `n_envs` | worker count | worker count, and with `n_steps` the rollout every cadence above is counted in |
| `min_policy_updates_before_stop` | must stay at its default, 20 (refused otherwise) | K: every early stop waits ceil(K · rollout / `eval_freq`) evaluations; a `performance_gate` `stage_eval_budget` stop at or below that many is refused |
| `action_noise_floor` | refused | keeps each action's real noise (its standard deviation, in action units) at or above this value and logs it as `train/action_std`; `0` only logs, `"none"` turns it off. Not with `use_expln` or `squash_output`. Set it in `[train.algo.ppo]` |
| `action_bound_cost` | refused | adds this weight times a cost to the loss, and logs the cost as `train/action_bound_cost`: the policy's squared distance beyond 1.1 times the action limits, in half ranges and summed over the actions. `0` only logs, `"none"` turns it off. SB3's `train/loss` leaves the cost out. Not with `squash_output`. Set it in `[train.algo.ppo]` |
| `action_bound_ramp_steps` | refused | raises that weight in a straight line from 0 over this many steps; `0` (default) starts at the full weight. Needs `action_bound_cost` |
| `normalize_reward` (unset) | off | on, with the model's gamma as the normalizer's discount |
| `performance_gate` levers `advance_update_pause_steps`, `clear_replay_buffer_on_advance`, `reset_entropy_on_advance` | available | refused; a PPO gate advances between rollouts instead |
| device (`model_kwargs["device"]`, `require_device` unset) | SB3's `"auto"` | the CPU, for SB3's MLP actor-critic |
| `warm_start` (`TrainConfig` only, not file-configurable) | `transfer_log_ent_coef = False` skips the entropy temperature | `reset_log_std = True` restarts the exploration noise; `transfer_log_ent_coef = False` is refused |

`vec_env` (`"dummy"` or `"subproc"`) and every other field mean the same
for both families. A plain Python script that trains with `"subproc"`
must call `train()` under `if __name__ == "__main__":`: SB3 starts the
workers with `forkserver` (or `spawn`), which re-imports the main
module, and an unguarded script fails with `EOFError` after
`config.json` and `run_config.toml` are written. Notebooks need no
guard.

## Validation and failure behavior

This repo's run history is a catalog of silent no-ops (the `set_attr`
curriculum, shadow attributes, inert `clip_reward`). The config loader
therefore fails loudly on everything:

- Missing file → `FileNotFoundError` (never silently skipped).
- Malformed TOML → a `ValueError` naming the file, chaining the
  `tomllib` error (whose constructor signature varies across Python
  versions).
- Unknown `[train]` key → `ValueError` naming the key and closest valid
  field names (`difflib.get_close_matches`).
- A rejected field (`env_fn`, ...) → `ValueError` explaining why.
- Unknown top-level table → `ValueError` (only `train`, `env`, `eval_env`).
- `requires_algo` that names no registered algorithm, or another one than
  the run's → `ValueError`.
- Unknown family table under `[train.algo]`, or a non-table there →
  `ValueError` naming the families (`sac`, `ppo`).
- `[train.performance_gate]` is validated structurally at load: the four
  required keys (`metric_key`, `threshold`, `sustain_evals`, `stages`)
  must all be present with sane types; the optional keys
  (`promotion_rule`, `advance_update_pause_steps`,
  `clear_replay_buffer_on_advance`, `reset_entropy_on_advance`,
  `entropy_reset_value`, `stage_eval_budget`,
  `stage_eval_budget_action`) are type-checked when present; any
  other key is rejected (it would be silently ignored downstream), and
  `stages` must be a non-empty array of non-empty tables. The
  allowlist is derived from `train.PERFORMANCE_GATE_KEYS` — the exact
  set `train()` reads — so a new gate lever is file-configurable the
  release it ships. Deeper semantics (e.g.
  `stage_eval_budget >= sustain_evals`) stay with
  `PerformanceGatedEnvStagesCallback`.
- `[train.ladder_certification]` is validated structurally at load:
  `oracle_probes` is required (the table replaces the recipe's spec
  wholesale) and must be a non-empty array of tables each carrying
  exactly one of `run_up`/`charge_gap`/`lead_charge` with a numeric
  value; `episodes` / `seed_start` / `max_episode_steps` are
  integer-checked, `feasibility_ge2_floor` must be a number in (0, 1],
  and `enforce` is boolean-checked when present; any other key is
  rejected with suggestions. The allowlist is derived from
  `ladder_certification.SPEC_KEYS` / `PROBE_KINDS`.
  Probe-count-vs-stage-count consistency is checked
  at `train()` startup instead, where the resolved gate is known.
- `phase_labels` keys must be strict decimal strings (`"1_0"`, `"+2"`,
  and whitespace variants are rejected rather than silently relabeling a
  different phase), and colliding spellings of the same id (`"1"`/`"01"`)
  are rejected.
- `[env]`/`[eval_env]` keys are validated by the environment constructor:
  when a config file is supplied, `build_train_config` eagerly constructs
  and closes one probe env (and one eval env) so a typo'd env kwarg fails
  at config-build time in seconds, not at `train()` after callbacks and
  loggers spin up.

## Provenance

`config.json` gains one block:

```json
"run_config_file": {
  "path": "/content/drive/.../wall_ball_bootstrap.toml",
  "sha256": "…",
  "content": { "train": { … }, "env": { … } }
}
```

(`null` when no file was used.) The file's byte-exact text is also
copied to `log_dir/run_config.toml` at run start, so the run directory
is self-contained even if the original is later edited or deleted.
The resolved winning values continue to be
recorded where they always were (`train_config`, `env.constructor_kwargs`),
so an audit can answer both "what did the file say" and "what actually
won". `stage_summary.txt` adds a one-line `Run config: <basename>
(<sha256[:12]>)`.

## API

```python
cfg = build_train_config(
    "WallBallBootstrap",
    log_dir=LOG_DIR,
    seed=SEED,
    config_file=CONFIG_FILE,   # str | Path | None (default None)
)
```

New module `courtside_dynamics/run_config.py`:

```python
@dataclass(frozen=True)
class RunFileConfig:
    path: str
    sha256: str
    text: str          # byte-exact file content, for the run-dir copy
    train: dict[str, Any]
    env: dict[str, Any]
    eval_env: dict[str, Any]
    raw: dict[str, Any]
    train_algo: dict[str, dict[str, Any]]  # family ("SAC"/"PPO") -> table
    requires_algo: str | None              # None: any algorithm

def load_run_config(path: str | Path) -> RunFileConfig: ...
```

`build_train_config` applies it between the recipe layer and `quick_test`,
routes `[env]`/`[eval_env]` through the existing
`make_env_fn(env_overrides=...)` / `make_eval_env_fn(env_overrides=...)`
factories (never mutating the recipe registry), and stashes the
`RunFileConfig` on the returned `TrainConfig` for `artifacts.py` to record.

### Colab usage

```python
from courtside_dynamics.run_config import copy_starter_config

CONFIG_FILE = copy_starter_config(ENV, os.path.join(DRIVE_ROOT, "configs"))
```

A starter TOML per recipe ships as package data
(`courtside_dynamics/run_configs/`), so a pip-installed Colab session can
bootstrap a config without cloning the repo: `available_run_configs()`
lists them, `copy_starter_config` copies one next to the runs --
rerun-safe after a runtime restart (an unedited, byte-identical copy is
returned as-is) while refusing to clobber an edited copy unless
`overwrite=True`. The copy
lives in Drive: editable from the Drive UI without touching a notebook
cell, survives runtime restarts, and each run records which file (and
which content hash) produced it. The notebook's `MODEL_KWARGS` variable
defaults to `None` (pass-nothing); ad-hoc sweeps edit the TOML.

## Testing plan

- Precedence: recipe < file < `quick_test` < explicit kwargs, one test per
  boundary, plus `total_timesteps`-beats-`quick_test` preserved.
- Deep-merge: file overriding one `model_kwargs` key preserves the
  recipe's remaining keys; `performance_gate` replaces wholesale.
- Loud failure: unknown train key (with suggestion text), rejected field,
  unknown table, missing file, malformed TOML, typo'd env kwarg caught by
  the eager probe.
- `"none"` sentinel round-trips to `None` for env kwargs.
- Provenance: `config.json` records path + sha256 + content; recipe
  registry is not mutated (build twice with different files → independent
  configs).

## Out of scope (v1)

- Multi-run sweep files, file inheritance/includes, a CLI entry point,
  YAML support, schema export. All are additive later.
- Changing the replace semantics of explicit keyword arguments.

## Open questions

1. Should `warm_start` be file-configurable (it is data — a run-dir path
   and index tuple)? Leaning yes in v2 once its dataclass gets a
   from-mapping constructor.
2. Should the notebook default to a conventional path
   (`<drive_root>/configs/<recipe>.toml`) when it exists, or must the file
   always be named explicitly? Leaning explicit-only: an implicitly
   discovered config that silently changes runs is the exact failure mode
   this repo keeps paying for.
3. Per-recipe sections in one shared file (`[recipes.WallBallBootstrap]`)
   vs one file per experiment. Leaning one file per experiment for v1 —
   simpler mental model, better diffs.
