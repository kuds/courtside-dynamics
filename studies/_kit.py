"""Describe a PaddleTennis PPO study once: run, score and report come from here.

A study file names its arms, its training seeds and its rules. See
studies/limit_runs.py. An arm is one change to the named setup ``SETUP``, runs
that another study has published, or policies made without PPO, from which
other arms can start (studies/copy_start.py). docs/experiments.md says how to
add a study, with ``start_noise`` as the example. One CPU thread per job, from
a clean clone that stays untouched until the last job has started::

    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=$PWD/src
    python -m studies.start_noise run DIR base-1
    python -m studies.start_noise report DIR          # the tables so far
    python -m studies.start_noise report DIR --write  # also save the evidence
    python -m studies.start_noise report              # recount the evidence
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import functools
import json
import subprocess
import tempfile
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

from courtside_dynamics.envs import PaddleTennisEnv
from courtside_dynamics.envs._paddle_court import (
    OBS_BALL_SIDE_INDEX,
    OBS_BOUNCE_COUNT_INDEX,
    OBS_RETURNER_INDEX,
)
from courtside_dynamics.experiments import records
from courtside_dynamics.experiments.harness import RunArtifact, run_artifacts
from courtside_dynamics.experiments.protocols import get_protocol
from courtside_dynamics.experiments.snapshots import warm_start_artifact_names
from courtside_dynamics.numerics import cpu_numerics_problem
from courtside_dynamics.recipes import RECIPES, build_train_config
from courtside_dynamics.seed_ledger import validate_seed_range
from courtside_dynamics.training import TrainConfig, train
from courtside_dynamics.training.algos import CheckpointPolicy
from courtside_dynamics.training.artifacts import (
    _git_dirty,
    _git_sha,
    write_run_config,
)
from courtside_dynamics.training.paddle_diagnosis import run_episode
from tools._checkout import checkout_package_mismatch

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
#: The named setup that every study starts from, and the sha256 of all that a
#: run's config.json says about it. If the second changes, so must the name,
#: unless config.json only gained or lost a field for an option that is off.
#: It lost three with WallBall: env_attr_schedules, performance_gate and
#: ladder_certification.
SETUP = ROOT / "src/courtside_dynamics/run_configs/paddle_tennis_ppo.toml"
SETUP_NAME = "paddle-ppo/1"
SETUP_SHA256 = "bf2a02b59a79514aecc5a8907a2fba9391a1fe4fd97e1a183fbfd546f9b0a9e7"
PROTOCOL = "paddle-npoint@v5"
SCRIPTED = "scripted"
FIRST, SECOND, THIRD = LONG = (983_040, 1_966_080, 3_006_464)
ROLES = ("receiving", "serving")
#: Per role: points, then points with an A hit, a first shot over the net, one
#: that landed in, and a second hit.
COUNTS = ("points", "k1", "crossed", "landed", "k2")
#: Below this forward speed, in m/s, the paddle did not swing at a ball.
SWING = 0.5
#: What config.json says about the machine. ``algorithm`` has SB3's version.
MACHINE = {"timestamp_utc", "git_sha", "versions", "cpu_threads", "gpu", "algorithm"}


# --- the setup -------------------------------------------------------------


def baseline(directory: Path, seed: int, steps: int | None = None) -> TrainConfig:
    """``SETUP`` for one seed, with its own budget unless ``steps`` is given."""
    config = build_train_config(
        "PaddleTennis",
        algo="PPO",
        log_dir=str(directory),
        seed=seed,
        total_timesteps=steps,
        config_file=SETUP,
    )
    recipe = RECIPES["PaddleTennis"]
    env = {**recipe.env_kwargs, **config.run_config_file.env}
    return dataclasses.replace(
        config,
        # Arms can change these. The recipe's factories hide their settings.
        env_fn=functools.partial(PaddleTennisEnv, **env),
        eval_env_fn=functools.partial(
            PaddleTennisEnv, **{**env, **recipe.eval_env_overrides}
        ),
        # A run records its resolved settings. The file would claim to
        # describe an arm that changes them.
        run_config_file=None,
    )


def settings(config: TrainConfig) -> dict[str, Any]:
    """What config.json says about a run before it starts, on any machine."""
    # train() sorts these before it writes the file.
    indices = tuple(sorted(config.normalize_obs_excluded_indices))
    config = dataclasses.replace(config, normalize_obs_excluded_indices=indices)
    with tempfile.TemporaryDirectory() as folder:
        write_run_config(config, folder)
        found = records.read_json_object(Path(folder) / "config.json")
    return {key: value for key, value in found.items() if key not in MACHINE}


def setup_digest() -> str:
    """The sha256 of what config.json says about the setup, whatever the seed."""
    return records.canonical_sha256(settings(baseline(Path("train"), 0)))


#: An edit of the setup.
Change = Callable[[TrainConfig], TrainConfig]


def same(config: TrainConfig) -> TrainConfig:
    return config


@dataclass(frozen=True)
class Arm:
    """``change`` edits the setup. ``source`` reuses published runs instead.

    ``make`` makes a policy without PPO, such as ``studies._copy.make``. It
    writes one finished run folder for each of the ``forms``, which edit the
    setup further, with one snapshot in it. The job plays the study's episodes
    once, as step 0, with its first form.

    An arm can start from such a job of its own pair. Its ``change`` then sets
    ``warm_start=WarmStartConfig("ARM/FORM")``, with any other options. The
    kit fills in the folder, the step and the sha256 of every file.
    """

    change: Change = same
    #: The other study's evidence file, and the arm's name in it.
    source: tuple[Path, str] | None = None
    make: Callable[[Mapping[str, TrainConfig]], None] | None = None
    forms: Mapping[str, Change] = field(default_factory=lambda: {"train": same})
    #: Added to the pair's seed, for a job that needs seeds of its own.
    shift: int = 0


@dataclass(frozen=True)
class Study:
    #: The module's name, its page and its evidence file.
    name: str
    page: Path
    evidence: Path
    schema: str
    arms: Mapping[str, Arm]
    #: Pair number -> training seed. Evaluation streams start 1,000,000 higher.
    #: A job is called ARM-NUMBER. An arm's name may have hyphens, a number not.
    seeds: Mapping[str, int]
    #: A block of courtside_dynamics.seed_ledger.
    score_seeds: tuple[int, int]
    #: The steps whose policies are scored. The last is the budget.
    scored: tuple[int, ...] = (FIRST,)
    #: Also score the scripted player.
    scripted: bool = False

    def __post_init__(self) -> None:
        if any("-" in number for number in self.seeds):
            raise ValueError(f"a pair number has a hyphen: {list(self.seeds)}")

    @property
    def jobs(self) -> tuple[str, ...]:
        own = [name for name, arm in self.arms.items() if not arm.source]
        jobs = tuple(f"{name}-{number}" for number in self.seeds for name in own)
        return ((SCRIPTED,) if self.scripted else ()) + jobs

    def arm(self, job: str) -> Arm:
        return self.arms[job.rsplit("-", 1)[0]]

    def seed(self, job: str) -> int:
        return self.seeds[job.rsplit("-", 1)[1]] + self.arm(job).shift

    def steps(self, name: str) -> tuple[int, ...]:
        """The PPO steps at which an arm's policies are scored."""
        return (0,) if self.arms[name].make else self.scored

    def config(self, job: str, directory: Path) -> TrainConfig:
        base = baseline(directory, self.seed(job), self.scored[-1])
        return self.arm(job).change(base)


# --- run and score ---------------------------------------------------------


class Watched:
    """A trained policy that also logs what it does with every ball it must play.

    A ball is A's to play from its bounce on A's side to A's hit or the next
    bounce. Each has the paddle's top forward speed, and the mean forward
    command before it is clipped to -1 and 1.
    """

    def __init__(self, policy: CheckpointPolicy) -> None:
        self._network: Any = policy._model.policy
        self._normalizer = policy._normalizer
        self._balls: list[list[float]] = []
        self._playing = False

    def command(self, observation: np.ndarray) -> np.ndarray:
        batch = observation[None, :].astype(np.float64)
        if self._normalizer is not None:
            batch = self._normalizer.normalize_obs(batch)
        states, _ = self._network.obs_to_tensor(batch)
        mean = self._network.get_distribution(states).distribution.mean
        return mean.detach().numpy()[0]

    def __call__(self, observation: np.ndarray) -> np.ndarray:
        command = self.command(observation)
        playing = bool(
            observation[OBS_BOUNCE_COUNT_INDEX] >= 1
            and observation[OBS_RETURNER_INDEX] > 0
            and observation[OBS_BALL_SIDE_INDEX] > 0
        )
        if playing:
            if not self._playing:
                self._balls.append([-np.inf, 0.0, 0.0])
            ball = self._balls[-1]
            ball[0] = max(ball[0], float(observation[12]))
            ball[1] += float(command[0])
            ball[2] += 1
        self._playing = playing
        return np.clip(command, -1.0, 1.0).astype(np.float64)

    def balls(self) -> list[list[float]]:
        """The finished episode's balls, as [top speed, mean command]."""
        balls = [[round(top, 2), round(sent / n, 2)] for top, sent, n in self._balls]
        self._balls, self._playing = [], False
        return balls


def score(
    policy: Callable[[np.ndarray], np.ndarray],
    seeds: tuple[int, int],
    env_class: type[PaddleTennisEnv] = PaddleTennisEnv,
) -> dict[str, Any]:
    """Play the study's own episodes on the unshaped evaluation task.

    For a trained policy, a row also has its ``balls`` and ``shots``: the
    paddle's forward speed at A's first hit of each point it receives, and how
    far past the net the ball landed, in or out.
    """
    start, last = seeds
    validate_seed_range(start, last - start + 1, allow=(seeds,))
    watched = Watched(policy) if isinstance(policy, CheckpointPolicy) else None
    episodes = []
    with env_class(**get_protocol(PROTOCOL).env_kwargs) as env:
        for index, seed in enumerate(range(start, last + 1)):
            points, _ = run_episode(
                env, watched or policy, seed, first_server="ab"[index % 2]
            )
            if points[-1].episode_end != "timeout":
                raise ValueError(f"seed {seed} ended early or unsafely")
            row: dict[str, Any] = {
                "returns": points[-1].episode_valid_return_count_a,
                "rally_returns": points[-1].episode_rally_returns_a,
            }
            for role, serving in zip(ROLES, (False, True), strict=True):
                own = [p for p in points if p.serve_side_is_policy == serving]
                first = [p.first_return or {} for p in own]
                row[role] = [
                    len(own),
                    sum(p.policy_hits >= 1 for p in own),
                    sum(bool(f.get("crossed")) for f in first),
                    sum(bool(f.get("landed_in")) for f in first),
                    sum(p.policy_hits >= 2 for p in own),
                ]
            if watched:
                row["balls"] = watched.balls()
                row["shots"] = [
                    [
                        round(p.first_return["paddle_forward_m_s"], 2),
                        p.first_return["landing_x_m"],
                    ]
                    for p in points
                    if not p.serve_side_is_policy and p.policy_hits and p.first_return
                ]
            episodes.append(row)
    return {"seed_start": start, "episodes": episodes}


def logged(config: TrainConfig, scored: Sequence[int]) -> dict[str, Any]:
    """The real action noise at each scored step, and what each third looks like.

    ``updates`` has the mean of each third of training. ``reward`` is the
    training reward per episode, so it is about the noisy play that PPO trains.
    """
    with open(Path(config.log_dir) / "metrics/progress.csv", newline="") as file:
        rows = list(csv.DictReader(file))
    std = [
        (int(r["time/total_timesteps"]), float(r["train/action_std"]))
        for r in rows
        if r.get("train/action_std")
    ]
    noise: dict[str, Any] = {
        str(at): next(value for step, value in std if step >= at) for at in scored[:-1]
    }
    noise[str(scored[-1])] = std[-1][1]
    floor = (config.action_noise_floor or 0) * 1.0001
    noise["first_at_floor"] = next((s for s, x in std if x <= floor), None)
    updates = {}
    for name, column in (
        ("approx_kl", "train/approx_kl"),
        ("clip_fraction", "train/clip_fraction"),
        ("explained_variance", "train/explained_variance"),
        ("reward", "rollout/ep_rew_mean"),
    ):
        values = [float(r[column]) for r in rows if r.get(column)]
        thirds = [third for third in np.array_split(values, 3) if len(third)]
        updates[name] = [round(float(np.mean(third)), 4) for third in thirds]
    return {"noise": noise, "updates": updates}


def problem(study: Study) -> str | None:
    """Why this checkout may not run ``study``, if so."""
    if found := checkout_package_mismatch(ROOT) or cpu_numerics_problem():
        return found
    # A run record counts edits only. New files are not in its commit either.
    new = ["git", "-C", str(ROOT), "ls-files", "-o", "--exclude-standard"]
    new += ["src", "studies", "tools"]
    if _git_dirty() is not False or subprocess.check_output(new):
        return "commit the code before running a job"
    if study.evidence.exists():
        return f"{study.name} is published. {study.page} says how to repeat it"
    if setup_digest() != SETUP_SHA256:
        return f"{SETUP.name} no longer gives {SETUP_NAME}. Raise its number"
    start, last = study.score_seeds
    try:
        validate_seed_range(start, last - start + 1, allow=(study.score_seeds,))
        Results(study, {"jobs": {}})  # checks the published runs that arms reuse
    except ValueError as error:
        return str(error)
    return None


def started(
    study: Study, root: Path, job: str, config: TrainConfig, here: Mapping[str, Any]
) -> TrainConfig:
    """Let a warm start read the made job of the same pair, and only as scored."""
    assert config.warm_start is not None
    name, form = Path(config.warm_start.source_run_dir).parts
    source = f"{name}-{job.rsplit('-', 1)[1]}"
    path = root / source / "score.json"
    if not path.is_file():
        raise SystemExit(f"{job} starts from {source}, and there is no {path}. Run {source} first")
    made = records.read_json_object(path)
    if [made.get(key) for key in ("schema", "job", "git")] != [study.schema, source, here]:
        raise SystemExit(
            f"{job} starts from {source}, and {path} is from another study or commit, "
            f"{made['git']['sha']}. Check that commit out, or use another DIR"
        )
    pins = made["forms"][form]
    start = dataclasses.replace(
        config.warm_start,
        source_run_dir=path.parent / form,
        snapshot_step=pins["step"],
        # train() compares these before it writes anything.
        expected_artifact_sha256=pins["sha256"],
    )
    return dataclasses.replace(config, warm_start=start)


def finished(
    config: TrainConfig, asked: dict[str, Any], here: Mapping[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The run record and config.json of ``config``, if that run is finished."""
    directory = Path(config.log_dir)
    folder, path = directory.parent, directory / records.RUN_RECORD_NAME
    record = records.read_json_object(path) if path.is_file() else {}
    if record.get("status") != "completed" or record["git"] != here:
        raise SystemExit(
            f"{folder} is still running, unfinished or from another commit. "
            "If no process is running it, delete it"
        )
    # Another study may have trained this folder. DIR can have another name now.
    made = records.read_json_object(directory / "config.json")
    wanted, found = asked["train_config"], made["train_config"]
    wanted["log_dir"] = found["log_dir"]
    if wanted["warm_start"] and found["warm_start"]:
        # The sha256 of the files says what the run started from.
        wanted["warm_start"]["source_run_dir"] = found["warm_start"]["source_run_dir"]
    if {key: made.get(key) for key in asked} != asked:
        raise SystemExit(f"{folder} has a run with other settings. Use another DIR")
    if record["budget"]["trained_timesteps"] != config.total_timesteps:
        raise ValueError(f"{folder.name} stopped before {config.total_timesteps} steps")
    return record, made


def snapshots(config: TrainConfig, steps: Sequence[int]) -> dict[int, RunArtifact]:
    """The run's snapshots at these steps, all there and undamaged."""
    artifacts, problems = run_artifacts(config.log_dir, ("snapshots",))
    found = {a.step: a for a in artifacts if a.step is not None and a.step in steps}
    if problems or len(found) != len(steps):
        name = Path(config.log_dir).parent.name
        raise ValueError(f"{name} has missing or damaged snapshots: {problems}")
    return found


def pinned(config: TrainConfig) -> dict[str, Any]:
    """The step and the sha256 of the files that a warm start from a made run reads."""
    step = config.total_timesteps
    saved = snapshots(config, [step])[step]
    settings_file = records.sha256_file(Path(config.log_dir) / "config.json")
    sums = (saved.model_sha256, saved.normalizer_sha256, settings_file)
    names = warm_start_artifact_names(step)
    return {"step": step, "sha256": dict(zip(names, sums, strict=True))}


def run(study: Study, root: Path, job: str) -> None:
    """Train or make one job and score it, writing ``DIR/JOB/score.json`` last.

    If only the scoring is missing, the same commit can add it.
    """
    import torch  # after the package, or its CPU results are not the pinned ones

    # Two threads round differently from one, from the first update on. What
    # counts is the number now, whether the variables or a call set it.
    if (threads := torch.get_num_threads()) != 1:
        raise SystemExit(
            f"torch uses {threads} CPU threads, which changes the results. Run\n"
            f"OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src "
            f"python -m studies.{study.name} run {root} {job}"
        )
    if found := problem(study):
        raise SystemExit(found)
    folder, here = root / job, {"sha": _git_sha(), "dirty": False}
    if (folder / "score.json").exists():
        raise SystemExit(f"{folder} is already scored")
    result: dict[str, Any] = {
        "schema": study.schema,
        "job": job,
        "setup": SETUP_NAME,
        "protocol": PROTOCOL,
        "threads": threads,
    }
    if job == SCRIPTED:
        folder.mkdir(parents=True, exist_ok=True)
        played = score(PaddleTennisEnv.scripted_player, study.score_seeds)
        result |= {"git": here, "scores": {"0": played}}
        records.write_json_atomic(folder / "score.json", result)
        return
    arm, (*earlier, last) = study.arm(job), study.scored
    configs = {f: edit(study.config(job, folder / f)) for f, edit in arm.forms.items()}
    config = next(iter(configs.values()))
    env: type[PaddleTennisEnv] = config.eval_env_fn.func  # type: ignore[union-attr]
    if not arm.make:
        rollout = config.n_envs * config.model_kwargs["n_steps"]
        if (
            config.total_timesteps != last
            or last % rollout
            or any(step % config.eval_freq or not 0 < step < last for step in earlier)
        ):
            raise SystemExit(f"no policy is saved at some of the steps {study.scored}")
        if config.warm_start:
            configs["train"] = config = started(study, root, job, config, here)
    asked = {form: settings(each) for form, each in configs.items()}
    if " at 0x" in json.dumps(asked):
        # The address is new in every process, so no later one can compare it.
        raise SystemExit(f"{job} has a setting without a name, such as a lambda")
    if not folder.exists():
        if arm.make:
            arm.make(configs)
        else:
            train(config)
    runs = [finished(each, asked[form], here) for form, each in configs.items()]
    (record, made), directory = runs[0], Path(config.log_dir)
    result |= {key: record[key] for key in ("git", "versions", "wall_clock")}
    result |= {"task": record["task"]["task_id"], "seed": made["train_config"]["seed"]}
    if arm.make:
        only = config.total_timesteps
        policies = {0: directory / snapshots(config, [only])[only].model}
        forms = {form: pinned(each) for form, each in configs.items()}
        result |= {"made": made["made"], "forms": forms}
    else:
        saved = snapshots(config, earlier) if earlier else {}
        policies = {step: directory / saved[step].model for step in earlier}
        # The last snapshot precedes the last update, so take the final model.
        policies[last] = directory / "model" / "final_model.zip"
        result |= logged(config, study.scored)
        if config.warm_start:
            result["start"] = config.warm_start.expected_artifact_sha256
    result["policies"] = {str(s): records.sha256_file(p) for s, p in policies.items()}
    result["scores"] = {
        str(step): score(
            CheckpointPolicy(records.resolve_checkpoint(model), env, algo="PPO"),
            study.score_seeds,
            env,
        )
        for step, model in policies.items()
    }
    records.write_json_atomic(folder / "score.json", result)


# --- collect and count -----------------------------------------------------


def spread(values: Sequence[float]) -> list[float] | None:
    """The 10%, 50% and 90% points."""
    if not values:
        return None
    return [round(float(q), 2) for q in np.quantile(values, [0.1, 0.5, 0.9])]


def pool(scored: Mapping[str, Any]) -> dict[str, Any]:
    """Merge a policy's episodes into one row that gives the same shares.

    The row of a trained policy also has the number of ``balls`` it had to
    play and of ``swings`` at them. ``spread`` sums up the rest: the
    ``top_speed`` and the ``command`` of each ball, and the ``hit_speed`` and
    the landing ``depth`` of each first shot when receiving.
    """
    episodes = scored["episodes"]
    row = {role: np.sum([e[role] for e in episodes], axis=0).tolist() for role in ROLES}
    for key in ("returns", "rally_returns"):
        row[key] = float(np.mean([e[key] for e in episodes]))
    if "balls" in episodes[0]:
        balls = [ball for e in episodes for ball in e["balls"]]
        shots = [shot for e in episodes for shot in e["shots"]]
        row |= {
            "balls": len(balls),
            "swings": sum(top >= SWING for top, _ in balls),
            "top_speed": spread([top for top, _ in balls]),
            "command": spread([command for _, command in balls]),
            "hit_speed": spread([speed for speed, _ in shots]),
            "depth": spread([depth for _, depth in shots if depth is not None]),
        }
    return {**scored, "episodes": [row], "pooled": len(episodes)}


def collect(study: Study, root: Path) -> dict[str, Any]:
    """Read every finished job and check they came from one clean revision."""
    jobs = {}
    for job in study.jobs:
        path = root / job / "score.json"
        if path.is_file():
            row = records.read_json_object(path)
            if (row.pop("schema"), row.pop("job")) != (study.schema, job):
                raise ValueError(f"{path} is not {job}'s score")
            jobs[job] = row | {"scores": {s: pool(v) for s, v in row["scores"].items()}}
    revisions = {(j["git"]["sha"], j["git"]["dirty"]) for j in jobs.values()}
    if len(revisions) > 1 or any(dirty for _, dirty in revisions):
        raise ValueError(f"jobs come from mixed or uncommitted code: {revisions}")
    return {"schema": study.schema, "steps": study.scored[-1], "jobs": jobs}


def rates(scored: Mapping[str, Any]) -> dict[str, float]:
    """One scored policy: shots per episode, and shares of points by role.

    ``returned`` counts landed shots from balls the opponent returned: all but
    the first ones against a serve. Whole numbers are subtracted, so that
    rounding never breaks a tie.
    """
    (row,) = scored["episodes"]
    pooled = scored["pooled"]
    result = {key: float(row[key]) for key in ("returns", "rally_returns")}
    landed = round(row["returns"] * pooled) - row["receiving"][COUNTS.index("landed")]
    result["returned"] = landed / pooled
    for role in ROLES:
        for name, count in zip(COUNTS[1:], row[role][1:], strict=True):
            result[f"{role}_{name}"] = float(count / row[role][0])
    return result


class Results:
    """A study's evidence joined with the published runs that its arms reuse.

    Every run must have its pair's training seed and the study's episodes. A
    reused run must exist too, with the study's budget and in the layout that
    ``collect`` writes. A run that started from a made policy must have
    started from the one that was scored.
    """

    def __init__(self, study: Study, evidence: Mapping[str, Any]) -> None:
        self.study = study
        self.scripted = evidence["jobs"].get(SCRIPTED)
        self.runs: dict[str, dict[str, Any]] = {}
        start, last = study.score_seeds
        for name, arm in study.arms.items():
            file, label = arm.source or (study.evidence, name)
            jobs = evidence["jobs"]
            if arm.source:
                published = records.read_json_object(file)
                jobs = published["jobs"]
                # In a longer run, a schedule has gone less far at the same step.
                if published.get("steps") != study.scored[-1]:
                    raise ValueError(f"{file.name} has no runs of {study.scored[-1]} steps")
            self.runs[name] = {}
            steps = study.steps(name)
            for number in study.seeds:
                job, seed = f"{label}-{number}", study.seed(f"{name}-{number}")
                if job not in jobs and not arm.source:
                    continue  # not scored yet
                run = jobs.get(job, {"scores": {}})
                scores = [run["scores"].get(str(step), {}) for step in steps]
                played = {(s.get("seed_start"), s.get("pooled")) for s in scores}
                if run.get("seed") != seed or played != {(start, last - start + 1)}:
                    raise ValueError(
                        f"{file.name} has no {job} with training seed {seed} and "
                        f"pooled scores on seeds {start}-{last} at {steps}"
                    )
                self.runs[name][number] = run
        for number in study.seeds:
            pair = {name: r[number] for name, r in self.runs.items() if number in r}
            forms = [f["sha256"] for r in pair.values() for f in r.get("forms", {}).values()]
            for name, run in pair.items():
                if "start" in run and run["start"] not in forms:
                    raise ValueError(f"{name}-{number} did not start from a scored policy")

    def values(self, arm: str, key: str, step: int) -> list[float]:
        """One number per finished run. ``noise`` comes from the training log."""
        if key == "noise":
            return [run["noise"][str(step)] for run in self.runs[arm].values()]
        return [rates(run["scores"][str(step)])[key] for run in self.runs[arm].values()]

    def average(self, arm: str, key: str, steps: Sequence[int]) -> dict[str, Fraction]:
        """Pair -> a number of ``rates``, over all of a run's episodes at ``steps``.

        It is exact, so that rounding never decides a comparison.
        """
        role, _, count = key.partition("_")
        averages = {}
        for number, run in self.runs[arm].items():
            top = bottom = 0
            for scored in (run["scores"][str(step)] for step in steps):
                (row,), pooled = scored["episodes"], scored["pooled"]
                if role in ROLES:
                    top += row[role][COUNTS.index(count)]
                    bottom += row[role][0]
                else:
                    top += round(row[key] * pooled)
                    bottom += pooled
            averages[number] = Fraction(top, bottom)
        return averages

    def complete(self) -> bool:
        return all(len(runs) == len(self.study.seeds) for runs in self.runs.values())


def wins(low: Iterable[float | Fraction], high: Iterable[float | Fraction]) -> int:
    """In how many pairs the second is larger. A tie counts for neither."""
    return sum(b > a for a, b in zip(low, high, strict=True))


def pair_rule(results: Results, key: str, step: int, enough: int) -> str:
    """The arm that has more in ``enough`` pairs of runs with the same seed."""
    if not results.complete():
        return "INCOMPLETE"
    (a, first), (b, second) = (
        (arm, results.values(arm, key, step)) for arm in results.study.arms
    )
    if wins(first, second) >= enough:
        return b.upper()
    return a.upper() if wins(second, first) >= enough else "NO CLEAR DIFFERENCE"


# --- tables ----------------------------------------------------------------

#: A column: its title, its key in ``rates`` (or ``noise``) and its format.
Column = tuple[str, str, str]


def millions(step: int) -> str:
    return f"{step / 1e6:.1f}M".replace(".0M", "M")


def table(header: Sequence[str], rows: Iterable[Sequence[str]]) -> list[str]:
    """``header`` may hold cells that are several columns wide."""
    top = f"| {' | '.join(header)} |"
    lines = [top, "|---" * (top.count("|") - 1) + "|"]
    return lines + [f"| {' | '.join(row)} |" for row in rows]


def seed_table(
    results: Results, arm: str, columns: Sequence[Column], updates: bool = False
) -> list[str]:
    """Every run of one arm at each scored step, with its update sizes."""
    each = " | ".join(map(millions, results.study.scored))
    header = ["Seed", *(f"{title}: {each}" for title, _, _ in columns)]
    cells = [[number] for number in results.runs[arm]]
    for _, key, form in columns:
        for step in results.study.scored:
            for row, value in zip(cells, results.values(arm, key, step), strict=True):
                row.append(format(value, form))
    if updates:
        header.append("`approx_kl`, each third")
        for row, job in zip(cells, results.runs[arm].values(), strict=True):
            row.append(" / ".join(f"{x:.2f}" for x in job["updates"]["approx_kl"]))
    return [f"**{arm}**", "", *table(header, cells), ""]


def average_table(results: Results, columns: Sequence[Column]) -> list[str]:
    """Every arm's average over its seeds, step by step."""
    rows = [
        [f"{arm}, {millions(step)}"]
        + [format(np.mean(results.values(arm, key, step)), f) for _, key, f in columns]
        for step in results.study.scored
        for arm in results.study.arms
        if results.runs[arm]
    ]
    return [*table(["Average", *(title for title, _, _ in columns)], rows), ""]


def main(study: Study, report: Callable[[Results], list[str]]) -> None:
    parser = argparse.ArgumentParser(prog=f"python -m studies.{study.name}")
    commands = parser.add_subparsers(dest="command", required=True)
    launch = commands.add_parser("run", help="train and score one job")
    launch.add_argument("root", type=Path)
    launch.add_argument("job", choices=study.jobs)
    show = commands.add_parser("report", help="print the tables")
    show.add_argument("root", type=Path, nargs="?", help="default: the evidence")
    show.add_argument(
        "--write", action="store_true", help="save DIR's scores as the evidence"
    )
    args = parser.parse_args()
    if args.command == "run":
        run(study, args.root, args.job)
    else:
        if args.write and study.evidence.exists():
            parser.error(f"{study.evidence} exists, and evidence is never replaced")
        if args.root is None and not study.evidence.exists():
            parser.error("nothing is published yet, so name the folder with the jobs")
        if args.root is not None and not args.root.is_dir():
            parser.error(f"there is no folder {args.root}")
        found = (
            collect(study, args.root)
            if args.root
            else records.read_json_object(study.evidence)
        )
        if args.write and set(found["jobs"]) != set(study.jobs):
            parser.error("some jobs are not scored yet, so there is nothing to publish")
        lines = report(Results(study, found))
        if args.write:
            text = json.dumps(found, separators=(",", ":"), sort_keys=True)
            study.evidence.write_text(text + "\n")
        print("\n".join(lines))
