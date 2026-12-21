"""Courtside Dynamics: MuJoCo environments for learning racket sports with RL.

The long-term goal of this project is to train humanoid agents that can rally
and play tennis. The environments in this package form a progression of
stepping stones toward that goal, from simple ball balancing and paddle
juggling up to full wall-rally and (eventually) humanoid tennis.
"""
from __future__ import annotations

# First, before anything here can reach torch: pin MKL's CPU numerics so a
# CPU score is the same on every host (docs/DECISIONS.md, "CPU scores pin
# MKL's numerics"). MKL reads the setting once, at its first call.
from courtside_dynamics.numerics import pin_cpu_numerics as _pin_cpu_numerics

_pin_cpu_numerics()

from gymnasium.envs.registration import WrapperSpec, register  # noqa: E402

# 0.2.0: WallBall contact physics made realistic (ball contact priority
# + solref tuned to regulation-like restitution; racket reaches a
# grounded ball). Task dynamics changed, so results are not comparable
# with earlier runs.
# 0.3.0: first registered centralized cooperative two-G1 tennis environment.
# This adds a new environment/API without changing the existing task IDs.
# 0.4.0: WallBall enforces the wall-ball rally rules it was always meant
# to have: the episode terminates on the second consecutive floor
# bounce (with ``double_bounce_penalty``), paddle/wall touch readings
# come from ball contact forces (a sagging paddle scraping the floor no
# longer pays the paddle bonus, opens the wall gate, or resets the
# stall clock), the stall cutoff runs from reset instead of arming only
# after the first contact, and the obs gains ``floor_bounce_count``
# (20->21 dims). This realizes the env's intended termination spec rather
# than changing it, but
# reward/episode-length curves (and saved policies, due to the obs
# change) are not comparable with earlier runs.
# 0.5.0: fixed-stage humanoid-tennis curriculum contracts, physical pelvis
# welds, action masking/PD holds, Stage 0–2 objectives and recipes, and held-out
# promotion metrics. The registered action/observation dimensions remain
# 58/299; stages 3–5 stay explicit planned-only presets.
# 0.6.0: registered Gymnasium IDs are unversioned.
# 0.7.0: BallBounce uses substep ball-paddle pair contacts, rewards only
# deliberate upward top-face rebounds, terminates relative to the paddle, and
# corrects its rotation units and vertical actuator authority. Its observation
# grows from 18 to 30 values to expose spin, contact-event state, and time.
# Existing BallBounce policies are incompatible and should be retrained.
# 0.8.0: WallBall replaces its raw 5-motor racket with a face-only paddle at a
# fixed 10-degree upward pitch. Three normalized actions now command
# force-limited x/y/z position targets, and yaw/pitch removal shrinks
# observations from 26 to 22 values. Existing WallBall policies, normalizers,
# replay buffers, and raw simulator states are incompatible and must not be
# resumed.
# 0.9.0: WallBall one-bounce training adds tapered recovery-state resets and
# recoverable-bounce credit while keeping evaluation on full normal serves.
# The bonus-eligibility flag grows WallBall observations from 22 to 23 values,
# so 0.8 WallBall policies and VecNormalize statistics must be retrained.
# 0.10.0: WallBallBaseline geometry recalibration -- per-preset paddle slide
# damping (8), lane front widened to x=-1.6, and a softened non-terminal
# early-touch fine -- so the second exchange is learnable. Shapes unchanged;
# 0.9 baseline policies and statistics are not comparable.
# 0.11.0: WallBall bootstrap package -- once-per-episode outright
# first_hit_bonus, weak_return_penalty fined retries, a performance-gated
# serve-spread ladder (WallBallBootstrap recipe), and curriculum plumbing
# (serve_start_x / paddle_start_x / paddle_x_fence / schedulable damping).
# Existing recipes unchanged; 0.10 artifacts remain comparable.
# 0.11.1: WallBall court markings -- render-only floor sites for the wall
# base, baseline, metre ticks, and the preset's lane/home/fence/serve
# lines (repositioned each reset). No physics, observation, or reward
# change; all 0.11 artifacts remain comparable.
# 0.12.0: starter run-configs ship as package data
# (courtside_dynamics/run_configs/, discover via
# run_config.available_run_configs / copy_starter_config) and the SAC
# recipes carry their Colab-calibrated n_envs=8 so the worker count
# layers correctly under TOML files. Physics unchanged; 0.11 artifacts
# remain comparable.
# 0.13.0: WallBallBaseline recalibration from runs 20260717_165358 /
# 20260718_023737 (weak_return_penalty 0.1 fined retries in training
# with strict eval, gamma 0.995, ge_5 selection tiebreak); WallBall
# court_style kwarg ("diagnostic" | "tennis" | "none", render-only
# to-size ITF half-court with the wall as the net); notebook resolves
# the recipe's run config automatically (resolve_run_config_file).
# Eval task unchanged -- eval metrics remain comparable with 0.10+.
# 0.14.0: WallBallBaseline recalibration reverted (run 20260718_213222
# falsified the weak-return retry: asymmetric penalties taught soft,
# unchainable returns; ge_5 tiebreak kept); new wall_reward_increment
# env kwarg (n-th return banks 1 + (n-1)*increment; 0.0 default is
# bit-identical, ships dark, ladder-calibrated at 0.5); run directories
# restructured (model/ metrics/ reports/ media/; readers fall back to
# the legacy flat layout) and eval_info.png split into themed pages.
# 0.15.0: new WallBallDepthCurriculum recipe -- open scoring (volleys
# legal, no early-touch fine) with a performance-gated depth ladder
# that walks the paddle fence from volley range to the workspace
# baseline (five stages calibrated by tools/depth_stage_sweep.py);
# WallBallBootstrap marked historical. A new metric era: depth-ladder
# numbers are not comparable to fixed-lane baseline runs (reference:
# 20260718_023737).
# 0.16.0: humanoid-tennis stringbed collision bounds fixed (the
# racket_contact_scale enlargement now physically collides; stage-1
# oracle recalibrated) and the three tennis stage recipes gain
# task-metric selection, gSDE exploration, escrowed hit shaping
# (stages 1-2), normalize_reward=False, and per-stage early-stop
# patience. A new metric era for the tennis stages: contact behavior
# and rewards changed, so prior tennis-stage artifacts are not
# comparable. Eager algo/model_kwargs validation in
# build_train_config. WallBall recipes unchanged.
# 0.16.1: version bump only; no physics, observation, action, or
# recipe changes -- 0.16.0 artifacts remain comparable.
# 0.17.0: WallBallDepthCurriculum promotion window widened
# (sustain_evals 2 -> 3, window_mean) after run 20260721_142121's
# stage-0 exit cleared on a 2-eval mean of 3.08 (~0.3 SE above the
# bar). Threshold unchanged at 3.0. Promotion timing -- and therefore
# stage_index trajectories -- are not comparable with 2-eval runs;
# per-stage eval metrics remain comparable.
# 0.18.0: performance-gated runs archive each stage's best triple to
# model/stage_bests/stage_NN/ (before the advance's selection reset
# destroys it) and write reports/curriculum_stages.json (entry/exit
# timesteps, eval counts, promotion windows, per-stage bests);
# config.json's gate block now records promotion_rule /
# advance_update_pause_steps / clear_replay_buffer_on_advance. No
# physics, reward, or training-behavior change; all 0.17.0 artifacts
# and curves remain comparable.
# 0.19.0: WallBallDepthCurriculum replaces its all-stage common
# front-court refuge with overlapping sliding paddle windows and raises
# the default budget to 6M steps. New info-only counters distinguish
# pre-bounce, post-bounce, opening-volley, and post-bounce-return
# behavior. Policy spaces and rewards are unchanged, but curriculum
# trajectories start a new comparison era.
__version__ = "0.25.0"

# Register environments with gymnasium so they can be created via
# ``gymnasium.make("CourtsideDynamics/BallBalance")`` etc.
# The environments settle their own rewards on the final step. Apply
# explicit Gymnasium time limits inside that same boundary.
_HORIZON = (
    WrapperSpec(
        name="internal_horizon",
        entry_point="courtside_dynamics.envs._base:internal_horizon",
        kwargs={},
    ),
)
register(
    id="CourtsideDynamics/BallBalance",
    entry_point="courtside_dynamics.envs.ball_balance:BallBalanceEnv",
    additional_wrappers=_HORIZON,
)

register(
    id="CourtsideDynamics/BallBounce",
    entry_point="courtside_dynamics.envs.ball_bounce:BallBounceEnv",
    additional_wrappers=_HORIZON,
)

# WallBall uses realistic ball restitution and a slide_z range that can
# address a grounded ball. Results from the earlier, nearly inelastic
# implementation are not comparable.
register(
    id="CourtsideDynamics/WallBall",
    entry_point="courtside_dynamics.envs.wall_ball:WallBallEnv",
    additional_wrappers=_HORIZON,
)

# PaddleTennis is the two-sided rung between wall-ball and humanoid
# tennis: the calibrated paddles rally 1v1 across a regulation net on
# the probe-frozen 13 m court (docs/design_paddle_tennis.md).
register(
    id="CourtsideDynamics/PaddleTennis",
    entry_point="courtside_dynamics.envs.paddle_tennis:PaddleTennisEnv",
    additional_wrappers=_HORIZON,
)

register(
    id="CourtsideDynamics/HumanoidTennisCoop",
    entry_point=(
        "courtside_dynamics.envs.humanoid_tennis:HumanoidTennisCoopEnv"
    ),
    additional_wrappers=_HORIZON,
)

__all__ = ["__version__"]
