# PaddleTennis spin migration

The 48-element observation now reports the ball's angular velocity in
rad/s in the player's court frame at indices 6–8. MuJoCo stores the
free joint's angular velocity in the ball frame. Both the probe court
and the training environment rotate this three-vector by the current
ball quaternion. Side B then turns the court 180° around the vertical
axis, reversing x and y and preserving z.

## Starting a run

Use the current PaddleTennis recipe with fresh policies and normalization
statistics. Reharvest drill libraries and demonstrations. The two identifiers
are `task_id = paddle-tennis-ground/3` and `observation_id = paddle-world-spin/2`.
The spin correction arrived with `paddle-tennis-ground/2`. Version 3 changed
the ball, the back edge and the forward control
([plan](design_paddle_tennis_ground3.md)), but not the observation.
They travel with the model and normalizer observation spaces, environment
profiles, evaluation fingerprint, run record and library headers. The names
of the three inputs changed to `ball_court_spin_x`, `ball_court_spin_y` and
`ball_court_spin_z`.

Use `paddle-npoint@v5` for selection. It scores 30 paired episodes of up
to 1,500 steps on the task reward. The `paddle-shaped@v5` control enables
contact and reach shaping. Both protocols record the first server as
`initial_serve_side_is_policy`. Its mean is 0.5 on a full alternating batch.
The final point's server can differ in continuous play. Score rows record
the selection rule version independently.

Use the producing revision to replay v2, v3 or v4 artifacts. For v4 that is
commit `a614266`. The original observation lacks the orientation needed to convert stored local spin to
court spin. Enabling legacy file loading cannot make the versions compatible.
Keep historical scores separate from corrected runs.

## Evidence

The reference revision was [4629d55](https://github.com/kuds/courtside-dynamics/tree/4629d551a36d652933660840903047e63e1d8466).
A controlled rally at seed 17 previously gave identical observations for
two balls with the same local spin and opposite world spin. The corrected
observations distinguish +30 and −30 rad/s on y. The same action produces
post-bounce x velocities of +0.370 and −0.370 m/s, respectively. On the
ball of version 3 they are +0.257 and −0.257 m/s.

In the seed 23 scripted rally at step 386, the local vector differed from
MuJoCo's world reference by 17.055 rad/s in Euclidean norm (3.331 rad/s on
version 3). The corrected
vector agrees with `mj_objectVelocity` within 1e−12 rad/s. The integration
tests exercise both player views and mirrored, nonidentity orientations.
Long simulated trajectories can still diverge under contact dynamics.

## Other environments

BallBounce, WallBall and HumanoidTennisCoop now expose world spin under
the names `ball_world_spin_x`, `ball_world_spin_y` and `ball_world_spin_z`.
Each position in the table is zero-based. At seed 17, two initial states
with identical local spin and opposite ±30 rad/s world y spin produced
identical policy inputs in each previous environment. The corrected inputs
differ at the y component. One zero-action step produces the measured
opposite x velocities after impact.

| Environment | Observation identifier | Slots | Rebound x velocity (m/s) |
|---|---|---|---|
| BallBounce | `ball-bounce-observation/2` | 18–20 | ±0.070 |
| WallBall | `wall-ball-observation/2` | 17–19 | ±0.341 |
| HumanoidTennisCoop | `humanoid-tennis-coop-observation/2` | 178–180 | ±0.170 |

Use fresh policies and normalization statistics for these tasks. WallBall is
closed since. Its code and the P5 transfer probe, which copied spin directly
across the two environments, are at commit `dfe644a`. A policy from before this
correction needs the commit that trained it. BallBalance exposes only the ball's position and
linear velocity, so its observation format is unchanged.
