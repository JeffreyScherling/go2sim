# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Simulation of the Unitree Go2 robot dog: MuJoCo computes the physics, Panda3D renders it.
All commands, keys and default values are in `COMMANDS.md`.

## Current Status

@STATUS.md

Update `STATUS.md` in the same commit when something important changes.

## Architecture

- **The robot model is not in Git.** `go2_description/` is third-party, marked as proprietary and
  ignored by Git; `README.md` explains the download. Never commit it or files derived from it.
- **One object, four sources.** `Go2Simulation` (`controller.py`) inherits from `ShowBase`,
  `GaitMixin` (`gait.py`), `UIMixin` (`ui.py`) and `RendererMixin` (`renderer.py`). The mixins have
  no state of their own: every attribute they use is created in `Go2Simulation.__init__`, except
  a few jump attributes set in `start_jump`/`update_jump`. `UIMixin` also contains the jump, lie
  and stand-up motions, not only the user interface.
- **Parameters** (paths, poses, gains, gait timing) are constants in `robot_model.py` and reach the
  other modules through `from .robot_model import *`.
- **Two models of the same robot.** `create_mjcf()` rebuilds `go2_mjcf.xml` from
  `go2_flat_base.urdf` at every start (trunk, free joint, ground, actuators, scaled masses), so
  never edit the MJCF by hand. `yourdfpy` loads the URDF meshes separately; each mesh is attached
  to a MuJoCo body with a fixed offset computed at start.
- **The look is made of shaders** (`renderer.py`), without textures or Panda3D lights. All colors and
  pattern values come from `design/`: a file in `sets/` names one in `dog/`, one in `floor/` and optionally
  one in `sky/`, whose horizon color then replaces the background color of the floor
  (unless the floor has `reflects_sky: false`). Its optional
  `floor_horizon` replaces `horizon` of the floor, the distance from the robot at which the floor ends.
  `design.py` loads them, and `Design.glsl()` replaces `@path@` in the shader sources with the value, so
  never write such a value into the code as well. `"pattern"` in the JSON selects the shader part
  (`COAT_PATTERNS`, `FLOOR_PATTERNS`, `SKY_PATTERNS`).
- **Below the translucent floor** lies the shadow (outback: `robot_root` flattened along the light) or the
  reflection (jungle and mirror, if `reflects_robot` is true in the floor: a mirrored instance of `robot_root`; the shader input `flip` lights it like
  the original). `update_paw_prints()` passes the paw prints to
  the floor. The force arrows also lie below the floor; their shader writes the depth of the point where
  the floor is looked through, so that the floor and the reflection do not hide them, but the robot does.
  `create_grass()` builds the tufts as tiles, so that Panda3D only draws the visible ones, and
  projects their shadows itself.

### Simulation step

`animate()` runs `simulation_step()` at a fixed 2 ms, independent of the frame rate. Order:

1. `update_balance()` computes roll, pitch and height corrections.
2. `update_control()` selects jump, lie, stand-up or gait and writes joint targets to `data.ctrl`.
3. `update_contact_force_distribution()` adds small offsets that equalize the foot forces.
4. `mj_step()`, then `measure_foot_forces()` for the next step.

`update_support_shift()` (called in step 2) shifts the trunk relative to the paws until the measured forces
are equal on average, front to rear and, when standing, left to right; lifting single paws, as in step 3, cannot do that.
It returns to zero for the gallop, which is tuned without it, and while turning in the walk.

`nominal_ctrl` holds the targets *without* the offsets from step 3. Use it, not `data.ctrl`, as the
start pose of a new motion; otherwise the offsets accumulate.

### Things that are easy to break

- Actuators are position servos (`tau = kp*(ctrl - q) - kv*qdot`). The walk and the jump change
  `actuator_gainprm`/`actuator_biasprm` at runtime; restore them from `default_gain`/`default_bias`.
- All motions are purely physical: never support the robot with external forces (`xfrc_applied`,
  `qfrc_applied`). A test checks this.
- The gallop is a bound: crouch and push-off with the rear legs, flight, landing on the front legs
  (`gallop_foot()`, `GALLOP_LEGS`). It only runs straight ahead; backward and turning fall back to
  the trot.
- The gallop starts from a stand and ends only at `GALLOP_STOP_PHASE`, followed by a stand until the
  trunk is level (`_pause_around_gallop()`, `pending_motion`): stopping in the air can make the
  robot fall. Start new motions from the gallop or the walk through `_brake_gallop_before()`.
- The gallop parameters are tuned together. After a change, check a few starts with random
  disturbances over at least 12 s (short runs hide late falls), stops at different phases and the
  sequence of foot contacts: speed and stability alone also accept a gait that drags the paws.
  Falls mostly begin in the first jump, so trace them back to the start before tuning the gait.
- Legs are named FL, FR, RL, RR in the code; the display shows the rear legs as HL and HR.

### Jump

`generate_jump.py` (SSQP optimizer, independent of the simulation) writes `go2_jump.json`.
`_load_jump_trajectory()` derives feedforward torques by inverse dynamics and mirrors left and
right. `update_jump()` tracks the trajectory until touchdown is detected, then blends into the stand.
The joint order in the JSON must match `JUMP_JOINT_ORDER`. SSQP gives the contact forces in the foot
frame, not in world coordinates. `trajectory_constraint_violation` in the JSON is the sum over all
steps, while the tolerance applies to each step.

## Checking Changes

**At most 100 simulation runs per test.** A test is one search, stability check or comparison.
Evaluate the result before starting the next one, prefer reasoning and rendered images to large
searches, and ask before exceeding the limit. The normal `uv run pytest` run does not count.

`uv run pytest` runs the simulation without a window; `test_mujoco.py` in the project folder is a
script, not a test. For experiments, use the fixtures in `tests/test_go2sim.py` as a pattern.
Creating `Go2Simulation` rewrites `go2_mjcf.xml`, so do not run several instances in the same project
folder at once.
