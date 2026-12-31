# Commands

## Start

| Command | Effect | Default |
|---|---|---|
| `./run.bash` | Clears the terminal, generates a jump trajectory and starts the simulation. Overwrites `go2_jump.json` | jump distance 0.3 m |
| `uv run go2sim` | Starts the simulation with the existing `go2_jump.json` | see below |
| `uv run go2jump` | Generates the jump trajectory | see below |

## Options of `go2sim`

| Option | Effect | Default |
|---|---|---|
| `--set` | Design of the robot, the floor and the sky: the name of a file in `design/sets/`, e.g. `australia`, `djungle`, `djungle_dark`, `psychedelic_mirror`, `lab`, `dark_lab`, `light_lab` or `army_lab` | `australia` |

## Options of `go2jump`

| Option | Effect | Default |
|---|---|---|
| `--distance` | Jump distance in m | `0.25` |
| `--start-step` | Step (10 ms each) at which the robot leaves the ground | `60` |
| `--end-step` | Step at which the robot lands | `90` |
| `-o`, `--output` | Output file | `go2_jump.json` in the project folder |
| `-q`, `--qp-solver` | QP solver: `admm`, `hpipm` or `piqp` | `hpipm` |

## Keys in the simulation

| Key | Effect | Default |
|---|---|---|
| `W` / `S` | Move forward / backward while held; in Jump mode `W` jumps and `S` does nothing | – |
| `A` / `D` | Turn left / right while held; no effect in Jump mode | – |
| `F2` | Next movement mode: Schritt → Trab → Galopp → Jump. The robot finishes the current jump after a gallop and stands still for at least 0.5 s before and after it, until it is level | Schritt |
| `L` | Lie down; from the walk and the gallop, the robot stops first | – |
| `U` | Stand up | – |
| `C` | Camera glides along with the robot at a fixed height, or stays in place | follows |
| Mouse wheel | Zoom | – |
| Left mouse button + drag | Rotate the camera | – |
| Right mouse button + drag | Pan the camera | – |

## Development

| Command | Effect | Default |
|---|---|---|
| `uv run pytest` | Runs all tests without opening a window | Tests that need the model are skipped if `go2_description/` is missing |
| `uv run pytest -k jump` | Runs only the tests with `jump` in their name | – |
| `uv run python test_mujoco.py` | Converts the URDF and loads it in MuJoCo. Overwrites `go2_mjcf.xml` with a version without actuators; the next `go2sim` start restores it | – |
| `uv run python diganose.py` | Prints the geometry frames and the parent tree of the URDF | – |
| `./get_code.bash` | Collects the simulation source files (without `generate_jump.py`) in `go2sim_sum.txt` and copies them to the clipboard (needs `xclip`) | – |
| `uv build` | Builds the package | output in `dist/` |
