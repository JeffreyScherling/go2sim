# Status
no tag e9c89f8

As of 2026-12-30. Measured without a window, in a copy of the project.

## Done

- Physics with MuJoCo: gravity, joint dynamics, ground contact, friction.
- Walk, trot, gallop (bound), jump, lying down and standing up run without falling
  (10 s per gait and direction, 5 s for a jump).
- Forward speed: walk 0.24 m/s, trot 0.27 m/s, gallop 0.25 m/s.
- The simulation step without rendering runs about 13 times faster than real time.

## Open

- `diganose.py` fails with an `ImportError`: `URDF_FILE` and `resolve_mesh` are in
  `go2sim.robot_model`, not in `go2sim`.
- A jump within the first second after the start or after standing up initializes the balance
  during the jump. The target height is then wrong (measured 0.371 m instead of 0.295 m).
- The jump trajectory is not fully converged: constraint violation 0.130 at 0.3 m and 0.053 at
  0.25 m, tolerance 0.01. The solver still reports success; the simulation prints a warning.
- The robot jumps about 0.40 m with the 0.3 m trajectory and 0.36 m with the 0.25 m one.
- "Current State", "Future State" and "Structure" in `README.md` are outdated.
- There are no automated tests.
- Decide whether these tracked files are still needed: `go2_gangart_f2.patch` (for a file that no
  longer exists), `go2sim_sum.txt` (generated).
- `origin` and `backup` still contain the old history with `go2_description/` and its ZIP, although
  `go2_description/package.xml` says "Proprietary" (MYBOTSHOP). Only a force push replaces it.

## Decisions

- The robot model is not kept in Git; users download it from MYBOTSHOP (since 2026-12-30). It was
  also removed from the local history on that day; all earlier commit hashes changed, so older
  clones must be cloned again once the new history is on the remotes.
- The gallop only runs straight ahead; the trot handles backward and turning.
- The walk runs without the external support force on the trunk.

## Known Limitations

- Without the downloaded `go2_description/`, the program stops with a `FileNotFoundError`.
- Standing, trot and gallop are supported by an external horizontal force on the trunk
  (at most 100 N), so they are not purely physical.
- Paths are relative to the source folder, so the program only runs from the project, not as an
  installed wheel.
