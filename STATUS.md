# Status
2026_12_25 3e55129

As of 2026-12-30. Measured without a window, in a copy of the project.

## Done

- Physics with MuJoCo: gravity, joint dynamics, ground contact, friction.
- Walk, trot, gallop (bound), jump, lying down and standing up run without falling
  (10 s per gait and direction, 5 s for a jump).
- Forward speed: walk 0.24 m/s, trot 0.27 m/s, gallop 0.25 m/s.
- Jump distance matches the plan: 0.29 m for 0.3 m, 0.26 m for 0.25 m.
- Automated tests cover gaits, lying down, standing up, jump and trajectory generation.
- The simulation step without rendering runs about 13 times faster than real time.

## Open

- `pycollada` 0.9.3 triggers NumPy deprecation warnings (setting `shape`); a future NumPy version
  could break loading the meshes.
- `run.bash` recalculates `go2_jump.json` at every start, so Git shows the file as changed although
  only solver run times differ. Left as it is for now.

## Decisions

- The robot model is not kept in Git; users download it from MYBOTSHOP (since 2026-12-30). It was
  also removed from the history on that day, and the GitHub repository was created anew, because
  `go2_description/package.xml` says "Proprietary" (MYBOTSHOP). All earlier commit hashes changed,
  so older clones must be cloned again.
- The gallop only runs straight ahead; the trot handles backward and turning.
- The walk runs without the external support force on the trunk.

## Known Limitations

- Without the downloaded `go2_description/`, the program stops with a `FileNotFoundError`.
- Standing, trot and gallop are supported by an external horizontal force on the trunk
  (at most 100 N), so they are not purely physical.
- Jumps beyond the default range miss the planned distance: 0.15 m for 0.1 m, 0.35 m for 0.4 m,
  0.41 m for 0.5 m.
- Paths are relative to the source folder, so the program only runs from the project, not as an
  installed wheel.
