# Status
2026_12_30 9c4df40

As of 2026-12-31. Measured without a window, in a copy of the project.

## Done

- Physics with MuJoCo: gravity, joint dynamics, ground contact, friction.
- Walk, trot, gallop (bound), jump, lying down and standing up run without falling
  (10 s per gait and direction, 5 s for a jump).
- Forward speed: walk 0.35 m/s, trot 0.37 m/s, gallop 0.75 m/s.
- The gallop did not fall in 60 runs of 12 s with random motion at the start (half of them with a side
  push of 100 N for 0.1 s), nor in 36 changes to standing, turning, jumping or lying down.
- Jump distance matches the plan: 0.28 m for 0.3 m, 0.24 m for 0.25 m.
- Black arrows below the floor show the force of the ground on each paw, including friction
  (2.5 mm per N, since 2026-12-31). Another arrow starts at the center
  of mass and shows their sum, reversed as the force of the robot on the ground: the weight when it stands.
- All paws carry the same load when the robot stands (36.8 N each), and on average within about 4 N in the
  trot and when walking straight ahead or backward. Before, the rear paws carried 61 % when it stood.
- Automated tests cover gaits, lying down, standing up, jump, trajectory generation and design sets.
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
- The gallop is a sequence of small jumps: the robot crouches on the rear legs and pushes off, the
  front legs are tucked and stretched forward in the air, land first and absorb the jump, the rear
  legs follow. Speed alone is not the goal: faster gaits that dragged the rear paws or hardly bent
  the legs were replaced (2026-12-30).
- At landing the center of mass is 34 cm behind the front paws (39 cm before 2026-12-31), so they carry
  more weight. Moving it further forward kept the rear paws from reaching under the body.
- The look comes from the design sets in `design/sets/`, each a coat, a floor and optionally a sky (since 2026-12-31). The JSON
  files are the only place for colors and patterns. `australia` (default): dingo on red outback earth with
  stones, grass, shadows and paw prints, under the sky of `light_lab`
  with Uluru (Ayers Rock) and, instead of the jungle, open bushland with eucalyptus and grass trees
  at the horizon (`australia_sky`). `djungle`: blue-green striped robot on a glowing forest floor,
  inspired by the film Avatar. `djungle_dark`: the same with a dark robot and bright stripes.
  `psychedelic_mirror`: the dark robot on a mirror. `lab`: the same on tiles with white neon lines, for now without the reflection of the robot (`reflects_robot`).
  `dark_lab`: like `lab`, with a black and gray robot with neon yellow lines
  under a night sky with stars and a faint Milky Way.
  `army_lab`: like `dark_lab`, with large yellow patches instead of the glowing lines.
  `light_lab`: like `army_lab`, under a light blue sky with a yellow sun behind
  thin clouds and a jungle at the horizon, both reflected in the distant floor. The jungle is only painted
  on the sky, so the robot never reaches it.
  The grass is only visual, without physics.
- The rubber of the paws is about 1.8 times stiffer than the MuJoCo default (since 2026-12-31): it sinks
  in up to 22 mm instead of 28 mm in the gallop, which costs about 8 % speed.
- The paws grip better through a more accurate contact model (elliptic friction cone, `impratio` 3), not
  through a higher friction coefficient (since 2026-12-31): raising it made the soft contacts creep more
  and the gallop fall. The paws slip 30 % less in the walk, 40 % in the trot and 70 % in the gallop.
  The walk and the start of the gallop were retuned for it; the walk was retuned again later.
- In the walk, the paws press down more than outward (since 2026-12-31): the sideways force is about 16 % of the
  load instead of 31 %. The track is narrower, the hips push against the measured load, and backward the front and
  rear legs swap their order. A narrower track would reduce it further, but then a side push of 50 N for 0.1 s
  makes the robot fall; with the current one it can fall at 80 N.
- No external support force on the trunk (removed on 2026-12-30): all motions are stable without it,
  and the trot is faster.

## Known Limitations

- The load is not equalized in the gallop (the rear paws carry about 70 %), in the jump and while turning in the walk.
- In the gallop, the rear paws touch down before the front paws about once every 4 to 5 s.
- The knee of the Go2 always stays bent by at least 48°, so the front legs cannot land fully straight.
- Without the downloaded `go2_description/`, the program stops with a `FileNotFoundError`.
- Jumps beyond the default range miss the planned distance: 0.13 m for 0.1 m, 0.35 m for 0.4 m,
  0.42 m for 0.5 m.
- Paths are relative to the source folder, so the program only runs from the project, not as an
  installed wheel.
