---
paths:
  - "tests/**"
  - "src/**"
---

# Test Rules

- Never open a window: `window-type none` is set at the top of the test file, before the first `Go2Simulation`.
- Create the simulation only through the fixtures `fresh` (right after the start) or `standing` (after 3 s). They redirect `MJCF_FILE` to a temporary directory and destroy the window object afterwards. Never write to the real `go2_description/` or `go2_jump.json`.
- Tests that need the downloaded model get the marker `@needs_model`, so that the others also run in a fresh clone.
- Take the planned jump distance from `go2_jump.json`, do not hard-code it: users generate other distances.
- Press keys through `sim.set_key()` and measure with `Driver.run()`.
