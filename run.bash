#!/bin/bash

# clear terminal
clear

# generate trajectory go2_jump.json
#uv run go2jump                  # erzeugt go2_jump.json (0,25 m)

# generate trajectory go2_jump.json with other jump distance
uv run go2jump --distance 0.3   # andere Weite

# run the project
uv run go2sim                   # Simulation starten

