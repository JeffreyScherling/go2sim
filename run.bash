#!/bin/bash

# clear terminal
clear

# generate trajectory go2_jump.json
#uv run go2jump                  # erzeugt go2_jump.json (0,25 m)

# generate trajectory go2_jump.json with other jump distance
uv run go2jump --distance 0.3   # andere Weite

# run the project
#uv run go2sim --set australia
#uv run go2sim --set djungle
#uv run go2sim --set djungle_dark
#uv run go2sim --set psychedelic_mirror
#uv run go2sim --set lab
#uv run go2sim --set dark_lab
#uv run go2sim --set army_lab
#uv run go2sim --set light_lab
uv run go2sim

