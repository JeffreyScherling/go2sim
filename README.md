# Unitree Go2 simulation
A simulation with Panda3D.
Trajektory is a good starting point.

- URDF: Liefert die Roboterstruktur, Gelenke, Achsen und Transformationen.
- DAE-Meshes: Liefern die Geometrie der einzelnen Bauteile.
- Panda3D: Übernimmt die 3D-Darstellung und Animation.

## ⚠️ WARNING AND DISCLAIMER

> **This software is still under development.** There are no automated tests, and the simulated
> motions have not been compared with a real robot.
>
> **Use at your own risk.** The software is provided "as is", without warranty of any kind. To
> the extent permitted by applicable law, the author is not liable for any damage arising from
> its use, including damage to devices, other property, data or persons. See also sections 15
> and 16 of the [LICENSE](LICENSE).
>
> Do not transfer trajectories or parameters from this simulation to a real robot unchecked.

# Getting started
The robot model is not part of this repository. Before the first start, download
[go2_description.zip](https://www.docs.mybotshop.de/downloads/go2_description.zip) (24 MB, from the
[MYBOTSHOP Go2 documentation](https://www.docs.mybotshop.de/go2.html)) and unpack it in the project
directory:

```bash
wget https://www.docs.mybotshop.de/downloads/go2_description.zip
unzip go2_description.zip
```

The directory `go2_description/` must then be next to `pyproject.toml`.

# Chain
URDF → yourdfpy → trimesh → Panda3D

# Usage
./run.bash
uv run go2sim

## Other commands
l=lay down
u=stan up
c=hold camera

# Installation
```bash
uv add panda3d yourdfpy trimesh pycollada 
uv add mujoco
uv run python -c "import mujoco; print(mujoco.__version__)"
uv add ssqp
uv run python -c "import ssqpy; print('OK')"   
uv add pin
```

# Show packages
```bash
uv tree --depth 1   

go2sim v0.1.0
├── mujoco v4.2.0
├── numpy v2.5.5
├── panda3d v1.10.16
├── pin v4.1.0
├── pycollada v0.9.3
├── ssqp v0.3
├── trimesh v5.2.6
└── yourdfpy v0.0.60
```

# Current State
- Gelenkbewegungen über Sinusfunktionen.
- Vorwärtsbewegung über eine konstante Geschwindigkeit.
- Kamerabewegung abhängig von der Roboterposition.
- Darstellung der URDF-Meshes.

# Future State
- Schwerkraft und Trägheit
- Bodenkontakt und Reibung
- Kollisionserkennung
- Kräfte und Drehmomente
- Dynamische Stabilisierung des Roboters
- Physikalisch berechnete Gangbewegung

# Possibilities
- MuJoCo	Robotik, Gelenkdynamik, Bodenkontakt, Sensoren
- PyBullet	Starrkörperphysik, Kollisionen, Robotersimulation
- NVIDIA Isaac Sim	Umfangreiche Robotik- und Sensorsimulation

# MuJoCo
MuJoCo steht für Multi-Joint dynamics with Contact.

Besondere Stärken:
- Präzise und effiziente Berechnung gekoppelter Gelenksysteme.
- Gute numerische Stabilität bei vielen Kontakten.
- Sehr gut für Laufbewegungen und dynamische Roboter.
- Geeignet für Reinforcement Learning und Bewegungsoptimierung.

# Testing MuJoCo
```bash
uv run python test_mujoco.py
Lade URDF: /home/jeffrey/Freizeit/Programmieren/Python/3D/go2sim/go2_description/urdf/go2_flat_base.urdf

MJCF erstellt: /home/jeffrey/Freizeit/Programmieren/Python/3D/go2sim/go2_description/urdf/go2_mjcf.xml

MuJoCo-Modell erfolgreich geladen
Körper:      13
Gelenke:     12
Aktuatoren:  0
Datei:       go2_mjcf.xml
```
# MJCF
- is a more capable file format as urdf and works together with MuJoCo

# MuJoCo integration
- MuJoCo: Gravitation, Gelenkdynamik, Bodenkontakt und physikalische Berechnung.
- Panda3D: Darstellung des Go2, Kamera, Boden und Raster.
- MJCF: go2_description/urdf/go2_mjcf.xml als Simulationsmodell.

# Camera
Parameter	Bedeutung
CAMERA_X	Abstand in X-Richtung (vor/zurück)
CAMERA_Y	Abstand in Y-Richtung (seitlich)
CAMERA_Z	Höhe der Kamera über dem Hund
CAMERA_TARGET_Z	Höhe des Blickziels relativ zum Hund
Wichtig für die Kameraneigung:
- CAMERA_Z erhöhen → Kamera blickt steiler nach unten.
- CAMERA_Z verringern → Kamera blickt flacher auf den Hund.
- CAMERA_TARGET_Z erhöhen → Blickpunkt wandert am Hund nach oben.
- CAMERA_TARGET_Z verringern → Blickpunkt wandert nach unten.

# Structure
src/
└── go2sim
    ├── controller.py
    ├── gait.py
    ├── __init__.py
    ├── __pycache__
    │   ├── controller.cpython-312.pyc
    │   ├── gait.cpython-312.pyc
    │   ├── __init__.cpython-312.pyc
    │   ├── renderer.cpython-312.pyc
    │   ├── robot_model.cpython-312.pyc
    │   └── ui.cpython-312.pyc
    ├── renderer.py
    ├── robot_model.py
    └── ui.py

# SSQP
git clone --recurse-submodules https://github.com/upatras-lar/ssqp ssqp   

uv run python ssqp/examples/trajgen/python/go2/go2_jump.py
Warning: HPIPM returned status 1
   SQP Iteration |         Norm/dx |         Norm/du |       Violation | Violation Stage |   QP Iterations | QP Runtime (us) |         Step Size
               0 |      1.0601e+06 |          3323.9 |        0.084673 |               0 |              25 |           97748 |            0.25
Warning: HPIPM returned status 1
               1 |           59640 |           127.7 |        0.045912 |               0 |              25 |           77938 |             0.5
               2 |         0.14651 |      7.4782e-05 |        0.022956 |               0 |              16 |           52420 |             0.5
               3 |          0.1763 |      5.5375e-05 |        0.011453 |               3 |              11 |           36341 |               1
               4 |          0.1346 |      0.00019622 |        0.033054 |               1 |              10 |           37603 |               1
               5 |        0.012426 |      4.7283e-05 |        0.011529 |               4 |               8 |           27551 |               1
               6 |       0.0046172 |      1.6296e-05 |         0.01022 |              34 |               9 |           30019 |               1
               7 |       0.0017881 |      6.1953e-06 |               0 |               - |               8 |           26456 |               1
SSQP: Total runtime: 482.75ms
Solver state: SolverState.Success

## Create Trajectory JSON
uv run examples/trajgen/python/go2/go2_jump.py -o ../go2_jump.json

## Using a Claude optimized version
uv run examples/trajgen/python/go2/go2_forward_jump.py --distance 0.25 -o ../go2_jump.json

## Find Python
find . -path "*go2*" -name "*.py"
./benchmarks/solver_modes/mpc/go2.py
./examples/mujoco_mpc/go2/go2_controllers/joystick.py
./examples/mujoco_mpc/go2/go2_handstand.py
./examples/mujoco_mpc/go2/go2_standing.py
./examples/mujoco_mpc/go2/go2_walking.py
./examples/mujoco_mpc/go2/go2_walking_kinematic.py
./examples/mujoco_mpc/go2/utils_go2_mujoco.py
./examples/real_mpc/go2/dynamic_walk_model.py
./examples/real_mpc/go2/dynamic_walk_model_cpp.py
./examples/real_mpc/go2/elevation_map.py
./examples/real_mpc/go2/elevation_map_cpp.py
./examples/real_mpc/go2/go2_joystick.py
./examples/real_mpc/go2/kinematic_walk_model.py
./examples/real_mpc/go2/lidar_map.py
./examples/trajgen/python/go2/go2_circle.py
./examples/trajgen/python/go2/go2_frog.py
./examples/trajgen/python/go2/go2_frontflip.py
./examples/trajgen/python/go2/go2_gaits.py
./examples/trajgen/python/go2/go2_handstand.py
./examples/trajgen/python/go2/go2_jump.py
./examples/trajgen/python/go2/go2_multi_jump.py
./examples/trajgen/python/go2/go2_srbd_jump.py
./examples/trajgen/python/go2/go2_srbd_walk.py
./examples/trajgen/python/go2/go2_stairs.py
./examples/trajgen/python/go2/go2_standing.py
./examples/trajgen/python/go2/utils/GaitManager.py

## Jump
./examples/trajgen/python/go2/go2_jump.py   

# Generate Trajectory
uv run go2jump                  # erzeugt go2_jump.json (0,25 m)
uv run go2jump --distance 0.2   # andere Weite
uv run go2sim                   # Simulation starten

# Commands
xclip -selection clipboard < src/go2sim/__init__.py

