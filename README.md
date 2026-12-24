# Unitree Go2 simulation
A simulation with Panda3D.

- URDF: Liefert die Roboterstruktur, Gelenke, Achsen und Transformationen.
- DAE-Meshes: Liefern die Geometrie der einzelnen Bauteile.
- Panda3D: Übernimmt die 3D-Darstellung und Animation.

# Chain
URDF → yourdfpy → trimesh → Panda3D

# Usage
uv run go2sim

# Installation
```bash
unzip go2_description.zip
uv add panda3d yourdfpy trimesh pycollada 
uv add mujoco
uv run python -c "import mujoco; print(mujoco.__version__)"
```

# Show packages
```bash
uv tree --depth 1   

go2sim v0.1.0
├── mujoco v4.2.0
├── panda3d v1.10.16
├── pycollada v0.9.3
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

# Commands
xclip -selection clipboard < src/go2sim/__init__.py


