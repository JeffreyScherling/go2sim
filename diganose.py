from pathlib import Path
from yourdfpy import URDF

from go2sim import URDF_FILE, resolve_mesh

robot = URDF.load(
    str(URDF_FILE),
    filename_handler=resolve_mesh,
)

scene = robot.scene

print("\n--- URDF-Geometrie-Frames ---")

for frame in scene.graph.nodes_geometry:
    transform, geometry_name = scene.graph.get(frame)

    print(f"\nFrame: {frame}")
    print(f"Geometrie: {geometry_name}")
    print(f"Elternknoten: {scene.graph.transforms.parents.get(frame)}")

print("\n--- Vollständiger Elternbaum ---")

for child, parent in scene.graph.transforms.parents.items():
    print(f"{child} -> {parent}")

