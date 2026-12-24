
from pathlib import Path
import mujoco

# Projektpfade
PROJECT_DIR = Path(__file__).resolve().parent
URDF_FILE = PROJECT_DIR / "go2_description/urdf/go2_flat_base.urdf"
MJCF_FILE = PROJECT_DIR / "go2_description/urdf/go2_mjcf.xml"


def main():
    print(f"Lade URDF: {URDF_FILE}")

    # 1. URDF als MuJoCo-Spezifikation einlesen
    spec = mujoco.MjSpec.from_file(str(URDF_FILE))

    # 2. Modell kompilieren
    model = spec.compile()

    # 3. Als MJCF speichern
    spec.encode(str(MJCF_FILE), model=model)

    print(f"\nMJCF erstellt: {MJCF_FILE}")

    # 4. Ausschließlich die MJCF-Datei erneut laden
    model = mujoco.MjModel.from_xml_path(str(MJCF_FILE))
    data = mujoco.MjData(model)

    # 5. Initialisierung der Simulation
    mujoco.mj_forward(model, data)

    print("\nMuJoCo-Modell erfolgreich geladen")
    print(f"Körper:      {model.nbody}")
    print(f"Gelenke:     {model.njnt}")
    print(f"Aktuatoren:  {model.nu}")
    print(f"Datei:       {MJCF_FILE.name}")


if __name__ == "__main__":
    main()

