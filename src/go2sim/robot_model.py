from pathlib import Path
import xml.etree.ElementTree as ET
import math

import numpy as np
import mujoco


# ------------------------------------------------------------
# Pfade und physikalische Parameter
# ------------------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parents[2]
GO2_DIR = PROJECT_DIR / "go2_description"
URDF_FILE = GO2_DIR / "urdf" / "go2_flat_base.urdf"
MJCF_FILE = GO2_DIR / "urdf" / "go2_mjcf.xml"
JUMP_FILE = PROJECT_DIR / "go2_jump.json"

ROBOT_MASS = 15.0
ROOT_MASS = 0.001
TRUNK_MASS = 6.824
FLOOR_Z = -0.318

RUBBER_FRICTION = "1.16 0.005 0.0001"

# Haerte des Gummis an den Pfoten (MuJoCo solref: Zeitkonstante
# in s, Daempfung). Kleiner ist haerter, MuJoCo-Standard ist
# 0.02. Haerter macht den Galopp langsamer, bei 0.007 stuerzt er.
RUBBER_SOLREF = "0.015 1"

# Haftung: MuJoCos Kontakte sind weich, deshalb kriechen die Pfoten
# auch unterhalb der Haftgrenze. Mit den Standardwerten (pyramidal, 1)
# rutschen sie 1.4- bis 3-mal so weit, und ein hoeherer Reibwert
# verstaerkt das noch.
FRICTION_CONE = "elliptic"
FRICTION_IMPRATIO = "3"

COM_FORWARD_SHIFT = 0.0

CAMERA_X = 1.8
CAMERA_Y = -3.0
CAMERA_Z = 2.0
CAMERA_TARGET_Z = 0.2

# Wie schnell die Kamera dem Hund folgt (1/s). Kleiner: ruhiger,
# groesser: enger am Hund.
CAMERA_FOLLOW_SPEED = 1.5


# ------------------------------------------------------------
# Gelenksteifigkeit der Unterschenkel
# ------------------------------------------------------------

FRONT_CALF_KP = 60.0
FRONT_CALF_KV = 3.0
REAR_CALF_KP = 60.0
REAR_CALF_KV = 3.0


# ------------------------------------------------------------
# Sollwinkel der Grundstellung
# ------------------------------------------------------------

FRONT_STAND_POSE = {
    "hip": 0.0,
    "thigh": 0.8,
    "calf": -1.6,
}

REAR_STAND_POSE = {
    "hip": 0.0,
    "thigh": 0.8,
    "calf": -1.6,
}


# ------------------------------------------------------------
# Sollwinkel der Liegeposition
# ------------------------------------------------------------

FRONT_LIE_POSE = {
    "hip": 0.0,
    "thigh": 1.15,
    "calf": -2.7,
}

REAR_LIE_POSE = {
    "hip": 0.0,
    "thigh": 1.15,
    "calf": -2.7,
}


# ------------------------------------------------------------
# Bewegungsdauer
# ------------------------------------------------------------

LIE_DURATION = 1.5
STAND_UP_DURATION = 1.5
JUMP_PREPARE_DURATION = 0.8
JUMP_RETURN_DURATION = 0.5
JUMP_KP = 80.0
JUMP_TORQUE_SCALE = 1.0
JUMP_MIN_FLIGHT = 0.05

# Ueberblendzeit vom Stand in einen Gang
GAIT_BLEND_DURATION = 0.25


# ------------------------------------------------------------
# Balance-Regler
# ------------------------------------------------------------

ROLL_KP = 1.2
ROLL_KD = 0.35
PITCH_KP = 1.2
PITCH_KD = 0.35
HEIGHT_KP = 0.8
HEIGHT_KD = 0.8

MAX_ROLL_CORRECTION = 0.20
MAX_PITCH_CORRECTION = 0.20
MAX_HEIGHT_CORRECTION = 0.20

BALANCE_SETTLE_TIME = 1.0
BALANCE_FILTER = 0.15


# ------------------------------------------------------------
# Gleiche Kraefte auf allen Pfoten
# ------------------------------------------------------------

# Der Rumpf verschiebt sich gegenueber den Pfoten, bis vorn und
# hinten sowie links und rechts im Mittel gleich viel lasten.
SUPPORT_FILTER = 0.4       # s, mittelt die Kraefte ueber die Schritte
SUPPORT_GAIN = 0.12        # m/s bei ganz einseitiger Last
SUPPORT_GAIN_WALK = 0.045  # ebenso beim Laufen
SUPPORT_MAX_SHIFT = 0.06   # m
SUPPORT_RELEASE = 0.1      # m/s, zurueck zur Mitte vor dem Galopp


# ------------------------------------------------------------
# Symmetrische Fußpositionsregelung
# ------------------------------------------------------------

FOOT_SIDE_Y = 0.142

FOOT_POSITION_GAIN = 0.35
FOOT_POSITION_GAIN_WALK = 0.15
FOOT_POSITION_DAMPING = 0.015
MAX_FOOT_JOINT_CORRECTION = 0.12


# ------------------------------------------------------------
# Fußkraftmessung
# ------------------------------------------------------------

FOOT_LEGS = ("FL", "FR", "RL", "RR")
JOINT_FORCE_DISPLAY_INTERVAL = 0.05

LEG_DISPLAY_NAMES = {
    "FL": "FL",
    "FR": "FR",
    "RL": "HL",
    "RR": "HR",
}

JOINT_FORCE_COLUMN_POSITIONS = {
    "FL": -1.28,
    "FR": -0.62,
    "RL": 0.04,
    "RR": 0.70,
}

LEG_LENGTH = 0.213
FOOT_OFFSET = np.array([0.0, 0.0, -LEG_LENGTH])


# ------------------------------------------------------------
# Gangparameter Trab
# ------------------------------------------------------------

GAIT_SPEED = 14.0
GAIT_STEP_X = 0.095
GAIT_STEP_Z = 0.06
GAIT_HEIGHT = 0.297
GAIT_DELTA = -0.35
GAIT_X0 = -0.035
GAIT_TURN_FACTOR = 0.8
HEADING_KP = 1.5  # Kurs halten bei Trab und Galopp


# ------------------------------------------------------------
# Gangparameter Schritt
# ------------------------------------------------------------

WALK_CYCLE = 0.6
WALK_SWING = 0.22
WALK_STEP_X = 0.1
WALK_STEP_Z = 0.08
WALK_X0 = -0.038
WALK_X0_BACKWARD = 0.0  # ab 0.02 Sturz beim Wechsel in den Trab
WALK_STRIDE_BACKWARD = 0.7
WALK_SWAY_X = 0.003
WALK_SWAY_Y = 0.024
WALK_SWAY_LEAD = 0.15
WALK_KP = 80.0

# Damit die Pfoten moeglichst senkrecht statt nach aussen auf den
# Boden druecken: schmalere Spur (rad) und die Hueften gegen die
# gemessene Last stuetzen (rad je N, Filter in s). Bei einer Spur
# von -0.12 wirft schon ein Stoss von 50 N den Hund um.
WALK_WIDTH = -0.08
WALK_HIP_SUPPORT = 0.0014
WALK_HIP_FILTER = 0.02
WALK_HEADING_KP = 3.0
WALK_TURN_FACTOR = 0.75

WALK_ORDER = {
    "RL": 0.0,
    "FL": 0.25,
    "RR": 0.5,
    "FR": 0.75,
}
WALK_ORDER_BACKWARD = {
    "FL": 0.0,
    "RL": 0.25,
    "FR": 0.5,
    "RR": 0.75,
}


# ------------------------------------------------------------
# Gangparameter Galopp
# ------------------------------------------------------------

# Sprunggalopp (Bound): Der Hund sinkt auf die Hinterbeine und
# stoesst sich ab. Im Flug werden die Vorderbeine angezogen und
# nach vorn gestreckt, die Hinterbeine schwingen hinten aus und
# werden nachgezogen. Die Vorderbeine landen zuerst und federn
# den Sprung ab. Beide Vorder- und beide Hinterbeine bewegen
# sich gemeinsam. Die Werte sind aufeinander abgestimmt
# (Laengen in m); schon kleine Aenderungen koennen zum Sturz
# fuehren.
# Je naeher die Vorderpfoten am Koerper aufsetzen (reach), desto
# mehr Gewicht liegt bei der Landung auf ihnen.
GALLOP_CYCLE = 0.541
GALLOP_FRONT_OFFSET = 0.775
GALLOP_KP = 91.0  # steifer: Vorderbeine strecken sich weniger, ab 99 kippelig

# Der Rumpf nickt und rollt beim Bound, die Balance darf das
# nur abgeschwaecht ausgleichen.
GALLOP_PITCH_GAIN = 0.84
GALLOP_ROLL_GAIN = 0.5

# Gegen seitliches Kippen: breitere Spur (rad), Pfoten in
# Richtung der seitlichen Drift setzen (rad pro m/s) und das
# Schaukeln ueber die Hueften daempfen (rad pro rad/s).
GALLOP_WIDTH = 0.05
GALLOP_SIDE_GAIN = 0.1
GALLOP_ROLL_DAMPING = 0.03

# Das Knie laesst sich nur bis etwa 0.389 m Beinlaenge strecken.
# Groessere Laengen setzen die Pfote weiter vorn auf.
GALLOP_LEGS = {
    "front": {
        "stance": 0.48,    # Anteil des Zyklus am Boden
        "reach": 0.207,    # Pfote vor der Huefte beim Aufsetzen
        "push": 0.007,     # Pfote hinter der Huefte beim Abstossen
        "land": 0.353,     # Pfote unter der Huefte beim Aufsetzen
        "crouch": 0.146,   # Einfedern in der Standphase
        "extend": 0.313,   # Pfote unter der Huefte beim Abstossen
        "tuck": 0.08,      # Anziehen in der Luft
        "tuck_shape": 0.6,  # unter 1: frueher anziehen, dann strecken
    },
    "rear": {
        "stance": 0.5,
        "reach": 0.155,
        "push": 0.29,
        "land": 0.196,
        "crouch": 0.095,
        "extend": 0.388,
        "tuck": 0.093,
        "tuck_shape": 1.0,
    },
}

# Mindeste Standzeit (s) und groesste Neigung (rad) vor und
# nach dem Galopp. Bei einem direkten Wechsel aus einer anderen
# Bewegung kann der Hund stuerzen.
GALLOP_PAUSE_DURATION = 0.5
GALLOP_PAUSE_TILT = 0.1
GALLOP_CENTER_DURATION = 0.35  # Standzeit ohne verschobenen Rumpf (s)

# Dauer des Uebergangs vom Stand in den Galopp (s). Ist sie
# laenger, baeumt sich der Hund beim ersten Sprung auf, weil die
# Hinterpfoten greifen: vereinzelt ab 0.2 s, ab 0.6 s stuerzt er.
GALLOP_BLEND_DURATION = 0.1

# Der Galopp endet erst, wenn der Hund auf allen Pfoten
# eingefedert ist. Beim Bremsen im Flug kann er stuerzen, beim
# Bremsen direkt nach dem Aufsetzen richtet er sich auf.
GALLOP_STOP_PHASE = 0.3


# ------------------------------------------------------------
# Kraftabhängige Stabilisierung der hinteren Hüftgelenke
# ------------------------------------------------------------

REAR_HIP_FORCE_THRESHOLD = 0.08
REAR_HIP_FORCE_FULL = 0.25
REAR_HIP_POSITION_KP = 2.0
REAR_HIP_MAX_CORRECTION = 0.25


# ------------------------------------------------------------
# Hilfsfunktionen
# ------------------------------------------------------------

def clamp(value, minimum, maximum):
    return max(minimum, min(value, maximum))


def leg_ik(x, z):
    cos_knee = clamp(
        (x * x + z * z) / (2.0 * LEG_LENGTH ** 2) - 1.0,
        -1.0,
        1.0,
    )

    calf = -math.acos(cos_knee)
    thigh = math.atan2(-x, -z) - calf / 2.0

    return thigh, calf


def leg_fk(thigh, calf):
    """Umkehrung von leg_ik()."""
    return (
        -LEG_LENGTH * (math.sin(thigh) + math.sin(thigh + calf)),
        -LEG_LENGTH * (math.cos(thigh) + math.cos(thigh + calf)),
    )


def gallop_foot(phase, leg):
    """Pfote relativ zur Huefte; phase 0 ist das Aufsetzen."""
    stride = leg["reach"] + leg["push"]

    if phase < leg["stance"]:
        p = phase / leg["stance"]
        x = leg["reach"] - stride * p
        length = (
            leg["land"]
            + (leg["extend"] - leg["land"]) * p
            - leg["crouch"] * math.sin(math.pi * p)
        )

    else:
        p = (phase - leg["stance"]) / (1.0 - leg["stance"])

        # Das Bein ist vor dem Aufsetzen schon vorn und gestreckt.
        p = min(1.0, p / 0.85)
        blend = p * p * (3.0 - 2.0 * p)
        x = -leg["push"] + stride * blend
        length = (
            leg["extend"]
            + (leg["land"] - leg["extend"]) * blend
            - leg["tuck"] * math.sin(math.pi * p ** leg["tuck_shape"])
        )

    return x, -length


# ------------------------------------------------------------
# URDF Mesh-Pfade auflösen
# ------------------------------------------------------------

def resolve_mesh(fname):
    if fname.startswith("package://"):
        package_path = fname[len("package://"):]
        package_name, relative_path = package_path.split("/", 1)
        path = PROJECT_DIR / package_name / relative_path
    else:
        path = Path(fname)

        if not path.is_absolute():
            path = URDF_FILE.parent / path

    if not path.is_file():
        raise FileNotFoundError(f"Mesh nicht gefunden: {path}")

    return str(path.resolve())


# ------------------------------------------------------------
# URDF nach MJCF konvertieren
# ------------------------------------------------------------

def create_mjcf():
    print(f"Konvertiere URDF: {URDF_FILE}")

    tree = ET.parse(URDF_FILE)
    root = tree.getroot()

    for mesh in root.iter("mesh"):
        filename = mesh.get("filename")

        if filename:
            mesh.set("filename", resolve_mesh(filename))

    urdf_xml = ET.tostring(root, encoding="unicode")
    spec = mujoco.MjSpec.from_string(urdf_xml)
    mjcf_xml = spec.to_xml()
    mjcf_root = ET.fromstring(mjcf_xml)

    worldbody = mjcf_root.find("worldbody")

    if worldbody is None:
        raise RuntimeError("MJCF enthält keinen worldbody.")

    root_bodies = list(worldbody.findall("body"))
    root_geoms = list(worldbody.findall("geom"))
    root_frames = list(worldbody.findall("frame"))

    if not root_bodies:
        raise RuntimeError("Keine Bein-Bodies gefunden.")

    print("\n--- Ursprüngliche MJCF-Body-Namen ---")

    for body in root_bodies:
        print(body.get("name"))

    inertials = []

    for body in root_bodies:
        inertials.extend(body.iter("inertial"))

    original_mass = sum(
        float(inertial.get("mass", "0"))
        for inertial in inertials
    )

    if original_mass <= 0:
        raise RuntimeError(
            "Keine gültigen Körpermassen in der MJCF gefunden."
        )

    target_mass = ROBOT_MASS - ROOT_MASS
    leg_target_mass = target_mass - TRUNK_MASS

    if leg_target_mass <= 0:
        raise RuntimeError("Die angenommene Rumpfmasse ist zu groß.")

    mass_factor = leg_target_mass / original_mass

    for inertial in inertials:
        mass = float(inertial.get("mass", "0"))
        inertial.set("mass", str(mass * mass_factor))

        for attribute in ("diaginertia", "fullinertia"):
            value = inertial.get(attribute)

            if value:
                values = [
                    float(v) * mass_factor
                    for v in value.split()
                ]

                inertial.set(
                    attribute,
                    " ".join(str(v) for v in values),
                )

    trunk_body = ET.Element(
        "body",
        {"name": "trunk", "pos": "0 0 0"},
    )

    hx, hy, hz = 0.1881, 0.04675, 0.057

    trunk_ixx = TRUNK_MASS / 3.0 * (hy ** 2 + hz ** 2)
    trunk_iyy = TRUNK_MASS / 3.0 * (hx ** 2 + hz ** 2)
    trunk_izz = TRUNK_MASS / 3.0 * (hx ** 2 + hy ** 2)

    ET.SubElement(
        trunk_body,
        "inertial",
        {
            "pos": f"{COM_FORWARD_SHIFT} 0 0",
            "mass": str(TRUNK_MASS),
            "diaginertia": (
                f"{trunk_ixx} {trunk_iyy} {trunk_izz}"
            ),
        },
    )

    for element in root_geoms + root_frames + root_bodies:
        worldbody.remove(element)
        trunk_body.append(element)

    free_root = ET.Element(
        "body",
        {"name": "go2_root", "pos": "0 0 0"},
    )

    ET.SubElement(
        free_root,
        "inertial",
        {
            "pos": "0 0 0",
            "mass": str(ROOT_MASS),
            "diaginertia": "0.000001 0.000001 0.000001",
        },
    )

    ET.SubElement(
        free_root,
        "freejoint",
        {"name": "root_freejoint"},
    )

    free_root.append(trunk_body)
    worldbody.insert(0, free_root)

    ET.SubElement(
        worldbody,
        "geom",
        {
            "name": "ground",
            "type": "plane",
            "pos": f"0 0 {FLOOR_Z}",
            "size": "0 0 0.1",
            "rgba": "0.15 0.35 0.10 1",
            "friction": RUBBER_FRICTION,
            "condim": "3",
        },
    )

    option = mjcf_root.find("option")
    if option is None:
        option = ET.SubElement(mjcf_root, "option")
    option.set("cone", FRICTION_CONE)
    option.set("impratio", FRICTION_IMPRATIO)

    foot_count = 0

    for body in mjcf_root.iter("body"):
        if not body.get("name", "").endswith("_calf"):
            continue

        for geom in body.iter("geom"):
            if geom.get("type", "sphere") == "sphere":
                geom.set("friction", RUBBER_FRICTION)
                geom.set("solref", RUBBER_SOLREF)
                # Sonst mittelt MuJoCo mit den Werten des Bodens.
                geom.set("priority", "1")
                foot_count += 1

    if foot_count != 4:
        raise RuntimeError(
            f"Erwartet wurden 4 Fußkugeln, gefunden: {foot_count}"
        )

    joint_names = []

    for joint in mjcf_root.iter("joint"):
        name = joint.get("name")
        joint_type = joint.get("type", "hinge")

        if name and joint_type in ("hinge", "slide"):
            joint_names.append(name)

    if len(joint_names) != 12:
        raise RuntimeError(
            f"Erwartet wurden 12 Gelenke, gefunden wurden "
            f"{len(joint_names)}: {joint_names}"
        )

    actuator = mjcf_root.find("actuator")

    if actuator is None:
        actuator = ET.SubElement(mjcf_root, "actuator")

    for joint_name in joint_names:
        kp, kv = 60.0, 3.0  # Huefte und Oberschenkel

        if joint_name in ("FL_calf_joint", "FR_calf_joint"):
            kp, kv = FRONT_CALF_KP, FRONT_CALF_KV

        elif joint_name in ("RL_calf_joint", "RR_calf_joint"):
            kp, kv = REAR_CALF_KP, REAR_CALF_KV

        ET.SubElement(
            actuator,
            "position",
            {
                "name": f"{joint_name}_position",
                "joint": joint_name,
                "kp": str(kp),
                "kv": str(kv),
            },
        )

    ET.indent(mjcf_root, space="  ")
    MJCF_FILE.parent.mkdir(parents=True, exist_ok=True)

    ET.ElementTree(mjcf_root).write(
        MJCF_FILE,
        encoding="utf-8",
        xml_declaration=True,
    )

    print(f"\nMJCF gespeichert: {MJCF_FILE}")
    print(f"Ursprüngliche Beinmasse: {original_mass:.3f} kg")
    print(f"Skalierungsfaktor: {mass_factor:.6f}")
    print(f"Rumpfmasse: {TRUNK_MASS:.3f} kg")
    print(f"Gesamtmasse: {ROBOT_MASS:.3f} kg")
    print(f"Bodenhöhe: {FLOOR_Z:.3f} m")
    print(f"Gelenke: {len(joint_names)}")
    print(f"Aktuatoren: {len(joint_names)}")


# ------------------------------------------------------------
# URDF Visual-Frame dem MuJoCo-Body zuordnen
# ------------------------------------------------------------

def find_mujoco_body(scene, model, frame):
    parents = scene.graph.transforms.parents
    current = parents.get(frame)

    while current is not None:
        body_id = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_BODY,
            current,
        )

        if body_id >= 0:
            return body_id, current

        current = parents.get(current)

    root_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_BODY,
        "go2_root",
    )

    if root_id >= 0:
        return root_id, "go2_root"

    raise RuntimeError(
        f"Kein MuJoCo-Body für URDF-Frame '{frame}' gefunden."
    )
