# Unitree Go2 - MuJoCo Physics + Panda3D Rendering

from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import mujoco

from yourdfpy import URDF

from direct.showbase.ShowBase import ShowBase
from direct.showbase.ShowBaseGlobal import globalClock
from direct.task import Task

from panda3d.core import (
    Geom,
    GeomNode,
    GeomTriangles,
    GeomVertexData,
    GeomVertexFormat,
    GeomVertexWriter,
    AmbientLight,
    DirectionalLight,
    Vec4,
    LMatrix4f,
    CardMaker,
    LineSegs,
)


# ------------------------------------------------------------
# Pfade und physikalische Parameter
# ------------------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parents[2]

GO2_DIR = PROJECT_DIR / "go2_description"

URDF_FILE = GO2_DIR / "urdf" / "go2_flat_base.urdf"
MJCF_FILE = GO2_DIR / "urdf" / "go2_mjcf.xml"

ROBOT_MASS = 15.0
ROOT_MASS = 0.001

# Bodenhöhe in Metern
FLOOR_Z = -5.0

# Kameraabstand und Blickpunkt
CAMERA_X = 1.8
CAMERA_Y = -3.0
CAMERA_Z = 2.0
CAMERA_TARGET_Z = 0.2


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

    urdf_xml = ET.tostring(
        root,
        encoding="unicode",
    )

    spec = mujoco.MjSpec.from_string(urdf_xml)

    mjcf_xml = spec.to_xml()
    mjcf_root = ET.fromstring(mjcf_xml)

    worldbody = mjcf_root.find("worldbody")

    if worldbody is None:
        raise RuntimeError("MJCF enthält keinen worldbody.")

    # Alle ursprünglichen Root-Bodys erfassen
    root_bodies = list(worldbody.findall("body"))

    if not root_bodies:
        raise RuntimeError("Kein Roboter-Root-Body gefunden.")

    root_body_names = [
        body.get("name") for body in root_bodies
    ]

    # --------------------------------------------------------
    # Masse aller ursprünglichen Roboter-Bodys ermitteln
    # --------------------------------------------------------

    inertials = []

    for body in root_bodies:

        inertials.extend(
            body.iter("inertial")
        )

    original_mass = sum(
        float(inertial.get("mass", "0"))
        for inertial in inertials
    )

    if original_mass <= 0:
        raise RuntimeError(
            "Keine gültigen Körpermassen in der MJCF gefunden."
        )

    # Vorhandene Massen proportional skalieren
    # Der künstliche Root-Body erhält zusätzlich ROOT_MASS.

    target_mass = ROBOT_MASS - ROOT_MASS
    mass_factor = target_mass / original_mass

    for inertial in inertials:

        mass = float(inertial.get("mass", "0"))
        inertial.set(
            "mass",
            str(mass * mass_factor),
        )

        diaginertia = inertial.get("diaginertia")

        if diaginertia:

            values = [
                float(value) * mass_factor
                for value in diaginertia.split()
            ]

            inertial.set(
                "diaginertia",
                " ".join(str(value) for value in values),
            )

        fullinertia = inertial.get("fullinertia")

        if fullinertia:

            values = [
                float(value) * mass_factor
                for value in fullinertia.split()
            ]

            inertial.set(
                "fullinertia",
                " ".join(str(value) for value in values),
            )

    # --------------------------------------------------------
    # Gemeinsamen Root-Body erzeugen
    # --------------------------------------------------------

    free_root = ET.Element(
        "body",
        {
            "name": "go2_root",
            "pos": "0 0 0",
        },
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
        {
            "name": "root_freejoint",
        },
    )

    # Alle vier Bein-Hierarchien unter den Root-Body verschieben
    for body in root_bodies:

        worldbody.remove(body)
        free_root.append(body)

    worldbody.insert(0, free_root)

    # --------------------------------------------------------
    # Physikalischen Boden ergänzen
    # --------------------------------------------------------

    ET.SubElement(
        worldbody,
        "geom",
        {
            "name": "ground",
            "type": "plane",
            "pos": f"0 0 {FLOOR_Z}",
            "size": "0 0 0.1",
            "rgba": "0.95 0.95 0.95 1",
            "friction": "1.0 0.005 0.0001",
            "condim": "3",
        },
    )

    # --------------------------------------------------------
    # Gelenke aus der MJCF lesen
    # --------------------------------------------------------

    joint_names = []

    for joint in mjcf_root.iter("joint"):

        joint_name = joint.get("name")
        joint_type = joint.get("type", "hinge")

        if joint_name and joint_type in ("hinge", "slide"):
            joint_names.append(joint_name)

    if len(joint_names) != 12:

        raise RuntimeError(
            f"Erwartet wurden 12 Gelenke, "
            f"gefunden wurden {len(joint_names)}: {joint_names}"
        )

    # --------------------------------------------------------
    # Positionsaktoren erzeugen
    # --------------------------------------------------------

    actuator = mjcf_root.find("actuator")

    if actuator is None:

        actuator = ET.SubElement(
            mjcf_root,
            "actuator",
        )

    for joint_name in joint_names:

        ET.SubElement(
            actuator,
            "position",
            {
                "name": f"{joint_name}_position",
                "joint": joint_name,
                "kp": "30",
                "kv": "2",
            },
        )

    # --------------------------------------------------------
    # MJCF speichern
    # --------------------------------------------------------

    ET.indent(
        mjcf_root,
        space="  ",
    )

    MJCF_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    ET.ElementTree(mjcf_root).write(
        MJCF_FILE,
        encoding="utf-8",
        xml_declaration=True,
    )

    print(f"MJCF gespeichert: {MJCF_FILE}")
    print("Root-Body: go2_root")
    print(f"Roboter-Root-Bodies: {root_body_names}")
    print(f"Ursprüngliche Masse: {original_mass:.3f} kg")
    print(f"Skalierungsfaktor: {mass_factor:.6f}")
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


# ------------------------------------------------------------
# Panda3D Mesh erzeugen
# ------------------------------------------------------------

def create_panda_mesh(mesh, parent, frame, link_name, visual_link):

    vertex_data = GeomVertexData(
        "Go2Mesh",
        GeomVertexFormat.getV3c4(),
        Geom.UHStatic,
    )

    vertex_writer = GeomVertexWriter(
        vertex_data,
        "vertex",
    )

    color_writer = GeomVertexWriter(
        vertex_data,
        "color",
    )

    # Namen der tatsächlichen URDF-Links berücksichtigen
    part_name = (
        frame + " " + link_name + " " + str(visual_link)
    ).lower()

    # Farbzuordnung
    if "thigh" in part_name:

        color = (0.02, 0.02, 0.02, 1.0)

    elif "trunk" in part_name or "calf" in part_name:

        color = (0.95, 0.95, 0.95, 1.0)

    else:

        color = (0.45, 0.24, 0.10, 1.0)

    for vertex in mesh.vertices:

        vertex_writer.addData3f(
            float(vertex[0]),
            float(vertex[1]),
            float(vertex[2]),
        )

        color_writer.addData4f(*color)

    triangles = GeomTriangles(Geom.UHStatic)

    for face in mesh.faces:

        triangles.addVertices(
            int(face[0]),
            int(face[1]),
            int(face[2]),
        )

    triangles.closePrimitive()

    geometry = Geom(vertex_data)
    geometry.addPrimitive(triangles)

    node = GeomNode("Go2Link")
    node.addGeom(geometry)

    model = parent.attachNewNode(node)
    model.setTwoSided(True)

    return model


# ------------------------------------------------------------
# MuJoCo-Transformation nach Panda3D
# ------------------------------------------------------------

def to_panda_matrix(matrix):

    return LMatrix4f(
        *matrix.T.flatten().tolist()
    )


def mujoco_body_matrix(data, body_id):

    matrix = np.eye(4)

    matrix[:3, :3] = data.xmat[body_id].reshape(3, 3)
    matrix[:3, 3] = data.xpos[body_id]

    return matrix


# ------------------------------------------------------------
# Go2 Simulation
# ------------------------------------------------------------

class Go2Simulation(ShowBase):

    def __init__(self):

        super().__init__()

        self.setBackgroundColor(
            0.12, 0.14, 0.18, 1
        )

        self.disableMouse()

        # ----------------------------------------------------
        # MJCF bei jedem Start neu erzeugen
        # ----------------------------------------------------

        create_mjcf()

        # ----------------------------------------------------
        # MuJoCo laden
        # ----------------------------------------------------

        print(f"Lade MJCF: {MJCF_FILE}")

        self.model = mujoco.MjModel.from_xml_path(
            str(MJCF_FILE)
        )

        self.data = mujoco.MjData(self.model)

        self.model.opt.timestep = 0.002

        mujoco.mj_forward(
            self.model,
            self.data,
        )

        print(f"MuJoCo Körper: {self.model.nbody}")
        print(f"MuJoCo Gelenke: {self.model.njnt}")
        print(f"MuJoCo Aktuatoren: {self.model.nu}")

        if self.model.nu != 12:

            raise RuntimeError(
                f"Erwartet wurden 12 Aktuatoren, "
                f"gefunden wurden {self.model.nu}."
            )

        # ----------------------------------------------------
        # URDF für Panda3D laden
        # ----------------------------------------------------

        print(f"Lade URDF-Meshes: {URDF_FILE}")

        self.robot = URDF.load(
            str(URDF_FILE),
            filename_handler=resolve_mesh,
        )

        self.scene = self.robot.scene

        # ----------------------------------------------------
        # Panda3D Roboter-Wurzel
        # ----------------------------------------------------

        self.robot_root = self.render.attachNewNode(
            "Go2Root"
        )

        self.mesh_nodes = {}
        self.mesh_offsets = {}
        self.mesh_body_ids = {}

        # ----------------------------------------------------
        # Meshes erzeugen und MuJoCo-Bodys zuordnen
        # ----------------------------------------------------

        for frame in self.scene.graph.nodes_geometry:

            visual_transform, geometry_name = (
                self.scene.graph.get(frame)
            )

            mesh = self.scene.geometry[geometry_name]

            visual_link = (
                self.scene.graph.transforms.parents.get(frame)
            )

            body_id, link_name = find_mujoco_body(
                self.scene,
                self.model,
                frame,
            )

            node = create_panda_mesh(
                mesh,
                self.robot_root,
                frame,
                link_name,
                visual_link,
            )

            body_transform = mujoco_body_matrix(
                self.data,
                body_id,
            )

            mesh_offset = (
                np.linalg.inv(body_transform)
                @ visual_transform
            )

            self.mesh_nodes[frame] = node
            self.mesh_offsets[frame] = mesh_offset
            self.mesh_body_ids[frame] = body_id

        print(
            f"Panda3D Meshes: {len(self.mesh_nodes)}"
        )

        # ----------------------------------------------------
        # Root-Body ermitteln
        # ----------------------------------------------------

        self.root_body_id = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_BODY,
            "go2_root",
        )

        if self.root_body_id < 0:

            raise RuntimeError(
                "MuJoCo-Root-Body 'go2_root' nicht gefunden."
            )

        # ----------------------------------------------------
        # Aktuatoren zuordnen
        # ----------------------------------------------------

        self.actuator_ids = {}

        for leg in ("FL", "FR", "RL", "RR"):

            for joint_type in ("hip", "thigh", "calf"):

                joint_name = f"{leg}_{joint_type}_joint"
                actuator_name = f"{joint_name}_position"

                actuator_id = mujoco.mj_name2id(
                    self.model,
                    mujoco.mjtObj.mjOBJ_ACTUATOR,
                    actuator_name,
                )

                if actuator_id < 0:

                    raise RuntimeError(
                        f"Aktuator nicht gefunden: {actuator_name}"
                    )

                self.actuator_ids[joint_name] = actuator_id

        # ----------------------------------------------------
        # Beleuchtung
        # ----------------------------------------------------

        ambient = AmbientLight("ambient")

        ambient.setColor(
            Vec4(0.55, 0.55, 0.55, 1)
        )

        ambient_node = self.render.attachNewNode(ambient)
        self.render.setLight(ambient_node)

        directional = DirectionalLight("directional")

        directional.setColor(
            Vec4(0.9, 0.9, 0.9, 1)
        )

        directional_node = self.render.attachNewNode(
            directional
        )

        directional_node.setHpr(45, -45, 0)
        self.render.setLight(directional_node)

        # ----------------------------------------------------
        # Panda3D Boden
        # ----------------------------------------------------

        floor_maker = CardMaker("floor")

        floor_maker.setFrame(
            -50, 50, -50, 50
        )

        self.floor = self.render.attachNewNode(
            floor_maker.generate()
        )

        self.floor.setP(90)
        self.floor.setZ(FLOOR_Z)

        self.floor.setColor(
            0.95, 0.95, 0.95, 1
        )

        self.floor.setTwoSided(True)

        # ----------------------------------------------------
        # Dunkelgraues Raster
        # ----------------------------------------------------

        lines = LineSegs("floor_grid")

        lines.setThickness(1.2)

        lines.setColor(
            0.25, 0.25, 0.25, 1
        )

        extent = 50
        spacing = 0.5

        for i in range(-100, 101):

            position = i * spacing

            lines.moveTo(
                -extent, position, 0
            )

            lines.drawTo(
                extent, position, 0
            )

            lines.moveTo(
                position, -extent, 0
            )

            lines.drawTo(
                position, extent, 0
            )

        self.grid = self.render.attachNewNode(
            lines.create()
        )

        self.grid.setZ(FLOOR_Z + 0.001)

        # ----------------------------------------------------
        # Simulationsparameter und Kamera
        # ----------------------------------------------------

        self.sim_accumulator = 0.0

        # Startposition der Kamera
        self.camera.setPos(
            CAMERA_X,
            CAMERA_Y,
            CAMERA_Z,
        )

        self.camera.lookAt(
            0,
            0,
            CAMERA_TARGET_Z,
        )

        # ----------------------------------------------------
        # Simulation starten
        # ----------------------------------------------------

        self.taskMgr.add(
            self.animate,
            "go2_animation",
        )

    # --------------------------------------------------------
    # Steuerung
    # --------------------------------------------------------

    def update_control(self):

        # Gelenk-Sollwerte bleiben unverändert
        self.data.ctrl[:] = 0.0

    # --------------------------------------------------------
    # Darstellung aktualisieren
    # --------------------------------------------------------

    def update_rendering(self):

        for frame, node in self.mesh_nodes.items():

            body_id = self.mesh_body_ids[frame]

            body_transform = mujoco_body_matrix(
                self.data,
                body_id,
            )

            mesh_transform = (
                body_transform
                @ self.mesh_offsets[frame]
            )

            node.setMat(
                to_panda_matrix(mesh_transform)
            )

        # Kamera folgt dem Roboter
        root_position = self.data.xpos[
            self.root_body_id
        ]

        # Kameraabstand
        self.camera.setPos(
            root_position[0] + CAMERA_X,
            root_position[1] + CAMERA_Y,
            root_position[2] + CAMERA_Z,
        )

        # Blickpunkt oberhalb des Roboter-Roots
        self.camera.lookAt(
            root_position[0],
            root_position[1],
            root_position[2] + CAMERA_TARGET_Z,
        )

    # --------------------------------------------------------
    # Hauptschleife
    # --------------------------------------------------------

    def animate(self, task):

        dt = min(
            globalClock.getDt(),
            0.05,
        )

        self.sim_accumulator += dt

        # Physik mit fester Schrittweite
        while (
            self.sim_accumulator
            >= self.model.opt.timestep
        ):

            self.update_control()

            mujoco.mj_step(
                self.model,
                self.data,
            )

            self.sim_accumulator -= (
                self.model.opt.timestep
            )

        self.update_rendering()

        return Task.cont


# ------------------------------------------------------------
# Programmstart
# ------------------------------------------------------------

def main():

    simulation = Go2Simulation()
    simulation.run()


if __name__ == "__main__":
    main()
