import json
import numpy as np
import mujoco
import math

from panda3d.core import AntialiasAttrib, loadPrcFileData

from direct.gui.OnscreenText import OnscreenText
from direct.showbase.ShowBase import ShowBase
from direct.showbase.ShowBaseGlobal import globalClock
from direct.task import Task

from yourdfpy import URDF

from .robot_model import *
from .renderer import (
    PAW_PRINT_COUNT,
    TEXT_COLOR,
    create_floor,
    create_force_arrow,
    create_panda_mesh,
    create_robot_root,
    create_sky,
    mujoco_body_matrix,
)
from .design import DEFAULT_SET, load_set
from .gait import GaitMixin
from .ui import UIMixin
from .renderer import RendererMixin

loadPrcFileData("", "win-size 1024 768")
loadPrcFileData("", "framebuffer-multisample 1\nmultisamples 4")


class Go2Simulation(
    ShowBase,
    GaitMixin,
    UIMixin,
    RendererMixin,
):

    def __init__(self, design_set=DEFAULT_SET):
        self.dog_design, self.floor_design, self.sky_design = load_set(
            design_set
        )

        super().__init__()

        self.setBackgroundColor(*self.floor_design["colors.background"], 1)
        self.disableMouse()

        create_mjcf()

        print(f"Lade MJCF: {MJCF_FILE}")

        self.model = mujoco.MjModel.from_xml_path(str(MJCF_FILE))
        self.data = mujoco.MjData(self.model)
        self.model.opt.timestep = 0.002

        mujoco.mj_forward(self.model, self.data)

        print(f"MuJoCo Körper: {self.model.nbody}")
        print(f"MuJoCo Gelenke: {self.model.njnt}")
        print(f"MuJoCo Aktuatoren: {self.model.nu}")

        if self.model.nu != 12:
            raise RuntimeError(
                f"Erwartet wurden 12 Aktuatoren, "
                f"gefunden wurden {self.model.nu}."
            )

        print(f"Lade URDF-Meshes: {URDF_FILE}")

        self.robot = URDF.load(
            str(URDF_FILE),
            filename_handler=resolve_mesh,
        )

        self.scene = self.robot.scene
        self.robot_root = create_robot_root(self.render, self.dog_design)

        self.mesh_nodes = {}
        self.mesh_offsets = {}
        self.mesh_body_ids = {}

        for frame in self.scene.graph.nodes_geometry:
            visual_transform, geometry_name = (
                self.scene.graph.get(frame)
            )

            mesh = self.scene.geometry[geometry_name]
            body_id, _ = find_mujoco_body(
                self.scene,
                self.model,
                frame,
            )

            node = create_panda_mesh(
                mesh,
                self.robot_root,
                self.model.body(body_id).name,
                self.dog_design,
            )

            body_transform = mujoco_body_matrix(self.data, body_id)
            mesh_offset = (
                np.linalg.inv(body_transform) @ visual_transform
            )

            self.mesh_nodes[frame] = node
            self.mesh_offsets[frame] = mesh_offset
            self.mesh_body_ids[frame] = body_id

        print(f"Panda3D Meshes: {len(self.mesh_nodes)}")

        self.root_body_id = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_BODY,
            "go2_root",
        )

        if self.root_body_id < 0:
            raise RuntimeError(
                "MuJoCo-Root-Body 'go2_root' nicht gefunden."
            )

        self.trunk_body_id = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_BODY,
            "trunk",
        )

        if self.trunk_body_id < 0:
            raise RuntimeError(
                "MuJoCo-Rumpf-Body 'trunk' nicht gefunden."
            )

        print(
            "Balance-Body:",
            mujoco.mj_id2name(
                self.model,
                mujoco.mjtObj.mjOBJ_BODY,
                self.trunk_body_id,
            ),
        )

        self.foot_body_ids = {}
        self.joint_force_body_ids = {}

        for leg in FOOT_LEGS:
            body_id = mujoco.mj_name2id(
                self.model,
                mujoco.mjtObj.mjOBJ_BODY,
                f"{leg}_calf",
            )

            if body_id < 0:
                raise RuntimeError(
                    f"Bein-Endpunkt nicht gefunden: {leg}_calf"
                )

            self.foot_body_ids[leg] = body_id

            thigh_id = mujoco.mj_name2id(
                self.model,
                mujoco.mjtObj.mjOBJ_BODY,
                f"{leg}_thigh",
            )

            calf_id = body_id

            if thigh_id < 0 or calf_id < 0:
                raise RuntimeError(
                    f"Gelenkkörper für {leg} nicht gefunden."
                )

            self.joint_force_body_ids[leg] = {
                "thigh": thigh_id,
                "calf": calf_id,
            }

        self.ground_geom_id = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_GEOM,
            "ground",
        )

        if self.ground_geom_id < 0:
            raise RuntimeError(
                "Bodengeometrie 'ground' nicht gefunden."
            )

        self.foot_force_body_map = {
            body_id: leg
            for leg, body_id in self.foot_body_ids.items()
        }

        # Kugel am Ende jedes Beins
        self.foot_geom_ids = {
            leg: next(
                i for i in range(self.model.ngeom)
                if self.model.geom_bodyid[i] == body_id
                and self.model.geom_type[i] == mujoco.mjtGeom.mjGEOM_SPHERE
            )
            for leg, body_id in self.foot_body_ids.items()
        }

        # Leuchtende Abdruecke im Boden: x, y, Alter (0 bis 1), Staerke
        self.paw_prints = np.tile((0.0, 0.0, 1.0, 0.0), (PAW_PRINT_COUNT, 1))
        self.paw_print_index = dict.fromkeys(self.foot_body_ids)

        self.foot_forces = {
            leg: 0.0 for leg in FOOT_LEGS
        }

        # Kraft des Bodens auf jede Pfote in Weltkoordinaten
        self.foot_force_vectors = {
            leg: np.zeros(3) for leg in FOOT_LEGS
        }

        # Geglaettet fuer die Anzeige
        self.force_arrow_vectors = {
            leg: np.zeros(3) for leg in FOOT_LEGS
        }
        self.force_arrows = {
            leg: create_force_arrow(self.render, FLOOR_Z) for leg in FOOT_LEGS
        }
        self.total_force_arrow = create_force_arrow(
            self.render, FLOOR_Z, on_top=True
        )

        self.foot_contact_counts = {
            leg: 0 for leg in FOOT_LEGS
        }

        self.total_foot_force = 0.0
        self.joint_force_display_timer = 0.0

        # ----------------------------------------------------
        # Kraftverteilung auf die Kontaktpfoten
        # ----------------------------------------------------

        # Verschiebung des Rumpfs nach vorn und links (m) und die
        # gemittelten Pfotenkraefte, siehe update_support_shift()
        self.support_shift = np.zeros(2)
        self.centered_time = 0.0
        self.mean_foot_forces = np.zeros(len(FOOT_LEGS))
        self.hip_loads = dict.fromkeys(FOOT_LEGS, 0.0)

        # Kumulierte Gelenkwinkelkorrekturen.
        # Sie bleiben über mehrere Simulationsschritte erhalten.
        self.contact_force_joint_offsets = {
            leg: np.zeros(3, dtype=float)
            for leg in FOOT_LEGS
        }

        # Kraftabweichungen unterhalb dieser Schwelle
        # werden nicht korrigiert.
        self.contact_force_deadband = 3.0

        # Umrechnung Kraftabweichung in Fußhöhenänderung.
        # Kleine Werte verhindern abrupte Bewegungen.
        self.contact_force_position_gain = 1.0e-7

        # Maximale Fußhöhenänderung pro Simulationsschritt.
        self.contact_force_max_step = 0.00002

        # Maximale kumulierte Gelenkwinkelkorrektur.
        self.contact_force_max_angle = 0.12

        # Dämpfung der inversen Kinematik.
        self.contact_force_damping = 0.02

        # Rücknahme der Korrektur bei fehlendem Kontakt.
        self.contact_force_decay_time = 0.15

        self.rear_hip_reference = {
            "RL": 0.0,
            "RR": 0.0,
        }

        self.rear_force_reference_ratio = 0.5
        self.rear_hip_reference_initialized = False

        self.joint_force_texts = {}

        for leg in FOOT_LEGS:
            self.joint_force_texts[leg] = OnscreenText(
                text="",
                pos=(JOINT_FORCE_COLUMN_POSITIONS[leg], 0.88),
                scale=0.028,
                fg=TEXT_COLOR,
                align=0,
                mayChange=True,
                wordwrap=22,
            )

        self.actuator_ids = {}

        for leg in FOOT_LEGS:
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

        self.leg_dof_addresses = {}
        self.leg_joint_ids = {}

        for leg in FOOT_LEGS:
            self.leg_dof_addresses[leg] = []
            self.leg_joint_ids[leg] = []

            for joint_type in ("hip", "thigh", "calf"):
                joint_name = f"{leg}_{joint_type}_joint"

                joint_id = mujoco.mj_name2id(
                    self.model,
                    mujoco.mjtObj.mjOBJ_JOINT,
                    joint_name,
                )

                if joint_id < 0:
                    raise RuntimeError(
                        f"Gelenk nicht gefunden: {joint_name}"
                    )

                self.leg_joint_ids[leg].append(joint_id)

                self.leg_dof_addresses[leg].append(
                    int(self.model.jnt_dofadr[joint_id])
                )

        self.foot_reference_x = {}

        self.balance_time = 0.0
        self.balance_initialized = False

        self.target_height = 0.0
        self.target_roll = 0.0
        self.target_pitch = 0.0

        self.filtered_roll_rate = 0.0
        self.filtered_pitch_rate = 0.0
        self.filtered_height_rate = 0.0

        self.previous_height = 0.0
        self.previous_roll = 0.0
        self.previous_pitch = 0.0

        self.balance_roll_correction = 0.0
        self.balance_pitch_correction = 0.0
        self.balance_height_correction = 0.0

        self.lie_active = False
        self.lie_finished = False
        self.lie_progress = 0.0
        self.lie_start_angles = {}

        self.stand_up_active = False
        self.stand_up_progress = 0.0
        self.stand_up_start_angles = {}

        # ----------------------------------------------------
        # Sprungsteuerung (aus JSON)
        # ----------------------------------------------------

        self.jump_active = False
        self.jump_progress = 0.0
        self.jump_start_angles = {}

        self._load_jump_trajectory()

        for leg in FOOT_LEGS:
            pose = (
                FRONT_STAND_POSE
                if leg in ("FL", "FR")
                else REAR_STAND_POSE
            )

            for joint_type, angle in pose.items():
                joint_name = f"{leg}_{joint_type}_joint"
                actuator_id = self.actuator_ids[joint_name]

                self.data.ctrl[actuator_id] = angle

        # Sollwinkel ohne Kraftverteilungs-Offset
        self.nominal_ctrl = self.data.ctrl.copy()
        self.gait_blend = 0.0

        mujoco.mj_forward(self.model, self.data)

        self.render.setAntialias(AntialiasAttrib.MMultisample)

        if self.sky_design is not None:
            create_sky(
                self.render, FLOOR_Z, self.sky_design, self.floor_design
            )

        self.floor = create_floor(
            self.render,
            self.robot_root,
            FLOOR_Z,
            self.floor_design,
        )

        self.camera_distance = math.sqrt(
            CAMERA_X ** 2 + CAMERA_Y ** 2 + CAMERA_Z ** 2
        )

        self.camera_heading = math.degrees(
            math.atan2(CAMERA_Y, CAMERA_X)
        )

        self.camera_pitch = math.degrees(
            math.asin(CAMERA_Z / self.camera_distance)
        )

        self.camera_target_offset = np.array(
            [0.0, 0.0, CAMERA_TARGET_Z],
            dtype=float,
        )

        self.camera_min_distance = 0.5

        # Sonst schneidet die Kamera nahe Teile des Hundes ab.
        if self.camLens is not None:
            self.camLens.setNear(0.05)
        self.camera_max_distance = 20.0

        self.last_mouse_x = None
        self.last_mouse_y = None

        self.accept("wheel_up", self.zoom_camera, [-1])
        self.accept("wheel_down", self.zoom_camera, [1])

        self.keys = {
            "forward": False,
            "backward": False,
            "left": False,
            "right": False,
        }

        self.gait_phase = 0.0
        self.gait_mode = "Schritt"
        self.galloping = False
        self.gallop_braking = False
        self.stand_time = 0.0
        self.pending_motion = None

        self.gait_text = OnscreenText(
            text="BEWEGUNGSART: SCHRITT  |  F2: WECHSELN",
            pos=(0.0, 0.96),
            scale=0.045,
            fg=(*self.dog_design["colors.title"], 1.0),
            # Auch auf hellem Boden lesbar
            shadow=(0.0, 0.0, 0.0, 0.8),
            align=2,
            mayChange=True,
        )

        self.heading_reference = None
        self.walk_time = 0.0

        self.default_gain = self.model.actuator_gainprm.copy()
        self.default_bias = self.model.actuator_biasprm.copy()

        self.accept("w", self.set_key, ["forward", True])
        self.accept("w-up", self.set_key, ["forward", False])

        self.accept("s", self.set_key, ["backward", True])
        self.accept("s-up", self.set_key, ["backward", False])

        self.accept("a", self.set_key, ["left", True])
        self.accept("a-up", self.set_key, ["left", False])

        self.accept("d", self.set_key, ["right", True])
        self.accept("d-up", self.set_key, ["right", False])

        self.accept("l", self.start_lie)
        self.accept("u", self.start_stand_up)

        self.accept("f2", self.toggle_gait)

        # Taste C: Kamera folgt dem Roboter oder bleibt stehen
        self.camera_follow = True
        self.camera_position = self.data.xpos[self.root_body_id].copy()
        self.camera_velocity = np.zeros(2)
        self.accept("c", self.toggle_camera_follow)

        self.sim_accumulator = 0.0

        self.taskMgr.add(self.animate, "go2_animation")

    # --------------------------------------------------------
    # Sprung-Trajektorie laden und Momente vorberechnen
    # --------------------------------------------------------

    def _load_jump_trajectory(self):
        if not JUMP_FILE.is_file():
            raise FileNotFoundError(
                f"Sprung-Trajektorie nicht gefunden: {JUMP_FILE}"
            )

        with open(JUMP_FILE) as f:
            jump_data = json.load(f)

        props = jump_data["properties"]
        stages = jump_data["stage_data"]
        n = len(stages)
        dt = float(props["dt"])

        if n < 2:
            raise ValueError("Sprungtrajektorie braucht zwei Stufen.")

        if list(props["state_joints"]) != self.JUMP_JOINT_ORDER:
            raise ValueError("Gelenkreihenfolge der JSON passt nicht.")

        self.jump_times = np.arange(n) * dt
        self.jump_duration = float(self.jump_times[-1])
        self.jump_angles = np.array(
            [s["joint_configuration"] for s in stages], dtype=float
        )
        self.jump_velocities = np.array(
            [s["joint_velocity"] for s in stages], dtype=float
        )
        self.jump_torques = self._compute_jump_torques(
            stages, props, dt
        )

        # Links/rechts spiegeln, damit der Sprung gerade bleibt.
        for values in (
            self.jump_angles,
            self.jump_velocities,
            self.jump_torques,
        ):
            for left in (0, 6):
                for offset, sign in ((0, -1.0), (1, 1.0), (2, 1.0)):
                    a, z = left + offset, left + offset + 3
                    mean = 0.5 * (values[:, a] + sign * values[:, z])
                    values[:, a] = mean
                    values[:, z] = sign * mean

        # Die Toleranz gilt je Zeitschritt, "trajectory_..." ist
        # dagegen die Summe ueber alle Zeitschritte.
        iterations = jump_data.get("convergence", {}).get(
            "iteration_data", []
        )
        tolerance = jump_data.get("solver", {}).get(
            "constraint_tolerance", 0.01
        )
        violation = max(
            iterations[-1]["stage_constraint_violations"],
            default=0.0,
        ) if iterations else 0.0

        if violation > tolerance:
            print(
                "WARNUNG: Trajektorie nicht konvergiert "
                f"(Verletzung {violation:.3f} > {tolerance})."
            )

        print(f"\nSprung-Trajektorie geladen: {JUMP_FILE}")
        print(f"  Zeitschritte: {n}")
        print(f"  Dauer: {self.jump_duration:.3f} s")

    def _compute_jump_torques(self, stages, props, dt):
        """
        Inverse Dynamik: tau = M*a + c - J^T*F.

        "control" enthaelt die Gelenkbeschleunigungen, die
        Basisgeschwindigkeiten sind im Rumpfsystem angegeben.
        """
        data = mujoco.MjData(self.model)
        joint_ids = [
            mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_JOINT, name
            )
            for name in self.JUMP_JOINT_ORDER
        ]
        qpos_ids = [int(self.model.jnt_qposadr[i]) for i in joint_ids]
        dof_ids = [int(self.model.jnt_dofadr[i]) for i in joint_ids]

        def base_velocity(stage):
            x, y, z, w = stage["orientation"]
            rotation = np.zeros(9)
            mujoco.mju_quat2Mat(rotation, np.array([w, x, y, z]))
            linear = rotation.reshape(3, 3) @ stage["linear_velocity"]
            return np.concatenate(
                (linear, stage["angular_velocity"])
            )

        torques = np.zeros((len(stages), 12))

        for k, stage in enumerate(stages[:-1]):
            x, y, z, w = stage["orientation"]
            data.qpos[:3] = stage["position"]
            data.qpos[3:7] = (w, x, y, z)
            data.qpos[qpos_ids] = stage["joint_configuration"]
            data.qvel[:6] = base_velocity(stage)
            data.qvel[dof_ids] = stage["joint_velocity"]
            mujoco.mj_forward(self.model, data)

            acceleration = np.zeros(self.model.nv)
            acceleration[:6] = (
                base_velocity(stages[k + 1]) - data.qvel[:6]
            ) / dt
            acceleration[dof_ids] = stage["control"]

            generalized = np.zeros(self.model.nv)
            mujoco.mj_mulM(
                self.model, data, generalized, acceleration
            )
            generalized += data.qfrc_bias

            forces = np.asarray(
                stage.get("forces", []), dtype=float
            ).reshape(-1, 3)
            frames = props["stages"][k]["ordered_force_frames"]

            if len(forces) and len(forces) != len(frames):
                raise ValueError(f"Kraefte in Stufe {k} unklar.")

            for frame, force in zip(frames, forces):
                body_id = self.foot_body_ids[frame.split("_")[0]]
                point = (
                    data.xpos[body_id]
                    + data.xmat[body_id].reshape(3, 3) @ FOOT_OFFSET
                )
                jacobian = np.zeros((3, self.model.nv))
                mujoco.mj_jac(
                    self.model, data, jacobian, None, point, body_id
                )
                # SSQP gibt die Kraefte im Fusssystem an.
                world_force = data.xmat[body_id].reshape(3, 3) @ force
                generalized -= jacobian.T @ world_force

            torques[k] = JUMP_TORQUE_SCALE * generalized[dof_ids]

        return torques

    # --------------------------------------------------------
    # Fuß-Body-Zuordnung für Kontaktgeometrien
    # --------------------------------------------------------

    def find_leg_for_contact_body(self, body_id):
        current = body_id

        while current > 0:
            if current in self.foot_force_body_map:
                return self.foot_force_body_map[current]

            current = int(self.model.body_parentid[current])

        return None

    # --------------------------------------------------------
    # Fußkontaktkräfte erfassen
    # --------------------------------------------------------

    def measure_foot_forces(self):
        forces = {leg: 0.0 for leg in FOOT_LEGS}
        vectors = {leg: np.zeros(3) for leg in FOOT_LEGS}
        contact_counts = {leg: 0 for leg in FOOT_LEGS}
        contact_force = np.zeros(6, dtype=float)

        for contact_index in range(self.data.ncon):
            contact = self.data.contact[contact_index]

            geom1 = int(contact.geom1)
            geom2 = int(contact.geom2)

            if geom1 == self.ground_geom_id:
                robot_geom = geom2
            elif geom2 == self.ground_geom_id:
                robot_geom = geom1
            else:
                continue

            body_id = int(self.model.geom_bodyid[robot_geom])
            leg = self.find_leg_for_contact_body(body_id)

            if leg is None:
                continue

            mujoco.mj_contactForce(
                self.model,
                self.data,
                contact_index,
                contact_force,
            )

            contact_rotation = np.asarray(
                contact.frame
            ).reshape(3, 3)

            local_force = contact_force[:3].copy()
            world_force = contact_rotation.T @ local_force

            forces[leg] += abs(float(world_force[2]))
            # MuJoCo gibt die Kraft auf geom2 an.
            vectors[leg] += world_force if robot_geom == geom2 else -world_force
            contact_counts[leg] += 1

        self.foot_forces = forces
        self.foot_force_vectors = vectors
        self.foot_contact_counts = contact_counts
        self.total_foot_force = sum(forces.values())

    # --------------------------------------------------------
    # Bodenkontaktkräfte gleichmäßig auf die Pfoten verteilen
    # --------------------------------------------------------

    def update_contact_force_distribution(self, dt):
        self._update_contact_offsets(dt)

        if self.jump_active:
            return

        for leg in FOOT_LEGS:
            for index, joint_type in enumerate(
                ("hip", "thigh", "calf")
            ):
                joint_name = f"{leg}_{joint_type}_joint"
                actuator_id = self.actuator_ids[joint_name]

                self.data.ctrl[actuator_id] = self.limit_joint_target(
                    joint_name,
                    float(
                        self.nominal_ctrl[actuator_id]
                        + self.contact_force_joint_offsets[leg][index]
                    ),
                )

    def _update_contact_offsets(self, dt):
        """
        Gleicht die gemessenen vertikalen Fußkräfte aus.

        Es werden ausschließlich Pfoten berücksichtigt,
        die tatsächlich Bodenkontakt haben.

        Bei nur einer Kontaktpfote wird keine Verteilung
        erzwungen, da damit keine stabile Abstützung möglich ist.

        Die Regelung erfolgt über kleine Änderungen der
        Gelenk-Sollwinkel.
        """

        if dt <= 0.0:
            return

        # Während des Sprungs keine zusätzliche
        # Kraftverteilungsregelung ausführen.
        if self.jump_active:
            decay = math.exp(
                -dt / self.contact_force_decay_time
            )

            for leg in FOOT_LEGS:
                self.contact_force_joint_offsets[leg] *= decay

            return

        # Aktive Kontaktpfoten bestimmen.
        contact_legs = [
            leg
            for leg in FOOT_LEGS
            if self.foot_contact_counts[leg] > 0
        ]

        contact_count = len(contact_legs)

        # Bei einer oder keiner Kontaktpfote ist keine
        # gleichmäßige Stützverteilung möglich.
        if contact_count < 2:
            decay = math.exp(
                -dt / self.contact_force_decay_time
            )

            for leg in FOOT_LEGS:
                self.contact_force_joint_offsets[leg] *= decay

            return

        total_contact_force = sum(
            self.foot_forces[leg]
            for leg in contact_legs
        )

        if total_contact_force < 5.0:
            return

        # Gleicher Kraft-Sollwert für jede Kontaktpfote.
        target_force = (
            total_contact_force / contact_count
        )

        decay = math.exp(
            -dt / self.contact_force_decay_time
        )

        for leg in FOOT_LEGS:

            # Pfoten ohne Bodenkontakt werden nicht belastet.
            if leg not in contact_legs:
                self.contact_force_joint_offsets[leg] *= decay
                continue

            measured_force = self.foot_forces[leg]

            force_error = (
                target_force - measured_force
            )

            if abs(force_error) <= self.contact_force_deadband:
                continue

            # Eine unterbelastete Pfote wird geringfügig
            # abgesenkt, eine überbelastete Pfote angehoben.
            #
            # Positive Kraftabweichung bedeutet:
            # Pfote trägt zu wenig Gewicht.
            #
            # Die gewünschte Höhenänderung ist daher negativ.
            desired_foot_dz = -(
                force_error
                * self.contact_force_position_gain
            )

            desired_foot_dz = clamp(
                desired_foot_dz,
                -self.contact_force_max_step,
                self.contact_force_max_step,
            )

            body_id = self.foot_body_ids[leg]
            foot_world = self.foot_position(leg)

            jacobian_position = np.zeros(
                (3, self.model.nv),
                dtype=float,
            )

            jacobian_rotation = np.zeros(
                (3, self.model.nv),
                dtype=float,
            )

            mujoco.mj_jac(
                self.model,
                self.data,
                jacobian_position,
                jacobian_rotation,
                foot_world,
                body_id,
            )

            # Nur die drei Gelenke des jeweiligen Beins
            # werden für die inverse Kinematik verwendet.
            dof_addresses = self.leg_dof_addresses[leg]

            jacobian_z = jacobian_position[
                2,
                dof_addresses,
            ]

            denominator = (
                float(jacobian_z @ jacobian_z)
                + self.contact_force_damping ** 2
            )

            if denominator <= 1.0e-12:
                continue

            # Gedämpfte inverse Kinematik für die
            # vertikale Fußbewegung.
            delta_angles = (
                jacobian_z
                * desired_foot_dz
                / denominator
            )

            # Gelenkwinkelkorrekturen kumulieren.
            self.contact_force_joint_offsets[leg] += (
                delta_angles
            )

            self.contact_force_joint_offsets[leg] = np.clip(
                self.contact_force_joint_offsets[leg],
                -self.contact_force_max_angle,
                self.contact_force_max_angle,
            )


    # --------------------------------------------------------
    # Körperwinkel und Körperhöhe auslesen
    # --------------------------------------------------------

    def get_body_state(self):
        rotation = self.data.xmat[
            self.trunk_body_id
        ].reshape(3, 3)

        roll = math.atan2(
            rotation[2, 1],
            rotation[2, 2],
        )

        pitch = math.atan2(
            -rotation[2, 0],
            math.sqrt(
                rotation[2, 1] ** 2
                + rotation[2, 2] ** 2
            ),
        )

        height = float(
            self.data.xpos[self.trunk_body_id][2]
        )

        return roll, pitch, height

    # --------------------------------------------------------
    # Balance-Sollwerte initialisieren
    # --------------------------------------------------------

    def initialize_balance(self):
        roll, pitch, height = self.get_body_state()

        self.target_roll = 0.0
        self.target_pitch = 0.0
        self.target_height = height

        self.previous_height = height
        self.previous_roll = roll
        self.previous_pitch = pitch

        self.filtered_roll_rate = 0.0
        self.filtered_pitch_rate = 0.0
        self.filtered_height_rate = 0.0

        self.capture_foot_reference()
        self.capture_rear_hip_reference()

        self.balance_initialized = True

        print()
        print("Balance-Regelung initialisiert")
        print(f"Sollhöhe: {self.target_height:.4f} m")
        print(f"Soll-Roll: {math.degrees(self.target_roll):.2f} Grad")
        print(f"Soll-Pitch: {math.degrees(self.target_pitch):.2f} Grad")
        print()

    # --------------------------------------------------------
    # Balance-Regler berechnen
    # --------------------------------------------------------

    def update_balance(self, dt):
        roll, pitch, height = self.get_body_state()

        if dt <= 0:
            return

        roll_rate = (roll - self.previous_roll) / dt
        pitch_rate = (pitch - self.previous_pitch) / dt
        height_rate = (height - self.previous_height) / dt

        self.previous_roll = roll
        self.previous_pitch = pitch
        self.previous_height = height

        alpha = BALANCE_FILTER

        self.filtered_roll_rate += alpha * (
            roll_rate - self.filtered_roll_rate
        )

        self.filtered_pitch_rate += alpha * (
            pitch_rate - self.filtered_pitch_rate
        )

        self.filtered_height_rate += alpha * (
            height_rate - self.filtered_height_rate
        )

        roll_error = self.target_roll - roll
        pitch_error = self.target_pitch - pitch
        height_error = self.target_height - height

        roll_output = (
            ROLL_KP * roll_error
            - ROLL_KD * self.filtered_roll_rate
        )

        roll_output = clamp(
            roll_output,
            -MAX_ROLL_CORRECTION,
            MAX_ROLL_CORRECTION,
        )

        pitch_output = (
            PITCH_KP * pitch_error
            - PITCH_KD * self.filtered_pitch_rate
        )

        pitch_output = clamp(
            pitch_output,
            -MAX_PITCH_CORRECTION,
            MAX_PITCH_CORRECTION,
        )

        height_output = (
            HEIGHT_KP * height_error
            - HEIGHT_KD * self.filtered_height_rate
        )

        height_output = clamp(
            height_output,
            -MAX_HEIGHT_CORRECTION,
            MAX_HEIGHT_CORRECTION,
        )

        self.balance_roll_correction = roll_output
        self.balance_pitch_correction = pitch_output
        self.balance_height_correction = height_output

    # --------------------------------------------------------
    # Ein Simulationsschritt
    # --------------------------------------------------------

    def simulation_step(self, sim_dt):
        if (
            not self.balance_initialized
            and not self.jump_active
            and not self.lie_active
            and not self.lie_finished
            and not self.stand_up_active
        ):
            self.balance_time += sim_dt

            if self.balance_time >= BALANCE_SETTLE_TIME:
                self.initialize_balance()

        elif (
            self.balance_initialized
            and not self.lie_active
            and (not self.lie_finished or self.stand_up_active)
        ):
            self.update_balance(sim_dt)

        self.data.ctrl[:] = self.nominal_ctrl
        self.update_control(sim_dt)
        self.nominal_ctrl[:] = self.data.ctrl
        self.update_contact_force_distribution(sim_dt)

        mujoco.mj_step(self.model, self.data)
        self.measure_foot_forces()

    # --------------------------------------------------------
    # Hauptschleife
    # --------------------------------------------------------

    def animate(self, task):
        dt = min(globalClock.getDt(), 0.05)
        self.sim_accumulator += dt

        while self.sim_accumulator >= self.model.opt.timestep:
            sim_dt = self.model.opt.timestep

            self.simulation_step(sim_dt)
            self.sim_accumulator -= sim_dt

        self.update_rendering()
        self.update_paw_prints(dt)
        self.update_force_arrows(dt)

        mujoco.mj_rnePostConstraint(
            self.model,
            self.data,
        )

        self.update_joint_force_display(dt)
        self.update_mouse_control()
        self.move_camera(dt)
        self.update_camera()

        return Task.cont
