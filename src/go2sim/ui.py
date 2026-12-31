import math
import numpy as np
import mujoco

from panda3d.core import MouseButton

from .robot_model import *


class UIMixin:

    JUMP_JOINT_ORDER = [
        "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
        "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
        "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
        "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
    ]

    # --------------------------------------------------------
    # Nach Galopp und Schritt erst bremsen, dann die Bewegung starten
    # --------------------------------------------------------

    def _brake_gallop_before(self, motion):
        # Auch im Schritt, dort steht der Hund schmal auf wenigen Pfoten.
        if self.walk_time > 0.0:
            self.gallop_braking = True
            self.stand_time = 0.0

        if not (self.galloping or self.gallop_braking):
            self.stand_time = 0.0
            return False

        self.pending_motion = motion

        for key in self.keys:
            self.keys[key] = False

        return True

    # --------------------------------------------------------
    # Sprung vorbereiten
    # --------------------------------------------------------

    def start_jump(self):
        if (
            self.jump_active
            or self.lie_active
            or self.lie_finished
            or self.stand_up_active
        ):
            return

        if self._brake_gallop_before(self.start_jump):
            return

        self.jump_active = True
        self.support_shift[:] = 0.0
        self.jump_progress = 0.0
        self.jump_air_time = 0.0
        self.jump_landed_at = None

        # Balance-Sollwerte erst nach dem Sprung im Stand messen.
        self.balance_time = 0.0

        for key in self.keys:
            self.keys[key] = False

        self.jump_start_angles = np.array([
            self.nominal_ctrl[self.actuator_ids[name]]
            for name in self.JUMP_JOINT_ORDER
        ], dtype=float)

        for actuator_id in self.actuator_ids.values():
            self.model.actuator_gainprm[actuator_id, 0] = JUMP_KP
            self.model.actuator_biasprm[actuator_id, 1] = -JUMP_KP
            self.model.actuator_biasprm[actuator_id, 2] = -JUMP_KP / 20.0

        print("\nGo2 faehrt in die Startpose und springt.")

    # --------------------------------------------------------
    # Kubische Hermite-Interpolation mit JSON-Geschwindigkeiten
    # --------------------------------------------------------

    def _interpolate_jump(self, t):
        times = self.jump_times
        index = int(np.searchsorted(times, t, side="right") - 1)
        index = max(0, min(index, len(times) - 2))

        duration = times[index + 1] - times[index]
        s = clamp((t - times[index]) / duration, 0.0, 1.0)

        angles = (
            (2 * s**3 - 3 * s**2 + 1) * self.jump_angles[index]
            + (s**3 - 2 * s**2 + s)
            * duration * self.jump_velocities[index]
            + (-2 * s**3 + 3 * s**2) * self.jump_angles[index + 1]
            + (s**3 - s**2)
            * duration * self.jump_velocities[index + 1]
        )
        velocities = (
            (1 - s) * self.jump_velocities[index]
            + s * self.jump_velocities[index + 1]
        )

        return angles, velocities, self.jump_torques[index]

    # --------------------------------------------------------
    # Glatte Übergangsfunktion
    # --------------------------------------------------------

    @staticmethod
    def _smoothstep(value):
        value = clamp(value, 0.0, 1.0)
        return value * value * (3.0 - 2.0 * value)

    # --------------------------------------------------------
    # Sprung: Anfahren, Trajektorie, Rueckkehr in den Stand
    # --------------------------------------------------------

    def update_jump(self, dt):

        self.jump_progress += dt
        t = self.jump_progress - JUMP_PREPARE_DURATION
        feedforward = np.zeros(12)
        contacts = sum(
            count > 0 for count in self.foot_contact_counts.values()
        )

        # Aufsetzen erkennen: erst Flug, dann wieder Bodenkontakt.
        # Ab dann wird die Trajektorie nicht weiter abgespielt.
        if t > 0.0 and self.jump_landed_at is None:
            if contacts == 0:
                self.jump_air_time += dt

            elif (
                self.jump_air_time >= JUMP_MIN_FLIGHT
                and contacts >= 2
            ):
                self.jump_landed_at = t
                self.jump_landing_angles = np.array([
                    self.data.qpos[self.model.jnt_qposadr[
                        self.leg_joint_ids[name.split("_")[0]][
                            ("hip", "thigh", "calf").index(
                                name.split("_")[1]
                            )
                        ]
                    ]]
                    for name in self.JUMP_JOINT_ORDER
                ], dtype=float)

        landed = self.jump_landed_at is not None

        if t < 0.0:
            blend = self._smoothstep(
                self.jump_progress / JUMP_PREPARE_DURATION
            )
            angles = self.jump_start_angles + blend * (
                self.jump_angles[0] - self.jump_start_angles
            )

        elif t <= self.jump_duration and not landed:
            angles, velocities, torques = self._interpolate_jump(t)
            feedforward = torques
            damping_velocity = velocities

        else:
            start_time = (
                self.jump_landed_at if landed else self.jump_duration
            )
            start_angles = (
                self.jump_landing_angles
                if landed
                else self.jump_angles[-1]
            )
            blend = self._smoothstep(
                (t - start_time) / JUMP_RETURN_DURATION
            )
            stand = np.array([
                (
                    FRONT_STAND_POSE
                    if name[0] == "F"
                    else REAR_STAND_POSE
                )[name.split("_")[1]]
                for name in self.JUMP_JOINT_ORDER
            ])
            angles = start_angles + blend * (stand - start_angles)

        for i, joint_name in enumerate(self.JUMP_JOINT_ORDER):
            actuator_id = self.actuator_ids[joint_name]
            target = self.limit_joint_target(
                joint_name, float(angles[i])
            )

            # Vorsteuerung als Sollwertverschiebung, damit
            # "actuatorfrcrange" die Momente weiter begrenzt:
            # tau = kp*(ctrl - q) - kv*qdot
            if 0.0 <= t <= self.jump_duration and not landed:
                kp = self.model.actuator_gainprm[actuator_id, 0]
                kv = -self.model.actuator_biasprm[actuator_id, 2]
                target += (
                    feedforward[i] + kv * damping_velocity[i]
                ) / kp

            self.data.ctrl[actuator_id] = target

        end_time = (
            self.jump_landed_at
            if self.jump_landed_at is not None
            else self.jump_duration
        )

        if t >= end_time + JUMP_RETURN_DURATION:

            self.jump_active = False
            self.jump_progress = 0.0
            self.set_leg_stiffness(None)
            self.model.actuator_gainprm[:] = self.default_gain
            self.model.actuator_biasprm[:] = self.default_bias

            roll, pitch, height = self.get_body_state()

            self.previous_roll = roll
            self.previous_pitch = pitch
            self.previous_height = height

            self.filtered_roll_rate = 0.0
            self.filtered_pitch_rate = 0.0
            self.filtered_height_rate = 0.0

            self.balance_roll_correction = 0.0
            self.balance_pitch_correction = 0.0
            self.balance_height_correction = 0.0

            print("Sprung beendet.")

    # --------------------------------------------------------
    # Gelenkkraft aus internem Kraft-Wrench auslesen
    # --------------------------------------------------------

    def get_joint_force(self, body_id):
        spatial_force = self.data.cfrc_int[body_id]
        force_vector = spatial_force[3:6]

        return float(
            np.linalg.norm(force_vector)
        )

    # --------------------------------------------------------
    # Aktuator-Drehmoment eines Gelenks auslesen
    # --------------------------------------------------------

    def get_joint_torque(self, leg, joint_type):
        joint_name = f"{leg}_{joint_type}_joint"

        joint_id = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_JOINT,
            joint_name,
        )

        if joint_id < 0:
            return 0.0

        dof_address = int(
            self.model.jnt_dofadr[joint_id]
        )

        return float(
            self.data.qfrc_actuator[dof_address]
        )

    # --------------------------------------------------------
    # Gelenkkraft- und Drehmomentanzeige aktualisieren
    # --------------------------------------------------------

    def update_joint_force_display(self, dt):
        self.joint_force_display_timer += dt

        if (
            self.joint_force_display_timer
            < JOINT_FORCE_DISPLAY_INTERVAL
        ):
            return

        self.joint_force_display_timer = 0.0

        for leg in FOOT_LEGS:

            display_name = LEG_DISPLAY_NAMES[leg]

            lateral_torque = self.get_joint_torque(
                leg,
                "hip",
            )

            thigh_torque = self.get_joint_torque(
                leg,
                "thigh",
            )

            thigh_force = self.get_joint_force(
                self.joint_force_body_ids[leg]["thigh"]
            )

            calf_torque = self.get_joint_torque(
                leg,
                "calf",
            )

            calf_force = self.get_joint_force(
                self.joint_force_body_ids[leg]["calf"]
            )

            foot_force = self.foot_forces[leg]
            contacts = self.foot_contact_counts[leg]

            lines = [
                display_name,
                "",
                "SEITLICH",
                f"M: {lateral_torque:+7.2f} Nm",
                "",
                "SCHULTER / HUEFTE",
                f"M: {thigh_torque:+7.2f} Nm",
                f"F: {thigh_force:7.2f} N",
                "",
                "UNTERSCHENKEL",
                f"M: {calf_torque:+7.2f} Nm",
                f"F: {calf_force:7.2f} N",
                "",
                "FUSSKRAFT",
                f"Fz: {foot_force:7.2f} N",
                f"Kontakte: {contacts}",
            ]

            self.joint_force_texts[leg].setText(
                "\n".join(lines)
            )

    # --------------------------------------------------------
    # Tastatur-Eingaben
    # --------------------------------------------------------

    def set_key(self, key, value):

        if (
            self.lie_active
            or self.lie_finished
            or self.stand_up_active
        ):
            return

        if key == "forward" and value and self.gait_mode == "Jump":
            self.start_jump()
            return

        if self.gait_mode == "Jump":
            self.keys[key] = False
            return

        self.keys[key] = value

    # --------------------------------------------------------
    # Hinlegen starten
    # --------------------------------------------------------

    def start_lie(self):

        if (
            self.lie_active
            or self.lie_finished
            or self.stand_up_active
            or self.jump_active
        ):
            return

        if self._brake_gallop_before(self.start_lie):
            return

        self.lie_active = True
        self.support_shift[:] = 0.0
        self.lie_progress = 0.0
        self.lie_start_angles = {}

        for key in self.keys:
            self.keys[key] = False

        for leg in FOOT_LEGS:

            for joint_type in ("hip", "thigh", "calf"):

                joint_name = f"{leg}_{joint_type}_joint"
                actuator_id = self.actuator_ids[joint_name]

                self.lie_start_angles[joint_name] = float(
                    self.nominal_ctrl[actuator_id]
                )

        self.balance_roll_correction = 0.0
        self.balance_pitch_correction = 0.0
        self.balance_height_correction = 0.0

        self.set_leg_stiffness(None)

        print("Go2 legt sich hin.")

    # --------------------------------------------------------
    # Liegeposition anfahren
    # --------------------------------------------------------

    def update_lie(self, dt):

        self.lie_progress += dt

        t = min(
            self.lie_progress / LIE_DURATION,
            1.0,
        )

        rear_t = min(t / 0.65, 1.0)

        front_t = clamp(
            (t - 0.25) / 0.75,
            0.0,
            1.0,
        )

        rear_blend = (
            rear_t * rear_t
            * (3.0 - 2.0 * rear_t)
        )

        front_blend = (
            front_t * front_t
            * (3.0 - 2.0 * front_t)
        )

        for leg in FOOT_LEGS:

            pose = (
                FRONT_LIE_POSE
                if leg in ("FL", "FR")
                else REAR_LIE_POSE
            )

            blend = (
                front_blend
                if leg in ("FL", "FR")
                else rear_blend
            )

            for joint_type, target_angle in pose.items():

                joint_name = f"{leg}_{joint_type}_joint"
                actuator_id = self.actuator_ids[joint_name]

                start_angle = self.lie_start_angles[joint_name]

                self.data.ctrl[actuator_id] = (
                    start_angle
                    + blend * (target_angle - start_angle)
                )

        if t >= 1.0:
            self.lie_active = False
            self.lie_finished = True
            print("Go2 liegt.")

    # --------------------------------------------------------
    # Aufstehen starten
    # --------------------------------------------------------

    def start_stand_up(self):

        if (
            not self.lie_finished
            or self.lie_active
            or self.stand_up_active
            or self.jump_active
        ):
            return

        self.stand_up_active = True
        self.support_shift[:] = 0.0
        self.stand_up_progress = 0.0
        self.stand_up_start_angles = {}

        for leg in FOOT_LEGS:

            for joint_type in ("hip", "thigh", "calf"):

                joint_name = f"{leg}_{joint_type}_joint"
                actuator_id = self.actuator_ids[joint_name]

                self.stand_up_start_angles[joint_name] = float(
                    self.nominal_ctrl[actuator_id]
                )

        roll, pitch, height = self.get_body_state()

        self.previous_roll = roll
        self.previous_pitch = pitch
        self.previous_height = height

        self.filtered_roll_rate = 0.0
        self.filtered_pitch_rate = 0.0
        self.filtered_height_rate = 0.0

        self.balance_roll_correction = 0.0
        self.balance_pitch_correction = 0.0
        self.balance_height_correction = 0.0

        print("Go2 steht auf.")

    # --------------------------------------------------------
    # Aufstehbewegung
    # --------------------------------------------------------

    def update_stand_up(self, dt):

        self.stand_up_progress += dt

        t = min(
            self.stand_up_progress / STAND_UP_DURATION,
            1.0,
        )

        blend = t * t * (3.0 - 2.0 * t)

        for leg in FOOT_LEGS:

            pose = (
                FRONT_STAND_POSE
                if leg in ("FL", "FR")
                else REAR_STAND_POSE
            )

            for joint_type, target_angle in pose.items():

                joint_name = f"{leg}_{joint_type}_joint"
                actuator_id = self.actuator_ids[joint_name]

                start_angle = self.stand_up_start_angles[
                    joint_name
                ]

                self.data.ctrl[actuator_id] = (
                    start_angle
                    + blend * (target_angle - start_angle)
                )

        if t >= 1.0:

            self.stand_up_active = False
            self.lie_finished = False
            self.lie_progress = 0.0

            self.balance_initialized = False
            self.balance_time = 0.0

            self.balance_roll_correction = 0.0
            self.balance_pitch_correction = 0.0
            self.balance_height_correction = 0.0

            self.rear_hip_reference_initialized = False
            self.foot_reference_x = {}

            print("Go2 steht.")

    # --------------------------------------------------------
    # Kamera-Zoom
    # --------------------------------------------------------

    def zoom_camera(self, direction):

        self.camera_distance *= 1.1 ** direction

        self.camera_distance = max(
            self.camera_min_distance,
            min(
                self.camera_distance,
                self.camera_max_distance,
            ),
        )

    # --------------------------------------------------------
    # Maussteuerung
    # --------------------------------------------------------

    def update_mouse_control(self):

        if not self.mouseWatcherNode.hasMouse():
            self.last_mouse_x = None
            self.last_mouse_y = None
            return

        mouse = self.mouseWatcherNode.getMouse()

        mouse_x = mouse.getX()
        mouse_y = mouse.getY()

        left_down = self.mouseWatcherNode.isButtonDown(
            MouseButton.one()
        )

        right_down = self.mouseWatcherNode.isButtonDown(
            MouseButton.three()
        )

        if left_down or right_down:

            if self.last_mouse_x is not None:

                dx = mouse_x - self.last_mouse_x
                dy = mouse_y - self.last_mouse_y

                if left_down:

                    self.camera_heading -= dx * 180.0
                    self.camera_pitch -= dy * 120.0

                    self.camera_pitch = max(
                        -85.0,
                        min(self.camera_pitch, 85.0),
                    )

                if right_down:

                    heading = math.radians(
                        self.camera_heading
                    )

                    right_x = -math.sin(heading)
                    right_y = math.cos(heading)

                    pan_speed = self.camera_distance * 0.8

                    self.camera_target_offset[0] += (
                        right_x * dx * pan_speed
                    )

                    self.camera_target_offset[1] += (
                        right_y * dx * pan_speed
                    )

                    self.camera_target_offset[2] += (
                        dy * pan_speed
                    )

            self.last_mouse_x = mouse_x
            self.last_mouse_y = mouse_y

        else:

            self.last_mouse_x = None
            self.last_mouse_y = None

    # --------------------------------------------------------
    # Kamera mitfuehren oder festhalten
    # --------------------------------------------------------

    def toggle_camera_follow(self):
        self.camera_follow = not self.camera_follow
        self.camera_velocity[:] = 0.0

        if self.camera_follow:
            self.camera_position[:2] = (
                self.data.xpos[self.root_body_id][:2]
            )

    def move_camera(self, dt):
        if not self.camera_follow:
            return

        # Gleichmaessig mitgleiten: Das mittlere Tempo des Hundes
        # wird uebernommen, sein Huepfen und Rucken nicht. Die
        # Hoehe bleibt fest.
        error = (
            self.data.xpos[self.root_body_id][:2]
            - self.camera_position[:2]
        )

        self.camera_velocity += CAMERA_FOLLOW_SPEED ** 2 * error * dt
        self.camera_position[:2] += dt * (
            self.camera_velocity + 2.0 * CAMERA_FOLLOW_SPEED * error
        )

    # --------------------------------------------------------
    # Kamera aktualisieren
    # --------------------------------------------------------

    def update_camera(self):

        target = self.camera_position + self.camera_target_offset

        heading = math.radians(
            self.camera_heading
        )

        pitch = math.radians(
            self.camera_pitch
        )

        horizontal_distance = (
            self.camera_distance
            * math.cos(pitch)
        )

        camera_x = (
            target[0]
            + horizontal_distance * math.cos(heading)
        )

        camera_y = (
            target[1]
            + horizontal_distance * math.sin(heading)
        )

        camera_z = (
            target[2]
            + self.camera_distance * math.sin(pitch)
        )

        self.camera.setPos(
            camera_x,
            camera_y,
            camera_z,
        )

        self.camera.lookAt(
            float(target[0]),
            float(target[1]),
            float(target[2]),
        )
