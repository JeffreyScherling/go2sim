import math
import numpy as np
import mujoco

from .robot_model import *


class GaitMixin:

    # --------------------------------------------------------
    # Bewegungsart umschalten
    # --------------------------------------------------------

    def toggle_gait(self):
        if self.jump_active:
            return

        movement_modes = [
            "Schritt",
            "Trab",
            "Galopp",
            "Jump",
        ]

        current_index = movement_modes.index(self.gait_mode)
        next_index = (current_index + 1) % len(movement_modes)

        self.gait_mode = movement_modes[next_index]
        self.pending_motion = None

        # Ein laufender Galopp wird erst noch zu Ende gefuehrt.
        if not self.galloping:
            self.gait_phase = 0.0

        self.walk_time = 0.0
        self.heading_reference = None

        for key in self.keys:
            self.keys[key] = False

        self.gait_text.setText(
            f"BEWEGUNGSART: {self.gait_mode.upper()}  |  F2: WECHSELN"
        )

        print(f"Bewegungsart gewechselt: {self.gait_mode}")

    # --------------------------------------------------------
    # Fußposition in Weltkoordinaten
    # --------------------------------------------------------

    def foot_position(self, leg):
        body_id = self.foot_body_ids[leg]

        rotation = self.data.xmat[
            body_id
        ].reshape(3, 3)

        return (
            self.data.xpos[body_id]
            + rotation @ FOOT_OFFSET
        )

    # --------------------------------------------------------
    # Steifigkeit von Oberschenkel- und Kniegelenken setzen
    # --------------------------------------------------------

    def set_leg_stiffness(self, kp):
        for leg in FOOT_LEGS:
            for joint_type in ("thigh", "calf"):
                i = self.actuator_ids[
                    f"{leg}_{joint_type}_joint"
                ]

                if kp is None:
                    self.model.actuator_gainprm[i] = (
                        self.default_gain[i]
                    )

                    self.model.actuator_biasprm[i] = (
                        self.default_bias[i]
                    )

                else:
                    self.model.actuator_gainprm[i, 0] = kp
                    self.model.actuator_biasprm[i, 1] = -kp
                    self.model.actuator_biasprm[i, 2] = -kp / 20.0

    # --------------------------------------------------------
    # Ausgangslage der hinteren Hüftgelenke speichern
    # --------------------------------------------------------

    def capture_rear_hip_reference(self):
        for leg in ("RL", "RR"):
            joint_id = self.leg_joint_ids[leg][0]

            qpos_address = int(
                self.model.jnt_qposadr[joint_id]
            )

            self.rear_hip_reference[leg] = float(
                self.data.qpos[qpos_address]
            )

        total_force = self.total_foot_force

        if total_force > 1.0:
            rear_force = (
                self.foot_forces["RL"]
                + self.foot_forces["RR"]
            )

            self.rear_force_reference_ratio = (
                rear_force / total_force
            )

        else:
            self.rear_force_reference_ratio = 0.5

        self.rear_hip_reference_initialized = True

        print("\nHintere Hüftgelenke als Referenz gespeichert:")

        for leg in ("RL", "RR"):
            print(
                f"{leg}: "
                f"{math.degrees(self.rear_hip_reference[leg]):.2f} Grad"
            )

        print(
            "Hinterer Kraftanteil: "
            f"{self.rear_force_reference_ratio * 100:.1f} %"
        )

    # --------------------------------------------------------
    # Kraftabhängige Stabilisierung der hinteren Hüftgelenke
    # --------------------------------------------------------

    def calculate_rear_hip_corrections(self):
        corrections = {
            "RL": 0.0,
            "RR": 0.0,
        }

        if not self.rear_hip_reference_initialized:
            return corrections

        total_force = self.total_foot_force

        if total_force < 1.0:
            return corrections

        rear_force = (
            self.foot_forces["RL"]
            + self.foot_forces["RR"]
        )

        rear_force_ratio = rear_force / total_force

        force_increase = (
            rear_force_ratio
            - self.rear_force_reference_ratio
        )

        activation = (
            force_increase - REAR_HIP_FORCE_THRESHOLD
        ) / (
            REAR_HIP_FORCE_FULL
            - REAR_HIP_FORCE_THRESHOLD
        )

        activation = clamp(activation, 0.0, 1.0)

        if activation <= 0.0:
            return corrections

        for leg in ("RL", "RR"):
            joint_id = self.leg_joint_ids[leg][0]

            qpos_address = int(
                self.model.jnt_qposadr[joint_id]
            )

            current_angle = float(
                self.data.qpos[qpos_address]
            )

            reference_angle = self.rear_hip_reference[leg]

            angle_error = (
                reference_angle - current_angle
            )

            correction = (
                REAR_HIP_POSITION_KP * angle_error
            )

            correction = clamp(
                correction,
                -REAR_HIP_MAX_CORRECTION,
                REAR_HIP_MAX_CORRECTION,
            )

            corrections[leg] = activation * correction

        return corrections

    # --------------------------------------------------------
    # Rumpf-Ausrichtung in der Bodenebene
    # --------------------------------------------------------

    def get_trunk_yaw_rotation(self):
        rotation = self.data.xmat[
            self.trunk_body_id
        ].reshape(3, 3)

        heading = math.atan2(
            rotation[1, 0],
            rotation[0, 0],
        )

        c = math.cos(heading)
        s = math.sin(heading)

        return np.array(
            [
                [c, -s],
                [s, c],
            ],
            dtype=float,
        )

    # --------------------------------------------------------
    # Ausgangsposition der Füße speichern
    # --------------------------------------------------------

    def capture_foot_reference(self):
        trunk_position = self.data.xpos[
            self.trunk_body_id
        ].copy()

        trunk_rotation = self.data.xmat[
            self.trunk_body_id
        ].reshape(3, 3).copy()

        for leg in FOOT_LEGS:
            foot_position = self.foot_position(leg)

            local_position = (
                trunk_rotation.T
                @ (foot_position - trunk_position)
            )

            self.foot_reference_x[leg] = float(
                local_position[0]
            )

        print("\nFuß-Längspositionen gespeichert:")

        for leg, position in self.foot_reference_x.items():
            print(f"{leg}: X={position:.3f} m")

        print(
            f"Seitlicher Sollabstand: {FOOT_SIDE_Y:.3f} m"
        )

    # --------------------------------------------------------
    # Symmetrische Sollpositionen der vier Füße berechnen
    # --------------------------------------------------------

    def calculate_foot_targets(self):
        targets = {}

        for leg in FOOT_LEGS:
            left = leg in ("FL", "RL")

            x = self.foot_reference_x[leg]

            y = (
                FOOT_SIDE_Y
                if left
                else -FOOT_SIDE_Y
            )

            targets[leg] = np.array(
                [x, y],
                dtype=float,
            ) - self.support_shift

        return targets

    # --------------------------------------------------------
    # Fußpositionen über inverse Kinematik korrigieren
    # --------------------------------------------------------

    def calculate_foot_position_corrections(self):
        corrections = {}

        if not self.foot_reference_x:
            return corrections

        trunk_position = self.data.xpos[
            self.trunk_body_id
        ]

        yaw_rotation = self.get_trunk_yaw_rotation()
        target_positions = self.calculate_foot_targets()

        walking = (
            self.keys["forward"]
            or self.keys["backward"]
            or self.keys["left"]
            or self.keys["right"]
        )

        gain = (
            FOOT_POSITION_GAIN_WALK
            if walking
            else FOOT_POSITION_GAIN
        )

        for leg, body_id in self.foot_body_ids.items():
            target_local_xy = target_positions[leg]

            target_world_xy = (
                trunk_position[:2]
                + yaw_rotation @ target_local_xy
            )

            foot_world = self.foot_position(leg)
            actual_world_xy = foot_world[:2]

            position_error = (
                target_world_xy - actual_world_xy
            )

            jacobian_position = np.zeros(
                (3, self.model.nv)
            )

            jacobian_rotation = np.zeros(
                (3, self.model.nv)
            )

            mujoco.mj_jac(
                self.model,
                self.data,
                jacobian_position,
                jacobian_rotation,
                foot_world,
                body_id,
            )

            if walking:
                axis = yaw_rotation[:, 0]

                position_error -= (
                    axis * (position_error @ axis)
                )

            dof_addresses = self.leg_dof_addresses[leg]

            jacobian_xy = jacobian_position[
                :2,
                dof_addresses,
            ]

            damping_matrix = (
                jacobian_xy @ jacobian_xy.T
                + FOOT_POSITION_DAMPING ** 2 * np.eye(2)
            )

            try:
                delta_angles = (
                    jacobian_xy.T
                    @ np.linalg.solve(
                        damping_matrix,
                        position_error,
                    )
                )

            except np.linalg.LinAlgError:
                delta_angles = np.zeros(3)

            delta_angles *= gain

            delta_angles = np.clip(
                delta_angles,
                -MAX_FOOT_JOINT_CORRECTION,
                MAX_FOOT_JOINT_CORRECTION,
            )

            for joint_type, delta in zip(
                ("hip", "thigh", "calf"),
                delta_angles,
            ):
                joint_name = f"{leg}_{joint_type}_joint"

                corrections[joint_name] = float(delta)

        return corrections

    # --------------------------------------------------------
    # Gelenk-Sollwinkel auf Gelenkgrenzen begrenzen
    # --------------------------------------------------------

    def limit_joint_target(self, joint_name, target):
        joint_id = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_JOINT,
            joint_name,
        )

        if joint_id < 0:
            return target

        if self.model.jnt_limited[joint_id]:
            lower = float(
                self.model.jnt_range[joint_id, 0]
            )

            upper = float(
                self.model.jnt_range[joint_id, 1]
            )

            target = clamp(
                target,
                lower,
                upper,
            )

        return target

    # --------------------------------------------------------
    # Sollwinkel auf die Aktuatoren übertragen
    # --------------------------------------------------------

    def apply_joint_targets(
        self,
        base_targets,
        foot_corrections,
        rear_hip_corrections,
    ):
        roll_correction = self.balance_roll_correction
        pitch_correction = self.balance_pitch_correction

        if self.galloping:
            pitch_correction *= GALLOP_PITCH_GAIN
            roll_correction *= GALLOP_ROLL_GAIN

        height_correction = self.balance_height_correction

        for leg in FOOT_LEGS:
            left_side = leg in ("FL", "RL")
            front_side = leg in ("FL", "FR")

            side_sign = 1.0 if left_side else -1.0
            front_sign = 1.0 if front_side else -1.0

            extension = (
                height_correction
                - front_sign * pitch_correction
                + side_sign * roll_correction
            )

            corrections = {
                "hip": 0.0,
                "thigh": -extension,
                "calf": 2.0 * extension,
            }

            for joint_type, correction in corrections.items():
                joint_name = f"{leg}_{joint_type}_joint"

                target = (
                    base_targets[joint_name]
                    + correction
                    + foot_corrections.get(
                        joint_name,
                        0.0,
                    )
                )

                if (
                    leg in ("RL", "RR")
                    and joint_type == "hip"
                ):
                    target += rear_hip_corrections[leg]

                target = self.limit_joint_target(
                    joint_name,
                    target,
                )

                actuator_id = self.actuator_ids[joint_name]
                self.data.ctrl[actuator_id] = target

    # --------------------------------------------------------
    # Vor und nach dem Galopp kurz stehen bleiben
    # --------------------------------------------------------

    def _pause_around_gallop(self, forward, turn, dt):
        # Der Bound laeuft nur geradeaus vorwaerts stabil,
        # Rueckwaerts und Drehen uebernimmt der Trab.
        wanted = (
            self.gait_mode == "Galopp"
            and forward > 0.01
            and abs(turn) < 0.01
            and self.pending_motion is None
        )
        roll, pitch, _ = self.get_body_state()
        rested = (
            self.stand_time >= GALLOP_PAUSE_DURATION
            and max(abs(roll), abs(pitch)) < GALLOP_PAUSE_TILT
            and (not wanted or self.centered_time >= GALLOP_CENTER_DURATION)
        )

        if self.galloping and not wanted:
            since_stop_phase = (
                self.gait_phase / (2.0 * math.pi) - GALLOP_STOP_PHASE
            ) % 1.0

            # Den Sprung zu Ende fuehren, egal welche Taste gilt.
            if since_stop_phase > 2.0 * dt / GALLOP_CYCLE:
                return 1.0, 0.0

            self.galloping = False
            self.gallop_braking = True
            rested = False

        elif wanted and not self.galloping and rested:
            self.galloping = True
            self.gait_phase = 0.0

        if self.gallop_braking and rested:
            self.gallop_braking = False

            if self.pending_motion:
                motion, self.pending_motion = self.pending_motion, None
                motion()

        if self.gallop_braking or (wanted and not self.galloping):
            forward = turn = 0.0

        if abs(forward) > 0.01 or abs(turn) > 0.01:
            self.stand_time = 0.0
        else:
            self.stand_time += dt

        return forward, turn

    # --------------------------------------------------------
    # Rumpf verschieben, bis alle Pfoten gleich viel tragen
    # --------------------------------------------------------

    def update_support_shift(self, dt, gain, release):
        forces = np.array([self.foot_forces[leg] for leg in FOOT_LEGS])
        self.mean_foot_forces += (
            dt / SUPPORT_FILTER * (forces - self.mean_foot_forces)
        )

        if release:
            step = SUPPORT_RELEASE * dt
            self.support_shift -= np.clip(self.support_shift, -step, step)
            self.centered_time += dt
            if self.support_shift.any():
                self.centered_time = 0.0
            return

        self.centered_time = 0.0
        total = self.mean_foot_forces.sum()
        if not self.balance_initialized or total < 50.0:
            return

        front_left, front_right, rear_left, rear_right = self.mean_foot_forces
        error = np.array([
            rear_left + rear_right - front_left - front_right,
            front_right + rear_right - front_left - rear_left,
        ]) / total
        # Beim Laufen schwankt der Rumpf seitlich, das regelt der Gang.
        if gain == SUPPORT_GAIN_WALK:
            error[1] = 0.0
        self.support_shift = np.clip(
            self.support_shift + gain * error * dt,
            -SUPPORT_MAX_SHIFT,
            SUPPORT_MAX_SHIFT,
        )

    # --------------------------------------------------------
    # WASD-Laufsteuerung und Balance-Regelung
    # --------------------------------------------------------

    def update_control(self, dt):

        if self.jump_active:
            self.update_jump(dt)
            return

        if self.lie_active:
            self.update_lie(dt)
            return

        if self.stand_up_active:
            self.update_stand_up(dt)

            t = min(
                self.stand_up_progress / STAND_UP_DURATION,
                1.0,
            )

            balance_blend = clamp(
                (t - 0.65) / 0.35,
                0.0,
                1.0,
            )

            balance_blend = (
                balance_blend * balance_blend
                * (3.0 - 2.0 * balance_blend)
            )

            roll_correction = clamp(
                self.balance_roll_correction * balance_blend,
                -0.05,
                0.05,
            )

            pitch_correction = clamp(
                self.balance_pitch_correction * balance_blend,
                -0.05,
                0.05,
            )

            height_correction = clamp(
                self.balance_height_correction * balance_blend,
                -0.05,
                0.05,
            )

            for leg in FOOT_LEGS:
                left_side = leg in ("FL", "RL")
                front_side = leg in ("FL", "FR")

                side_sign = 1.0 if left_side else -1.0
                front_sign = 1.0 if front_side else -1.0

                extension = (
                    height_correction
                    - front_sign * pitch_correction
                    + side_sign * roll_correction
                )

                corrections = {
                    "hip": 0.0,
                    "thigh": -extension,
                    "calf": 2.0 * extension,
                }

                for joint_type, correction in corrections.items():
                    joint_name = f"{leg}_{joint_type}_joint"
                    actuator_id = self.actuator_ids[joint_name]

                    target = (
                        self.data.ctrl[actuator_id]
                        + correction
                    )

                    target = self.limit_joint_target(
                        joint_name,
                        target,
                    )

                    self.data.ctrl[actuator_id] = target

            return

        if self.lie_finished:
            return

        forward = (
            float(self.keys["forward"])
            - float(self.keys["backward"])
        )

        turn = (
            float(self.keys["right"])
            - float(self.keys["left"])
        )

        forward, turn = self._pause_around_gallop(forward, turn, dt)

        # Nach dem Bremsen kann eine wartende Bewegung begonnen haben.
        if self.jump_active or self.lie_active:
            return

        # Der Galopp ist ohne Verschiebung abgestimmt, und beim Drehen
        # im Schritt kann der Hund durch sie stuerzen.
        self.update_support_shift(
            dt,
            SUPPORT_GAIN_WALK if forward or turn else SUPPORT_GAIN,
            release=self.galloping
            or self.gallop_braking
            or (self.gait_mode == "Schritt" and turn != 0.0)
            or (
                self.gait_mode == "Galopp"
                and self.keys["forward"]
                and not (self.keys["left"] or self.keys["right"])
            ),
        )

        # ----------------------------------------------------
        # Standard-Sollwerte für alle zwölf Gelenke
        # ----------------------------------------------------

        base_targets = {}

        for leg in FOOT_LEGS:
            pose = (
                FRONT_STAND_POSE
                if leg in ("FL", "FR")
                else REAR_STAND_POSE
            )

            for joint_type, angle in pose.items():
                base_targets[
                    f"{leg}_{joint_type}_joint"
                ] = angle

        moving = abs(forward) > 0.01 or abs(turn) > 0.01
        straight = abs(forward) > 0.01 and abs(turn) < 0.01
        gait = "Galopp" if self.galloping else self.gait_mode
        step_walking = moving and gait == "Schritt"

        if step_walking:
            self.set_leg_stiffness(WALK_KP)
        elif self.galloping:
            self.set_leg_stiffness(GALLOP_KP)
        else:
            self.set_leg_stiffness(None)

        heading = math.atan2(
            self.data.xmat[self.trunk_body_id][3],
            self.data.xmat[self.trunk_body_id][0],
        )

        if not moving:
            self.walk_time = 0.0
            self.gait_blend = 0.0

        if not straight:
            self.heading_reference = None

        else:
            if self.heading_reference is None:
                self.heading_reference = heading

            error = heading - self.heading_reference

            error = math.atan2(
                math.sin(error),
                math.cos(error),
            )

            turn = clamp(
                (WALK_HEADING_KP if step_walking else HEADING_KP)
                * error,
                -0.4,
                0.4,
            )

        # ----------------------------------------------------
        # Schrittgang
        # ----------------------------------------------------

        if step_walking:
            self.walk_time += dt

            # Rueckwaerts sind vorn und hinten vertauscht, sonst haelt
            # der Hund den Kurs nicht.
            if forward < 0.0:
                order, middle = WALK_ORDER_BACKWARD, WALK_X0_BACKWARD
                forward *= WALK_STRIDE_BACKWARD
            else:
                order, middle = WALK_ORDER, WALK_X0

            cycle = (
                self.walk_time / WALK_CYCLE
            ) % 1.0

            for leg in FOOT_LEGS:
                left = leg in ("FL", "RL")

                u = (
                    cycle - order[leg]
                ) % 1.0

                if u < WALK_SWING:
                    p = u / WALK_SWING

                    x = -math.cos(math.pi * p)
                    z = math.sin(math.pi * p)

                else:
                    p = (
                        u - WALK_SWING
                    ) / (1.0 - WALK_SWING)

                    x = 1.0 - 2.0 * p
                    z = 0.0

                stride = clamp(
                    forward
                    + WALK_TURN_FACTOR * (turn if left else -turn),
                    -1.4,
                    1.4,
                )

                angle = (
                    2.0 * math.pi
                    * (cycle + WALK_SWAY_LEAD)
                )

                body_x = (
                    WALK_SWAY_X
                    * math.sin(2.0 * angle)
                )

                body_y = (
                    -WALK_SWAY_Y
                    * math.sin(angle)
                )

                thigh, calf = leg_ik(
                    middle
                    + WALK_STEP_X * stride * x
                    - body_x,
                    -GAIT_HEIGHT + WALK_STEP_Z * z,
                )

                self.hip_loads[leg] += min(1.0, dt / WALK_HIP_FILTER) * (
                    self.foot_forces[leg] - self.hip_loads[leg]
                )
                outward = 1.0 if left else -1.0

                base_targets[f"{leg}_hip_joint"] = (
                    -body_y / GAIT_HEIGHT
                    + outward * WALK_WIDTH
                    - outward * WALK_HIP_SUPPORT * self.hip_loads[leg]
                )

                base_targets[f"{leg}_thigh_joint"] = thigh
                base_targets[f"{leg}_calf_joint"] = calf

        # ----------------------------------------------------
        # Grundstellung
        # ----------------------------------------------------

        elif abs(forward) < 0.01 and abs(turn) < 0.01:
            for leg in FOOT_LEGS:
                pose = (
                    FRONT_STAND_POSE
                    if leg in ("FL", "FR")
                    else REAR_STAND_POSE
                )

                for joint_type, angle in pose.items():
                    base_targets[
                        f"{leg}_{joint_type}_joint"
                    ] = angle

        # ----------------------------------------------------
        # Trab
        # ----------------------------------------------------

        elif gait == "Trab" or (
            gait == "Galopp"
            and not self.galloping
        ):
            self.gait_phase += GAIT_SPEED * dt

            stride_left = clamp(
                forward + GAIT_TURN_FACTOR * turn,
                -1.0,
                1.0,
            )

            stride_right = clamp(
                forward - GAIT_TURN_FACTOR * turn,
                -1.0,
                1.0,
            )

            for leg in FOOT_LEGS:
                stride = (
                    stride_left
                    if leg in ("FL", "RL")
                    else stride_right
                )

                phase = self.gait_phase + (
                    math.pi
                    if leg in ("FR", "RL")
                    else 0.0
                )

                direction = (
                    1.0 if stride >= 0 else -1.0
                )

                swing = max(
                    0.0,
                    math.cos(
                        phase + GAIT_DELTA * direction
                    ),
                )

                pose = (
                    FRONT_STAND_POSE
                    if leg in ("FL", "FR")
                    else REAR_STAND_POSE
                )

                thigh, calf = leg_ik(
                    GAIT_X0
                    + GAIT_STEP_X
                    * stride
                    * math.sin(phase),

                    -GAIT_HEIGHT
                    + GAIT_STEP_Z * swing,
                )

                base_targets[f"{leg}_hip_joint"] = pose["hip"]
                base_targets[f"{leg}_thigh_joint"] = thigh
                base_targets[f"{leg}_calf_joint"] = calf

        # ----------------------------------------------------
        # Galopp
        # ----------------------------------------------------

        elif self.galloping:
            self.gait_phase += 2.0 * math.pi * dt / GALLOP_CYCLE

            stride_left = clamp(
                forward + GAIT_TURN_FACTOR * turn,
                -1.0,
                1.0,
            )

            stride_right = clamp(
                forward - GAIT_TURN_FACTOR * turn,
                -1.0,
                1.0,
            )

            cycle = (
                self.gait_phase / (2.0 * math.pi)
            ) % 1.0

            # Pfoten dorthin setzen, wohin der Rumpf seitlich driftet
            drift = float(
                self.get_trunk_yaw_rotation()[:, 1] @ self.data.qvel[:2]
            )
            side_step = clamp(
                GALLOP_SIDE_GAIN * drift
                - GALLOP_ROLL_DAMPING * float(self.data.qvel[3]),
                -0.35,
                0.35,
            )

            for leg in FOOT_LEGS:
                left = leg in ("FL", "RL")

                stride = (
                    stride_left if left else stride_right
                )

                front = leg in ("FL", "FR")

                x, z = gallop_foot(
                    (cycle - (GALLOP_FRONT_OFFSET if front else 0.0)) % 1.0,
                    GALLOP_LEGS["front" if front else "rear"],
                )

                thigh, calf = leg_ik(stride * x, z)

                pose = (
                    FRONT_STAND_POSE
                    if leg in ("FL", "FR")
                    else REAR_STAND_POSE
                )

                base_targets[f"{leg}_hip_joint"] = (
                    pose["hip"]
                    + side_step
                    + (GALLOP_WIDTH if left else -GALLOP_WIDTH)
                )
                base_targets[f"{leg}_thigh_joint"] = thigh
                base_targets[f"{leg}_calf_joint"] = calf

        # ----------------------------------------------------
        # Weicher Uebergang vom Stand in den Gang
        # ----------------------------------------------------

        if moving:
            duration = (
                GALLOP_BLEND_DURATION
                if self.galloping
                else GAIT_BLEND_DURATION
            )
            self.gait_blend = min(1.0, self.gait_blend + dt / duration)

            for leg in FOOT_LEGS:
                pose = (
                    FRONT_STAND_POSE
                    if leg in ("FL", "FR")
                    else REAR_STAND_POSE
                )

                for joint_type, angle in pose.items():
                    name = f"{leg}_{joint_type}_joint"
                    base_targets[name] = angle + self.gait_blend * (
                        base_targets[name] - angle
                    )

        # ----------------------------------------------------
        # Pfoten gegenueber dem Rumpf verschieben
        # ----------------------------------------------------

        if self.support_shift.any():
            for leg in FOOT_LEGS:
                x, z = leg_fk(
                    base_targets[f"{leg}_thigh_joint"],
                    base_targets[f"{leg}_calf_joint"],
                )
                thigh, calf = leg_ik(x - self.support_shift[0], z)
                base_targets[f"{leg}_thigh_joint"] = thigh
                base_targets[f"{leg}_calf_joint"] = calf
                base_targets[f"{leg}_hip_joint"] -= (
                    self.support_shift[1] / GAIT_HEIGHT
                )

        # ----------------------------------------------------
        # Fuß- und Hüftkorrekturen
        # ----------------------------------------------------

        foot_corrections = (
            self.calculate_foot_position_corrections()
        )

        rear_hip_corrections = (
            self.calculate_rear_hip_corrections()
        )

        if step_walking:
            foot_corrections = {}

            rear_hip_corrections = {
                "RL": 0.0,
                "RR": 0.0,
            }

        self.apply_joint_targets(
            base_targets,
            foot_corrections,
            rear_hip_corrections,
        )
