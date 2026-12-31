"""Tests for the simulation. No window is opened."""

import json
import math
import sys

import mujoco
import numpy as np
import pytest
from panda3d.core import loadPrcFileData

from go2sim import controller, design, generate_jump, renderer, robot_model

loadPrcFileData("", "window-type none\naudio-library-name null")

needs_model = pytest.mark.skipif(
    not robot_model.GO2_DIR.is_dir(),
    reason="go2_description/ is not downloaded, see README.md",
)

STAND_HEIGHT = 0.295
SIDE_PUSH = 50.0  # N, for 0.1 s
SKY_DIR = design.SETS_DIR.parent / "sky"


class Driver:
    """Runs the simulation and records what the robot does."""

    def __init__(self, sim):
        self.sim = sim

    @property
    def height(self):
        return self.sim.get_body_state()[2] - robot_model.FLOOR_Z

    @property
    def target_height(self):
        return self.sim.target_height - robot_model.FLOOR_Z

    @property
    def yaw(self):
        matrix = self.sim.data.xmat[self.sim.trunk_body_id]
        return math.atan2(matrix[3], matrix[0])

    def mode(self, name):
        while self.sim.gait_mode != name:
            self.sim.toggle_gait()

    def run(self, seconds):
        """Returns forward distance, turn angle, max. tilt, min. height and air time."""
        sim = self.sim
        dt = sim.model.opt.timestep
        start = sim.data.qpos[:2].copy()
        axis = np.array([math.cos(self.yaw), math.sin(self.yaw)])
        yaw, tilt, height, air = [self.yaw], 0.0, self.height, 0.0

        for _ in range(round(seconds / dt)):
            sim.simulation_step(dt)
            roll, pitch, _ = sim.get_body_state()
            tilt = max(tilt, abs(roll), abs(pitch))
            height = min(height, self.height)
            yaw.append(self.yaw)
            if not any(sim.foot_contact_counts.values()):
                air += dt

        return {
            "forward": float((sim.data.qpos[:2] - start) @ axis),
            "turn": math.degrees(np.unwrap(yaw)[-1] - yaw[0]),
            "tilt": math.degrees(tilt),
            "height": height,
            "air": air,
        }


@pytest.fixture
def fresh(tmp_path, monkeypatch):
    """Simulation right after the start. The MJCF goes to a temporary directory."""
    for module in (robot_model, controller):
        monkeypatch.setattr(module, "MJCF_FILE", tmp_path / "go2_mjcf.xml")

    sim = controller.Go2Simulation()
    yield Driver(sim)
    sim.destroy()


@pytest.fixture
def standing(fresh):
    fresh.run(3)
    return fresh


def planned_distance():
    data = json.loads(robot_model.JUMP_FILE.read_text())
    return data["stage_data"][-1]["position"][0]


# --- Movements ---------------------------------------------------


@needs_model
def test_stands_still(standing):
    result = standing.run(3)

    assert abs(result["forward"]) < 0.02
    assert result["tilt"] < 2
    assert standing.height == pytest.approx(STAND_HEIGHT, abs=0.01)


@needs_model
@pytest.mark.parametrize("gait", ["Schritt", "Trab", "Galopp"])
@pytest.mark.parametrize("key, sign", [("forward", 1), ("backward", -1)])
def test_gait_moves_straight(standing, gait, key, sign):
    standing.mode(gait)
    standing.sim.set_key(key, True)
    result = standing.run(5)

    assert sign * result["forward"] > 0.8
    assert abs(result["turn"]) < 10
    gallop = gait == "Galopp" and key == "forward"  # crouches before each jump
    assert result["tilt"] < (20 if gallop else 10)
    assert result["height"] > (0.18 if gallop else 0.25)


@needs_model
@pytest.mark.parametrize("gait", ["Schritt", "Trab", "Galopp"])
@pytest.mark.parametrize("key, sign", [("left", 1), ("right", -1)])
def test_gait_turns(standing, gait, key, sign):
    standing.mode(gait)
    standing.sim.set_key(key, True)
    result = standing.run(3)

    assert sign * result["turn"] > 30
    assert result["tilt"] < 15
    assert result["height"] > 0.25


@needs_model
def test_paws_grip_the_ground(standing):
    """The soft contacts of MuJoCo let the paws creep; keep that small."""
    sim = standing.sim
    standing.mode("Trab")
    sim.set_key("forward", True)
    standing.run(1)

    dt = sim.model.opt.timestep
    jacobian = np.zeros((3, sim.model.nv))
    slip = 0.0
    for _ in range(round(3 / dt)):
        sim.simulation_step(dt)
        for contact in sim.data.contact:
            body = sim.model.geom_bodyid[contact.geom].max()
            mujoco.mj_jac(sim.model, sim.data, jacobian, None, contact.pos, body)
            slip += np.linalg.norm((jacobian @ sim.data.qvel)[:2]) * dt

    assert slip / 4 / 3 < 0.06  # m/s per paw


@needs_model
@pytest.mark.parametrize("gait, key", [
    ("Schritt", None), ("Schritt", "forward"), ("Trab", "forward"),
    ("Trab", "backward"),
])
def test_all_paws_carry_the_same_load(standing, gait, key):
    """On average over the steps; standing if there is no key."""
    sim = standing.sim
    standing.mode(gait)
    if key:
        sim.set_key(key, True)
    standing.run(12)  # the control adapts slowly

    forces = []
    for _ in range(2000):
        sim.simulation_step(0.002)
        forces.append(list(sim.foot_forces.values()))

    share = np.mean(forces, axis=0) / (robot_model.ROBOT_MASS * 9.81)
    assert share == pytest.approx([0.25] * 4, abs=0.025 if key else 0.01)


@needs_model
@pytest.mark.parametrize("key", ["forward", "backward"])
def test_walk_presses_down_and_survives_a_push(standing, key):
    """The paws should press down instead of outward."""
    sim = standing.sim
    sim.set_key(key, True)
    standing.run(4)

    sideways = down = 0.0
    for _ in range(2000):
        sim.simulation_step(0.002)
        rotation = sim.get_trunk_yaw_rotation()
        for force in sim.foot_force_vectors.values():
            sideways += abs(float(rotation[:, 1] @ force[:2]))
            down += force[2]
    assert sideways / down < 0.2

    sim.data.xfrc_applied[sim.trunk_body_id, 1] = SIDE_PUSH
    standing.run(0.1)
    sim.data.xfrc_applied[:] = 0.0
    assert standing.run(4)["tilt"] < 20

    sim.start_lie()  # stops first
    assert not sim.lie_active
    assert standing.run(4)["tilt"] < 20
    assert sim.lie_finished


@needs_model
def test_gallop_is_fast_and_survives_a_push(standing):
    sim = standing.sim
    standing.mode("Galopp")
    sim.set_key("forward", True)
    before = standing.run(10)

    sim.data.xfrc_applied[sim.trunk_body_id, 1] = SIDE_PUSH
    standing.run(0.1)
    sim.data.xfrc_applied[:] = 0.0
    after = standing.run(10)

    for result in (before, after):
        assert result["forward"] / 10 > 0.6
        assert result["tilt"] < 25
        assert result["height"] > 0.18


@needs_model
def test_gallop_is_a_sequence_of_jumps(standing):
    """Front paws land first, rear paws follow and push off alone, then flight."""
    sim = standing.sim
    standing.mode("Galopp")
    sim.set_key("forward", True)
    standing.run(2)

    contacts = []
    for _ in range(1500):
        sim.simulation_step(0.002)
        counts = sim.foot_contact_counts
        contacts.append(
            (counts["FL"] + counts["FR"] > 0, counts["RL"] + counts["RR"] > 0)
        )

    share = {state: contacts.count(state) / len(contacts) for state in set(contacts)}
    assert share[False, False] > 0.4
    assert share[True, False] > 0.04
    assert share[False, True] > 0.2
    assert share[True, True] < 0.2

    # Ignore contact changes shorter than 10 ms.
    phases = []
    for i in range(5, len(contacts)):
        if len(set(contacts[i - 5 : i])) == 1 and contacts[i - 1] not in phases[-1:]:
            phases.append(contacts[i - 1])
    landings = [
        after
        for before, flight, after in zip(phases, phases[1:], phases[2:])
        if before == (False, True) and flight == (False, False)
    ]
    assert len(landings) >= 4
    assert (False, True) not in landings
    assert landings.count((True, False)) >= len(landings) - 1


@needs_model
def test_gallop_bends_and_stretches_the_legs(standing):
    sim = standing.sim
    standing.mode("Galopp")
    sim.set_key("forward", True)
    standing.run(2)

    lengths = {"FL": [], "RL": []}
    for _ in range(1000):
        sim.simulation_step(0.002)
        for leg, values in lengths.items():
            hip = sim.data.xpos[sim.joint_force_body_ids[leg]["thigh"]]
            values.append(np.linalg.norm(sim.foot_position(leg) - hip))

    assert max(lengths["FL"]) > 0.36  # the knee allows 0.389 m
    assert max(lengths["RL"]) > 0.33
    for values in lengths.values():
        assert max(values) - min(values) > 0.15


@needs_model
@pytest.mark.parametrize("motion", ["turn", "jump", "lie"])
def test_changes_from_gallop_to_another_motion(standing, motion):
    """The robot must stop first; a direct change can make it fall."""
    sim = standing.sim
    standing.mode("Galopp")
    sim.set_key("forward", True)
    standing.run(1.5)
    while not 0.5 < (sim.gait_phase / (2 * math.pi)) % 1 < 0.55:
        standing.run(0.002)  # in the air: the most difficult moment
    assert sim.galloping

    if motion == "turn":
        sim.set_key("left", True)
    elif motion == "jump":
        standing.mode("Jump")
        sim.set_key("forward", True)
    else:
        sim.start_lie()

    result = standing.run(0.5)
    assert not (sim.galloping or sim.jump_active or sim.lie_active)

    if motion == "turn":
        assert standing.run(2)["turn"] > 20
        sim.set_key("left", False)
        result = standing.run(3)
        assert sim.galloping
    elif motion == "jump":
        standing.run(0.6)
        assert sim.jump_active
        gains = sim.model.actuator_gainprm[list(sim.actuator_ids.values()), 0]
        assert (gains == robot_model.JUMP_KP).all()
        result = standing.run(4)
        assert result["air"] > 0.15
    else:
        result = standing.run(3)
        assert sim.lie_finished

    assert result["tilt"] < 25


@needs_model
@pytest.mark.parametrize("gait", ["Schritt", "Trab", "Galopp"])
def test_no_external_force(standing, gait):
    sim = standing.sim
    standing.mode(gait)
    sim.set_key("forward", True)

    for _ in range(10):
        standing.run(0.1)
        assert not sim.data.xfrc_applied.any()
        assert not sim.data.qfrc_applied.any()


@needs_model
def test_lies_down_and_stands_up(standing):
    sim = standing.sim
    sim.start_lie()
    standing.run(2)
    assert sim.lie_finished
    assert standing.height < 0.15

    sim.set_key("forward", True)
    assert not sim.keys["forward"]

    sim.start_stand_up()
    standing.run(4)
    assert not sim.lie_finished
    assert standing.height == pytest.approx(STAND_HEIGHT, abs=0.01)


# --- Jump --------------------------------------------------------


@needs_model
def test_jumps_the_planned_distance(standing):
    sim = standing.sim
    standing.mode("Jump")

    for _ in range(2):
        sim.set_key("forward", True)
        assert sim.jump_active
        result = standing.run(4)

        assert not sim.jump_active
        assert result["forward"] == pytest.approx(
            planned_distance(), rel=0.25, abs=0.06
        )
        assert result["air"] > 0.15
        assert result["tilt"] < 15
        assert standing.height == pytest.approx(STAND_HEIGHT, abs=0.01)

    np.testing.assert_array_equal(sim.model.actuator_gainprm, sim.default_gain)
    np.testing.assert_array_equal(sim.model.actuator_biasprm, sim.default_bias)


@needs_model
def test_early_jump_keeps_target_height(fresh):
    fresh.run(0.3)
    assert not fresh.sim.balance_initialized

    fresh.mode("Jump")
    fresh.sim.set_key("forward", True)
    fresh.run(5)

    assert fresh.sim.balance_initialized
    assert fresh.target_height == pytest.approx(STAND_HEIGHT, abs=0.01)


@needs_model
@pytest.mark.parametrize("violation, warns", [(0.0, False), (0.5, True)])
def test_warns_about_inaccurate_trajectory(
    fresh, tmp_path, monkeypatch, capsys, violation, warns
):
    data = json.loads(robot_model.JUMP_FILE.read_text())
    stages = data["convergence"]["iteration_data"][-1]["stage_constraint_violations"]
    stages[10] = max(stages[10], violation)
    path = tmp_path / "jump.json"
    path.write_text(json.dumps(data))
    monkeypatch.setattr(controller, "JUMP_FILE", path)
    capsys.readouterr()

    fresh.sim._load_jump_trajectory()

    assert ("WARNUNG" in capsys.readouterr().out) == warns


def test_generates_jump_trajectory(tmp_path, monkeypatch):
    path = tmp_path / "jump.json"
    monkeypatch.setattr(
        sys, "argv", ["go2jump", "--distance", "0.2", "-o", str(path)]
    )

    generate_jump.main()

    data = json.loads(path.read_text())
    last = data["convergence"]["iteration_data"][-1]
    assert data["stage_data"][-1]["position"][0] == pytest.approx(0.2, abs=0.01)
    assert max(last["stage_constraint_violations"]) < 0.01


# --- Helpers -----------------------------------------------------


@needs_model
def test_f2_cycles_through_the_modes(fresh):
    modes = []
    for _ in range(4):
        modes.append(fresh.sim.gait_mode)
        fresh.sim.toggle_gait()

    assert modes == ["Schritt", "Trab", "Galopp", "Jump"]
    assert fresh.sim.gait_mode == "Schritt"


@pytest.mark.parametrize("x, z", [(0.0, -0.3), (0.1, -0.25), (-0.1, -0.35)])
def test_leg_ik_reaches_the_target(x, z):
    thigh, calf = robot_model.leg_ik(x, z)
    length = robot_model.LEG_LENGTH

    assert -length * (math.sin(thigh) + math.sin(thigh + calf)) == pytest.approx(x)
    assert -length * (math.cos(thigh) + math.cos(thigh + calf)) == pytest.approx(z)


def test_missing_mesh_is_reported():
    with pytest.raises(FileNotFoundError, match="none.stl"):
        robot_model.resolve_mesh("package://go2_description/meshes/none.stl")


@needs_model
def test_camera_glides_along(standing):
    """The camera keeps up with the gallop, but does not hop with it."""
    sim = standing.sim
    standing.mode("Galopp")
    sim.set_key("forward", True)
    camera, robot = [], []

    for _ in range(500):
        standing.run(0.02)
        sim.move_camera(0.02)
        camera.append(sim.camera_position.copy())
        robot.append(sim.data.xpos[sim.root_body_id].copy())

    camera, robot = np.array(camera[250:]), np.array(robot[250:])
    assert np.abs(camera - robot)[:, 0].max() < 0.2
    assert np.ptp(robot[:, 2]) > 0.1
    assert np.ptp(camera[:, 2]) == 0
    assert np.diff(camera[:, 0]).std() < 0.5 * np.diff(robot[:, 0]).std()

    sim.toggle_camera_follow()
    standing.run(0.5)
    sim.move_camera(0.02)
    assert (sim.camera_position == camera[-1]).all()


@needs_model
def test_paw_prints_light_up_and_fade(standing):
    sim = standing.sim
    sim.update_paw_prints(0.01)
    lit = sim.paw_prints[sim.paw_prints[:, 2] == 0.0]
    feet = [sim.data.geom_xpos[i][:2] for i in sim.foot_geom_ids.values()]
    assert sorted(map(tuple, lit[:, :2])) == sorted(map(tuple, feet))

    sim.foot_forces = dict.fromkeys(sim.foot_forces, 0.0)
    sim.update_paw_prints(10.0)
    assert (sim.paw_prints[:, 2] == 1.0).all()


@needs_model
def test_force_arrows_show_the_ground_force(standing):
    sim = standing.sim
    sim.update_force_arrows(1.0)
    total = sum(sim.force_arrow_vectors.values())
    weight = robot_model.ROBOT_MASS * 9.81
    assert total == pytest.approx([0, 0, weight], abs=0.05 * weight)

    for leg, arrow in sim.force_arrows.items():
        force = sim.foot_force_vectors[leg]
        assert not arrow.isHidden()
        low, high = arrow.getTightBounds()
        assert high[2] == pytest.approx(robot_model.FLOOR_Z, abs=0.002)
        length = renderer.FORCE_ARROW_SCALE * force[2]
        assert high[2] - low[2] == pytest.approx(length, abs=0.01)

    # The sum starts at the center of mass and points down.
    center = sim.data.subtree_com[sim.root_body_id]
    low, high = sim.total_force_arrow.getTightBounds()
    assert high[2] == pytest.approx(center[2], abs=0.002)
    assert high[2] - low[2] == pytest.approx(
        renderer.FORCE_ARROW_SCALE * total[2], abs=0.002
    )
    assert (low + high)[0] / 2 == pytest.approx(center[0], abs=0.002)

    sim.foot_contact_counts = dict.fromkeys(sim.foot_contact_counts, 0)
    sim.update_force_arrows(0.01)
    assert all(arrow.isHidden() for arrow in sim.force_arrows.values())
    assert sim.total_force_arrow.isHidden()


@pytest.mark.parametrize("name", design.available_sets())
def test_design_set_has_all_values(name):
    """Every @path@ in the shaders exists in the JSON files of the set."""
    dog, floor, sky = design.load_set(name)
    sources = [
        dog.glsl(renderer.choose_pattern(dog, renderer.COAT_PATTERNS)),
        dog.glsl(renderer.ROBOT_MAIN),
        floor.glsl(renderer.choose_pattern(floor, renderer.FLOOR_PATTERNS)),
    ]
    assert not any("@" in source for source in sources)
    for color in ("shell", "joint", "black_parts", "title"):
        assert len(dog[f"colors.{color}"]) == 3
    assert floor["paw_prints.duration"] > 0
    if sky is not None:
        same = floor["colors.background"] == sky["colors.horizon"]
        assert same == floor["reflects_sky"]


@pytest.mark.parametrize("path", sorted(SKY_DIR.glob("*.json")), ids=lambda p: p.stem)
def test_sky_has_all_values(path):
    """Also covers skies that no set uses yet."""
    sky = design.Design(path)
    assert "@" not in sky.glsl(renderer.choose_pattern(sky, renderer.SKY_PATTERNS))


def test_unknown_design_set_names_the_available_ones():
    with pytest.raises(ValueError, match=design.DEFAULT_SET):
        design.load_set("missing")


def test_missing_design_value_names_file_and_key(tmp_path):
    path = tmp_path / "floor.json"
    path.write_text('{"colors": {}}')
    with pytest.raises(KeyError, match="floor.json.*colors.earth"):
        design.Design(path).glsl("@colors.earth@")
