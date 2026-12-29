"""Parallel wheel-leg robot: two coaxial motors and two closed loops per leg.
"""

from __future__ import annotations

from pathlib import Path
from xml.etree import ElementTree

import mujoco

from mjlab.actuator import XmlActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

ROBOT_NAME = "robot"
PACKAGE_ROOT = Path(__file__).resolve().parent.parent
ROBOT_XML = PACKAGE_ROOT / "resources" / "robots" / "infantry_V2" / "infantry_V2.xml"

# XML torque and policy order, independent of the kinematic tree order.
ACTION_JOINT_NAMES = (
    "lf0_Joint", "l20_Joint", "l_wheel_Joint",
    "rf0_Joint", "r20_Joint", "r_wheel_Joint",
)
LEG_ACTION_INDICES = (0, 1, 3, 4)
WHEEL_ACTION_INDICES = (2, 5)
LEG_JOINT_NAMES = tuple(ACTION_JOINT_NAMES[i] for i in LEG_ACTION_INDICES)
WHEEL_JOINT_NAMES = tuple(ACTION_JOINT_NAMES[i] for i in WHEEL_ACTION_INDICES)
GEOMETRY_JOINT_NAMES = ("lf0_Joint", "lf1_Joint", "rf0_Joint", "rf1_Joint")
ACTUATOR_NAMES = ("act_lf0", "act_l20", "act_lw", "act_rf0", "act_r20", "act_rw")

# Include passive hinges. MJCF ref is the closed nominal pose, not all zeros.
DEFAULT_JOINT_ANGLES = {
    j.attrib["name"]: float(j.get("ref", "0"))
    for j in ElementTree.parse(ROBOT_XML).iterfind("worldbody//joint")
}

# Height of the base body origin when the wheels touch the floor with the default
# joint angles is ~0.17913 m (wheel center offset 0.11913 + radius 0.06).
# The reset pose is raised slightly (about 2.1 cm) above contact so the robot
# starts clear of the ground; the policy settles onto the wheels.
DEFAULT_BASE_HEIGHT = 0.20

# Fudan plane task control parameters (wheel_legged_config.py).
POS_ACTION_SCALE = 0.5
VEL_ACTION_SCALE = 10.0
LEG_KP = 20.0
LEG_KD = 1.0
WHEEL_KP = 0.0
WHEEL_KD = 0.2
LEG_TORQUE_LIMIT = 50.0   # URDF leg effort limit (mujoco/plane config uses 50)
WHEEL_TORQUE_LIMIT = 5.0  # URDF wheel effort limit
SOFT_JOINT_POS_LIMIT = 0.97


def get_spec() -> mujoco.MjSpec:
    """Load the robot-only MJCF (first six actuators, closed-chain equalities)."""
    assert ROBOT_XML.exists(), f"missing robot MJCF: {ROBOT_XML}"
    return mujoco.MjSpec.from_file(str(ROBOT_XML))


def get_robot_cfg() -> EntityCfg:
    """Fresh EntityCfg for the wheel-leg robot."""
    articulation = EntityArticulationInfoCfg(
        actuators=(
            # The six motor actuators that remain in the XML.  Torques are produced
            # by WheelLegPDAction (position PD on legs, velocity PD on wheels).
            XmlActuatorCfg(
                target_names_expr=ACTION_JOINT_NAMES,
                command_field="effort",
            ),
        ),
        soft_joint_pos_limit_factor=SOFT_JOINT_POS_LIMIT,
    )
    init_state = EntityCfg.InitialStateCfg(
        pos=(0.0, 0.0, DEFAULT_BASE_HEIGHT),
        rot=(1.0, 0.0, 0.0, 0.0),
        joint_pos=DEFAULT_JOINT_ANGLES.copy(),
        joint_vel={".*": 0.0},
    )
    return EntityCfg(
        init_state=init_state,
        spec_fn=get_spec,
        articulation=articulation,
    )
