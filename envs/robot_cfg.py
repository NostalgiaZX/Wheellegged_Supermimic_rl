"""wheel-leg (infantry_V2) robot configuration for mjlab.

Derived from ``~/rl_workspace/fudan_rl_wheel_leg``:
  * plane task config: ``plane/wheel_legged_gym/envs/wheel_legged/wheel_legged_config.py``
  * MuJoCo model: ``mujoco/assert_now/infantry_binglian_yuntai/infantry_V2/meshes/mjmodel.xml``

The source XML has 10 <motor> actuators. Only the first six are real actuators
(4 leg joints + 2 wheel joints); the other four (l20/r20 + two loop tendons) are
removed in ``resources/robots/infantry_V2/infantry_V2.xml``.  The four equality
constraints that form the closed chain are preserved.
"""

from __future__ import annotations

from pathlib import Path

import mujoco

from mjlab.actuator import XmlActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

ROBOT_NAME = "robot"
PACKAGE_ROOT = Path(__file__).resolve().parent.parent
ROBOT_XML = PACKAGE_ROOT / "resources" / "robots" / "infantry_V2" / "infantry_V2.xml"

# Fudan's DOF_NAMES / first-six XML actuator order.
ACTION_JOINT_NAMES = (
    "lf0_Joint",
    "lf1_Joint",
    "l_wheel_Joint",
    "rf0_Joint",
    "rf1_Joint",
    "r_wheel_Joint",
)
LEG_JOINT_NAMES = ("lf0_Joint", "lf1_Joint", "rf0_Joint", "rf1_Joint")
WHEEL_JOINT_NAMES = ("l_wheel_Joint", "r_wheel_Joint")
# action-vector indices (0-based): legs are [lf0, lf1, rf0, rf1], wheels [l, r]
LEG_ACTION_INDICES = (0, 1, 3, 4)
WHEEL_ACTION_INDICES = (2, 5)

ACTUATOR_NAMES = ("act_lf0", "act_lf1", "act_lw", "act_rf0", "act_rf1", "act_rw")

DEFAULT_JOINT_ANGLES = {
    "lf0_Joint": 0.2,
    "lf1_Joint": 0.4,
    "l_wheel_Joint": 0.0,
    "rf0_Joint": -0.2,
    "rf1_Joint": -0.4,
    "r_wheel_Joint": 0.0,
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
        joint_pos={**DEFAULT_JOINT_ANGLES, ".*": 0.0},
        joint_vel={".*": 0.0},
    )
    return EntityCfg(
        init_state=init_state,
        spec_fn=get_spec,
        articulation=articulation,
    )
