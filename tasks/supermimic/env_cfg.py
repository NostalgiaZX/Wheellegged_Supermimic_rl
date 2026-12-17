"""SuperMimic (GenCoord) environment for the wheel-leg robot.

Mirrors ``supermimic/tasks/env_cfgs.py::gencoord_env_cfg`` but with:
  * wheel-leg robot + flat plane terrain
  * WheelLegPDAction (6-D action, PD inside env)
  * ``motion`` command whose MotionLoader is fed by a wheel-leg motion npz
    (see ``scripts/make_standing_motion.py``).

The env step rate is 100 Hz (dt 0.005 x decimation 2) to match the PPO plane
task; reference motions for the motion command must therefore be 100 Hz.
"""

from __future__ import annotations

from pathlib import Path

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.tracking.mdp import MotionCommandCfg
from mjlab.tasks.tracking.tracking_env_cfg import make_tracking_env_cfg
from mjlab.terrains import TerrainEntityCfg

from supermimic.tasks.env_cfgs import (
  _goal_obs_group,
  _sensor_actor_group,
  joint_pos,
  joint_vel,
  root_ang_vel,
  root_lin_vel,
  root_ori,
  root_pos,
)

from envs.pd_action import WheelLegPDActionCfg
from envs.robot_cfg import ROBOT_NAME, get_robot_cfg

BASE_BODY = "base_Link_del"
TRACKED_BODIES = (
    "base_Link_del",
    "lf0_Link",
    "lf1_Link",
    "l_wheel_Link",
    "rf0_Link",
    "rf1_Link",
    "r_wheel_Link",
)
DEFAULT_MOTION = (
    Path(__file__).resolve().parent.parent.parent
    / "resources"
    / "motions"
    / "wheelleg_standing_100fps.npz"
)


def make_wheelleg_supermimic_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = make_tracking_env_cfg()
  cfg.scene.terrain = TerrainEntityCfg(terrain_type="plane", env_spacing=2.0)
  cfg.scene.entities = {ROBOT_NAME: get_robot_cfg()}
  cfg.scene.sensors = ()
  cfg.scene.num_envs = 1
  cfg.scene.extent = 2.0

  # SuperMimic observation contract: actor (proprio), full_state, goal.
  cfg.observations = {
    "actor": _sensor_actor_group(),
    "full_state": ObservationGroupCfg(
      terms={
        "root_pos": ObservationTermCfg(func=root_pos),
        "root_ori": ObservationTermCfg(func=root_ori),
        "joint_pos": ObservationTermCfg(func=joint_pos),
        "root_lin_vel": ObservationTermCfg(func=root_lin_vel),
        "root_ang_vel": ObservationTermCfg(func=root_ang_vel),
        "joint_vel": ObservationTermCfg(func=joint_vel),
      },
      concatenate_terms=True,
      enable_corruption=False,
    ),
    "goal": _goal_obs_group(),
  }

  # 6-D action: PD inside the env (legs position PD, wheels velocity PD).
  cfg.actions = {
    "wheelleg_pd": WheelLegPDActionCfg(
        entity_name=ROBOT_NAME,
        randomize_kp=False,
        randomize_kd=False,
        randomize_torque=False,
        randomize_default_pos=False,
        randomize_action_delay=False,
    ),
  }

  motion_cmd = cfg.commands["motion"]
  assert isinstance(motion_cmd, MotionCommandCfg)
  motion_cmd.motion_file = str(DEFAULT_MOTION)
  motion_cmd.anchor_body_name = BASE_BODY
  motion_cmd.body_names = TRACKED_BODIES
  motion_cmd.pose_range = {}
  motion_cmd.velocity_range = {}
  motion_cmd.joint_position_range = (0.0, 0.0)

  # Keep only events relevant to SuperMimic collection.
  cfg.events = {
    "foot_friction": cfg.events["foot_friction"],
    "base_com": cfg.events["base_com"],
    "encoder_bias": cfg.events["encoder_bias"],
  }
  cfg.events["foot_friction"].params["asset_cfg"] = SceneEntityCfg(
      ROBOT_NAME, geom_names=".*_geom"
  )
  cfg.events["base_com"].params["asset_cfg"] = SceneEntityCfg(
      ROBOT_NAME, body_names=(BASE_BODY,)
  )
  cfg.events["encoder_bias"].params["asset_cfg"] = SceneEntityCfg(ROBOT_NAME)

  # Remove self-collision reward (sensor is not created) and follow SuperMimic's
  # joint_limit weight.
  cfg.rewards.pop("self_collisions", None)
  cfg.rewards["joint_limit"].weight = -2.0
  cfg.terminations.pop("ee_body_pos", None)

  cfg.viewer.body_name = BASE_BODY
  cfg.decimation = 2
  cfg.sim.mujoco.timestep = 0.005
  cfg.sim.mujoco.solver = "newton"
  cfg.sim.mujoco.iterations = 100
  cfg.sim.mujoco.tolerance = 1e-8
  cfg.sim.mujoco.ls_iterations = 50
  cfg.sim.nconmax = 50
  cfg.sim.njmax = 500
  cfg.episode_length_s = 1.0e9 if play else 20.0
  if play:
    cfg.observations["actor"].enable_corruption = False
    motion_cmd.sampling_mode = "start"

  return cfg
