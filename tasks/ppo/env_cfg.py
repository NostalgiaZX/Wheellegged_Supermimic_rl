"""mjlab plane task for the wheel-leg robot (fudan plane port).

Task: velocity (vx, wz) + base-height command, 100 Hz (dt 0.005 x decimation 2).
Rewards: fudan plane ``LeggedRobotCfg.rewards.scales`` ported in ``rewards.py``.
Observations (actor, 25 per frame, 5-frame history in mjlab term-major order):
    base_ang_vel(3)*0.25, projected_gravity(3), command(3)*[2,0.25,5],
    leg_joint_pos_rel(4), joint_vel(6)*0.05, actions(6)
Privileged critic: 141-D single frame matching Fudan's privileged observation
    (base_lin_vel, actor obs, last two actions, joint_acc, 77 heights,
    torques, base mass, base COM, default-pose offset, friction, restitution).
"""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.viewer import ViewerConfig

from envs.mdp import dr as wheelleg_dr
from envs.mdp import observations as obs
from envs.mdp import rewards as rw
from envs.mdp.commands import WheelLegCommandCfg
from envs.mdp.terminations import SustainedBadOrientation
from envs.pd_action import WheelLegPDActionCfg
from envs.robot_cfg import (
  ACTION_JOINT_NAMES,
  GEOMETRY_JOINT_NAMES,
  DEFAULT_BASE_HEIGHT,
  LEG_JOINT_NAMES,
  ROBOT_NAME,
  get_robot_cfg,
)

COMMAND_NAME = "wheelleg_cmd"
ACTION_NAME = "wheelleg_pd"

# Fudan's normalization.clip_observations = 100. mjlab clips per observation
# term (before scale), so apply the same ±100 bound to every term.
OBS_CLIP = (-100.0, 100.0)

# Camera/world body name for the camera origin.
BASE_BODY = "base_Link_del"


def _actor_terms() -> dict[str, ObservationTermCfg]:
  # Fudan noise is applied after scaling; mjlab noise is applied before scaling,
  # so the raw noise widths below are multiplied by the obs scale.
  # (ang_vel: 0.2*0.25, gravity: 0.05, dof_pos: 0.02*1.0,
  #  dof_vel: 1.5*0.05)
  return {
    "base_ang_vel": ObservationTermCfg(
      func=mdp.builtin_sensor,
      params={"sensor_name": f"{ROBOT_NAME}/imu_ang_vel"},
      noise=Unoise(n_min=-0.2, n_max=0.2),
      scale=0.25,
      clip=OBS_CLIP,
    ),
    "projected_gravity": ObservationTermCfg(
      func=mdp.projected_gravity,
      noise=Unoise(n_min=-0.05, n_max=0.05),
      clip=OBS_CLIP,
    ),
    "command": ObservationTermCfg(
      func=mdp.generated_commands,
      params={"command_name": COMMAND_NAME},
      scale=(2.0, 0.25, 5.0),
      clip=OBS_CLIP,
    ),
    "joint_pos": ObservationTermCfg(
      func=mdp.joint_pos_rel,
      params={
        "asset_cfg": SceneEntityCfg(
          ROBOT_NAME, joint_names=LEG_JOINT_NAMES, preserve_order=True
        )
      },
      noise=Unoise(n_min=-0.02, n_max=0.02),
      clip=OBS_CLIP,
    ),
    "joint_vel": ObservationTermCfg(
      func=mdp.joint_vel_rel,
      params={
        "asset_cfg": SceneEntityCfg(
          ROBOT_NAME, joint_names=ACTION_JOINT_NAMES, preserve_order=True
        )
      },
      noise=Unoise(n_min=-1.5, n_max=1.5),
      scale=0.05,
      clip=OBS_CLIP,
    ),
    "actions": ObservationTermCfg(func=mdp.last_action, clip=OBS_CLIP),
  }


def _critic_terms() -> dict[str, ObservationTermCfg]:
  # Fudan's privileged obs starts with base_lin_vel (scaled by 2.0), followed by
  # the current actor obs and extra physics terms.  Keeping base_lin_vel first
  # lets the latent-encoder auxiliary loss use critic_obs[:, :3] as target.
  # Total below is 3 + 25 + 12 + 6 + 77 + 6 + 1 + 3 + 6 + 1 + 1 = 141.
  terms: dict[str, ObservationTermCfg] = {
      "base_lin_vel": ObservationTermCfg(
          func=mdp.base_lin_vel, scale=2.0, clip=OBS_CLIP
      )
  }
  terms.update(_actor_terms())
  terms["last_actions"] = ObservationTermCfg(
      func=obs.previous_actions,
      params={"action_name": ACTION_NAME},
      clip=OBS_CLIP,
  )
  terms["joint_acc"] = ObservationTermCfg(
      func=obs.joint_acc,
      params={
        "asset_cfg": SceneEntityCfg(
          ROBOT_NAME, joint_names=ACTION_JOINT_NAMES, preserve_order=True
        )
      },
      scale=0.0025,
      clip=OBS_CLIP,
  )
  terms["heights"] = ObservationTermCfg(
      func=obs.contact_heights, scale=5.0, clip=OBS_CLIP
  )
  terms["pd_torques"] = ObservationTermCfg(
      func=obs.pd_torques,
      params={"action_name": ACTION_NAME},
      scale=0.05,
      clip=OBS_CLIP,
  )
  terms["base_mass"] = ObservationTermCfg(
      func=obs.base_mass_centered,
      params={
        "asset_cfg": SceneEntityCfg(
          ROBOT_NAME, body_names=(BASE_BODY,)
        )
      },
      clip=OBS_CLIP,
  )
  terms["base_com"] = ObservationTermCfg(
      func=obs.base_com_offset,
      params={
        "asset_cfg": SceneEntityCfg(
          ROBOT_NAME, body_names=(BASE_BODY,)
        )
      },
      clip=OBS_CLIP,
  )
  terms["default_joint_pos"] = ObservationTermCfg(
      func=obs.default_dof_pos_offset,
      params={"action_name": ACTION_NAME},
      clip=OBS_CLIP,
  )
  terms["friction"] = ObservationTermCfg(
      func=obs.friction_coef,
      params={
        "asset_cfg": SceneEntityCfg(
          ROBOT_NAME, geom_names=".*_geom"
        )
      },
      clip=OBS_CLIP,
  )
  terms["restitution"] = ObservationTermCfg(
      func=obs.restitution_coef,
      params={
        "asset_cfg": SceneEntityCfg(
          ROBOT_NAME, geom_names=".*_geom"
        )
      },
      clip=OBS_CLIP,
  )
  return terms


def _reward_term(
    func, weight: float, clip: float = 1.0, **params
) -> RewardTermCfg:
  return RewardTermCfg(
      func=rw.clipped(func, weight, clip=clip),
      weight=weight,
      params=params,
  )


def make_wheelleg_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create the fudan-plane-derived mjlab environment configuration."""
  robot = get_robot_cfg()
  geometry_cfg = SceneEntityCfg(ROBOT_NAME, joint_names=GEOMETRY_JOINT_NAMES, preserve_order=True)
  leg_cfg = SceneEntityCfg(ROBOT_NAME, joint_names=LEG_JOINT_NAMES, preserve_order=True)
  active_cfg = SceneEntityCfg(
      ROBOT_NAME, joint_names=ACTION_JOINT_NAMES, preserve_order=True
  )

  observations = {
    # Shape (num_envs, 5, 25): chronological history (oldest -> newest), frame-major.
    # The newest frame is the current actor observation; the flattened 125-D
    # history feeds Fudan's latent encoder and the current 25-D frame feeds the
    # actor MLP.
    "actor": ObservationGroupCfg(
      terms=_actor_terms(),
      concatenate_terms=True,
      enable_corruption=not play,
      history_length=5,
      flatten_history_dim=False,
      # Diagnose the source term on transient non-finite values instead of
      # aborting an entire long PPO run with a generic rsl_rl check_nan error.
      # The observation manager logs the term/env ids and sanitizes the value.
      nan_policy="warn",
    ),
    # Fudan's privileged critic observation is a single frame (base_lin_vel first).
    "critic": ObservationGroupCfg(
      terms=_critic_terms(),
      concatenate_terms=True,
      enable_corruption=False,
      nan_policy="warn",
    ),
  }

  rewards = {
    "tracking_lin_vel": _reward_term(
      rw.tracking_lin_vel, 1.5, clip=1.5, command_name=COMMAND_NAME
    ),
    # Unlike the old exponential penalty, this does not flatten for large
    # command errors. Zero velocity gives zero progress for every command.
    "tracking_lin_vel_progress": _reward_term(
      rw.tracking_lin_vel_progress, 0.85, clip=4.0, command_name=COMMAND_NAME
    ),
    "tracking_ang_vel": _reward_term(
      rw.tracking_ang_vel, 1.5, clip=1.5, command_name=COMMAND_NAME
    ),
    "tracking_ang_vel_progress": _reward_term(
      rw.tracking_ang_vel_progress, 0.75, clip=4.0, command_name=COMMAND_NAME
    ),
    # Keep the height signal useful even near the collapsed/grounded pose.
    "base_height": _reward_term(
      rw.base_height, 3.0, clip=3.0, command_name=COMMAND_NAME,
      half_reward_error_m=0.06,
    ),
    "nominal_state": _reward_term(rw.nominal_state, -1.0, asset_cfg=geometry_cfg),
    # Left/right symmetry alone cannot see both legs bracing forward together.
    "support_offset": _reward_term(
      rw.support_offset, -0.5, clip=1.0,
      asset_cfg=SceneEntityCfg(ROBOT_NAME, body_names=(
        "lf0_Link", "rf0_Link", "l_wheel_Link", "r_wheel_Link",
      ), preserve_order=True),
    ),
    # Dynamic body damping; leave commanded forward speed and yaw rate out.
    "lin_vel_z": _reward_term(rw.lin_vel_z, -2.5, clip=1.5),
    "ang_vel_xy": _reward_term(rw.ang_vel_xy, -0.55, clip=1.5),
    # Penalize tilt without making a low, flat pose preferable to standing up.
    "orientation": _reward_term(rw.orientation, -8.0, clip=3.0),
    # Fudan-style small-tilt sensitivity without its full -100 coefficient:
    # cap the *additional* cost so standing up/turning remains worthwhile.
    "orientation_fine": _reward_term(rw.orientation, -12.0, clip=0.08),
    # Penalize actual leg motion as well as alternating leg commands. Neither
    # term includes the two wheels, which must keep turning for locomotion.
    "dof_vel": _reward_term(rw.dof_vel, -0.0015, asset_cfg=leg_cfg),
    "dof_acc": _reward_term(rw.dof_acc, -2.5e-7, asset_cfg=active_cfg),
    "torques": _reward_term(rw.torques, -1e-4, action_name=ACTION_NAME),
    "action_rate": _reward_term(rw.action_rate, -0.01),
    "action_smooth": _reward_term(rw.action_smooth, -0.030),
    "collision": _reward_term(rw.collision, -1.0),
    "dof_pos_limits": _reward_term(rw.dof_pos_limits, -1.0, asset_cfg=geometry_cfg),
  }

  events = {
    "reset_base": EventTermCfg(
      func=mdp.reset_root_state_uniform,
      mode="reset",
      params={
        "pose_range": {"x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.0)},
        "velocity_range": {},
      },
    ),
    "reset_robot_joints": EventTermCfg(
      func=mdp.reset_joints_by_offset,
      mode="reset",
      params={
        "position_range": (0.0, 0.0),
        "velocity_range": (0.0, 0.0),
        "asset_cfg": SceneEntityCfg(ROBOT_NAME, joint_names=(".*",)),
      },
    ),
    "base_com": EventTermCfg(
      mode="startup",
      func=mdp.dr.body_com_offset,
      params={
        "asset_cfg": SceneEntityCfg(ROBOT_NAME, body_names=(BASE_BODY,)),
        "operation": "add",
        "ranges": {0: (-0.02, 0.02), 1: (-0.02, 0.02), 2: (-0.02, 0.02)},
      },
    ),
    "wheel_friction": EventTermCfg(
      mode="startup",
      func=mdp.dr.geom_friction,
      params={
        "asset_cfg": SceneEntityCfg(ROBOT_NAME, geom_names=".*_geom"),
        "operation": "abs",
        "ranges": (0.6, 1.4),
        "shared_random": True,
      },
    ),
    "geom_restitution": EventTermCfg(
      mode="startup",
      func=wheelleg_dr.geom_restitution,
      params={
        "asset_cfg": SceneEntityCfg(ROBOT_NAME, geom_names=".*_geom"),
        "restitution_range": (0.6, 1.0),
      },
    ),
    "base_mass_inertia": EventTermCfg(
      mode="startup",
      func=wheelleg_dr.body_mass_inertia,
      params={
        "asset_cfg": SceneEntityCfg(ROBOT_NAME, body_names=(".*",)),
        "added_mass_range": (-1.0, 2.0),
        "inertia_range": (0.9, 1.1),
      },
    ),
  }

  terminations = {
    "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
    "bad_orientation": TerminationTermCfg(
      func=SustainedBadOrientation,
      params={"gravity_z_threshold": -0.1, "fail_time_s": 1.0},
    ),
    "nan": TerminationTermCfg(func=mdp.nan_detection),
  }

  return ManagerBasedRlEnvCfg(
    scene=SceneCfg(
      terrain=TerrainEntityCfg(terrain_type="plane", env_spacing=2.0),
      entities={ROBOT_NAME: robot},
      sensors=(),
      num_envs=1,
      extent=2.0,
    ),
    observations=observations,
    actions={
      ACTION_NAME: WheelLegPDActionCfg(
        entity_name=ROBOT_NAME,
        # Fudan plane DR: Kp/Kd/torque/default pose randomized per env; action
        # delay is supported but off by default (same as fudan plane config).
        randomize_kp=True,
        kp_scale_range=(0.95, 1.05),
        randomize_kd=True,
        kd_scale_range=(0.95, 1.05),
        randomize_torque=True,
        torque_scale_range=(0.95, 1.05),
        randomize_default_pos=True,
        default_pos_range=(-0.03, 0.03),
        randomize_action_delay=False,
        delay_ms_range=(0.0, 10.0),
      ),
    },
    commands={
      COMMAND_NAME: WheelLegCommandCfg(
        entity_name=ROBOT_NAME,
        resampling_time_range=(5.0, 5.0),
        lin_vel_x_range=(-4.0, 4.0),
        ang_vel_z_range=(-4.0, 4.0),
        height_range=(0.10, 0.25),
      )
    },
    events=events,
    rewards=rewards,
    terminations=terminations,
    viewer=ViewerConfig(
      origin_type=ViewerConfig.OriginType.ASSET_BODY,
      entity_name=ROBOT_NAME,
      body_name=BASE_BODY,
      distance=3.0,
      elevation=-5.0,
      azimuth=90.0,
    ),
    sim=SimulationCfg(
      # The closed-chain wheel-leg can produce >50 robot-ground contacts when
      # tilted or lying on the ground during play.  MuJoCo Warp then reports
      # "narrowphase overflow"; raise the contact/constraint capacities.
      nconmax=200,
      njmax=1000,
      mujoco=MujocoCfg(
        timestep=0.005,
        solver="newton",
        iterations=100,
        tolerance=1e-8,
        ls_iterations=50,
      ),
    ),
    decimation=2,
    episode_length_s=20.0,
  )
