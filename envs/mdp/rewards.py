"""Plane-task rewards ported from ``fudan_rl_wheel_leg/plane``.

Original Fudan reward scales (current task weights are in ``tasks/ppo/env_cfg.py``)::

    tracking_lin_vel             1.0
    tracking_lin_vel_enhance     1.0
    tracking_ang_vel             1.0
    tracking_ang_vel_enhance     1.0
    base_height                  1.0
    nominal_state               -1.0
    lin_vel_z                   -1.0
    ang_vel_xy                  -0.20
    orientation               -100.0
    dof_vel                   -5e-5
    dof_acc                    -2.5e-7
    torques                    -1e-4
    action_rate                -0.01
    action_smooth              -0.01
    collision                   -1.0  (penalize_contacts_on=[] -> always 0)
    dof_pos_limits              -1.0

Legacy env: reward = clip(raw * weight * dt, +-clip_single_reward * dt).
mjlab's RewardManager already multiplies by ``weight * dt``; the
``clipped`` wrapper reproduces the per-term clipping.
"""

from __future__ import annotations

import math
from typing import Callable

import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot", preserve_order=True)
LEG_JOINTS = ("lf0_Joint", "lf1_Joint", "rf0_Joint", "rf1_Joint")
ACTIVE_JOINTS = (
    "lf0_Joint",
    "lf1_Joint",
    "l_wheel_Joint",
    "rf0_Joint",
    "rf1_Joint",
    "r_wheel_Joint",
)

DEFAULT_TRACKING_SIGMA = 0.25
NOMINAL_L1 = 0.175
NOMINAL_L2 = 0.208


def clipped(func: Callable, weight: float, clip: float = 1.0) -> Callable:
  """Wrap a raw reward so ``weight * raw * dt`` is clipped like the legacy env."""

  def term(env, **params):
    raw = func(env, **params)
    if weight == 0.0:
      return raw
    return torch.clamp(raw * weight, -clip, clip) / weight

  return term


def _cmd(env, command_name: str) -> torch.Tensor:
  return env.command_manager.get_command(command_name)


def _robot(env, asset_cfg: SceneEntityCfg):
  return env.scene[asset_cfg.name]


# ---------------------------------------------------------------------------
# Velocity / height tracking
# ---------------------------------------------------------------------------


def tracking_lin_vel(
    env,
    command_name: str = "wheelleg_cmd",
    sigma: float = DEFAULT_TRACKING_SIGMA,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  cmd = _cmd(env, command_name)
  vx = _robot(env, asset_cfg).data.root_link_lin_vel_b[:, 0]
  return torch.exp(-torch.square(cmd[:, 0] - vx) / sigma)


def tracking_lin_vel_enhance(
    env,
    command_name: str = "wheelleg_cmd",
    sigma: float = DEFAULT_TRACKING_SIGMA,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  cmd = _cmd(env, command_name)
  vx = _robot(env, asset_cfg).data.root_link_lin_vel_b[:, 0]
  return torch.exp(-torch.square(cmd[:, 0] - vx) / sigma / 10.0) - 1.0


def tracking_ang_vel(
    env,
    command_name: str = "wheelleg_cmd",
    sigma: float = DEFAULT_TRACKING_SIGMA,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  cmd = _cmd(env, command_name)
  wz = _robot(env, asset_cfg).data.root_link_ang_vel_b[:, 2]
  return torch.exp(-torch.square(cmd[:, 1] - wz) / sigma)


def tracking_ang_vel_enhance(
    env,
    command_name: str = "wheelleg_cmd",
    sigma: float = DEFAULT_TRACKING_SIGMA,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  cmd = _cmd(env, command_name)
  wz = _robot(env, asset_cfg).data.root_link_ang_vel_b[:, 2]
  return torch.exp(-torch.square(cmd[:, 1] - wz) / sigma / 10.0) - 1.0


def _velocity_error_improvement(
    target: torch.Tensor, actual: torch.Tensor, smooth: float = 0.25
) -> torch.Tensor:
  """Smoothed absolute-error improvement over standing still for this command."""
  still_error = torch.sqrt(target.square() + smooth**2)
  actual_error = torch.sqrt((target - actual).square() + smooth**2)
  return still_error - actual_error


def tracking_lin_vel_progress(
    env,
    command_name: str = "wheelleg_cmd",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  target = _cmd(env, command_name)[:, 0]
  vx = _robot(env, asset_cfg).data.root_link_lin_vel_b[:, 0]
  return _velocity_error_improvement(target, vx)


def tracking_ang_vel_progress(
    env,
    command_name: str = "wheelleg_cmd",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  target = _cmd(env, command_name)[:, 1]
  wz = _robot(env, asset_cfg).data.root_link_ang_vel_b[:, 2]
  return _velocity_error_improvement(target, wz)


def base_height(
    env,
    command_name: str = "wheelleg_cmd",
    half_reward_error_m: float = 0.06,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Retain a height floor; unlock the rest by following active commands."""
  cmd = _cmd(env, command_name)
  robot = _robot(env, asset_cfg)
  z = robot.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
  height_score = torch.reciprocal(1.0 + torch.square((z - cmd[:, 2]) / half_reward_error_m))
  actual = torch.stack((robot.data.root_link_lin_vel_b[:, 0],
                        robot.data.root_link_ang_vel_b[:, 2]), dim=1)
  # Relative deficit: 1 when stalled, 0 on target. A zero/small command
  # must not destroy the standing reward. Use the worse active axis so that
  # following vx alone cannot unlock full height credit on a turning command.
  magnitude = cmd[:, :2].abs()
  activity = (magnitude / 0.3).clamp(max=1.0)
  deficit = ((cmd[:, :2] - actual).abs() / magnitude.clamp(min=0.3)).clamp(max=1.0)
  return height_score * (1.0 - 0.65 * (activity * deficit).amax(dim=1))


def support_offset(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
  """Fore/aft axle midpoint relative to the hip midpoint in the body frame."""
  robot = _robot(env, asset_cfg)
  lf, rf, lw, rw = robot.data.body_link_pos_w[:, asset_cfg.body_ids].unbind(dim=1)
  # Project the displacement onto the robot's local forward axis (wxyz).
  w, x, y, z = robot.data.root_link_quat_w.unbind(dim=1)
  forward = torch.stack((1 - 2*(y*y + z*z), 2*(x*y + w*z), 2*(x*z - w*y)), dim=1)
  offset = (0.5 * ((lw - lf) + (rw - rf)) * forward).sum(dim=1)
  return ((offset.abs() - 0.08).clamp(min=0.0) / 0.10).square()


# ---------------------------------------------------------------------------
# Posture / nominal leg
# ---------------------------------------------------------------------------


def nominal_state(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg(
        "robot", joint_names=LEG_JOINTS, preserve_order=True
    ),
    l1: float = NOMINAL_L1,
    l2: float = NOMINAL_L2,
    offset: float = 0.0,
) -> torch.Tensor:
  """Squared left/right difference of the virtual leg angle theta0.

  Legacy implementation::

      theta1 = [q_lf0, -q_rf0]
      theta2 = [q_lf1 + pi/2, -q_rf1 + pi/2]
      end   = offset + l1*[cos(theta1), sin(theta1)] + l2*[cos(t1+t2), sin(t1+t2)]
      theta0 = atan2(end_y, end_x) - pi/2
      reward = (theta0_left - theta0_right)^2   (weight -1.0)
  """
  asset = _robot(env, asset_cfg)
  q = asset.data.joint_pos[:, asset_cfg.joint_ids]
  q_lf0, q_lf1, q_rf0, q_rf1 = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
  theta1 = torch.stack([q_lf0, -q_rf0], dim=1)
  theta2 = torch.stack([q_lf1 + math.pi / 2, -q_rf1 + math.pi / 2], dim=1)
  end_x = (
      offset
      + l1 * torch.cos(theta1)
      + l2 * torch.cos(theta1 + theta2)
  )
  end_y = l1 * torch.sin(theta1) + l2 * torch.sin(theta1 + theta2)
  theta0 = torch.atan2(end_y, end_x) - math.pi / 2
  return torch.square(theta0[:, 0] - theta0[:, 1])


# ---------------------------------------------------------------------------
# Regularization
# ---------------------------------------------------------------------------


def lin_vel_z(env, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG) -> torch.Tensor:
  v = _robot(env, asset_cfg).data.root_link_lin_vel_b
  return torch.square(v[:, 2])


def ang_vel_xy(env, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG) -> torch.Tensor:
  w = _robot(env, asset_cfg).data.root_link_ang_vel_b
  return torch.sum(torch.square(w[:, :2]), dim=1)


def orientation(env, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG) -> torch.Tensor:
  g = _robot(env, asset_cfg).data.projected_gravity_b
  return torch.sum(torch.square(g[:, :2]), dim=1)


def dof_vel(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg(
        "robot", joint_names=LEG_JOINTS, preserve_order=True
    ),
) -> torch.Tensor:
  v = _robot(env, asset_cfg).data.joint_vel[:, asset_cfg.joint_ids]
  return torch.sum(torch.square(v), dim=1)


def dof_acc(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg(
        "robot", joint_names=ACTIVE_JOINTS, preserve_order=True
    ),
) -> torch.Tensor:
  a = _robot(env, asset_cfg).data.joint_acc[:, asset_cfg.joint_ids]
  return torch.sum(torch.square(a), dim=1)


def torques(env, action_name: str = "wheelleg_pd") -> torch.Tensor:
  tau = env.action_manager.get_term(action_name).torques
  return torch.sum(torch.square(tau), dim=1)


def action_rate(env) -> torch.Tensor:
  a = env.action_manager.action
  prev = env.action_manager.prev_action
  return torch.sum(torch.square(a - prev), dim=1)


def action_smooth(env, leg_action_indices=(0, 1, 3, 4)) -> torch.Tensor:
  idx = torch.as_tensor(leg_action_indices, dtype=torch.long, device=env.device)
  a = env.action_manager.action[:, idx]
  a1 = env.action_manager.prev_action[:, idx]
  a2 = env.action_manager.prev_prev_action[:, idx]
  return torch.sum(torch.square(a - 2.0 * a1 + a2), dim=1)


def dof_pos_limits(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg(
        "robot", joint_names=LEG_JOINTS, preserve_order=True
    ),
) -> torch.Tensor:
  asset = _robot(env, asset_cfg)
  soft = asset.data.soft_joint_pos_limits[:, asset_cfg.joint_ids]
  q = asset.data.joint_pos[:, asset_cfg.joint_ids]
  out = -(q - soft[:, :, 0]).clip(max=0.0)
  out += (q - soft[:, :, 1]).clip(min=0.0)
  return torch.sum(out, dim=1)


def collision(env) -> torch.Tensor:
  """Inactive penalty: ``penalize_contacts_on=[]`` in the fudan plane config."""
  return torch.zeros(env.num_envs, device=env.device)
