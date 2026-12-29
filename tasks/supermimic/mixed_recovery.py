"""One PPO objective for random folded starts and ordinary velocity tracking."""
from __future__ import annotations

from envs.parallel_kinematics import close_chain

from dataclasses import dataclass
import math

import torch
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg

from envs.mdp import rewards as rw
from envs.mdp.commands import WheelLegCommand, WheelLegCommandCfg
from tasks.ppo.env_cfg import ACTION_NAME, COMMAND_NAME

WHEELS = ("l_wheel_Link_geom", "r_wheel_Link_geom")


def _wheel_support(env):
  found = env.scene["startup_wheels"].data.found
  return (found > 0).reshape(env.num_envs, 2).all(dim=1)


def _clear_chassis(env):
  found = env.scene["startup_other"].data.found
  return ~(found > 0).reshape(env.num_envs, -1).any(dim=1)


def _support_score(env):
  # Shared by all starts and all commands: no speed credit for lying still.
  upright = (-env.scene["robot"].data.projected_gravity_b[:, 2]).clamp(0, 1)
  return upright * _wheel_support(env) * _clear_chassis(env)


def supported_lin(env, command_name):
  return rw.tracking_lin_vel(env, command_name) * _support_score(env)


def supported_yaw(env, command_name):
  return rw.tracking_ang_vel(env, command_name) * _support_score(env)


def track_height(env, command_name, span_m, fine_m):
  """Track base-link height independently of velocity and startup status."""
  target = env.command_manager.get_command(command_name)[:, 2]
  height = env.scene["robot"].data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
  error = (target - height).abs()
  # Keep a constant incentive to extend the legs even far from the target.
  # The second term rewards settling accurately without a hard success band.
  coarse = (1.0 - error / span_m).clamp_min(0.0)
  fine = torch.reciprocal(1.0 + (error / fine_m).square())
  return (2.0 * coarse + fine) / 3.0


def motor_overload(env, soft_fraction):
  """Penalize high utilization without changing the available motor torque."""
  pd = env.action_manager.get_term(ACTION_NAME)
  # Normalize before combining: 5 Nm at a wheel is as significant as 50 at a leg.
  usage = pd.torques.abs() / pd._limits
  excess = ((usage - soft_fraction).clamp_min(0.) / (1. - soft_fraction)).square()
  return excess[:, pd._leg_idx].amax(1) + excess[:, pd._wheel_idx].amax(1)


def level_roll(env, command_name, half_roll_deg, half_height_m):
  """Reward level two-wheel support at the commanded height, not lying flat."""
  data = env.scene["robot"].data
  gravity = data.projected_gravity_b
  roll = torch.atan2(-gravity[:, 1], -gravity[:, 2])
  height = data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
  target = env.command_manager.get_command(command_name)[:, 2]
  level = torch.reciprocal(1.0 + (roll / math.radians(half_roll_deg)).square())
  at_height = torch.reciprocal(1.0 + ((height - target) / half_height_m).square())
  return _support_score(env) * level * at_height


def leg_alignment(env):
  """Dense signal even when the wheels have not reached the ground yet."""
  cmd = env.command_manager.get_term(COMMAND_NAME)
  pos = cmd.robot.data.body_link_pos_w[:, cmd.leg_bodies]
  down = pos[:, :2] - pos[:, 2:]
  cosine = down[:, :, 2] / down.norm(dim=-1).clamp_min(1e-5)
  return (0.5 + 0.5 * cosine).mean(dim=1)


def reset_mixed(env, env_ids):
  # Runs after the standard PPO reset events; only overwrite sampled rows.
  cmd = env.command_manager.get_term(COMMAND_NAME)
  if not cmd.enabled or cmd.cfg.manual_control:
    return
  mask = torch.rand(len(env_ids), device=env.device) < cmd.cfg.recovery_ratio
  cmd.recovering[env_ids] = mask
  cmd.stable[env_ids] = 0
  cmd.elapsed[env_ids] = 0
  ids = env_ids[mask]
  if ids.numel() == 0:
    return
  rows = torch.randint(len(cmd.poses), (ids.numel(),), device=env.device)
  # Each state belongs to this world, including its origin and randomized dynamics.
  poses = cmd.poses[rows, ids]
  data = cmd.robot.data
  data.write_root_state(poses[:, :13], env_ids=ids)
  q, dq = poses[:, 13:].chunk(2, dim=1)
  data.write_joint_state(q, dq, env_ids=ids)


def startup_failed(env):
  cmd = env.command_manager.get_term(COMMAND_NAME)
  return cmd.recovering & (cmd.elapsed >= cmd.max_steps)


@dataclass(kw_only=True)
class MixedCommandCfg(WheelLegCommandCfg):
  recovery_ratio: float = 0.30
  settle_s: float = 1.2
  starts_per_env: int = 8
  stand_height: float = 0.18
  stable_s: float = 0.5
  max_recovery_s: float = 7.0

  def build(self, env):
    return MixedCommand(self, env)


class MixedCommand(WheelLegCommand):
  def __init__(self, cfg, env):
    self.enabled = False
    super().__init__(cfg, env)
    self.recovering = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
    self.stable = torch.zeros_like(self.recovering, dtype=torch.long)
    self.elapsed = torch.zeros_like(self.stable)
    self.stable_steps = round(cfg.stable_s / env.step_dt)
    self.max_steps = round(cfg.max_recovery_s / env.step_dt)
    self.leg_bodies = [self.robot.body_names.index(name) for name in
                       ("lf0_Link", "rf0_Link", "l_wheel_Link", "r_wheel_Link")]
    self.stand = self.command.new_tensor([0., 0., cfg.stand_height])
    self.metrics["recovery_start"] = torch.zeros_like(self.time_left)
    self.metrics["recovery_ready"] = torch.zeros_like(self.time_left)

  @torch.no_grad()
  def enable(self, poses):
    """Prepare passive landings once, between warmup and the first PPO reset.

    Never step the shared simulator inside a partial reset: doing so would
    advance unrelated episodes and put uncontrolled transitions into PPO.
    The caller performs a full environment reset immediately after this method.
    """
    env = self._env
    sim = env.sim
    data = self.robot.data
    bank = self.command.new_tensor(poses)
    steps = round(self.cfg.settle_s / env.physics_dt)
    count = self.cfg.starts_per_env
    if not 0 < count <= len(bank) or steps < 1:
      raise ValueError('Invalid number of passive starts or settling duration')
    # Sample distinct folded poses per world without a worlds x bank allocation.
    order = torch.randperm(len(bank), device=self.device)
    offset = torch.arange(self.num_envs, device=self.device)
    states = []
    for i in range(count):
      initial = bank[order[(offset + i) % len(bank)]]
      initial[:, :3] += env.scene.env_origins
      sim.reset()
      data.write_root_state(initial[:, :13])
      q = initial[:, 13:]
      data.write_joint_state(q, torch.zeros_like(q))
      # No action_manager.apply_action(): zero policy actions still generate PD torque.
      sim.data.ctrl.zero_()
      sim.forward()
      for _ in range(steps):
        sim.step()
      sim.forward()
      states.append(torch.cat((data.root_link_pose_w, data.root_link_vel_w,
                               data.joint_pos, data.joint_vel), dim=1))
    self.poses = torch.stack(states)
    # Ground contact and soft constraints introduce drift during settling.
    q, dq = self.poses[..., 13:].chunk(2, dim=-1)
    self.poses[..., 13:] = torch.cat(close_chain(q, dq, self.robot.joint_names), dim=-1)
    if not torch.isfinite(self.poses).all():
      raise ValueError('Non-finite physical state during passive recovery initialization')
    self.enabled = True

  def reset(self, env_ids):
    # Parent logs and clears the previous episode's metrics before resampling.
    extras = super().reset(env_ids)
    if self.enabled:
      self.metrics["recovery_start"][env_ids] = self.recovering[env_ids].float()
    return extras

  def _resample_command(self, env_ids):
    super()._resample_command(env_ids)
    if self.enabled and not self.cfg.manual_control:
      self.command[env_ids] = torch.where(self.recovering[env_ids, None], self.stand,
                                          self.command[env_ids])

  def _update_command(self, env_ids):
    if not self.enabled or self.cfg.manual_control or env_ids is not None:
      return
    data = self.robot.data
    height = data.root_link_pos_w[:, 2] - self._env.scene.env_origins[:, 2]
    w = data.root_link_ang_vel_b
    active = self.recovering & (self._env.episode_length_buf > 0)
    ready = (active & _wheel_support(self._env) & _clear_chassis(self._env)
             & ((height - self.cfg.stand_height).abs() < 0.022)
             & (data.projected_gravity_b[:, 2] < -math.cos(0.12))
             & (w[:, :2].abs().amax(1) < 0.5) & (w[:, 2].abs() < 0.3)
             & (data.root_link_lin_vel_b[:, :2].norm(dim=1) < 0.2))
    self.elapsed += active.long()
    self.stable = torch.where(ready, self.stable + 1, 0)
    done = (self.stable >= self.stable_steps) & active
    self.recovering &= ~done
    self.metrics["recovery_ready"][done] = 1.0
    self._resample(done.nonzero().flatten())


def configure_mixed(cfg, ratio):
  """Configure a fresh env config, never the standalone task registry."""
  original = cfg.commands[COMMAND_NAME]
  cfg.commands[COMMAND_NAME] = MixedCommandCfg(**vars(original), recovery_ratio=ratio)
  cfg.events["mixed_start"] = EventTermCfg(func=reset_mixed, mode="reset")
  cfg.terminations["startup_failed"] = TerminationTermCfg(func=startup_failed)
  cfg.scene.sensors = (*cfg.scene.sensors, *(
      ContactSensorCfg(name=name, primary=primary,
                       secondary=ContactMatch(mode="body", pattern="terrain"),
                       fields=("found",), reduce="none", num_slots=1)
      for name, primary in (
          ("startup_wheels", ContactMatch(mode="geom", pattern=WHEELS, entity="robot")),
          ("startup_other", ContactMatch(mode="geom", pattern=".*_geom", entity="robot",
                                         exclude=WHEELS)),
      )
  ))
  cfg.rewards["tracking_lin_vel"].func = supported_lin
  cfg.rewards["tracking_ang_vel"].func = supported_yaw
  cfg.rewards["base_height"] = RewardTermCfg(
      func=track_height, weight=4.5,
      params={"command_name": COMMAND_NAME, "span_m": 0.20, "fine_m": 0.025},
  )
  cfg.rewards["leg_alignment"] = RewardTermCfg(func=leg_alignment, weight=1.0)
  # Both starts share the same objective, with no recovery-mode flag.
  cfg.rewards["motor_overload"] = RewardTermCfg(
      func=motor_overload, weight=-1.5, params={"soft_fraction": 0.70},
  )
  cfg.rewards["level_roll"] = RewardTermCfg(
      func=level_roll, weight=1.5,
      params={"command_name": COMMAND_NAME, "half_roll_deg": 5.0, "half_height_m": 0.05},
  )
