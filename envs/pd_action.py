"""PD control action term for the wheel-leg robot.

Parallel motor action semantics:

    6 raw actions -> [lf0_Joint, l20_Joint, l_wheel_Joint,
                       rf0_Joint, r20_Joint, r_wheel_Joint]

    leg joints (index 0, 1, 3, 4):   position PD
        q_target = q_default + pos_action_scale * a
        tau      = kp * (q_target - q) - kd * qd
    wheel joints (index 2, 5):       velocity PD
        v_target = vel_action_scale * a
        tau      = kd * (v_target - qd)          (kp = 0)

Torques are clipped to the URDF effort limits (legs 50 Nm, wheels 5 Nm) and
written as effort targets to the six motor actuators.  PD is evaluated every
physics substep from the current joint state, exactly like the original env.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from mjlab.managers.action_manager import ActionTerm, ActionTermCfg

from .parallel_kinematics import close_chain
from .robot_cfg import (
  ACTION_JOINT_NAMES,
  LEG_ACTION_INDICES,
  LEG_KD,
  LEG_KP,
  LEG_TORQUE_LIMIT,
  POS_ACTION_SCALE,
  VEL_ACTION_SCALE,
  WHEEL_ACTION_INDICES,
  WHEEL_KD,
  WHEEL_KP,
  WHEEL_TORQUE_LIMIT,
)


@dataclass(kw_only=True)
class WheelLegPDActionCfg(ActionTermCfg):
  """Configuration of the 6-DoF PD action term."""

  joint_order: tuple[str, ...] = ACTION_JOINT_NAMES
  action_dim: int = len(ACTION_JOINT_NAMES)
  leg_action_indices: tuple[int, ...] = LEG_ACTION_INDICES
  wheel_action_indices: tuple[int, ...] = WHEEL_ACTION_INDICES
  pos_action_scale: float = POS_ACTION_SCALE
  vel_action_scale: float = VEL_ACTION_SCALE
  leg_kp: float = LEG_KP
  leg_kd: float = LEG_KD
  wheel_kp: float = WHEEL_KP
  wheel_kd: float = WHEEL_KD
  leg_torque_limit: float = LEG_TORQUE_LIMIT
  wheel_torque_limit: float = WHEEL_TORQUE_LIMIT

  # Fudan plane domain randomization (randomized once per env at init).
  randomize_kp: bool = True
  kp_scale_range: tuple[float, float] = (0.95, 1.05)
  randomize_kd: bool = True
  kd_scale_range: tuple[float, float] = (0.95, 1.05)
  randomize_torque: bool = True
  torque_scale_range: tuple[float, float] = (0.95, 1.05)
  randomize_default_pos: bool = True
  default_pos_range: tuple[float, float] = (-0.03, 0.03)
  randomize_action_delay: bool = False
  delay_ms_range: tuple[float, float] = (0.0, 10.0)

  # --- First-order motor model + motor torque-command delay (initial placeholders).
  # Torque output follows  d(tau)/dt = (tau_cmd_delayed - tau) / motor_tau.
  # Set motor_tau <= 0 or motor_delay_ms <= 0 to disable. Values are initial
  # placeholders; identify them from real motor step-response data.
  motor_tau: float = 0.01          # seconds (~16 Hz bandwidth)
  motor_delay_ms: float = 5.0      # milliseconds (~1 physics step at dt=0.005)
  # Optional per-world distributions. None keeps the legacy fixed model.
  wheel_speed_gain_range: tuple[float, float] | None = None
  motor_delay_steps_range: tuple[int, int] | None = None
  leg_tau_ms_range: tuple[float, float] | None = None
  wheel_tau_ms_range: tuple[float, float] | None = None

  def build(self, env) -> "WheelLegPDAction":
    return WheelLegPDAction(self, env)


class WheelLegPDAction(ActionTerm):
  """Position PD on legs, velocity PD on wheels; outputs joint effort targets."""

  cfg: WheelLegPDActionCfg

  def __init__(self, cfg: WheelLegPDActionCfg, env) -> None:
    super().__init__(cfg, env)

    joint_ids, joint_names = self._entity.find_joints(
      list(cfg.joint_order), preserve_order=True
    )
    if tuple(joint_names) != tuple(cfg.joint_order):
      raise RuntimeError(
        f"joint order mismatch: got {joint_names}, expected {cfg.joint_order}"
      )
    self._joint_ids = torch.tensor(joint_ids, dtype=torch.long, device=self.device)
    self._joint_names = tuple(joint_names)
    self._dim = len(joint_ids)
    assert self._dim == cfg.action_dim == len(ACTION_JOINT_NAMES)

    self._raw_actions = torch.zeros(
      self.num_envs, self._dim, device=self.device, dtype=torch.float
    )
    # Two previous policy actions, ordered [t-1, t-2].  This mirrors Fudan's
    # ``last_actions[:, :, 0:2]`` privileged-observation terms.
    self._previous_actions = torch.zeros(
      self.num_envs, 2, self._dim, device=self.device, dtype=torch.float
    )
    self._default_joint_pos = self._entity.data.default_joint_pos[
      :, self._joint_ids
    ].clone()

    # --- Fudan plane DR: gains / torque scale / default pose (once per env). ---
    kp = torch.zeros(self._dim, device=self.device, dtype=torch.float)
    kd = torch.zeros(self._dim, device=self.device, dtype=torch.float)
    limits = torch.zeros(self._dim, device=self.device, dtype=torch.float)
    leg_idx = torch.tensor(cfg.leg_action_indices, dtype=torch.long, device=self.device)
    wheel_idx = torch.tensor(
      cfg.wheel_action_indices, dtype=torch.long, device=self.device
    )
    kp[leg_idx] = cfg.leg_kp
    kd[leg_idx] = cfg.leg_kd
    limits[leg_idx] = cfg.leg_torque_limit
    kp[wheel_idx] = cfg.wheel_kp
    kd[wheel_idx] = cfg.wheel_kd
    limits[wheel_idx] = cfg.wheel_torque_limit

    kp_env = kp.unsqueeze(0).expand(self.num_envs, -1).clone()
    kd_env = kd.unsqueeze(0).expand(self.num_envs, -1).clone()
    if cfg.randomize_kp:
      lo, hi = cfg.kp_scale_range
      kp_env *= torch.rand_like(kp_env) * (hi - lo) + lo
    if cfg.randomize_kd:
      lo, hi = cfg.kd_scale_range
      kd_env *= torch.rand_like(kd_env) * (hi - lo) + lo
    if cfg.wheel_speed_gain_range is not None:
      # Speed-loop P gain replaces (not multiplies) the generic Kd sample.
      lo, hi = cfg.wheel_speed_gain_range
      if not 0 < lo <= hi:
        raise ValueError('Expected a positive wheel speed gain range')
      kd_env[:, wheel_idx] = kd_env.new_empty((self.num_envs, len(wheel_idx))).uniform_(lo, hi)
    torque_scale = torch.ones_like(kp_env)
    if cfg.randomize_torque:
      lo, hi = cfg.torque_scale_range
      torque_scale *= torch.rand_like(torque_scale) * (hi - lo) + lo
    self._kp = kp_env
    self._kd = kd_env
    self._torque_scale = torque_scale
    self._limits = limits.unsqueeze(0).expand(self.num_envs, -1)
    self._leg_idx = leg_idx
    self._wheel_idx = wheel_idx

    # Default pose randomization: per env & per active joint, same as Fudan
    # ``default_dof_pos += uniform(-0.03, 0.03)``. Write it back into the
    # entity so reset events and joint_pos_rel observations use the same pose.
    if cfg.randomize_default_pos:
      lo, hi = cfg.default_pos_range
      offset = torch.rand_like(self._default_joint_pos) * (hi - lo) + lo
      self._default_pos = self._default_joint_pos + offset
    else:
      self._default_pos = self._default_joint_pos.clone()
    self._entity.data.default_joint_pos[:, self._joint_ids] = self._default_pos
    # Defaults are randomized once per world. Cache the matching passive state
    # here so partial resets need no solver or extra simulation steps.
    data = self._entity.data
    q, dq = close_chain(data.default_joint_pos, data.default_joint_vel, self._entity.joint_names)
    data.default_joint_pos.copy_(q)
    data.default_joint_vel.copy_(dq)
    self._pos_target = self._default_pos.clone()
    self._vel_target = torch.zeros_like(self._raw_actions)
    self._torques = torch.zeros_like(self._raw_actions)

    # Action delay FIFO (physics substeps, same convention as Fudan).
    self._delay_enabled = bool(cfg.randomize_action_delay)
    if self._delay_enabled:
      dt = float(env.physics_dt)
      lo_ms, hi_ms = cfg.delay_ms_range
      max_steps = int(torch.tensor(hi_ms / 1000.0 / dt).ceil().item())
      min_steps = float(lo_ms / 1000.0 / dt)
      max_f = float(hi_ms / 1000.0 / dt)
      lag = torch.rand(self.num_envs, device=self.device) * (max_f - min_steps) + min_steps
      self._delay_idx = torch.round(lag).long().clamp(0, max_steps)
      self._action_fifo = torch.zeros(
          self.num_envs, max_steps + 1, self._dim, device=self.device
      )
    else:
      self._delay_idx = torch.zeros(
          self.num_envs, dtype=torch.long, device=self.device
      )
      self._action_fifo = None

    # --- First-order motor response + torque-command delay. ---
    self._physics_dt = float(env.physics_dt)
    self._motor_tau = float(cfg.motor_tau)
    self._motor_alpha = (
        1.0 - math.exp(-self._physics_dt / self._motor_tau)
        if self._motor_tau > 0.0
        else 1.0
    )
    self._motor_tau_ms = None
    if cfg.leg_tau_ms_range is not None or cfg.wheel_tau_ms_range is not None:
      if self._motor_tau <= 0:
        raise ValueError('Randomized response requires the first-order motor model')
      self._motor_tau_ms = self._raw_actions.new_full(self._raw_actions.shape, self._motor_tau * 1000)
      for indices, bounds in ((leg_idx, cfg.leg_tau_ms_range), (wheel_idx, cfg.wheel_tau_ms_range)):
        if bounds is not None:
          lo, hi = bounds
          if not 0 < lo <= hi:
            raise ValueError('Expected a positive motor time constant range')
          # One time constant per motor family per world, shared left/right.
          self._motor_tau_ms[:, indices] = self._raw_actions.new_empty((self.num_envs, 1)).uniform_(lo, hi)
      self._motor_alpha = -torch.expm1(-1000.0 * self._physics_dt / self._motor_tau_ms)
    self._motor_torque = torch.zeros_like(self._raw_actions)
    motor_delay_steps = (
        int(round(cfg.motor_delay_ms / 1000.0 / self._physics_dt))
        if cfg.motor_delay_ms > 0.0
        else 0
    )
    self._motor_delay_steps = max(0, motor_delay_steps)
    self._motor_lag = None
    if cfg.motor_delay_steps_range is not None:
      lo, hi = cfg.motor_delay_steps_range
      if not 0 <= lo <= hi:
        raise ValueError('Expected nonnegative motor delay steps')
      self._motor_delay_steps = hi  # FIFO capacity, not the sampled delay.
      self._motor_lag = torch.randint(lo, hi + 1, (self.num_envs, 1, 1), device=self.device)
    if self._motor_delay_steps > 0:
      self._motor_torque_fifo = torch.zeros(
          self.num_envs, self._motor_delay_steps + 1, self._dim,
          device=self.device,
      )
    else:
      self._motor_torque_fifo = None

    # SuperMimic's extract_action_scale_offset() reads ``scale`` and ``_offset``.
    # Legs: position action scale + default pose offset; wheels: velocity scale.
    scale = torch.zeros(self._dim, device=self.device, dtype=torch.float)
    scale[leg_idx] = cfg.pos_action_scale
    scale[wheel_idx] = cfg.vel_action_scale
    offset = self._default_pos[0].clone()
    offset[wheel_idx] = 0.0
    self._scale = scale
    self._offset = offset

  # ActionTerm interface.
  @property
  def scale(self) -> torch.Tensor:
    return self._scale

  @property
  def action_dim(self) -> int:
    return self._dim

  @property
  def raw_action(self) -> torch.Tensor:
    return self._raw_actions

  @property
  def joint_ids(self) -> torch.Tensor:
    return self._joint_ids

  @property
  def joint_names(self) -> tuple[str, ...]:
    return self._joint_names

  @property
  def torques(self) -> torch.Tensor:
    """Current clipped PD torques, shape (num_envs, 6)."""
    return self._torques

  def motor_dr_context(self) -> torch.Tensor:
    """19 fixed per-world motor features for the training-only dynamics model.

    Gains and torque factors are fractional deviations from nominal. Time
    constants and transport lag are in physics steps, not seconds. A disabled
    lag or instantaneous motor is represented by zero.
    """
    legs, wheels = self._leg_idx, self._wheel_idx
    tau_ms = self._motor_tau_ms
    if tau_ms is None:
      tau_ms = self._kp.new_full((self.num_envs, 2), max(0., self._motor_tau) * 1000.)
    else:
      tau_ms = torch.cat((tau_ms[:, legs[:1]], tau_ms[:, wheels[:1]]), dim=1)
    lag = (self._kp.new_full((self.num_envs, 1), self._motor_delay_steps)
           if self._motor_lag is None else self._motor_lag[:, :, 0].to(self._kp))
    return torch.cat((
        self._kp[:, legs] / self.cfg.leg_kp - 1.,
        self._kd[:, legs] / self.cfg.leg_kd - 1.,
        self._kd[:, wheels] / self.cfg.wheel_kd - 1.,
        self._torque_scale - 1., tau_ms / (1000. * self._physics_dt), lag,
    ), dim=1)

  @property
  def previous_actions(self) -> torch.Tensor:
    """Previous two raw actions: (num_envs, 2, 6), [t-1, t-2]."""
    return self._previous_actions

  @property
  def default_pos_offset(self) -> torch.Tensor:
    """Randomized default-pose offset, shape (num_envs, 6)."""
    return self._default_pos - self._default_joint_pos

  @property
  def position_targets(self) -> torch.Tensor:
    return self._pos_target

  @property
  def velocity_targets(self) -> torch.Tensor:
    return self._vel_target

  def _make_targets(self, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # Position targets: q_default + scale * a; wheels have kp=0 (target unused).
    pos_target = self._default_pos + actions * self.cfg.pos_action_scale
    pos_target[:, self._wheel_idx] = self._default_pos[:, self._wheel_idx]
    # Velocity targets: scale * a; leg velocities are zero (pure damping).
    vel_target = actions * self.cfg.vel_action_scale
    vel_target[:, self._leg_idx] = 0.0
    return pos_target, vel_target

  def process_actions(self, actions: torch.Tensor) -> None:
    # Shift before installing the new action: at observation time after the
    # step, slot 0 is A_{t-1} and slot 1 is A_{t-2} (Fudan last_actions).
    self._previous_actions[:, 1].copy_(self._previous_actions[:, 0])
    self._previous_actions[:, 0].copy_(self._raw_actions)
    self._raw_actions[:] = actions
    self._pos_target, self._vel_target = self._make_targets(actions)

  def apply_actions(self) -> None:
    if self._delay_enabled:
      # FIFO: index 0 is the newest action; lag=0 uses the current action.
      self._action_fifo[:, 1:, :].copy_(self._action_fifo[:, :-1, :])
      self._action_fifo[:, 0, :].copy_(self._raw_actions)
      gather_idx = self._delay_idx.view(-1, 1, 1).expand(-1, 1, self._dim)
      actions = torch.gather(self._action_fifo, 1, gather_idx).squeeze(1)
    else:
      actions = self._raw_actions
    self._pos_target, self._vel_target = self._make_targets(actions)

    q = self._entity.data.joint_pos[:, self._joint_ids]
    qd = self._entity.data.joint_vel[:, self._joint_ids]
    tau_cmd = self._kp * (self._pos_target - q) + self._kd * (self._vel_target - qd)
    tau_cmd = tau_cmd * self._torque_scale
    tau_cmd = torch.clamp(tau_cmd, -self._limits, self._limits)

    # Motor torque-command delay (pure transport delay at physics substeps).
    if self._motor_torque_fifo is not None:
      previous = self._motor_torque_fifo[:, :-1, :]
      # With a multi-substep delay the source overlaps the destination.
      if self._motor_delay_steps > 1:
        previous = previous.clone()
      self._motor_torque_fifo[:, 1:, :].copy_(previous)
      self._motor_torque_fifo[:, 0, :].copy_(tau_cmd)
      if self._motor_lag is None:
        tau_cmd = self._motor_torque_fifo[:, self._motor_delay_steps, :]
      else:
        tau_cmd = self._motor_torque_fifo.gather(1, self._motor_lag.expand(-1, 1, self._dim)).squeeze(1)

    # First-order motor response (exact zero-order-hold discretization).
    if self._motor_tau > 0.0:
      self._motor_torque.add_(self._motor_alpha * (tau_cmd - self._motor_torque))
      tau = torch.clamp(self._motor_torque, -self._limits, self._limits)
    else:
      tau = tau_cmd
    self._torques[:] = tau
    self._entity.set_joint_effort_target(tau, joint_ids=self._joint_ids)

  def reset(self, env_ids=None) -> None:
    if env_ids is None:
      env_ids = slice(None)
    self._raw_actions[env_ids] = 0.0
    self._previous_actions[env_ids] = 0.0
    self._pos_target[env_ids] = self._default_pos[env_ids]
    self._vel_target[env_ids] = 0.0
    self._torques[env_ids] = 0.0
    self._motor_torque[env_ids] = 0.0
    if self._action_fifo is not None:
      self._action_fifo[env_ids] = 0.0
    if self._motor_torque_fifo is not None:
      self._motor_torque_fifo[env_ids] = 0.0
