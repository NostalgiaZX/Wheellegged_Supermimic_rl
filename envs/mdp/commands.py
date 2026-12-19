"""Command generator for the wheel-leg plane task.

Matches ``fudan_rl_wheel_leg/plane`` commands::

    command = [lin_vel_x, ang_vel_yaw, height]

sampled uniformly in ``lin_vel_x=(-2, 2)``, ``ang_vel_yaw=(-2, 2)`` and
``height=(0.10, 0.20)`` every 5 s (``commands.resampling_time``).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from mjlab.managers.command_manager import CommandTerm, CommandTermCfg


@dataclass(kw_only=True)
class WheelLegCommandCfg(CommandTermCfg):
  entity_name: str = "robot"
  lin_vel_x_range: tuple[float, float] = (-3.5, 3.5)
  ang_vel_z_range: tuple[float, float] = (-3.5, 3.5)
  height_range: tuple[float, float] = (0.10, 0.25)
  rel_standing_envs: float = 0.0
  # When True, commands are not randomly resampled (play / manual teleop).
  manual_control: bool = False
  # When True, the viewer shows the browser keyboard-control panel served at
  # /teleop by scripts/play_ppo.py.
  show_keyboard_control: bool = False

  def build(self, env) -> "WheelLegCommand":
    return WheelLegCommand(self, env)


class WheelLegCommand(CommandTerm):
  """Uniform [vx, wz, height] command, body-frame velocity + world z height."""

  cfg: WheelLegCommandCfg

  def __init__(self, cfg: WheelLegCommandCfg, env) -> None:
    super().__init__(cfg, env)
    self.robot = env.scene[cfg.entity_name]
    self._command = torch.zeros(self.num_envs, 3, device=self.device)
    self._command[:, 2] = 0.5 * (cfg.height_range[0] + cfg.height_range[1])
    self.metrics["error_lin_vel"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["error_ang_vel"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["error_height"] = torch.zeros(self.num_envs, device=self.device)
    # Seed initial commands so the first observation is valid.
    self._resample_command(torch.arange(self.num_envs, device=self.device))

  @property
  def command(self) -> torch.Tensor:
    return self._command

  def set_command(
      self,
      lin_vel_x: float,
      ang_vel_z: float,
      height: float,
      env_idx: int | slice = 0,
  ) -> None:
    """Set command directly (used by play-time keyboard/gamepad teleop)."""
    lo, hi = self.cfg.lin_vel_x_range
    self._command[env_idx, 0] = max(lo, min(hi, float(lin_vel_x)))
    lo, hi = self.cfg.ang_vel_z_range
    self._command[env_idx, 1] = max(lo, min(hi, float(ang_vel_z)))
    lo, hi = self.cfg.height_range
    self._command[env_idx, 2] = max(lo, min(hi, float(height)))

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    if self.cfg.manual_control:
      # Play/manual mode keeps the command set by teleop across resets.
      return
    r = torch.empty(len(env_ids), device=self.device)
    self._command[env_ids, 0] = r.uniform_(*self.cfg.lin_vel_x_range)
    self._command[env_ids, 1] = r.uniform_(*self.cfg.ang_vel_z_range)
    self._command[env_ids, 2] = r.uniform_(*self.cfg.height_range)
    if self.cfg.rel_standing_envs > 0.0:
      standing = r.uniform_(0.0, 1.0) <= self.cfg.rel_standing_envs
      self._command[env_ids[standing], :2] = 0.0

  def create_gui(self, name, server, get_env_idx, on_change=None, request_action=None):
    if self.cfg.show_keyboard_control:
      with server.gui.add_folder("Keyboard Teleop", expand_by_default=True):
        server.gui.add_html(
            '<iframe src="/teleop" title="wheel-leg keyboard teleop" '
            'style="width:100%;height:170px;border:0;border-radius:6px;">'
            "</iframe>"
        )
    return

  def _update_metrics(self) -> None:
    max_command_step = max(self.cfg.resampling_time_range) / self._env.step_dt
    vx = self.robot.data.root_link_lin_vel_b[:, 0]
    wz = self.robot.data.root_link_ang_vel_b[:, 2]
    z = self.robot.data.root_link_pos_w[:, 2] - self._env.scene.env_origins[:, 2]
    self.metrics["error_lin_vel"] += (
      torch.abs(self._command[:, 0] - vx) / max_command_step
    )
    self.metrics["error_ang_vel"] += (
      torch.abs(self._command[:, 1] - wz) / max_command_step
    )
    self.metrics["error_height"] += (
      torch.abs(self._command[:, 2] - z) / max_command_step
    )

  def _update_command(self, env_ids: torch.Tensor | None) -> None:
    return
