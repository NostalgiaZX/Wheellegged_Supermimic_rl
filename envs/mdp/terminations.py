"""Termination terms ported from the fudan plane task."""

from __future__ import annotations

import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg


class SustainedBadOrientation:
  """Fudan's ``projected_gravity[:,2] > -0.1`` must hold for 1 s to fail.

  Legacy code::

      fail_buf = projected_gravity[:, 2] > -0.1
      self.fail_buf *= fail_buf
      self.fail_buf += fail_buf
      reset if fail_buf > fail_to_terminal_time_s / dt

  i.e. the robot is only terminated when the tilt has persisted for
  ``fail_to_terminal_time_s`` (1 s default).
  """

  def __init__(self, cfg, env) -> None:
    self._gravity_z_threshold = float(
        cfg.params.get("gravity_z_threshold", -0.1)
    )
    self._fail_time_s = float(cfg.params.get("fail_time_s", 1.0))
    self._steps = max(1, int(round(self._fail_time_s / env.step_dt)))
    self._buf = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)
    self._asset_cfg = cfg.params.get(
        "asset_cfg", SceneEntityCfg("robot")
    )

  def __call__(self, env, **kwargs) -> torch.Tensor:
    del kwargs
    asset = env.scene[self._asset_cfg.name]
    fail = asset.data.projected_gravity_b[:, 2] > self._gravity_z_threshold
    # \`buf = (buf + fail) * fail\`  ->  consecutive failure counter.
    self._buf = torch.where(
        fail, self._buf + 1, torch.zeros_like(self._buf)
    )
    return self._buf > self._steps

  def reset(self, env_ids=None) -> None:
    if env_ids is None:
      env_ids = slice(None)
    self._buf[env_ids] = 0
