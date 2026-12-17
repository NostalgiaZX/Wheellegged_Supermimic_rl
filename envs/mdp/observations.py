"""Extra observation terms for the wheel-leg mjlab environment."""

from __future__ import annotations

import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg


def joint_acc(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
  asset = env.scene[asset_cfg.name]
  return asset.data.joint_acc[:, asset_cfg.joint_ids]


def pd_torques(env, action_name: str = "wheelleg_pd") -> torch.Tensor:
  return env.action_manager.get_term(action_name).torques


def root_height(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
  asset = env.scene[asset_cfg.name]
  z = asset.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
  return z.unsqueeze(-1)
