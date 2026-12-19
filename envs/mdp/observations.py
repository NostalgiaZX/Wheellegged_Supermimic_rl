"""Extra observation terms for the wheel-leg mjlab environment."""

from __future__ import annotations

import math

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


def previous_actions(env, action_name: str = "wheelleg_pd") -> torch.Tensor:
  """Fudan's two previous actions: [A_{t-1}, A_{t-2}] -> (num_envs, 12)."""
  term = env.action_manager.get_term(action_name)
  return term.previous_actions.reshape(env.num_envs, -1)


def contact_heights(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    num_points: int = 77,
) -> torch.Tensor:
  """Fudan-style 77-dim height observations for the flat plane.

  Fudan's plane ``measured_heights`` are exactly zero, so all 77 entries are the
  same clipped base-height value.  The height scale (5.0) is applied by the
  observation term's ``scale``.
  """
  asset = env.scene[asset_cfg.name]
  z = asset.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
  height = torch.clamp(z - 0.5, -1.0, 1.0).unsqueeze(-1)
  return height.expand(-1, num_points)


def base_mass_centered(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg(
        "robot", body_names=("base_Link_del",)
    ),
) -> torch.Tensor:
  """Fudan ``(base_mass - base_mass.mean())`` privileged observation."""
  meta = getattr(env, "_wheelleg_dr", None)
  if meta is not None and "base_mass" in meta:
    mass = meta["base_mass"]
  else:
    asset = env.scene[asset_cfg.name]
    body_global = _base_body_global(asset)
    mass = env.sim.model.body_mass[:, body_global]
  return (mass - mass.mean()).unsqueeze(-1)


def base_com_offset(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg(
        "robot", body_names=("base_Link_del",)
    ),
) -> torch.Tensor:
  """Fudan ``base_com`` is the randomized COM offset added to the base body."""
  asset = env.scene[asset_cfg.name]
  body_global = _base_body_global(asset)
  default_com = env.sim.get_default_field("body_ipos")[body_global].to(
      env.sim.model.body_ipos.device
  )
  return env.sim.model.body_ipos[:, body_global, :] - default_com


def default_dof_pos_offset(env, action_name: str = "wheelleg_pd") -> torch.Tensor:
  """Fudan ``default_dof_pos - raw_default_dof_pos`` for the six active joints."""
  return env.action_manager.get_term(action_name).default_pos_offset


def _base_body_global(asset) -> int:
  if "base_Link_del" in asset.body_names:
    local_body = asset.body_names.index("base_Link_del")
  else:
    local_body = 0
  return int(asset.indexing.body_ids[local_body])


def _first_robot_geom(env, asset_cfg: SceneEntityCfg) -> int:
  asset = env.scene[asset_cfg.name]
  return int(asset.indexing.geom_ids[0])


def friction_coef(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg(
        "robot", geom_names=".*_geom"
    ),
) -> torch.Tensor:
  """Fudan per-environment friction coefficient (all robot geoms share it)."""
  geom_id = _first_robot_geom(env, asset_cfg)
  return env.sim.model.geom_friction[:, geom_id, 0].unsqueeze(-1)


def restitution_coef(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg(
        "robot", geom_names=".*_geom"
    ),
) -> torch.Tensor:
  """Fudan per-environment restitution coefficient.

  The environment's DR event stores the sampled coefficient; deriving it from
  the solver damping ratio is only a fallback for envs without that event.
  """
  meta = getattr(env, "_wheelleg_dr", None)
  if meta is not None and "restitution" in meta:
    return meta["restitution"].reshape(env.num_envs, 1)
  geom_id = _first_robot_geom(env, asset_cfg)
  zeta = env.sim.model.geom_solref[:, geom_id, 1]
  zeta = zeta.clamp(1e-6, 0.999999)
  e = torch.exp(-math.pi * zeta / torch.sqrt(1.0 - zeta * zeta))
  return e.unsqueeze(-1)


def root_height(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
  asset = env.scene[asset_cfg.name]
  z = asset.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
  return z.unsqueeze(-1)
