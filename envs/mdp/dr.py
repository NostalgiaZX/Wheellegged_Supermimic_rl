"""Extra domain-randomization events ported from fudan plane config.

- ``geom_restitution``: MuJoCo has no PhysX ``restitution`` field.  We map the
  Fudan coefficient of restitution range ``[0.6, 1.0]`` to the contact solver's
  damping ratio (``geom_solref[..., 1]``) using the under-damped oscillator
  relation ``e = exp(-pi*zeta / sqrt(1 - zeta^2))``.
- ``body_mass_inertia``: Fudan adds uniform(-1, 2) kg to the base body and then
  scales every rigid body's mass and diagonal inertia by uniform(0.9, 1.1) per
  environment.
"""

from __future__ import annotations

import math

import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def _dr_meta(env) -> dict:
  """Per-env randomization metadata exposed to privileged observations."""
  meta = getattr(env, "_wheelleg_dr", None)
  if meta is None:
    meta = {}
    env._wheelleg_dr = meta
  return meta


def _env_ids(env, env_ids: torch.Tensor | None) -> torch.Tensor:
  if env_ids is None:
    return torch.arange(env.num_envs, device=env.device, dtype=torch.long)
  return env_ids.to(env.device, dtype=torch.long)


def _local_ids(cfg_ids, count: int, device) -> torch.Tensor:
  if isinstance(cfg_ids, slice):
    return torch.arange(count, device=device, dtype=torch.long)
  return torch.as_tensor(cfg_ids, device=device, dtype=torch.long)


def geom_restitution(
    env,
    env_ids: torch.Tensor | None,
    restitution_range: tuple[float, float] = (0.6, 1.0),
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> None:
  """Randomize contact restitution per environment via ``geom_solref`` dampratio."""
  asset = env.scene[asset_cfg.name]
  ids = _env_ids(env, env_ids)
  local_geoms = _local_ids(asset_cfg.geom_ids, asset.num_geoms, env.device)
  geom_ids = asset.indexing.geom_ids[local_geoms].to(env.device)

  lo, hi = restitution_range
  e = torch.rand(len(ids), device=env.device) * (hi - lo) + lo
  e = torch.clamp(e, 1e-4, 0.999)  # keep log finite and avoid e=1 singularity
  log_e = torch.log(e)
  zeta = -log_e / torch.sqrt(math.pi**2 + log_e**2)
  zeta = torch.clamp(zeta, min=0.02, max=1.0)
  meta = _dr_meta(env)
  if "restitution" not in meta:
    meta["restitution"] = torch.zeros(
        env.num_envs, device=env.device, dtype=torch.float
    )
  meta["restitution"][ids] = e

  solref = env.sim.model.geom_solref  # (nworld, ngeom, 2)
  solref[ids[:, None], geom_ids[None, :], 1] = zeta[:, None]


def body_mass_inertia(
    env,
    env_ids: torch.Tensor | None,
    added_mass_range: tuple[float, float] = (-1.0, 2.0),
    inertia_range: tuple[float, float] = (0.9, 1.1),
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> None:
  """Randomize robot body mass (base addition) and inertia/mass scaling."""
  asset = env.scene[asset_cfg.name]
  ids = _env_ids(env, env_ids)
  local_bodies = _local_ids(asset_cfg.body_ids, asset.num_bodies, env.device)
  body_ids = asset.indexing.body_ids[local_bodies].to(env.device)

  mass = env.sim.model.body_mass       # (nworld, nbody)
  inertia = env.sim.model.body_inertia  # (nworld, nbody, 3)

  # Fudan: base_bodymass += uniform(added_mass_range).
  if "base_Link_del" in asset.body_names:
    base_local = asset.body_names.index("base_Link_del")
    base_global = int(asset.indexing.body_ids[base_local])
    lo, hi = added_mass_range
    mass[ids, base_global] += torch.rand(len(ids), device=env.device) * (hi - lo) + lo
    # Fudan's privileged obs uses the base mass after the base-mass addition,
    # before the inertia/mass scaling applied below.
    meta = _dr_meta(env)
    if "base_mass" not in meta:
      meta["base_mass"] = torch.zeros(
          env.num_envs, device=env.device, dtype=torch.float
      )
    meta["base_mass"][ids] = mass[ids, base_global].clone()

  # Fudan: every body mass and (diagonal) inertia *= uniform(inertia_range).
  lo, hi = inertia_range
  scales = torch.rand(
      len(ids), len(body_ids), device=env.device
  ) * (hi - lo) + lo
  grid_env = ids[:, None]
  grid_bodies = body_ids[None, :]
  mass[grid_env, grid_bodies] *= scales
  inertia[grid_env, grid_bodies, :] *= scales[:, :, None]
