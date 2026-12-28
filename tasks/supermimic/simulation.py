"""Per-world model allocation and contact handling for the two-stage runner."""
import mujoco
import torch
from mjlab.managers.event_manager import requires_model_fields

from envs.mdp import dr
from envs.robot_cfg import get_spec
from tasks.ppo.env_cfg import ACTION_NAME


def _training_spec():
  spec = get_spec()
  # Scene attachment discards child options. Leave tolerance to MujocoCfg.
  spec.option.tolerance = mujoco.MjSpec().option.tolerance
  return spec


@requires_model_fields("geom_solref")
def _restitution(env, env_ids, **params):
  dr.geom_restitution(env, env_ids, **params)


@requires_model_fields("body_mass", "body_inertia")
def _mass_inertia(env, env_ids, **params):
  dr.body_mass_inertia(env, env_ids, **params)


@requires_model_fields("geom_friction")
def _surface_friction(env, env_ids, asset_cfg, ranges, buckets, guide_ratio):
  """Sample a surface per world; MuJoCo combines equal-priority friction by max."""
  model = env.sim.mj_model
  planes = (model.geom_type == mujoco.mjtGeom.mjGEOM_PLANE).nonzero()[0]
  if len(planes) != 1 or buckets < 2 or not 0 < guide_ratio <= 1:
    raise ValueError('Expected a single flat terrain and valid friction buckets')
  ids = torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids
  robot = env.scene[asset_cfg.name]
  geoms = robot.indexing.geom_ids[asset_cfg.geom_ids].to(env.device)
  guides = [model.geom(f'robot/usher{i}_Link_geom').id for i in range(1, 5)]
  mu = torch.linspace(*ranges, buckets, device=env.device)[torch.randint(buckets, (len(ids),), device=env.device)]
  friction = env.sim.model.geom_friction
  # Put the minimum material coefficient on the plane; otherwise the default
  # floor (1.0) masks all low-friction samples. Only sliding friction changes.
  friction[ids, int(planes[0]), 0] = ranges[0] * guide_ratio
  friction[ids[:, None], geoms[None, :], 0] = mu[:, None]
  friction[ids[:, None], guides, 0] = (mu * guide_ratio)[:, None]


def configure_simulation(cfg, *, training=False):
  """Only change the copy loaded by train_supermimic, never the PPO registry."""
  # Keep control at 100 Hz while resolving the closed chain at 400 Hz.
  # With refsafe, positive connect time constants are at least 2 * dt.
  cfg.sim.mujoco.timestep = 0.0025
  cfg.decimation = 4
  cfg.scene.entities["robot"].spec_fn = _training_spec
  # Custom DR events must declare their writable fields before graph capture.
  # Otherwise multiple worlds write to a shared, expanded (stride-zero) tensor.
  cfg.events["base_mass_inertia"].func = _mass_inertia
  cfg.events["geom_restitution"].func = _restitution
  if training:
    motor = cfg.actions[ACTION_NAME]
    motor.wheel_speed_gain_range = (0.16, 0.24)
    motor.motor_delay_steps_range = (1, 3)  # 2.5, 5 or 7.5 ms at 400 Hz
    motor.leg_tau_ms_range = (1.5, 3.5)
    motor.wheel_tau_ms_range = (3.0, 8.0)
    friction = cfg.events['wheel_friction']
    friction.func = _surface_friction
    friction.params = dict(asset_cfg=friction.params['asset_cfg'], ranges=(0.5, 1.4),
                           buckets=64, guide_ratio=0.2)
    # The privileged coefficient must refer to the drive tire, not the chassis.
    cfg.observations['critic'].terms['friction'].params['asset_cfg'].geom_names = 'l_wheel_Link_geom'
