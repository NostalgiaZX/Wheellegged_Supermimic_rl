"""Simulation and domain randomization for the two-stage runner."""
import mujoco
import torch
from mjlab.managers.event_manager import requires_model_fields
from mjlab.utils.noise import UniformNoiseCfg

from envs.mdp import dr
from envs.robot_cfg import get_spec
from tasks.ppo.env_cfg import ACTION_NAME, COMMAND_NAME


def _configure_training_randomization(cfg):
  """SuperMimic training defaults. Edit ranges here, not in the standalone PPO task."""
  # Physical parameters: sampled once per environment, retained across resets.
  cfg.events['base_com'].params['ranges'] = {
      0: (-0.02, 0.02), 1: (-0.02, 0.02), 2: (-0.02, 0.02),  # x/y/z offsets, m
  }
  cfg.events['base_mass_inertia'].params.update(
      added_mass_range=(-1.0, 2.0),  # kg, base only, before scaling
      inertia_range=(0.9, 1.1),     # shared mass/inertia scale per body
  )
  cfg.events['geom_restitution'].params['restitution_range'] = (0.6, 1.0)
  friction = cfg.events['wheel_friction']
  friction.func = _surface_friction
  friction.params = dict(asset_cfg=friction.params['asset_cfg'], ranges=(0.5, 1.4),
                         buckets=64, guide_ratio=0.2)
  cfg.observations['critic'].terms['friction'].params['asset_cfg'].geom_names = 'l_wheel_Link_geom'

  # Motor gains: independent per actuator. Wheel velocity P replaces generic Kd.
  motor = cfg.actions[ACTION_NAME]
  motor.randomize_kp = True
  motor.kp_scale_range = (0.95, 1.05)
  motor.randomize_kd = True
  motor.kd_scale_range = (0.95, 1.05)
  motor.wheel_speed_gain_range = (0.12, 0.24)
  motor.randomize_torque = True
  motor.torque_scale_range = (0.95, 1.05)
  motor.randomize_default_pos = True
  motor.default_pos_range = (-0.03, 0.03)  # rad

  # Post-PD transport delays are independent per world and motor family.
  motor.randomize_action_delay = False
  motor.delay_ms_range = (0.0, 10.0)  # inactive unless action delay is enabled
  motor.leg_delay_steps_range = (1, 3)    # inclusive: 2.5, 5 or 7.5 ms at 400 Hz
  motor.wheel_delay_steps_range = (1, 3)

  # Independent uniform sensor noise per frame, before observation scaling.
  actor = cfg.observations['actor']
  actor.enable_corruption = True
  for name, amplitude in {
      'base_ang_vel': 0.2,       # rad/s
      'projected_gravity': 0.05,
      'joint_pos': 0.02,         # rad
      'joint_vel': 1.5,          # rad/s
  }.items():
    actor.terms[name].noise = UniformNoiseCfg(n_min=-amplitude, n_max=amplitude)

  # Task sampling, separate from sensor noise. Also bounds the LQR references.
  cmd = cfg.commands[COMMAND_NAME]
  cmd.lin_vel_x_range = (-4.0, 4.0)
  cmd.ang_vel_z_range = (-4.0, 4.0)
  cmd.height_range = (0.10, 0.25)
  cmd.resampling_time_range = (5.0, 5.0)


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
  # Two-stage training and its folded Play mode use pure transport delay only.
  cfg.actions[ACTION_NAME].motor_tau = 0.0
  cfg.scene.entities["robot"].spec_fn = _training_spec
  # Custom DR events must declare their writable fields before graph capture.
  # Otherwise multiple worlds write to a shared, expanded (stride-zero) tensor.
  cfg.events["base_mass_inertia"].func = _mass_inertia
  cfg.events["geom_restitution"].func = _restitution
  if training:
    _configure_training_randomization(cfg)
