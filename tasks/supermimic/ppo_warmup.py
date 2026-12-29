"""Differentiable LQR trajectory warmup for the standard wheel-leg PPO policy.

The learned model predicts the next PPO sensor frame and base state from the
same history the policy sees, conditioned on the action and privileged DR
parameters. Only real, non-terminal transitions train the world model. Imagined
rollouts optimize the policy mean; they never populate PPO's rollout storage.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from mjlab.utils.lab_api.math import quat_apply_inverse

from envs.parallel_kinematics import close_chain
from envs.robot_cfg import ACTION_JOINT_NAMES, LEG_JOINT_NAMES
from tasks.ppo.env_cfg import ACTION_NAME, COMMAND_NAME
from .warmup_critics import HORIZON, MimicValue, RealValueWarmup


@dataclass(frozen=True)
class MotionReference:
  fps: float
  commands: np.ndarray
  state: np.ndarray
  joint_names: tuple[str, ...]
  initial_root: np.ndarray  # unscaled xyz, wxyz, world linear and angular velocity
  initial_joints: np.ndarray  # (2, all joints): positions and velocities

  @classmethod
  def from_motion(cls, path: Path) -> MotionReference:
    """Load synchronized commands and supervised state targets in PPO order."""
    with np.load(Path(path).expanduser(), allow_pickle=False) as motion:
      def labels(key):
        return [n.decode() if isinstance(n, bytes) else str(n) for n in motion[key]]

      names = labels("joint_names")
      if 'action_joint_names' not in motion or tuple(labels('action_joint_names')) != ACTION_JOINT_NAMES:
        raise ValueError(f"Expected parallel LQR motor order {ACTION_JOINT_NAMES}; re-record {path}")
      command_names = labels("command_names")
      fps = float(motion["fps"].item())
      pos = motion["root_pos_w"]
      quat = motion["root_quat_w"]
      lin = motion["root_lin_vel_w"]
      ang = motion["root_ang_vel_w"]
      q, dq = motion["joint_pos"], motion["joint_vel"]
      commands = motion["command"]
      time = motion["time"]
    n = len(pos)
    arrays = (pos, quat, lin, ang, q, dq, commands, time)
    shapes = ((n, 3), (n, 4), (n, 3), (n, 3), (n, len(names)),
              (n, len(names)), (n, len(command_names)), (n,))
    if (n < 2 or not np.isfinite(fps) or fps <= 0
        or len(set(names)) != len(names) or len(set(command_names)) != len(command_names)
        or any(x.shape != shape or not np.isfinite(x).all()
               for x, shape in zip(arrays, shapes, strict=True))
        or not np.allclose(np.linalg.norm(quat, axis=1), 1, atol=1e-4)
        or not np.allclose(np.diff(time), 1 / fps, rtol=1e-3, atol=1e-6)):
      raise ValueError(f"Invalid or unsynchronized LQR trajectory: {path}")
    initial_root = np.concatenate((pos[0], quat[0], lin[0], ang[0]))
    rotation, lin, ang = (torch.as_tensor(x, dtype=torch.float32) for x in (quat, lin, ang))
    gravity = quat_apply_inverse(rotation, lin.new_tensor([0., 0., -1.]).expand_as(lin))
    state = np.concatenate((
        quat_apply_inverse(rotation, ang).numpy() * 0.25, gravity.numpy(),
        q[:, [names.index(x) for x in LEG_JOINT_NAMES]],
        dq[:, [names.index(x) for x in ACTION_JOINT_NAMES]] * 0.05,
        quat_apply_inverse(rotation, lin).numpy() * 2.0, pos[:, 2:3] * 10.0,
    ), axis=1)
    return cls(
        fps, commands[:, [command_names.index(x) for x in ("vx", "wz", "height")]],
        state, tuple(names), initial_root, np.stack((q[0], dq[0])),
    )


def list_motions(source: str | Path) -> list[Path]:
  path = Path(source).expanduser().resolve()
  if path.is_file():
    return [path]
  candidates = sorted(p for p in path.glob("lqr_*.npz") if p.is_file())
  if not candidates:
    raise ValueError(f"No LQR recordings found at {path}; pass an LQR NPZ or recording directory")
  return candidates


class WarmupWorldModel(nn.Module):
  """One control-step residual model over PPO proprioception, vx/vy/vz and z."""

  def __init__(self, context_dim: int) -> None:
    super().__init__()
    self.net = nn.Sequential(
        nn.Linear(125 + 4 + context_dim + 6, 384), nn.ELU(),
        nn.Linear(384, 256), nn.ELU(), nn.Linear(256, 20),
    )
    nn.init.zeros_(self.net[-1].weight)
    nn.init.zeros_(self.net[-1].bias)

  @staticmethod
  def state(history, base):
    frame = history[:, -1]
    return torch.cat((frame[:, :6], frame[:, 9:19], base), dim=-1)

  def forward(self, history, base, context, action):
    features = torch.cat((history.flatten(1), base, context, action), dim=-1)
    return self.state(history, base) + self.net(features)

  @staticmethod
  def advance(history, prediction, action, command):
    # The PPO frame is [ang, gravity, scaled command, q_rel, qvel, action].
    frame = torch.cat((prediction[:, :6], command, prediction[:, 6:16], action), dim=-1)
    return torch.cat((history[:, 1:], frame.unsqueeze(1)), dim=1), prediction[:, 16:]


def _base_state(env, obs):
  base_z = env.scene["robot"].data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
  return torch.cat((obs["critic"][:, :3], (10.0 * base_z).unsqueeze(1)), dim=1)


def _snapshot(env, obs):
  # PPO's privileged tail is [base mass, COM, default pose, friction, restitution].
  return (
      obs["actor"].detach().clone(), _base_state(env, obs).detach().clone(),
      obs["critic"][:, 129:].detach().clone(),
  )


def _tracking_loss(prediction, target, default_q, action):
  # Reference joint angles are absolute; PPO predicts the offset from the
  # per-environment randomized default pose.
  error = prediction - target
  return (
      error[:, 19].square() + error[:, 16:19].square().mean(1)
      + 2.0 * error[:, 3:6].square().mean(1)
      + (error[:, 6:10] + default_q).square().mean(1)
      + error[:, :3].square().mean(1) + error[:, 10:16].square().mean(1)
      + 0.01 * action.square().mean(1)
  )


def use_ppo_commands(env) -> None:
  """Restore the unchanged PPO command sampler before resetting for phase two."""
  env.unwrapped.command_manager.get_term(COMMAND_NAME).cfg.manual_control = False
  env.reset()


@contextmanager
def _reference_resets(raw, references, clip_ids):
  """Override only this env's two reset events, before forward and history backfill."""
  robot = raw.scene["robot"]
  names = tuple(robot.joint_names)
  ordered = []
  for i, ref in enumerate(references):
    if set(ref.joint_names) != set(names):
      raise ValueError(f"LQR clip {i} joint mismatch: {set(ref.joint_names) ^ set(names)}")
    ordered.append(ref.initial_joints[:, [ref.joint_names.index(n) for n in names]])
  roots = raw.scene.env_origins.new_tensor(np.stack([ref.initial_root for ref in references]))
  joints = robot.data.default_joint_pos.new_tensor(np.stack(ordered))
  joints = torch.stack(close_chain(joints[:, 0], joints[:, 1], names), dim=1)

  def reset_root(env, env_ids, **_):
    # index_select returns a copy so adding origins cannot shift the recording.
    state = roots.index_select(0, clip_ids[env_ids])
    state[:, :3] += env.scene.env_origins[env_ids]
    # mjlab converts world angular velocity to the free joint's body frame.
    robot.data.write_root_state(state, env_ids=env_ids)

  def reset_joints(env, env_ids, **_):
    state = joints.index_select(0, clip_ids[env_ids])
    robot.data.write_joint_state(state[:, 0], state[:, 1], env_ids=env_ids)

  base_event = raw.event_manager.get_term_cfg("reset_base")
  joint_event = raw.event_manager.get_term_cfg("reset_robot_joints")
  cmd = raw.command_manager.get_term(COMMAND_NAME)
  old_funcs = base_event.func, joint_event.func
  old_modes = raw.cfg.auto_reset, cmd.cfg.manual_control
  # mjlab calls this hook after reward computation but before observation
  # history advances. Partial resets already have their new command via pick().
  pending = torch.empty_like(cmd.command)
  previous_update = cmd._update_command

  def advance_command(env_ids):
    previous_update(env_ids)
    if env_ids is None:
      cmd.command.copy_(pending)

  try:
    base_event.func, joint_event.func = reset_root, reset_joints
    raw.cfg.auto_reset, cmd.cfg.manual_control = False, True
    cmd._update_command = advance_command
    yield pending
  finally:
    cmd._update_command = previous_update
    base_event.func, joint_event.func = old_funcs
    raw.cfg.auto_reset, cmd.cfg.manual_control = old_modes


def warmup_reference(runner, references: list[MotionReference], steps: int, log_interval: int) -> None:
  """Collect one real step per iteration and update from a small replay window."""
  if steps == 0:
    return
  if not references:
    raise ValueError("Reference warmup requires at least one clip")
  raw = runner.env.unwrapped
  clip_ids = torch.empty(raw.num_envs, device=raw.device, dtype=torch.long)
  with _reference_resets(raw, references, clip_ids) as pending:
    _run_warmup(runner, references, steps, log_interval, clip_ids, pending)


def _run_warmup(runner, references, steps, log_interval, clip_ids, pending):
  env = runner.env
  raw = env.unwrapped
  cmd = raw.command_manager.get_term(COMMAND_NAME)
  if not references or not all(np.isclose(ref.fps * raw.step_dt, 1.0) for ref in references):
    raise ValueError(f"Reference bank must be nonempty and match PPO's {1/raw.step_dt:g} Hz")
  bounds = np.asarray((cmd.cfg.lin_vel_x_range, cmd.cfg.ang_vel_z_range, cmd.cfg.height_range))
  all_commands = np.concatenate([ref.commands for ref in references])
  if np.any(all_commands < bounds[:, 0] - 1e-7) or np.any(all_commands > bounds[:, 1] + 1e-7):
    raise ValueError("Reference commands exceed PPO ranges; refusing to silently clamp the recording")
  limit = env.clip_actions
  if limit is None:
    raise ValueError("Reference warmup requires PPO action clipping")
  n = env.num_envs
  commands = cmd.command.new_tensor(all_commands)
  stops = torch.as_tensor(np.cumsum([len(ref.commands) for ref in references]),
                          device=commands.device, dtype=torch.long)
  starts = torch.cat((stops.new_zeros(1), stops[:-1]))
  frame = torch.empty(n, device=commands.device, dtype=torch.long)
  last_frame = torch.empty_like(frame)
  draws = torch.zeros_like(stops)

  def pick(env_ids):
    clip = torch.randint(len(references), (env_ids.numel(),), device=commands.device)
    clip_ids[env_ids] = clip
    frame[env_ids] = starts[clip]
    last_frame[env_ids] = stops[clip] - 1
    cmd.command[env_ids] = commands[frame[env_ids]]
    draws.scatter_add_(0, clip, torch.ones_like(clip))

  pick(torch.arange(n, device=commands.device))
  obs, _ = env.reset()
  actor = runner.alg.get_policy()
  actor.train()
  h, base, dr = _snapshot(raw, obs)
  if h.shape[1:] != (5, 25) or obs["critic"].shape[-1] != 141:
    raise ValueError("Reference warmup requires the PPO (5,25) actor and 141-D critic layout")

  # Motor DR is sampled once per world, not per episode. Look up replay rows
  # by world ID instead of duplicating the same constants in every replay slot.
  motor_dr = raw.action_manager.get_term(ACTION_NAME).motor_dr_context().detach()
  if motor_dr.shape != (n, 19) or not torch.isfinite(motor_dr).all():
    raise ValueError('Expected 19 finite motor parameters per environment')
  model = WarmupWorldModel(dr.shape[-1] + motor_dr.shape[-1]).to(h.device)
  print(f'[INFO] World model: {model.net[0].in_features} inputs '
        f'(DR: {dr.shape[-1]} physical + {motor_dr.shape[-1]} motor), 20 state outputs')
  mimic = MimicValue(dr.shape[-1]).to(h.device)
  mimic_opt = torch.optim.Adam(mimic.parameters(), lr=2e-4)
  real_value = RealValueWarmup(runner)
  gamma, lam = runner.alg.gamma, runner.alg.lam
  vmax = raw.step_dt / (1.0 - gamma)
  print(f"[INFO] Dual critic warmup: horizon={HORIZON}, real rollout={real_value.length}, "
        f"gamma={gamma}, lambda={lam}")
  reference_state = h.new_tensor(np.concatenate([ref.state for ref in references]))
  command_scale = raw.observation_manager.get_term_cfg("actor", "command").scale
  scaled_commands = commands * torch.as_tensor(command_scale, device=h.device)
  model_opt = torch.optim.Adam(model.parameters(), lr=1e-3)
  actor_opt = torch.optim.Adam(actor.actor.parameters(), lr=3e-4)
  encoder_opt = runner.alg.extra_optimizer
  if encoder_opt is None:
    raise ValueError("Reference warmup requires SequencePPO's velocity encoder optimizer")
  robot = raw.scene["robot"]
  leg_ids, _ = robot.find_joints(list(LEG_JOINT_NAMES), preserve_order=True)
  default_q = robot.data.default_joint_pos[:, leg_ids]
  replay_slots = 16
  replay = [x.new_empty((replay_slots * n, *x.shape[1:])) for x in (
      h, base, dr, h.new_zeros((n, 6)), h.new_zeros((n, 20)),
      frame, last_frame,
      torch.zeros(n, dtype=torch.bool, device=h.device),
  )]
  for step in range(steps):
    with torch.no_grad():
      features = real_value.features(obs)
      action = actor(obs, stochastic_output=True).clamp(-limit, limit)
      # Reward uses command t; advance_command installs t+1 for the next obs.
      next_frame = frame + 1
      pending.copy_(commands[next_frame])
      obs, reward, dones, _ = env.step(action)
      reset = dones.reshape(-1).bool() | (next_frame == last_frame)
      # Bootstrap timeouts/clip truncations from the pre-reset successor only.
      real_value.append(features, reward, obs, raw.reset_terminated, reset)
      next_h, next_base, next_dr = _snapshot(raw, obs)
      next_state = model.state(next_h, next_base)
      fields = (h, base, dr, action, next_state)
      valid = ~dones.reshape(-1).bool()
      for x in fields:
        valid &= torch.isfinite(x).flatten(1).all(1)
      start = (step % replay_slots) * n
      for dst, value in zip(replay, (*fields, frame, last_frame, valid), strict=True):
        dst[start:start + n].copy_(value)
      frame.copy_(next_frame)
      reset_ids = reset.nonzero().flatten()
      if reset_ids.numel():
        pick(reset_ids)
        obs, _ = raw.reset(env_ids=reset_ids)
        h, base, dr = _snapshot(raw, obs)
      else:
        h, base, dr = next_h, next_base, next_dr

    real_value.update(final=step + 1 == steps)
    available = min(step + 1, replay_slots) * n
    ids = torch.randint(available, (min(512, available),), device=h.device)
    ids = ids[replay[-1][ids]]
    if ids.numel() == 0:
      continue
    hist, root, ctx, policy_action, sim_next_state, ref_frame, ref_end = (x[ids] for x in replay[:-1])
    world_ids = ids % n
    model_ctx = torch.cat((ctx, motor_dr[world_ids]), dim=1)
    # The simulator was driven by this pre-PD action, not by the LQR torque.
    model_loss = F.smooth_l1_loss(model(hist, root, model_ctx, policy_action), sim_next_state)
    model_opt.zero_grad(set_to_none=True)
    model_loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    model_opt.step()

    # Keep the encoder's supervised update separate from both value losses.
    encoder_loss = F.mse_loss(actor.encode(hist), root[:, :3])
    encoder_opt.zero_grad(set_to_none=True)
    encoder_loss.backward()
    nn.utils.clip_grad_norm_(actor.encoder.parameters(), 0.1)
    encoder_opt.step()

    # A short data-only period gives the residual model a chance to learn.
    if step < min(32, steps // 4):
      continue
    model.requires_grad_(False)
    mimic.requires_grad_(False)
    inputs, rewards, continuation, masks = [], [], [], []
    alive = torch.ones_like(ref_frame, dtype=hist.dtype)
    ret = torch.zeros_like(alive)
    features = mimic.features(model.state(hist, root), reference_state[ref_frame],
                              hist, ctx, ref_end - ref_frame, raw.step_dt)
    inputs.append(features.detach())
    for offset in range(1, HORIZON + 1):
      next_frame = ref_frame + offset
      valid = next_frame <= ref_end
      index = torch.minimum(next_frame, ref_end)
      mean = actor({"actor": hist}).clamp(-limit, limit)
      predicted = model(hist, root, model_ctx, mean)
      hist, root = model.advance(hist, predicted, mean, scaled_commands[index])
      error = _tracking_loss(predicted, reference_state[index], default_q[world_ids], mean)
      # Positive bounded reward: a failure can't improve return by ending costs.
      imitation = torch.where(valid, raw.step_dt / (1.0 + error), 0.)
      ret = ret + gamma**(offset - 1) * alive * imitation
      # Smooth tilt survival for differentiable imagination; never cross clips.
      survive = torch.sigmoid((-0.1 - predicted[:, 5]) / 0.05) * (next_frame < ref_end)
      alive = alive * survive
      features = mimic.features(predicted, reference_state[index], hist, ctx,
                                ref_end - index, raw.step_dt)
      inputs.append(features.detach())
      rewards.append(imitation.detach())
      continuation.append(survive.detach())
      masks.append(valid)
    # Freeze critic weights but keep the derivative through the predicted state.
    tail = mimic(features).squeeze(-1).clamp(max=vmax)
    actor_loss = -(ret + gamma**HORIZON * alive * tail).mean()
    actor_opt.zero_grad(set_to_none=True)
    actor_loss.backward()
    nn.utils.clip_grad_norm_(actor.actor.parameters(), 1.0)
    actor_opt.step()
    model.requires_grad_(True)
    mimic.requires_grad_(True)
    mimic_loss = mimic.fit_rollout(mimic_opt, inputs, rewards, continuation, masks,
                                    gamma, lam, vmax)
    if (step + 1) % log_interval == 0 or step + 1 == steps:
      value_log = 'pending' if real_value.last_loss is None else f'{real_value.last_loss.item():.5f}'
      print(f"[LQR warmup {step + 1}/{steps}] world_model={model_loss.item():.5f} "
            f"actor={actor_loss.item():.5f} encoder={encoder_loss.item():.5f} "
            f"mimic_critic={mimic_loss.item():.5f} ppo_critic={value_log} "
            f"ppo_value_rollouts={real_value.updates}")
  print(f"[INFO] LQR sample counts in manifest order: {draws.tolist()}")
