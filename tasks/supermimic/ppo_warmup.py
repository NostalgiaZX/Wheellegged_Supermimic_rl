"""Differentiable LQR trajectory warmup for the standard wheel-leg PPO policy.

The learned model predicts the next PPO sensor frame and base state from the
same history the policy sees, conditioned on the action and privileged DR
parameters. Only real, non-terminal transitions train the world model. Imagined
rollouts optimize the policy mean; they never populate PPO's rollout storage.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from mjlab.utils.lab_api.math import quat_apply_inverse

from envs.robot_cfg import ACTION_JOINT_NAMES, LEG_JOINT_NAMES
from tasks.ppo.env_cfg import COMMAND_NAME


@dataclass(frozen=True)
class MotionReference:
  fps: float
  commands: np.ndarray
  state: np.ndarray

  @classmethod
  def from_motion(cls, path: Path) -> MotionReference:
    """Load synchronized commands and supervised state targets in PPO order."""
    with np.load(Path(path).expanduser(), allow_pickle=False) as motion:
      def labels(key):
        return [n.decode() if isinstance(n, bytes) else str(n) for n in motion[key]]

      names = labels("joint_names")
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
    rotation, lin, ang = (torch.as_tensor(x, dtype=torch.float32) for x in (quat, lin, ang))
    gravity = quat_apply_inverse(rotation, lin.new_tensor([0., 0., -1.]).expand_as(lin))
    state = np.concatenate((
        quat_apply_inverse(rotation, ang).numpy() * 0.25, gravity.numpy(),
        q[:, [names.index(x) for x in LEG_JOINT_NAMES]],
        dq[:, [names.index(x) for x in ACTION_JOINT_NAMES]] * 0.05,
        quat_apply_inverse(rotation, lin).numpy() * 2.0, pos[:, 2:3] * 10.0,
    ), axis=1)
    return cls(fps, commands[:, [command_names.index(x) for x in ("vx", "wz", "height")]], state)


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
        nn.Linear(125 + 4 + context_dim + 6, 256), nn.ELU(),
        nn.Linear(256, 256), nn.ELU(), nn.Linear(256, 20),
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


def warmup_reference(runner, references: list[MotionReference], steps: int, log_interval: int) -> None:
  """Collect one real step per iteration and update from a small replay window."""
  if steps == 0:
    return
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
  cmd.cfg.manual_control = True
  original_auto_reset = raw.cfg.auto_reset
  raw.cfg.auto_reset = False  # Pick the new clip before resetting and building its observation history.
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

  model = WarmupWorldModel(dr.shape[-1]).to(h.device)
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
      action = actor(obs, stochastic_output=True).clamp(-limit, limit)
      # The action used frame t's command. The observation assembled by step()
      # must carry the command for t+1 (PPO reward isn't used in warmup).
      next_frame = frame + 1
      cmd.command.copy_(commands[next_frame])
      obs, _, dones, _ = env.step(action)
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
      reset_ids = (dones.reshape(-1).bool() | (frame == last_frame)).nonzero().flatten()
      if reset_ids.numel():
        pick(reset_ids)
        obs, _ = raw.reset(env_ids=reset_ids)
        h, base, dr = _snapshot(raw, obs)
      else:
        h, base, dr = next_h, next_base, next_dr

    available = min(step + 1, replay_slots) * n
    ids = torch.randint(available, (min(512, available),), device=h.device)
    ids = ids[replay[-1][ids]]
    if ids.numel() == 0:
      continue
    hist, root, ctx, applied, next_sensor, ref_frame, ref_end = (x[ids] for x in replay[:-1])
    model_loss = F.smooth_l1_loss(model(hist, root, ctx, applied), next_sensor)
    model_opt.zero_grad(set_to_none=True)
    model_loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    model_opt.step()

    # Same supervised velocity-encoder objective as SequencePPO, independent
    # of the actor loss. The shared critic value head is never called here.
    encoder_loss = F.mse_loss(actor.encode(hist), root[:, :3])
    encoder_opt.zero_grad(set_to_none=True)
    encoder_loss.backward()
    nn.utils.clip_grad_norm_(actor.encoder.parameters(), 0.1)
    encoder_opt.step()

    # A short data-only period gives the residual model a chance to learn.
    if step < min(32, steps // 4):
      continue
    model.requires_grad_(False)
    losses = []
    for offset in range(1, 9):
      next_frame = ref_frame + offset
      valid = next_frame <= ref_end
      index = torch.minimum(next_frame, ref_end)
      mean = actor({"actor": hist}).clamp(-limit, limit)
      predicted = model(hist, root, ctx, mean)
      hist, root = model.advance(hist, predicted, mean, scaled_commands[index])
      error = _tracking_loss(predicted, reference_state[index], default_q[ids % n], mean)
      losses.append(torch.where(valid, error, 0.).sum())
    actor_loss = torch.stack(losses).sum() / (ref_end - ref_frame).clamp(max=8).sum()
    actor_opt.zero_grad(set_to_none=True)
    actor_loss.backward()
    nn.utils.clip_grad_norm_(actor.actor.parameters(), 1.0)
    actor_opt.step()
    model.requires_grad_(True)
    if (step + 1) % log_interval == 0 or step + 1 == steps:
      print(f"[LQR warmup {step + 1}/{steps}] world_model={model_loss.item():.5f} "
            f"actor={actor_loss.item():.5f} encoder={encoder_loss.item():.5f}")
  raw.cfg.auto_reset = original_auto_reset
  print(f"[INFO] LQR sample counts in manifest order: {draws.tolist()}")
