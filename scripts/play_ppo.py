#!/usr/bin/env python3
"""Load a PPO checkpoint and play with manual keyboard teleop.

Browser (Viser, default):
  python scripts/play_ppo.py --checkpoint-file logs/.../model_4999.pt
  Open http://localhost:8080, press Start recovery, then use the keyboard:
      W/S  forward/backward      A/D  turn left/right
      J/K  lower/raise height

Native MuJoCo viewer (needs a display and pynput):
  python scripts/play_ppo.py --checkpoint-file ... --viewer native

Use --reset-mode standing for ordinary standing playback.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402

import tasks  # noqa: E402,F401  (registers task IDs)
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.managers.event_manager import EventTermCfg  # noqa: E402
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls  # noqa: E402
from mjlab.utils.torch import configure_torch_backends  # noqa: E402
from mjlab.viewer import NativeMujocoViewer, ViserPlayViewer  # noqa: E402
from tasks.ppo.env_cfg import COMMAND_NAME  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TASK = "Mjlab-Velocity-Flat-WheelLeg"
START_HEIGHT = 0.18
from wheelleg_teleop import KEYS, TeleopState, install_teleop_routes
from motion_clips import MotionPanel


def reset_folded(env, env_ids):
  """Run after normal reset but before forward and observation history fill."""
  cmd = env.command_manager.get_term(COMMAND_NAME)
  if not hasattr(cmd, 'play_poses'):
    from tasks.supermimic.recovery_poses import make_startup_bank

    bank = make_startup_bank(env.sim.mj_model, cmd.robot.joint_names, seed=None)
    cmd.play_poses = cmd.command.new_tensor(bank)
    cmd.play_index = torch.full((env.num_envs,), -1, device=env.device, dtype=torch.long)
    cmd.play_stand = cmd.command.new_tensor([0., 0., START_HEIGHT])
  # Draw independently without repeating the previous pose in the same env.
  old = cmd.play_index[env_ids]
  size = len(cmd.play_poses)
  rows = torch.randint(size, old.shape, device=env.device)
  rows = torch.where(old < 0, rows, (old + torch.randint(1, size, old.shape, device=env.device)) % size)
  cmd.play_index[env_ids] = rows
  poses = cmd.play_poses[rows]
  poses[:, :3] += env.scene.env_origins[env_ids]
  cmd.robot.data.write_root_state(poses[:, :13], env_ids=env_ids)
  q = poses[:, 13:]
  cmd.robot.data.write_joint_state(q, torch.zeros_like(q), env_ids=env_ids)
  cmd.command[env_ids] = cmd.play_stand
  if hasattr(cmd, 'teleop'):
    cmd.teleop.reset(START_HEIGHT)


def configure_folded_play(cfg):
  from tasks.supermimic.simulation import configure_simulation

  configure_simulation(cfg)
  cfg.events['play_folded'] = EventTermCfg(func=reset_folded, mode='reset')


class WheelLegViserViewer(ViserPlayViewer):
  """Display the selected robot's measured motion next to its command."""

  def setup(self) -> None:
    super().setup()
    self._folded = 'play_folded' in self.env.unwrapped.cfg.events
    if self._folded:
      with self._server.gui.add_folder('Recovery · 起身测试'):
        button = self._server.gui.add_button('随机姿态 · Reset')
        button.on_click(lambda _: self.request_reset())
        self._start_button = self._server.gui.add_button('开始起身 · Start recovery')
        self._start_button.on_click(lambda _: self.request_action('CUSTOM', 'start_recovery'))
        self._server.gui.add_html('Reset 后电机无力矩，机器人自然落地。点击「开始起身」从当前姿态接管。')
      self._wait_for_start()
    with self._server.gui.add_folder("Body state · 机体状态"):
      self._body_state_html = self._server.gui.add_html("")
    self._last_body_update = 0.0
    self._body_env_idx = None
    self.motion = MotionPanel(self, self.env.unwrapped.command_manager.get_term(COMMAND_NAME))
    self._update_body_state(time.monotonic())

  def _wait_for_start(self):
    raw = self.env.unwrapped
    cmd = raw.command_manager.get_term(COMMAND_NAME)
    cmd.teleop.reset(START_HEIGHT)
    cmd.command[:] = cmd.play_stand
    raw.action_manager.reset(env_ids=torch.arange(raw.num_envs, device=raw.device))
    raw.sim.data.ctrl.zero_()
    self._awaiting_start = True
    self._start_button.disabled = False
    self.resume()
    self._sync_ui_state()

  def _handle_custom_action(self, action, payload):
    if isinstance(payload, tuple) and payload[:1] == ('motion',):
      self.motion.handle(*payload[1:])
      return True
    if self.motion.replay is not None:
      return True
    if payload == 'start_recovery' and self._folded:
      if self._awaiting_start:
        self.env.unwrapped.command_manager.get_term(COMMAND_NAME).teleop.reset(START_HEIGHT)
        self._awaiting_start = False
        self._start_button.disabled = True
        self.resume()
      return True
    return super()._handle_custom_action(action, payload)

  @torch.no_grad()
  def _passive_step(self):
    # A zero policy action still drives the PD controller to its default pose.
    # Bypass PD and episode accounting, but keep real sensor history for takeover.
    raw = self.env.unwrapped
    raw.sim.data.ctrl.zero_()
    for _ in range(raw.cfg.decimation):
      raw.sim.step()
      raw.scene.update(dt=raw.physics_dt)
    raw.sim.forward()
    raw.sim.sense()
    raw.obs_buf = raw.observation_manager.compute(update_history=True)
    self._stats_steps += 1

  def reset_environment(self):
    if hasattr(self, 'motion'):
      if self.motion.replay is not None:
        self.motion.index = 0
        return
      self.motion.finish('reset')
    super().reset_environment()
    if getattr(self, '_folded', False):
      self._wait_for_start()

  def _handle_gui_reset(self, all_envs):
    self.motion.finish('gui_reset')
    super()._handle_gui_reset(all_envs)
    if self._folded:
      self._wait_for_start()

  def _execute_step(self):
    if self.motion.replay is not None:
      return self.motion.advance()
    self.motion.capture()
    if self._folded and self._awaiting_start:
      self._passive_step()
      return True
    ok = super()._execute_step()
    if self.motion.rows is not None and (not ok or self.env.unwrapped.reset_buf[self.motion.env_idx].item()):
      self.motion.finish('episode_end')
    if ok and self._folded and self.env.unwrapped.reset_buf[self._scene.env_idx].item():
      self._wait_for_start()
      return False  # Stop the remaining substeps in this viewer tick.
    return ok

  def sync_env_to_viewer(self) -> None:
    if self.motion.replay is not None:
      self.motion.render()
      return
    super().sync_env_to_viewer()
    now = time.monotonic()
    if self._scene.env_idx != self._body_env_idx or now - self._last_body_update >= 0.10:
      self._update_body_state(now)

  def close(self):
    try:
      if hasattr(self, 'motion'):
        self.motion.finish('close')
    finally:
      super().close()

  def _update_body_state(self, now: float) -> None:
    env = self.env.unwrapped
    idx = self._scene.env_idx
    command_term = env.command_manager.get_term(COMMAND_NAME)
    data = command_term.robot.data
    readings = torch.stack((
        data.root_link_lin_vel_b[idx, 0],
        data.root_link_ang_vel_b[idx, 2],
        data.root_link_pos_w[idx, 2] - env.scene.env_origins[idx, 2],
        *command_term.command[idx],
    )).detach().tolist()
    vx, wz, height, goal_vx, goal_wz, goal_height = readings
    content = (
        f"<b>环境 {idx}</b><br>"
        "<table><tr><th>读数</th><th>实际</th><th>指令</th></tr>"
        f"<tr><td>前进 vx (m/s)</td><td>{vx:+.3f}</td><td>{goal_vx:+.3f}</td></tr>"
        f"<tr><td>偏航 wz (rad/s)</td><td>{wz:+.3f}</td><td>{goal_wz:+.3f}</td></tr>"
        f"<tr><td>机身高度 (m)</td><td>{height:.3f}</td><td>{goal_height:.3f}</td></tr></table>"
    )
    if self._folded:
      pose_id = command_term.play_index[idx].item()
      content += f'<br>起始姿态 #{pose_id} · ' + ('自然落地 · 电机零力矩' if self._awaiting_start else '策略接管')
    if content != self._body_state_html.content:
      self._body_state_html.content = content
    self._last_body_update = now
    self._body_env_idx = idx


def find_latest_checkpoint(root: Path) -> Path:
  log_root = root / "logs" / "rsl_rl" / "wheelleg_plane"
  if not log_root.exists():
    raise FileNotFoundError(f"log directory not found: {log_root}")
  runs = sorted(
      [p for p in log_root.iterdir() if p.is_dir()],
      key=lambda p: p.stat().st_mtime,
      reverse=True,
  )
  for run in runs:
    checkpoints = []
    for p in run.glob("model_*.pt"):
      try:
        step = int(p.stem.split("_")[1])
      except (IndexError, ValueError):
        continue
      checkpoints.append((step, p))
    if checkpoints:
      return max(checkpoints, key=lambda x: x[0])[1]
  raise FileNotFoundError(f"no model_*.pt found under {log_root}")


def start_pynput_listener(state: TeleopState):
  try:
    from pynput import keyboard
  except Exception as exc:
    print("[WARN] native keyboard listener unavailable (pynput):", exc)
    return None

  def char_of(key):
    c = getattr(key, "char", None)
    if isinstance(c, str) and len(c) == 1 and c.upper() in KEYS:
      return c.upper()
    return None

  def on_press(key):
    c = char_of(key)
    if c:
      state.key_down(c)

  def on_release(key):
    c = char_of(key)
    if c:
      state.key_up(c)

  listener = keyboard.Listener(on_press=on_press, on_release=on_release)
  listener.daemon = True
  listener.start()
  return listener


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--task", default=DEFAULT_TASK)
  parser.add_argument(
      "--checkpoint-file",
      default="latest",
      help="Checkpoint path, or 'latest' to use the latest model_*.pt",
  )
  parser.add_argument("--num-envs", type=int, default=1)
  parser.add_argument("--viewer", choices=["viser", "native"], default="viser")
  parser.add_argument('--reset-mode', choices=('folded', 'standing'),
                      default=os.environ.get('PLAY_RESET_MODE', 'folded'))
  parser.add_argument("--device", default=None)
  parser.add_argument("--no-terminations", action="store_true")
  parser.add_argument("--lin-vel", type=float, default=3.5, help="W/S speed m/s")
  parser.add_argument("--yaw-vel", type=float, default=1.5, help="A/D yaw rate rad/s")
  parser.add_argument("--height-rate", type=float, default=0.10, help="J/K height rate m/s")
  args = parser.parse_args()

  configure_torch_backends()
  device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")

  checkpoint = args.checkpoint_file
  if checkpoint in (None, "", "latest"):
    checkpoint = str(find_latest_checkpoint(ROOT))
  if not Path(checkpoint).exists():
    raise FileNotFoundError(f"Checkpoint file not found: {checkpoint}")
  print(f"[INFO] Loading checkpoint: {checkpoint}")

  env_cfg = load_env_cfg(args.task, play=True)
  agent_cfg = load_rl_cfg(args.task)
  if args.no_terminations:
    env_cfg.terminations = {}
  env_cfg.scene.num_envs = args.num_envs
  if args.reset_mode == 'folded':
    configure_folded_play(env_cfg)

  cmd_cfg = env_cfg.commands[COMMAND_NAME]
  cmd_cfg.manual_control = True
  cmd_cfg.show_keyboard_control = args.viewer == "viser"

  env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
  env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
  runner_cls = load_runner_cls(args.task) or MjlabOnPolicyRunner
  runner = runner_cls(env, asdict(agent_cfg), device=device)
  runner.load(
      checkpoint, load_cfg={"actor": True}, strict=True, map_location=device
  )
  policy = runner.get_inference_policy(device=device)

  command_term = env.unwrapped.command_manager.get_term(COMMAND_NAME)
  teleop = TeleopState(
      height=float(command_term.command[0, 2].item()),
      lin_vel=args.lin_vel,
      yaw_vel=args.yaw_vel,
      height_rate=args.height_rate,
  )
  command_term.teleop = teleop
  print(f'[INFO] PPO Play reset={args.reset_mode}, physics_dt={env.unwrapped.physics_dt:g}')

  # Every control step: translate current keys into the env command.
  original_step = env.step

  def manual_step(actions):
    vx, wz, height = teleop.update(float(env.unwrapped.step_dt))
    for i in range(env.unwrapped.num_envs):
      command_term.set_command(vx, wz, height, env_idx=i)
    return original_step(actions)

  env.step = manual_step  # type: ignore[method-assign]

  print(
      "[INFO] Teleop: W/S=forward/back, A/D=left/right, J/K=lower/raise, "
      f"lin_vel={args.lin_vel:g}, yaw_vel={args.yaw_vel:g}, "
      f"height_rate={args.height_rate:g}"
  )
  if args.viewer == "viser":
    install_teleop_routes(teleop)
    print("[INFO] Viser: open http://localhost:8080 and click the keyboard panel")
    WheelLegViserViewer(env, policy).run()
  else:
    listener = start_pynput_listener(teleop)
    try:
      NativeMujocoViewer(env, policy).run()
    finally:
      if listener is not None:
        listener.stop()
  env.close()


if __name__ == "__main__":
  main()
