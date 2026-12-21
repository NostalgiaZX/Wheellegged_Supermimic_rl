#!/usr/bin/env python3
"""Load a PPO checkpoint and play with manual keyboard teleop.

Browser (Viser, default):
  python scripts/play_ppo.py --checkpoint-file logs/.../model_4999.pt
  Open http://localhost:8080, click the keyboard panel, then hold:
      W/S  forward/backward      A/D  turn left/right
      J/K  lower/raise height

Native MuJoCo viewer (needs a display and pynput):
  python scripts/play_ppo.py --checkpoint-file ... --viewer native

Command mapping is applied to the env command [vx, wz, height] while the
policy runs; manual mode keeps the command across env resets.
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
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls  # noqa: E402
from mjlab.utils.torch import configure_torch_backends  # noqa: E402
from mjlab.viewer import NativeMujocoViewer, ViserPlayViewer  # noqa: E402
from tasks.ppo.env_cfg import COMMAND_NAME  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TASK = "Mjlab-Velocity-Flat-WheelLeg"
DEFAULT_HEIGHT = 0.15
from wheelleg_teleop import KEYS, TeleopState, install_teleop_routes


class WheelLegViserViewer(ViserPlayViewer):
  """Display the selected robot's measured motion next to its command."""

  def setup(self) -> None:
    super().setup()
    with self._server.gui.add_folder("Body state · 机体状态"):
      self._body_state_html = self._server.gui.add_html("")
    self._last_body_update = 0.0
    self._body_env_idx = None
    self._update_body_state(time.monotonic())

  def sync_env_to_viewer(self) -> None:
    super().sync_env_to_viewer()
    now = time.monotonic()
    if self._scene.env_idx != self._body_env_idx or now - self._last_body_update >= 0.10:
      self._update_body_state(now)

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
