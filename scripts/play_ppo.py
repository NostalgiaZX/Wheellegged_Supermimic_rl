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
import http
import os
import sys
import threading
import urllib.parse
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
KEYS = set("WSADJK")

TELEOP_HTML = r"""<!doctype html>
<html>
<head>
<meta charset="utf-8">
<style>
  body { margin: 0; padding: 10px 12px; background: #1b1b1b; color: #f1f1f1;
         font: 13px/1.45 system-ui, sans-serif; }
  b { color: #7dd3fc; }
  .hint { color: #bbb; }
  #status { margin-top: 8px; color: #86efac; font-family: ui-monospace, monospace; }
  kbd { display: inline-block; min-width: 14px; padding: 1px 5px; margin: 0 1px;
        border-radius: 4px; background: #333; border: 1px solid #555; text-align: center; }
</style>
</head>
<body tabindex="0">
  <div><b>Click this panel first, then hold keys</b></div>
  <div class="hint">
    <kbd>W</kbd><kbd>S</kbd> 前进/后退 &nbsp;
    <kbd>A</kbd><kbd>D</kbd> 左转/右转 &nbsp;
    <kbd>J</kbd><kbd>K</kbd> 降低/升高
  </div>
  <div id="status">pressed: -</div>
<script>
  const held = new Set();
  const map = new Set(["KeyW", "KeyA", "KeyS", "KeyD", "KeyJ", "KeyK"]);
  let sending = false;
  let pending = false;
  const status = document.getElementById("status");
  function show() {
    status.textContent = "pressed: " + (Array.from(held).map(c => c.slice(3)).join(" ") || "-");
  }
  function send() {
    if (sending) { pending = true; return; }
    sending = true;
    const letters = Array.from(held).map(c => c.slice(3)).join(",");
    fetch("/key?d=" + encodeURIComponent(letters), {cache: "no-store"})
      .catch(() => {}).finally(() => {
        sending = false;
        if (pending) { pending = false; send(); }
      });
  }
  function isFormElement(el) {
    if (!el) return false;
    const tag = (el.tagName || "").toLowerCase();
    return tag === "input" || tag === "textarea" || tag === "select" ||
           el.isContentEditable;
  }
  function onKeyDown(e) {
    if (!map.has(e.code)) return;
    if (isFormElement(e.target)) return;
    // Capture on the parent page too, so Viser's built-in WASD camera
    // shortcuts cannot steal these keys when the 3D canvas has focus.
    e.preventDefault();
    e.stopPropagation();
    e.stopImmediatePropagation();
    if (!held.has(e.code)) { held.add(e.code); show(); send(); }
  }
  function onKeyUp(e) {
    if (!map.has(e.code)) return;
    e.preventDefault();
    e.stopPropagation();
    e.stopImmediatePropagation();
    if (held.delete(e.code)) { show(); send(); }
  }
  function clearHeld() {
    if (held.size) { held.clear(); show(); send(); }
  }
  function attachKeyboard(doc, win) {
    doc.addEventListener("keydown", onKeyDown, true);
    doc.addEventListener("keyup", onKeyUp, true);
    win.addEventListener("blur", clearHeld);
  }
  attachKeyboard(document, window);
  try {
    if (window.parent && window.parent !== window && window.parent.document) {
      attachKeyboard(window.parent.document, window.parent);
    }
  } catch (e) {
    // Cross-origin fallback: clicking this panel still focuses the iframe.
  }
  window.addEventListener("pointerdown", () => window.focus());
  window.addEventListener("pagehide", () => {
    navigator.sendBeacon("/key?d=");
  });
</script>
</body>
</html>
"""


class TeleopState:
  """Thread-safe WSAD/JK key state -> [vx, wz, height] command."""

  def __init__(self, height: float, lin_vel: float, yaw_vel: float, height_rate: float):
    self._lock = threading.Lock()
    self._keys: set[str] = set()
    self.height = float(height)
    self.lin_vel = float(lin_vel)
    self.yaw_vel = float(yaw_vel)
    self.height_rate = float(height_rate)

  def set_keys(self, keys) -> None:
    normalized = {str(k).upper() for k in keys if str(k).upper() in KEYS}
    with self._lock:
      self._keys = normalized

  def key_down(self, key: str) -> None:
    key = key.upper()
    if key not in KEYS:
      return
    with self._lock:
      self._keys.add(key)

  def key_up(self, key: str) -> None:
    with self._lock:
      self._keys.discard(key.upper())

  def update(self, dt: float) -> tuple[float, float, float]:
    with self._lock:
      keys = set(self._keys)
      forward = "W" in keys and "S" not in keys
      backward = "S" in keys and "W" not in keys
      left = "A" in keys and "D" not in keys
      right = "D" in keys and "A" not in keys
      lower = "J" in keys and "K" not in keys
      raise_ = "K" in keys and "J" not in keys
      vx = self.lin_vel if forward else (-self.lin_vel if backward else 0.0)
      wz = self.yaw_vel if left else (-self.yaw_vel if right else 0.0)
      if lower:
        self.height = max(0.10, self.height - self.height_rate * dt)
      elif raise_:
        self.height = min(0.25, self.height + self.height_rate * dt)
      height = self.height
    return vx, wz, height


def install_teleop_routes(state: TeleopState) -> None:
  """Serve /teleop and /key on the same port as Viser.

  Viser's client has no raw keyboard event API.  The viewer embeds an iframe
  pointing at /teleop; that page sends keydown/keyup state to /key, which
  updates TeleopState.  The routes are injected into the websockets HTTP
  request handler used by Viser, so no extra port is required.
  """
  try:
    import websockets.asyncio.server as ws_server
    from websockets.datastructures import Headers
    from websockets.http11 import Response
  except Exception as exc:  # pragma: no cover - only relevant for play
    print("[WARN] cannot install teleop HTTP routes:", exc)
    return

  original_serve = ws_server.serve
  if getattr(original_serve, "_wheelleg_teleop_patch", False):
    return

  def patched_serve(handler, host=None, port=None, *args, **kwargs):
    original_process = kwargs.get("process_request")

    def process_request(connection, request):
      path, _, query = request.path.partition("?")
      if path == "/teleop":
        body = TELEOP_HTML.encode("utf-8")
        headers = Headers([
            ("Content-Type", "text/html; charset=utf-8"),
            ("Content-Length", str(len(body))),
        ])
        return Response(http.HTTPStatus.OK, "OK", headers, body)
      if path == "/key":
        params = urllib.parse.parse_qs(query)
        raw = params.get("d", [""])[0]
        state.set_keys(filter(None, raw.split(",")))
        body = b"ok"
        headers = Headers([
            ("Content-Type", "text/plain"),
            ("Content-Length", str(len(body))),
        ])
        return Response(http.HTTPStatus.OK, "OK", headers, body)
      if original_process is not None:
        return original_process(connection, request)
      return None

    kwargs["process_request"] = process_request
    return original_serve(handler, host, port, *args, **kwargs)

  patched_serve._wheelleg_teleop_patch = True  # type: ignore[attr-defined]
  ws_server.serve = patched_serve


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
  parser.add_argument("--lin-vel", type=float, default=3.0, help="W/S speed m/s")
  parser.add_argument("--yaw-vel", type=float, default=0.5, help="A/D yaw rate rad/s")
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
    ViserPlayViewer(env, policy).run()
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
