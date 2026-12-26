"""Browser keyboard controls shared by the PPO and LQR players."""
import http
import threading
import time
import urllib.parse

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
  window.setInterval(() => { if (held.size) send(); }, 200);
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
    self._last_http = None
    self.height = float(height)
    self.lin_vel = float(lin_vel)
    self.yaw_vel = float(yaw_vel)
    self.height_rate = float(height_rate)

  def reset(self, height: float) -> None:
    with self._lock:
      self.height = float(height)
      self._keys.clear()
      self._last_http = None

  def set_keys(self, keys) -> None:
    normalized = {str(k).upper() for k in keys if str(k).upper() in KEYS}
    with self._lock:
      self._keys = normalized
      self._last_http = time.monotonic()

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
      if self._last_http is not None and time.monotonic() - self._last_http > 1.0:
        self._keys.clear()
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
