#!/usr/bin/env bash
# CPU-only foreground player; only the recordings directory is writable.
set -euo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"
params="${repo%/*}/Wheel-Legged-Robot-2026/app/chassis_parameter"
port="${LQR_PORT:-8082}"
replace="${LQR_KILL_PORT:-${PLAY_KILL_PORT:-1}}"
[[ $port =~ ^[1-9][0-9]{0,4}$ ]] && (( port <= 65535 )) || { echo 'Invalid LQR_PORT (expected 1..65535)' >&2; exit 2; }
[[ $replace == 0 || $replace == 1 ]] || { echo 'LQR_KILL_PORT must be 0 or 1' >&2; exit 2; }
record_dir="$repo/lqr_recordings"
mkdir -p "$record_dir"
[[ -w "$record_dir" && -x "$record_dir" ]] || { echo "Recording directory is not writable: $record_dir" >&2; exit 1; }
gain_mount=()
if [[ -f "$params/national_gold.h" ]]; then
  gain_mount=(-v "$params:/w/Wheel-Legged-Robot-2026/app/chassis_parameter:ro")
else
  echo '[lqr] No live controller gain file; NPZ playback is still available.' >&2
fi
mode=()
if [[ ${LQR_DETACH:-0} == 1 ]]; then mode=(-d); fi
# Match the host port (not the internal 8082). Never stop a container on
# image alone: PPO, training and reference viewers can all share this image.
containers=$(docker ps --no-trunc --format '{{.ID}}\t{{.Names}}\t{{.Image}}\t{{.Ports}}')
old=''
while IFS=$'\t' read -r id name image ports; do
  [[ $ports =~ :${port}-\>[0-9]+/tcp ]] || continue
  if [[ $replace != 1 || $name != "wheelleg-lqr-$port" || $image != wheellegged-supermimic-rl:latest ]]; then
    echo "Port $port is in use by $name ($image); not stopping it." >&2; exit 1
  fi
  mount=$(docker inspect --format '{{range .Mounts}}{{if eq .Destination "/w/wheellegged_supermimic_rl"}}{{.Source}}{{end}}{{end}}' "$id")
  cmd=$(docker inspect --format '{{range .Config.Cmd}}{{println .}}{{end}}' "$id")
  if [[ $mount != "$repo" || ${cmd%%$'\n'*} != scripts/play_lqr.py ]]; then
    echo "Port $port: $name is not this checkout's LQR player; refusing to stop it." >&2; exit 1
  fi
  old=$id
done <<< "$containers"
if [[ -n $old ]]; then
  echo "[lqr] Replacing previous LQR player on $port; unsaved recording buffers are lost." >&2
  docker stop "$old" >/dev/null
fi
listeners=$(ss -H -ltn "sport = :$port")
if [[ -n $listeners ]]; then
  echo "TCP port $port is still occupied; refusing to kill a host process. Choose another LQR_PORT." >&2; exit 1
fi
exec docker run "${mode[@]}" --rm --init --name "wheelleg-lqr-$port" -e PYTHONDONTWRITEBYTECODE=1 \
  --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -p "127.0.0.1:$port:8082" \
  -v "$repo:/w/wheellegged_supermimic_rl:ro" \
  --mount "type=bind,source=$record_dir,target=/recordings" \
  "${gain_mount[@]}" \
  -w /w/wheellegged_supermimic_rl --entrypoint python wheellegged-supermimic-rl:latest \
  scripts/play_lqr.py --host 0.0.0.0 --port 8082 --record-dir /recordings "$@"
