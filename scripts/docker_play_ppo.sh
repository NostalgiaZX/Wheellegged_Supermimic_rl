#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/_docker.sh"
DOCKER_BIN="${DOCKER_BIN:-docker}"
TASK="${TASK:-Mjlab-Velocity-Flat-WheelLeg}"
CHECKPOINT_FILE="${CHECKPOINT_FILE:-latest}"
PLAY_NUM_ENVS="${PLAY_NUM_ENVS:-1}"
PLAY_VIEWER="${PLAY_VIEWER:-viser}"
# By default, free port 8080 from the previous wheel-leg play container.
# Only containers from this project's play service/image are stopped; if an
# unrelated process/container owns the port, fail instead of killing it.
PLAY_KILL_PORT="${PLAY_KILL_PORT:-1}"
PLAY_PORT=8080
export TASK CHECKPOINT_FILE PLAY_NUM_ENVS PLAY_VIEWER

if [[ "$PLAY_KILL_PORT" == "1" ]]; then
  mapfile -t play_port_containers < <(
    "$DOCKER_BIN" ps --format '{{.ID}}\t{{.Names}}\t{{.Image}}\t{{.Ports}}' |
      awk -F'\t' -v p="$PLAY_PORT" '$4 ~ (":" p "->") {print $0}'
  )
  for entry in "${play_port_containers[@]}"; do
    IFS=$'\t' read -r cid cname image ports <<< "$entry"
    if [[ "$image" == "wheellegged-supermimic-rl:latest" ||
          "$cname" == wheellegged-supermimic-rl-play-run-* ||
          "$cname" == "wheelleg-play" ]]; then
      echo "[play] stopping existing viewer container $cname ($cid) on port $PLAY_PORT"
      "$DOCKER_BIN" rm -f "$cid" >/dev/null
    else
      echo "ERROR: port $PLAY_PORT is occupied by $cname ($image); refusing to kill unrelated container" >&2
      exit 1
    fi
  done
fi

"$DOCKER_BIN" compose -f "$ROOT/docker-compose.yml" run --rm --service-ports play
