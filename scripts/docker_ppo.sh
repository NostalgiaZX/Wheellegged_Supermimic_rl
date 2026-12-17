#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/_docker.sh"
DOCKER_BIN="${DOCKER_BIN:-docker}"
NUM_ENVS="${NUM_ENVS:-1024}" MAX_ITERS="${MAX_ITERS:-5000}" SAVE_INTERVAL="${SAVE_INTERVAL:-100}" RUN_NAME="${RUN_NAME:-wheelleg-ppo}" TASK="${TASK:-Mjlab-Velocity-Flat-WheelLeg}"
export NUM_ENVS MAX_ITERS SAVE_INTERVAL RUN_NAME TASK
"$DOCKER_BIN" compose -f "$ROOT/docker-compose.yml" run --rm ppo
