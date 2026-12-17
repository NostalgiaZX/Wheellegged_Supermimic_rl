#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/_docker.sh"
DOCKER_BIN="${DOCKER_BIN:-docker}"
TASK="${TASK:-Mjlab-Velocity-Flat-WheelLeg}"
CHECKPOINT_FILE="${CHECKPOINT_FILE:-latest}"
PLAY_NUM_ENVS="${PLAY_NUM_ENVS:-1}"
PLAY_VIEWER="${PLAY_VIEWER:-viser}"
export TASK CHECKPOINT_FILE PLAY_NUM_ENVS PLAY_VIEWER
"$DOCKER_BIN" compose -f "$ROOT/docker-compose.yml" run --rm --service-ports play
