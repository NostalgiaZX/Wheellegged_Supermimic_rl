#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/_docker.sh"
DOCKER_BIN="${DOCKER_BIN:-docker}"
SM_NUM_ENVS="${SM_NUM_ENVS:-64}" SM_MAX_ITERS="${SM_MAX_ITERS:-2000}" SM_SAVE_INTERVAL="${SM_SAVE_INTERVAL:-1000}" SM_LOG_INTERVAL="${SM_LOG_INTERVAL:-10}" SM_RUN_NAME="${SM_RUN_NAME:-wheelleg-sm}" SM_TASK="${SM_TASK:-Supermimic-GenCoord-WheelLeg}"
MOTION_FILE="${MOTION_FILE:-/workspace/wheellegged_supermimic_rl/resources/motions/wheelleg_standing_100fps.npz}"
export SM_NUM_ENVS SM_MAX_ITERS SM_SAVE_INTERVAL SM_LOG_INTERVAL SM_RUN_NAME SM_TASK MOTION_FILE
"$DOCKER_BIN" compose -f "$ROOT/docker-compose.yml" run --rm supermimic
