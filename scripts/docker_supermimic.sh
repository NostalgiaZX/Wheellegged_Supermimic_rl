#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/_docker.sh"
DOCKER_BIN="${DOCKER_BIN:-docker}"

SM_NUM_ENVS="${SM_NUM_ENVS:-2048}"
SM_MAX_ITERS="${SM_MAX_ITERS:-4000}"
SM_SAVE_INTERVAL="${SM_SAVE_INTERVAL:-1000}"
SM_LOG_INTERVAL="${SM_LOG_INTERVAL:-10}"
SM_RUN_NAME="${SM_RUN_NAME:-wheelleg-sm}"
SM_STAGE_SWITCH_ITER="${SM_STAGE_SWITCH_ITER:-2000}"
SM_RECOVERY_RATIO="${SM_RECOVERY_RATIO:-0.30}"
MOTION_FILE="${MOTION_FILE:-/workspace/wheellegged_supermimic_rl/motion_recordings}"
export SM_NUM_ENVS SM_MAX_ITERS SM_SAVE_INTERVAL SM_LOG_INTERVAL SM_RUN_NAME \
  SM_STAGE_SWITCH_ITER MOTION_FILE WANDB_MODE WANDB_API_KEY
WANDB_MODE="${WANDB_MODE:-offline}"
WANDB_API_KEY="${WANDB_API_KEY:-}"
export WANDB_MODE WANDB_API_KEY

"$DOCKER_BIN" compose -f "$ROOT/docker-compose.yml" run --rm supermimic \
  python scripts/train_supermimic.py \
    --num-envs "$SM_NUM_ENVS" \
    --motion-file "$MOTION_FILE" \
    --run-name "$SM_RUN_NAME" \
    --max-iterations "$SM_MAX_ITERS" \
    --save-interval "$SM_SAVE_INTERVAL" \
    --log-interval "$SM_LOG_INTERVAL" \
    --stage-switch-iter "$SM_STAGE_SWITCH_ITER" \
    --recovery-ratio "$SM_RECOVERY_RATIO"
