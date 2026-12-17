#!/usr/bin/env bash
# Shared helper: make sure the wrapper image exists and re-exec via 'sg docker' if needed.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SELF="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
DOCKER_BIN="${DOCKER_BIN:-docker}"
if ! "$DOCKER_BIN" info >/dev/null 2>&1; then
  if getent group docker | cut -d: -f4 | tr ',' '\n' | grep -qx "$(id -un)"; then
    exec sg docker -c "cd $(printf '%q' "$ROOT") && $(printf '%q ' "$SELF" "$@")"
  fi
  echo "ERROR: cannot reach Docker daemon (new login shell or newgrp docker)" >&2
  exit 1
fi
if ! "$DOCKER_BIN" image inspect wheellegged-supermimic-rl:latest >/dev/null 2>&1; then
  echo "[build] creating environment-only wrapper image from supermimic:latest ..."
  "$DOCKER_BIN" build -t wheellegged-supermimic-rl:latest -f "$ROOT/docker/Dockerfile" "$ROOT"
fi
