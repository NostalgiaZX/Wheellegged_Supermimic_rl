#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/_docker.sh"
DOCKER_BIN="${DOCKER_BIN:-docker}"
"$DOCKER_BIN" compose -f "$ROOT/docker-compose.yml" run --rm smoke
