#!/usr/bin/env bash
# CPU-only motion generation. No host Python or GPU required.
set -euo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"
outputs="$repo/motion_generator/outputs"
work=/w/wheellegged_supermimic_rl

if (( $# == 0 )) || [[ $1 == -h || $1 == --help ]]; then
  cat <<'HELP'
Usage: ./scripts/docker_generate_motion.sh {height|jump} --target METERS [options]
  --start METERS     Initial base height (default 0.18)
  --duration SEC     Clip duration (default 2)
  --population N     Candidates per iteration (default 8)
  --iterations N     CEM iterations (default 4)
  --refine N         Force/hip/wheel spline optimization rounds (default 4, 0 disables)
  --seed N           Random seed (default 42)
  --out NAME         New run under motion_generator/outputs/ (default automatic)
Example: ./scripts/docker_generate_motion.sh jump --target 0.05 --out hop_05
HELP
  exit 0
fi

skill=$1
shift
[[ $skill == height || $skill == jump ]] || { echo 'Expected height or jump' >&2; exit 2; }
name="${skill}_$(date +%Y%m%d_%H%M%S)_$$"
args=()
while (( $# )); do
  case $1 in
    --out) name=${2:?Missing output name}; shift 2 ;;
    --out=*) name=${1#*=}; shift ;;
    *) args+=("$1"); shift ;;
  esac
done
name=${name#motion_generator/outputs/}
[[ $name =~ ^[a-zA-Z0-9_-][a-zA-Z0-9_.-]*$ ]] || { echo 'Expected a single run name for --out' >&2; exit 2; }
mkdir -p "$outputs"
[[ ! -e "$outputs/$name" && ! -L "$outputs/$name" ]] || { echo "Output already exists: $outputs/$name" >&2; exit 2; }
out="motion_generator/outputs/$name"
echo "[motion] Output: $out"
docker run --rm --init --network none --user "$(id -u):$(id -g)" \
  -e HOME=/tmp -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 \
  -v "$repo:$work:ro" -v "$outputs:$work/motion_generator/outputs:rw" \
  -w "$work" --entrypoint python wheellegged-supermimic-rl:latest \
  -B -m motion_generator "$skill" "${args[@]}" --out "$out"
echo "[play_lqr] $out/motion.npz"
