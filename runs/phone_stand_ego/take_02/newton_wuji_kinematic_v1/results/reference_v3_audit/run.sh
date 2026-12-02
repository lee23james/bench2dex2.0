#!/usr/bin/env bash
set -euo pipefail
out="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
scene="$(cd -- "$out/../.." && pwd)"
cd "$scene"
eval_env=../../../../envs/isaac-lab-3.0
for package in "$eval_env"/IsaacLab/source/isaaclab*; do export PYTHONPATH="$package${PYTHONPATH:+:$PYTHONPATH}"; done
export PYTHONPATH="$scene:$PYTHONPATH" PYTHONDONTWRITEBYTECODE=1
exec "$eval_env/.port-smoke/bin/python" -u "$out/reference_v3_audit.py" "$@"
