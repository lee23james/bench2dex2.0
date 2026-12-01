#!/usr/bin/env bash
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd -- "$here/../../../.." && pwd)"
env_root="$repo/envs/isaac-lab-3.0"
for package in "$env_root"/IsaacLab/source/isaaclab*; do
    export PYTHONPATH="$package${PYTHONPATH:+:$PYTHONPATH}"
done
export PYTHONDONTWRITEBYTECODE=1
cd "$here"
if [[ "${1:-}" == eval || "${1:-}" == eval-case || "${1:-}" == render-eval ]]; then
    exec "$env_root/.port-smoke/bin/python" -u "$here/eval_suite.py" teacher "$@"
fi
exec "$env_root/.port-smoke/bin/python" -u "$here/mvp2_train.py" "$@"
