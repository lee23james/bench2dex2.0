#!/usr/bin/env bash
# Tested local A/B fallback: same shared workflow dependencies, native MuJoCo3.4.
set -euo pipefail
cd "$(dirname "$0")/.."
root="$PWD"
export PYTHONPATH="$root/third_party/do-as-i-do/retargeting${PYTHONPATH:+:$PYTHONPATH}"
"$root/.venv-retarget-mj34/bin/python" -c 'import mujoco; assert mujoco.__version__=="3.4.0"'
cd "$root/third_party/do-as-i-do/retargeting"
exec "$root/.venv-retarget-mj34/bin/python" launch.py "$@"
