#!/usr/bin/env bash
# MuJoCo4 compatibility profile; original retargeting algorithms/config retained.
set -euo pipefail
cd "$(dirname "$0")/.."
root="$PWD"
export PYTHONPATH="$PWD/third_party/do-as-i-do/retargeting${PYTHONPATH:+:$PYTHONPATH}"
.venv-retarget-mj4/bin/python -c 'import mujoco,warp,importlib.metadata as m; assert mujoco.__version__=="4.0.1"; assert m.version("warp-lang")=="1.10.1"'
cd "$root/third_party/do-as-i-do/retargeting"
exec "$root/.venv-retarget-mj4/bin/python" launch.py "$@"
