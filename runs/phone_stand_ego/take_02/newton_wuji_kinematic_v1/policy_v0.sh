#!/usr/bin/env bash
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd -- "$here/../../../.." && pwd)"
env_root="$repo/envs/isaac-lab-3.0"
for package in "$env_root"/IsaacLab/source/isaaclab*; do
    export PYTHONPATH="$package${PYTHONPATH:+:$PYTHONPATH}"
done
exec "$env_root/.port-smoke/bin/python" -u "$here/policy_v0.py" "$@"
