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
case "${1:-}" in
    smoke|train) entry=mvp2_v3_train.py ;;
    eval|eval-case|render-eval) entry=mvp2_v3_eval.py ;;
    report) shift; exec "$env_root/.port-smoke/bin/python" -u mvp2_v3_report.py "$@" ;;
    *) printf 'Usage: %s {smoke|train|eval|eval-case|render-eval|report}\n' "$0" >&2; exit 2 ;;
esac
exec "$env_root/.port-smoke/bin/python" -u "$entry" "$@"
