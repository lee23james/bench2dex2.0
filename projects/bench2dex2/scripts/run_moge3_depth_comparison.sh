#!/usr/bin/env bash
# Requires downloaded models, local licensed snapshots, RGB/masks and v1 cache.
# Uses separate MoGe3 environment; never changes hand poses or baseline CAD.
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=4
export FLEX_GEMM_AUTOTUNE_MODE=never
out=runs/moge3_depth_comparison
mkdir -p "$out"
if [[ ! -f "$out/experiment_config.json" ]]; then
  cp configs/moge3_depth_comparison.json "$out/experiment_config.json"
fi
.venv-moge3/bin/python scripts/infer_moge3_comparison.py --model v2 --profile v2 --tokens 2500 > "$out/v2.log" 2>&1
.venv-moge3/bin/python scripts/infer_moge3_comparison.py --model v3 --profile v3 --tokens 2500 --save-step0 > "$out/v3.log" 2>&1
.venv-moge3/bin/python scripts/infer_moge3_comparison.py --model v3 --profile v3_default --tokens 3600 > "$out/v3_default.log" 2>&1
.venv/bin/python scripts/evaluate_moge3_depths.py > "$out/evaluation.log" 2>&1
.venv/bin/python scripts/render_moge3_depths.py > "$out/render.log" 2>&1
.venv/bin/python -m pytest tests -q > "$out/pytest.log" 2>&1
.venv/bin/python scripts/summarize_moge3_depths.py > "$out/summary.log" 2>&1
