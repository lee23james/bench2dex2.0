#!/usr/bin/env bash
set -euo pipefail
cd /home/guagua/adadex-hoi
source scripts/object_runtime.sh
export CONDA_PREFIX=/home/guagua/bench2dex2/.cuda-build
export PYTHONUNBUFFERED=1
.venv-object/bin/python scripts/v2/prepare.py
.venv-hand/bin/python scripts/infer_wilor.py
.venv-hand/bin/python scripts/run_dyn_stage1.py
.venv-object/bin/python scripts/v2/generate_fast_reference.py
.venv-object/bin/python scripts/v2/run_velocity.py
.venv-object/bin/python scripts/v2/run_fast.py
.venv-object/bin/python scripts/v2/postprocess_fast.py
.venv-object/bin/python scripts/v2/render_fast_comparison.py
.venv-object/bin/python scripts/run_sam3d.py --frame 80 --output runs/methods_v2/adadex/sam3d_reference
.venv-hand/bin/python scripts/align_depth.py --input runs/dyn_stage1/hands_stage1.npz --depth-mode moge2 --output runs/methods_v2/adadex/hands
.venv-object/bin/python scripts/v2/run_adadex_tracking.py
.venv-object/bin/python scripts/v2/run_gravity.py
.venv-object/bin/python scripts/v2/world_align.py
.venv-object/bin/python scripts/v2/render_adadex.py
.venv-object/bin/python scripts/v2/finalize.py
