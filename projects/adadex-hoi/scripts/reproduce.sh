#!/usr/bin/env bash
set -euo pipefail
cd /home/guagua/adadex-hoi
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=4
export PYOPENGL_PLATFORM=egl
export PYTHONPATH=/home/guagua/bench2dex2/src
.venv-hand/bin/python scripts/infer_wilor.py
.venv-hand/bin/python scripts/run_dyn_stage1.py
.venv-hand/bin/python scripts/align_depth.py --input runs/dyn_stage1/hands_stage1.npz --depth-mode moge1_cadscale --output runs/dyn_depth_moge1
.venv-hand/bin/python scripts/compare_hands.py --aligned runs/dyn_depth_moge1/hands_aligned.npz --output runs/final_comparison --subtitle 'RGB adaptation: MoGe-v1 + shared CAD scale | fixed fingers'
source scripts/object_runtime.sh
.venv-object/bin/python scripts/run_sam3d.py --frame 80
.venv-object/bin/python scripts/run_sam3d.py --frame 240
.venv-object/bin/python scripts/track_rigid_pilot.py
.venv-object/bin/python scripts/render_object_comparison.py
