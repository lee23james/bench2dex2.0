#!/usr/bin/env bash
# Run from any directory on the experimental workstation.
set -eu
cd "$(dirname "$0")/../.."
out=runs/asset_source_ablation
mkdir -p "$out/astra" "$out/visual"
# The archived response is the experimental input. Resampling Astra may change geometry.
test -s "$out/astra/response.txt"
.venv-asset-blender/bin/python scripts/asset_ablation/build_blender.py
(
    source /home/guagua/adadex-hoi/scripts/object_runtime.sh
    export PYTHONPATH="/home/guagua/adadex-hoi/scripts/v2:$PYTHONPATH"
    /home/guagua/adadex-hoi/.venv-object/bin/python scripts/asset_ablation/sam_parts.py
    /home/guagua/adadex-hoi/.venv-object/bin/python scripts/asset_ablation/proxy.py
)
export PYOPENGL_PLATFORM=egl OPENBLAS_NUM_THREADS=1 PYTHONPATH=src
.venv/bin/python scripts/asset_ablation/fit.py
.venv/bin/python scripts/asset_ablation/control.py
.venv/bin/python scripts/asset_ablation/render.py
