#!/usr/bin/env bash
# Requires existing frozen reconstruction, licensed MANO, and verified MoGe-v1.
# No robot or retargeting stages. Pointmap inference resumes existing frames.
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=4
out=runs/hoi_method_comparison
mkdir -p "$out"
LD_LIBRARY_PATH="$PWD/.cuda-build/lib:${LD_LIBRARY_PATH:-}" \
  .venv-hawor/bin/python scripts/hoi_native_shape_ablation.py > "$out/native_shape.log" 2>&1
.venv/bin/python scripts/hoi_official_pointmaps.py > "$out/pointmaps.log" 2>&1
.venv/bin/python scripts/compare_hoi_methods.py prepare > "$out/prepare.log" 2>&1
.venv/bin/python scripts/compare_hoi_methods.py stages > "$out/stages.log" 2>&1
.venv/bin/python scripts/compare_hoi_methods.py align > "$out/alignment.log" 2>&1
.venv/bin/python scripts/validate_official_hoi_alignment.py > "$out/official_validation.log" 2>&1
.venv/bin/python scripts/compare_hoi_methods.py alignment > "$out/alignment_render.log" 2>&1
.venv/bin/python scripts/refine_hawor_mesh.py \
  --scene-config runs/articulated_temporal_reprocess/final_scene.json \
  --output "$out/rigid_only" --lock-finger-pose \
  --collision-margin .001 --left-accel-weight 10 --left-speed-weight .1 \
  --pose-accel-weight 10 --pose-speed-weight .5 --left-root-max-deg 20 \
  --left-keypoint-weight .25 --left-silhouette-weight 5 \
  --left-masks runs/official_components_reprocess/sam3/masks.npz \
  --observation-masks runs/official_components_reprocess/sam3/masks.npz \
  --iterations 700 --collision-weight 20 --contact-weight .8 > "$out/rigid_only.log" 2>&1
.venv/bin/python scripts/compare_hoi_methods.py rigid > "$out/rigid_render.log" 2>&1
.venv/bin/python scripts/summarize_hoi_methods.py > "$out/summary.log" 2>&1
