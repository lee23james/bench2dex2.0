#!/usr/bin/env bash
# Prepared environments/weights plus existing SAM3, BootsTAPIR and CAD inputs.
set -euo pipefail
cd "$(dirname "$0")/.."
root="$PWD"
py=.venv/bin/python
out=runs/articulated_temporal_reprocess
mkdir -p "$out/logs"
for stage in detect inference slam infiller export; do
  LD_LIBRARY_PATH="$root/.cuda-build/lib:${LD_LIBRARY_PATH:-}" \
    .venv-hawor/bin/python scripts/run_hawor_chain.py "$stage" > "$out/logs/hawor_$stage.log" 2>&1
done
# Scene JSONs retain the exact known camera/CAD/contact-phase assumptions.
"$py" scripts/refresh_articulated_constraints.py --scene-config "$out/newhand_scene.json"
"$py" scripts/prepare_mesh_contact_targets.py --scene-config "$out/newhand_scene.json"
common=(--collision-margin 0.001 --left-accel-weight 10 --left-speed-weight 0.1
        --pose-accel-weight 10 --pose-speed-weight 0.5 --left-root-max-deg 20
        --left-keypoint-weight 0.25 --left-silhouette-weight 5
        --left-masks runs/official_components_reprocess/sam3/masks.npz
        --observation-masks runs/official_components_reprocess/sam3/masks.npz --iterations 700)
"$py" scripts/refine_hawor_mesh.py --scene-config "$out/newhand_scene.json" \
  --output "$out/newhand/refined" --collision-weight 15 --contact-weight 0.3 "${common[@]}"
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 "$py" scripts/fit_articulated_tapir.py \
  --hands "$out/newhand/refined/hand_meshes_camera.npz" --output "$out/object_final"
"$py" scripts/initialize_contact_shift.py --hands "$out/newhand/refined/hand_meshes_camera.npz" \
  --proposal "$out/object_final/contact_translation_proposal.npz" --output "$out/contact_initialized.npz"
"$py" scripts/refresh_articulated_constraints.py --scene-config "$out/final_scene.json"
"$py" scripts/prepare_mesh_contact_targets.py --scene-config "$out/final_scene.json"
"$py" scripts/refine_hawor_mesh.py --scene-config "$out/final_scene.json" \
  --initialize "$out/contact_initialized.npz" --output "$out/final/refined" \
  --collision-weight 20 --contact-weight 0.8 "${common[@]}"
"$py" scripts/render_hand_object_meshes.py --scene-config "$out/final_scene.json" \
  --hands "$out/final/refined/hand_meshes_camera.npz" --output "$out/final/render" \
  --label 'Full HaWoR + part tracks + temporal/contact fit; estimated hidden fingers'
"$py" scripts/check_dense_hand_object_alignment.py --scene-config "$out/final_scene.json" \
  --raw runs/official_components_reprocess/refined_collision/hand_meshes_camera.npz \
  --fitted "$out/final/refined/hand_meshes_camera.npz" --output "$out/final/dense_audit.json" \
  --start-frame 80 --end-frame 324 --stride 1
