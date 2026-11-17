#!/usr/bin/env bash
# Reproduce the articulated phone-stand adaptation; does not run retargeting.
set -euo pipefail
cd "$(dirname "$0")/.."
py=.venv/bin/python
out=runs/official_components_reprocess
"$py" scripts/reprocess_phone_stand_sam3.py
"$py" scripts/track_phone_stand_bootstapir.py
"$py" scripts/refine_hawor_mesh.py \
  --scene-config configs/phone_stand_oblique_scene.json \
  --initialize runs/palm_orientation_repair/root_restored/hand_meshes_camera.npz \
  --asset-sdf runs/api_collision_repair/asset_sdf --output "$out/refined" \
  --collision-weight 3 --contact-weight 0.3 --left-accel-weight 10 \
  --left-speed-weight 0.1 --left-root-max-deg 20 --left-keypoint-weight 0.25 \
  --left-silhouette-weight 5 --left-masks "$out/sam3/masks.npz" --iterations 400
"$py" scripts/refine_hawor_mesh.py \
  --scene-config configs/phone_stand_oblique_scene.json \
  --initialize "$out/refined/hand_meshes_camera.npz" \
  --asset-sdf runs/api_collision_repair/asset_sdf --output "$out/refined_collision" \
  --collision-weight 15 --collision-margin 0.001 --contact-weight 0.3 \
  --left-accel-weight 10 --left-speed-weight 0.1 --left-root-max-deg 20 \
  --left-keypoint-weight 0.25 --left-silhouette-weight 5 \
  --left-masks "$out/sam3/masks.npz" --iterations 300
"$py" scripts/render_hand_object_meshes.py \
  --scene-config configs/phone_stand_oblique_scene.json \
  --hands "$out/refined_collision/hand_meshes_camera.npz" --output "$out/render_collision" \
  --label 'SAM3 silhouette + collision fit; hidden fingers uncertain'
"$py" scripts/check_dense_hand_object_alignment.py \
  --scene-config configs/phone_stand_oblique_scene.json \
  --raw runs/palm_orientation_repair/trust_refined/hand_meshes_camera.npz \
  --fitted "$out/refined_collision/hand_meshes_camera.npz" \
  --output "$out/dense_audit_collision.json" --start-frame 80 --end-frame 324 --stride 1
