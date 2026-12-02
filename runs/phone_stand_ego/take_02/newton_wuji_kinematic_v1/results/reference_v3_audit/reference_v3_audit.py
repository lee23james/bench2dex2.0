"""Offline 41–351 Wuji reference repair and bounded tabletop audit."""

import argparse
from pathlib import Path

import numpy as np
import torch

from eval_step0_scene import config
from eval_suite import launch, write_json
from mvp2_v3_env import TeacherSceneV3
from reference_v2 import NativeGeometry, OUT as V2, read_v2, scan
from replay import sha256
from ring_repair import fit_ring

OUT = Path(__file__).resolve().parent
FIRST, LAST = 41, 351
FRAMES = np.arange(FIRST, LAST + 1)


@torch.inference_mode()
def run(device, *, table_only=False):
    bundle = read_v2()
    active = (bundle[0] >= FIRST) & (bundle[0] <= LAST)
    cfg = config(device, nconmax=512, cuda_graph=False)
    work = OUT / "scene_work"
    work.mkdir(exist_ok=True)
    with launch(cfg, device):
        scene = TeacherSceneV3(cfg, device, 83, 1, work, "E0")
        geometry = NativeGeometry(scene, bundle)
        if table_only:
            from tabletop_audit import audit
            with np.load(OUT / "reference_ring_only.npz", allow_pickle=False) as ref:
                repaired = ref["qpos_kinematic"][active]
            audit(geometry, FRAMES, repaired)
            return
        motions = bundle[1][active]
        depths, tips, distances, fingers, sensors = scan(geometry, motions)
        np.savez_compressed(OUT / "before_scan.npz", frames=FRAMES, depths_mm=depths, tips_m=tips,
                            hook_signed_mm=distances, tray_finger_signed_mm=fingers, tray_sensor_signed_mm=sensors)
        print("min", distances.min(), "below .5", list(zip(FRAMES[distances < .5], distances[distances < .5])))
        repaired, blocks, active_cap, full_cap = fit_ring(geometry, FRAMES, distances)
        after = scan(geometry, repaired[active])
        non_ring = np.setdiff1d(np.arange(repaired.shape[1]), geometry.ring_ids)
        np.testing.assert_array_equal(repaired[:, non_ring], bundle[1][:, non_ring])
        np.testing.assert_allclose(after[3], fingers, atol=1e-5, rtol=0)
        np.testing.assert_allclose(after[4], sensors, atol=1e-5, rtol=0)
        peak = np.abs(np.diff(repaired[active][:, geometry.ring_ids], axis=0)).max(0) * 30.
        full_peak = np.abs(np.diff(repaired[:, geometry.ring_ids], axis=0)).max(0) * 30.
        assert (peak <= active_cap + 1e-6).all() and (full_peak <= full_cap + 1e-6).all()
        assert after[2].min() >= 0
        with np.load(V2 / "reference.npz", allow_pickle=False) as archive:
            fields = {key: archive[key] for key in archive.files}
        fields["qpos_kinematic"] = repaired
        tip_poses = fields["fingertip_pos_world_m"].copy()
        tip_poses[active, 1, 3] = after[1]
        modified_tail = np.flatnonzero((bundle[0] > LAST) & (repaired[:, geometry.ring_ids] != bundle[1][:, geometry.ring_ids]).any(1))
        for idx in modified_tail:
            geometry.on_gpu(repaired[idx])
            tip_poses[idx, 1, 3] = geometry.scene.right.data.body_link_pos_w.torch[0, geometry.tips].cpu().numpy()
        fields["fingertip_pos_world_m"] = tip_poses
        fields["input_reference_sha256"] = np.asarray(sha256(V2 / "reference.npz"))
        np.savez_compressed(OUT / "reference_ring_only.npz", **fields)
        np.savez_compressed(OUT / "ring_scan.npz", frames=FRAMES, before_depth_mm=depths, after_depth_mm=after[0],
                            before_hook_signed_mm=distances, after_hook_signed_mm=after[2],
                            before_tray_signed_mm=fingers, after_tray_signed_mm=after[3],
                            before_sensor_signed_mm=sensors, after_sensor_signed_mm=after[4])
        write_json(OUT / "ring_repair.json", {
            "source_sha256": sha256(V2 / "reference.npz"),
            "candidate_sha256": sha256(OUT / "reference_ring_only.npz"),
            "scope_frames": [FIRST, LAST], "collision_method": "same compiled native meshes + PenetrationMonitor MJWarp crosscheck",
            "ring_joint_order": [bundle[3][i] for i in geometry.ring_ids], "solver_blocks": blocks,
            "frames_below_margin_before": FRAMES[distances < .5].tolist(),
            "frames_below_margin_after": FRAMES[after[2] < .5].tolist(),
            "frames_penetrating_before": FRAMES[distances < 0].tolist(),
            "frames_penetrating_after": FRAMES[after[2] < 0].tolist(),
            "worst_before_signed_mm": float(distances.min()), "worst_before_frame": int(FRAMES[distances.argmin()]),
            "worst_after_signed_mm": float(after[2].min()), "worst_after_frame": int(FRAMES[after[2].argmin()]),
            "original_active_speed_peaks_rad_s": active_cap.tolist(), "repaired_active_speed_peaks_rad_s": peak.tolist(),
            "original_full_source_speed_peaks_rad_s": full_cap.tolist(), "repaired_full_source_speed_peaks_rad_s": full_peak.tolist(),
            "index_thumb_tray_max_change_mm": float(abs(after[3] - fingers).max()),
            "index_thumb_tray_sensor_max_change_mm": float(abs(after[4] - sensors).max()),
            "all_non_ring_joint_channels_bitwise_unchanged": True,
        })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--table-only", action="store_true")
    args = parser.parse_args()
    run(args.device, table_only=args.table_only)
