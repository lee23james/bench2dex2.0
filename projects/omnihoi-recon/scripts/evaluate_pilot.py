"""Same-frame shared-mask/image diagnostics and explicit geometric ablations.

Segmentation masks are shared noisy observations, not test-set ground truth. This
evaluation has no 3D truth and cannot measure a 3D accuracy improvement.
"""
import argparse
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import torch
import trimesh
from omnihoi_recon.common import config, save_json
from omnihoi_recon.geometry import Asset, BODY_NAMES, project, transform
from omnihoi_recon.rasterize import Rasterizer
from compare_pilot import triangle_diagnostics, legacy_object


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="pilot_v1")
    p.add_argument("--stages", nargs="+", default=["unweighted", "dense", "trusted", "refined_dense", "refined_trusted"])
    p.add_argument("--new-only",action="store_true",help="Evaluate only requested stages, not frozen baselines/raw")
    p.add_argument("--output",default="evaluation")
    a = p.parse_args()
    cfg = config()
    run = ROOT / "runs" / a.run
    out = run / a.output
    out.mkdir(exist_ok=True)
    raw = dict(np.load(run / "initialization/wilor_raw.npz"))
    old = dict(np.load(Path(cfg["legacy_baseline"]) / "hands.npz"))
    selected = dict(np.load(Path(cfg["baseline"]) / "hands.npz"))
    newtrack = np.load(run / "objects/articulated_initial.npz")
    ids = raw["source_frame_idx"]
    methods = [("legacy", old, np.load(Path(cfg["legacy_baseline"]) / "object_track.npz")),
               ("selected", selected, np.load(Path(cfg["baseline"]) / "object_track.npz")),
               ("raw", raw, newtrack)]
    if a.new_only:
        methods=[]
    for stage in a.stages:
        filename = run / stage / "hands.npz" if stage.startswith("refined") else run / "initialization" / f"hands_{stage}.npz"
        if filename.exists():
            methods.append((stage, dict(np.load(filename)), newtrack))
    md = np.load(cfg["observation_masks"])
    mmap = {int(f): k for k, f in enumerate(md["frame_indices"])}
    asset = Asset()
    parts = {n: [m for m in asset.meshes[n].split(only_watertight=False, repair=False) if m.is_watertight] for n in BODY_NAMES}
    raster = Rasterizer()
    tensor = lambda x: torch.tensor(x, dtype=torch.float32, device="cuda")
    records = []
    for name, hands, track in methods:
        idx = {int(f): k for k, f in enumerate(hands.get("source_frame_idx", hands.get("frame_indices")))}
        tmap = {int(f): k for k, f in enumerate(track["source_frame_idx"])} if "source_frame_idx" in track else None
        for rawi, f in enumerate(ids):
            f, hi = int(f), idx[int(f)]
            if tmap is None:
                obj, Twc = legacy_object(track, f, asset)
                B = np.eye(4)
                B[:3, :3] = Rotation.from_quat(track["base_pose_world"][f, 3:7]).as_matrix()
                B[:3, 3] = track["base_pose_world"][f, :3]
                cb = track["camera_T_world"][f] @ B
                q = track["object_joint_q_rad"][f]
                K = hands["camera_K"][hi]
            else:
                ti = tmap[f]
                cb, q = track["T_camera_base"][ti], track["object_joint_q_rad"][ti]
                obj = asset.whole(q, cb)
                K = hands["camera_K"]
            poses = asset.poses(q)
            components = []
            for n in BODY_NAMES:
                for m in parts[n]:
                    mm = m.copy()
                    mm.apply_transform(cb @ poses[n])
                    components.append(mm)
            meshlist = [trimesh.Trimesh(hands["vertices_camera_m"][hi, h], hands[f"faces_{side}"], process=False) for h, side in enumerate(["left", "right"])] + [obj]
            renders = []
            with torch.no_grad():
                for m in meshlist:
                    rr = raster(tensor(m.vertices), torch.tensor(m.faces, dtype=torch.int32, device="cuda"), tensor(K))
                    renders.append((rr["depth"][0].cpu().numpy(), rr["face_id"][0].cpu().numpy() >= 0))
            depth = np.stack([np.where(valid, d, np.inf) for d, valid in renders])
            foreground = np.isfinite(depth).any(0)
            labels = depth.argmin(0)
            masks = md["masks"][mmap[f]]
            image = []
            for h in range(3):
                predicted = foreground & (labels == h)
                observed = masks[h]
                # SAM masks can overlap; exclude that uncertain identity region.
                ambiguous = masks.sum(0) > 1
                predicted, observed = predicted & ~ambiguous, observed & ~ambiguous
                union = (predicted | observed).sum()
                dt = cv2.distanceTransform((~observed).astype("uint8"), cv2.DIST_L2, 5)
                image.append({"visible_iou": float((predicted & observed).sum() / max(union, 1)),
                              "predicted_outside_fraction": float((predicted & ~observed).sum() / max(predicted.sum(), 1)),
                              "predicted_to_mask_px": float(dt[predicted].mean()) if predicted.any() else None})
            diagnostics = []
            for h in range(2):
                diag = triangle_diagnostics(meshlist[h], hands["joints_camera_m"][hi, h], obj, components)
                uv = project(hands["vertices_camera_m"][hi, h], K)
                rawuv = project(raw["vertices_camera_m"][rawi, h], raw["camera_K"])
                diag["vs_fresh_raw_pixel_motion_p50_p95"] = np.percentile(np.linalg.norm(uv - rawuv, axis=-1), [50, 95]).tolist()
                worldverts = transform(meshlist[h].vertices, np.linalg.inv(cb))
                diag["below_assumed_table_vertex_fraction"] = float((worldverts[:, 2] < -.002).mean())
                diagnostics.append(diag)
            records.append({"method": name, "source_frame_idx": f, "image": image, "hands": diagnostics})
        save_json(out / "per_frame.json", records)
        print("Evaluated", name, flush=True)
    summary = {}
    for name, _, _ in methods:
        rr = [r for r in records if r["method"] == name]
        summary[name] = {
            "hand_visible_iou_median": float(np.median([r["image"][h]["visible_iou"] for r in rr for h in range(2)])),
            "object_visible_iou_median": float(np.median([r["image"][2]["visible_iou"] for r in rr])),
            "max_sample_penetration_mm_median": float(np.median([r["hands"][h]["max_sample_penetration_mm"] for r in rr for h in range(2)])),
            "max_sample_penetration_mm_worst": float(np.max([r["hands"][h]["max_sample_penetration_mm"] for r in rr for h in range(2)])),
            "penetration_over_1mm_handframes": sum(r["hands"][h]["max_sample_penetration_mm"] > 1 for r in rr for h in range(2)),
            "penetrating_face_area_mm2_median": float(np.median([r["hands"][h]["penetrating_face_area_mm2"] for r in rr for h in range(2)])),
            "closest_tip_gap_mm_median": float(np.median([min(r["hands"][h]["tip_to_object_mm"]) for r in rr for h in range(2)])),
            "crossing_fingers_total": sum(r["hands"][h]["crossing_fingers"] for r in rr for h in range(2)),
            "pixel_motion_median": float(np.median([r["hands"][h]["vs_fresh_raw_pixel_motion_p50_p95"][0] for r in rr for h in range(2)])),
        }
    save_json(out / "summary.json", {"source_frames": ids.tolist(), "methods": summary,
        "observation_masks": cfg["observation_masks"], "segmentation_mode": cfg["segmentation_mode"],
        "limitations": ["Shared segmentation observations are not ground truth or independent of all fitting.",
                         "No continuous collision-free guarantee or measured 3D accuracy.",
                         "Initial object/table gauge is an approximation; table is not independently calibrated."]})
    header = "| Variant | Hand IoU↑ | Object IoU↑ | Sample penetration median/worst mm↓ | >1mm handframes | Penetrating area mm²↓ | Closest fingertip gap mm | Pixel motion px |\n|---|---:|---:|---:|---:|---:|---:|---:|\n"
    lines = []
    for name, r in summary.items():
        lines.append(f"| {name} | {r['hand_visible_iou_median']:.3f} | {r['object_visible_iou_median']:.3f} | {r['max_sample_penetration_mm_median']:.2f}/{r['max_sample_penetration_mm_worst']:.2f} | {r['penetration_over_1mm_handframes']} | {r['penetrating_face_area_mm2_median']:.1f} | {r['closest_tip_gap_mm_median']:.2f} | {r['pixel_motion_median']:.1f} |")
    (out / "measured_results.md").write_text(f"# Same {len(ids)}-frame diagnostics (not 3D accuracy)\n\n" + header + "\n".join(lines) + f"\n\nEntries are medians over {len(ids)*2} hand-frames, except explicit worst/count columns and object IoU over {len(ids)} frames. No claim of collision-free reconstruction.\n")


if __name__ == "__main__":
    main()
