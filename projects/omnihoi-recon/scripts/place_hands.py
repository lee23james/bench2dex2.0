"""Pixel-aligned surface correspondence placement (paper Section 3.1).

Shared observation pilot: existing SAM3 masks, actual fresh MoGe3-G/WiLoR.
CAD-scale extension: one clip-wide metric gauge, NOT independent hand scales.
Saves unweighted, weighted, and raw results rather than overwriting them.
"""
import argparse
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt
import torch
import trimesh
from omnihoi_recon.common import config, save_json
from omnihoi_recon.geometry import Asset, similarity, transform, project
from omnihoi_recon.rasterize import Rasterizer


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="pilot_v1")
    p.add_argument("--alignment-only", action="store_true", help="Skip rejected unconstrained hand placements; still fit table/CAD gauge")
    a = p.parse_args()
    cfg = config()
    run = ROOT / "runs" / a.run
    out = run / "initialization"
    raw = dict(np.load(out / "wilor_raw.npz"))
    object_track = np.load(run / "objects/articulated_initial.npz")
    objmap = {int(f): k for k, f in enumerate(object_track["source_frame_idx"])}
    ids = raw["source_frame_idx"]
    K = raw["camera_K"]
    maskdata = np.load(cfg["observation_masks"])
    masks = maskdata["masks"]
    maskmap = {int(f): k for k, f in enumerate(maskdata["frame_indices"])}
    asset = Asset()
    raster = Rasterizer()
    kt = torch.tensor(K, dtype=torch.float32, device="cuda")
    def render(mesh):
        with torch.no_grad():
            r = raster(torch.tensor(mesh.vertices, dtype=torch.float32, device="cuda"),
                       torch.tensor(mesh.faces, dtype=torch.int32, device="cuda"), kt)
        return {k: v[0].cpu().numpy() for k, v in r.items()}
    # Explicit manually selected static tabletop region, not an inferred SAM3.1 mask.
    table = np.zeros((540, 960), np.uint8)
    cv2.fillPoly(table, [np.array([[620, 405], [740, 345], [939, 400], [939, 524], [620, 524]])], 1)
    # Reject pixels occupied by any tracked hand/object in ANY processed frame.
    for f in ids:
        table[masks[maskmap[int(f)]].any(0)] = 0
    table = cv2.erode(table, np.ones((9, 9), np.uint8)).astype(bool)
    ref = np.load(run / "pointmaps" / f"{int(ids[0]):06d}.npz")
    aligned = {}
    table_records = []
    rng = np.random.default_rng(7)
    for f in ids:
        pm = np.load(run / "pointmaps" / f"{int(f):06d}.npz")
        valid = table & pm["valid"] & ref["valid"]
        yy, xx = np.nonzero(valid)
        if len(xx) < 512:
            raise ValueError(f"Insufficient static table correspondences: {f}")
        take = rng.choice(len(xx), min(6000, len(xx)), replace=False)
        src = pm["points"][yy[take], xx[take]]
        dst = ref["points"][yy[take], xx[take]]
        s, T, res, keep = similarity(src, dst, rounds=3, trim=.2)
        aligned[int(f)] = (s, T)
        table_records.append({"source_frame_idx": int(f), "scale": float(s), "T_ref_frame": T.tolist(),
                              "trimmed_rms_map_units": float(np.sqrt(np.mean(res[keep]**2))),
                              "pixels": len(take)})
    cv2.imwrite(str(out / "table_roi.png"), table.astype("uint8") * 255)
    def aligned_points(f):
        with np.load(run / "pointmaps" / f"{f:06d}.npz") as pm:
            s, T = aligned[f]
            return s * pm["points"] @ T[:3, :3].T + T[:3, 3], pm["valid"]
    # Estimate the SINGLE clip-wide metric gauge from current newly fitted CAD.
    # Restrict to visible object pixels and use proper robust Sim3, not vertex indices.
    pairs_src, pairs_dst = [], []
    for f in ids:
        f = int(f)
        k = objmap[f]
        mesh = asset.whole(object_track["object_joint_q_rad"][k], object_track["T_camera_base"][k])
        r = render(mesh)
        pm, valid = aligned_points(f)
        use = masks[maskmap[f], 2] & valid & (r["face_id"] >= 0)
        yy, xx = np.nonzero(use)
        if len(xx) < 100:
            raise ValueError(f"Insufficient object scale support at {f}")
        take = rng.choice(len(xx), min(1500, len(xx)), replace=False)
        pairs_src.append(pm[yy[take], xx[take]])
        pairs_dst.append(r["points"][yy[take], xx[take]])
    scale, gauge, residual, keep = similarity(np.concatenate(pairs_src), np.concatenate(pairs_dst), rounds=3, trim=.2)
    save_json(run / "scene_alignment.json", {"scale_mode": "known_asset_scale",
              "table_mask": "explicit static tabletop polygon, eroded and foreground excluded; not SAM3.1 segmentation",
              "table_alignment": table_records, "pointmap_metric_scale": float(scale),
              "T_camera_ref_map": gauge.tolist(), "object_alignment_rms_m": float(np.sqrt(np.mean(residual[keep]**2))),
              "gauge_source": "current independently fitted known CAD, no previous object trajectory",
              "table_plane_status": "World is initialized by known base PnP; table normal verification pending",
              "limitations": ["Table Sim3 on a near-planar patch may be weakly conditioned.",
                  "Current CAD-scale Sim3 gauge can rotate off original image rays; reprojection drift is reported."]})
    if a.alignment_only:
        print("Scene alignment complete; unconstrained hand placement explicitly skipped", flush=True)
        return
    v = raw["vertices_camera_m"].copy()
    j = raw["joints_camera_m"].copy()
    vu, ju = v.copy(), j.copy()
    placement_R = np.zeros((len(ids), 2, 3, 3))
    placement_t = np.zeros((len(ids), 2, 3))
    records = []
    for k, f in enumerate(ids):
        f = int(f)
        pm, valid = aligned_points(f)
        pm = scale * pm @ gauge[:3, :3].T + gauge[:3, 3]
        oi = objmap[f]
        mesh = asset.whole(object_track["object_joint_q_rad"][oi], object_track["T_camera_base"][oi])
        for h, side in enumerate(["left", "right"]):
            hm = trimesh.Trimesh(v[k, h], raw[f"faces_{side}"], process=False)
            r = render(hm)
            use = masks[maskmap[f], h] & valid & (r["face_id"] >= 0)
            yy, xx = np.nonzero(use)
            if len(xx) < 64:
                raise ValueError(f"Too few pixel-aligned hand correspondences at {f}/{side}")
            take = rng.choice(len(xx), min(4000, len(xx)), replace=False)
            yy, xx = yy[take], xx[take]
            src = r["points"][yy, xx]
            dst = pm[yy, xx]
            s_test, _, _, _ = similarity(src, dst)
            _, T0, res0, keep0 = similarity(src, dst, allow_scale=False)
            vu[k, h] = transform(v[k, h], T0)
            ju[k, h] = transform(j[k, h], T0)
            # The paper weights distance to the object in 3D, not 2D mask distance.
            near, distance, _ = trimesh.proximity.closest_point(mesh, transform(src, T0))
            ell = float(np.linalg.norm(j[k, h, 8] - j[k, h, 7]))
            weights = np.exp(-2.41 * distance / max(ell, 1e-4))
            weights = np.maximum(weights, 1e-12)
            _, T1, res1, keep1 = similarity(src, dst, weights, allow_scale=False)
            # Do not hide a drastic pointmap-induced change; preserve and flag it.
            v[k, h] = transform(v[k, h], T1)
            j[k, h] = transform(j[k, h], T1)
            placement_R[k, h], placement_t[k, h] = T1[:3, :3], T1[:3, 3]
            uv_before = project(raw["vertices_camera_m"][k, h], K)
            uv_after = project(v[k, h], K)
            reproj = np.linalg.norm(uv_after - uv_before, axis=-1)
            # Verify faceID+barycentric corresponds to the actual surface location.
            face = raw[f"faces_{side}"][r["face_id"][yy, xx]]
            bary = r["barycentric"][yy, xx]
            check = (raw["vertices_camera_m"][k, h][face] * bary[..., None]).sum(1)
            bary_error = float(np.max(np.abs(check - src)))
            if bary_error > 1e-5:
                raise ValueError(f"Raster face/barycentric convention mismatch: {bary_error}")
            records.append({"source_frame_idx": f, "hand": side, "correspondences": len(take),
                "individual_scale_diagnostic_only": float(s_test), "shared_scale_applied": True,
                "unweighted_residual_m": float(np.median(res0[keep0])),
                "weighted_residual_m": float(np.median(res1[keep1])),
                "pixel_motion_p50_p95": np.percentile(reproj, [50, 95]).tolist(),
                "barycentric_roundtrip_max_m": bary_error,
                "pointmap_reprojection_warning": bool(np.median(reproj) > 15),
                "distal_phalanx_length_m": ell})
        print("Pixel-aligned dense placement", f, flush=True)
    for name, verts, joints in [("unweighted", vu, ju), ("dense", v, j)]:
        result = dict(raw)
        result.update(vertices_camera_m=verts, joints_camera_m=joints)
        if name == "dense":
            result.update(placement_R=placement_R, placement_t=placement_t)
        np.savez_compressed(out / f"hands_{name}.npz", **result)
    save_json(out / "placement_report.json", {"method": "visible raster faceID+barycentric paired at SAME pointmap pixels",
              "weights": "exp(-2.41 * distance_to_current_object / index_distal_length)",
              "per_hand_scale_optimized": False, "raw_pose_reestimated": True,
              "frames": records, "status": "diagnostic initialization; not yet contact-refined"})


if __name__ == "__main__":
    main()
