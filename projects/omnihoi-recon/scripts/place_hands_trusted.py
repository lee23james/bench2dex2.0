"""Explicit image-constrained extension of pixel-correspondence placement.

Retains the unconstrained paper-guided pilot as a diagnostic. Fit only rigid
placements; do not independently resize hands or load old hand trajectories.
Reject any fit with >10px median or >20px P95 vertex reprojection drift.
"""
import argparse
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
import torch
import trimesh
from omnihoi_recon.common import config, save_json
from omnihoi_recon.geometry import Asset, project
from omnihoi_recon.rasterize import Rasterizer


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="pilot_v1")
    a = p.parse_args()
    run = ROOT / "runs" / a.run
    raw = dict(np.load(run / "initialization/wilor_raw.npz"))
    align = json.loads((run / "scene_alignment.json").read_text())
    table = {r["source_frame_idx"]: r for r in align["table_alignment"]}
    gauge = np.array(align["T_camera_ref_map"])
    md = np.load(config()["observation_masks"])
    mmap = {int(f): k for k, f in enumerate(md["frame_indices"])}
    obj = np.load(run / "objects/articulated_initial.npz")
    omap = {int(f): k for k, f in enumerate(obj["source_frame_idx"])}
    K = raw["camera_K"]
    tensor = lambda x: torch.tensor(x, dtype=torch.float32, device="cuda")
    raster = Rasterizer()
    asset = Asset()
    v, j = raw["vertices_camera_m"].copy(), raw["joints_camera_m"].copy()
    rotations = np.zeros((len(v), 2, 3, 3))
    translations = np.zeros((len(v), 2, 3))
    records = []
    for k, f in enumerate(raw["source_frame_idx"]):
        f = int(f)
        pm = np.load(run / "pointmaps" / f"{f:06d}.npz")
        T = np.array(table[f]["T_ref_frame"])
        points = table[f]["scale"] * pm["points"] @ T[:3, :3].T + T[:3, 3]
        points = align["pointmap_metric_scale"] * points @ gauge[:3, :3].T + gauge[:3, 3]
        oi = omap[f]
        mesh = asset.whole(obj["object_joint_q_rad"][oi], obj["T_camera_base"][oi])
        for h, side in enumerate(["left", "right"]):
            with torch.no_grad():
                rr = raster(tensor(v[k, h]), torch.tensor(raw[f"faces_{side}"], dtype=torch.int32, device="cuda"), tensor(K))
                visible = rr["face_id"][0].cpu().numpy() >= 0
                surf = rr["points"][0].cpu().numpy()
            use = visible & md["masks"][mmap[f], h] & pm["valid"]
            yy, xx = np.nonzero(use)
            if len(xx) < 64:
                rotations[k, h], translations[k, h] = np.eye(3), np.zeros(3)
                records.append({"source_frame_idx": f, "hand": side, "accepted": False,
                                "failure": "insufficient_same_pixel_correspondences_raw_fallback", "correspondences": len(xx)})
                continue
            take = np.linspace(0, len(xx)-1, min(1500, len(xx))).astype(int)
            src, dst = surf[yy[take], xx[take]], points[yy[take], xx[take]]
            _, distance, _ = trimesh.proximity.closest_point(mesh, dst)
            ell = np.linalg.norm(j[k, h, 8] - j[k, h, 7])
            w = np.exp(-2.41 * distance / ell)
            w = np.maximum(w, 1e-4)
            w /= w.mean()
            uv0 = project(v[k, h], K)
            center = j[k, h, 0].copy()
            def motion(points, parameters):
                R = Rotation.from_rotvec(parameters[:3]).as_matrix()
                return (points-center) @ R.T + center + parameters[3:]
            def residual(parameters):
                xyz = (motion(src, parameters)-dst) * np.sqrt(w[:, None]) / .02
                uv = (project(motion(v[k, h], parameters), K)-uv0) / 5.
                prior = np.r_[parameters[:3] / .15, parameters[3:] / .10]
                # Normalize blocks so number of pixels cannot change their weights.
                return np.r_[xyz.ravel()/np.sqrt(len(src)), uv.ravel()/np.sqrt(len(v[k,h])), prior * .1]
            fit = least_squares(residual, np.zeros(6), bounds=(np.r_[np.full(3, -.25), np.full(3, -.08)], np.r_[np.full(3, .25), np.full(3, .08)]),
                                loss="soft_l1", f_scale=.2, max_nfev=80)
            candidate = motion(v[k, h], fit.x)
            pixel = np.linalg.norm(project(candidate, K)-uv0, axis=-1)
            accept = bool(np.median(pixel) <= 10 and np.percentile(pixel, 95) <= 20 and candidate[:, 2].min() > .02)
            pars = fit.x if accept else np.zeros(6)
            R = Rotation.from_rotvec(pars[:3]).as_matrix()
            rotations[k, h], translations[k, h] = R, center - R @ center + pars[3:]
            v[k, h], j[k, h] = motion(v[k,h], pars), motion(j[k,h], pars)
            records.append({"source_frame_idx": f, "hand": side, "accepted": accept,
                "pixel_drift_p50_p95": np.percentile(pixel, [50,95]).tolist(),
                "rotation_rad": pars[:3].tolist(), "translation_at_wrist_m": pars[3:].tolist(),
                "weighted_3d_rms_m": float(np.sqrt(np.mean(w * np.sum((motion(src, pars)-dst)**2, axis=-1))))})
        print("Image-trusted placement", f, flush=True)
    result = dict(raw)
    result.update(vertices_camera_m=v, joints_camera_m=j, placement_R=rotations, placement_t=translations)
    np.savez_compressed(run / "initialization/hands_trusted.npz", **result)
    save_json(run / "initialization/trusted_report.json", {"extension": "image-constrained rigid fit from same-pixel pointmap correspondences",
        "independent_hand_scale": False, "old_hand_loaded": False, "frames": records,
        "note": "This is an explicit robustness extension, not an exact implementation of the paper's similarity-only placement."})


if __name__ == "__main__":
    main()
