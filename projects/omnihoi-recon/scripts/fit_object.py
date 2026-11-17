"""Independent articulated-CAD initialization from existing 2D observations.

No previous object trajectory/hand result is loaded. Reuses measured CAD and
approximate 2D annotations, which are not held-out ground truth. A single
camera/base gauge is fitted, then two main hinges; hook state stays unknown.
"""
import argparse
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import cv2
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from omnihoi_recon.common import config, save_json, sha256
from omnihoi_recon.geometry import Asset, project, transform


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="pilot_v1")
    p.add_argument("--folded-prior", action="store_true", help="Honor annotated stationary folded intervals before interpolating")
    a = p.parse_args()
    cfg = config()
    run = ROOT / "runs" / a.run
    out = run / "objects"
    out.mkdir(exist_ok=True)
    ann = json.loads(Path(cfg["object_2d_annotations"]).read_text())
    asset = Asset()
    K = np.array(json.loads((run / "camera.json").read_text())["K_px"])
    calibration = ann["calibration"]
    local = np.array(calibration["base_local_xyz_m"], dtype=np.float64)
    obs = np.array(calibration["base_xy_px"], dtype=np.float64)
    ok, r, t = cv2.solvePnP(local, obs, K, None, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        raise ValueError("Base PnP failed")
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = cv2.Rodrigues(r)[0], t[:, 0]
    if np.min(transform(local, T)[:, 2]) <= 0:
        raise ValueError("Base PnP produced negative depth")
    # Reserve two already-existing manual annotations; they are NOT independent
    # of the legacy method but are unused by this new object angle fit.
    heldout = {185, 270}
    observed = [k for k in ann["keyframes"] if k["frame"] not in heldout]
    qrecords = []
    for item in observed:
        def residual(q):
            poses = asset.poses(np.r_[q, 0, 0])
            predictions, targets = [], []
            for name, xy in item["points"].items():
                feature = ann["features"][name]
                point = transform(np.array(feature["local_xyz_m"])[None], T @ poses[feature["body"]])
                predictions.append(project(point, K)[0])
                targets.append(xy)
            return (np.array(predictions) - targets).ravel()
        candidates = []
        for guess in [[.01, .01], [.6, .1], [1.1, .6], [.8, 1.2], [1.5, 1.5]]:
            result = least_squares(residual, guess, bounds=(0, np.deg2rad([100., 100.])), loss="soft_l1", f_scale=5)
            candidates.append(result)
        best = min(candidates, key=lambda z: z.cost)
        qrecords.append({"source_frame_idx": item["frame"], "q_rad": best.x.tolist(),
                         "median_residual_px": float(np.median(np.linalg.norm(residual(best.x).reshape(-1, 2), axis=-1))),
                         "observation_count": len(item["points"]), "underconstrained": len(item["points"]) < 3})
    qids = np.array([r["source_frame_idx"] for r in qrecords])
    qvalues = np.array([r["q_rad"] for r in qrecords])
    ids = np.load(run / "timebase.npz")["source_frame_idx"]
    if a.folded_prior:
        # This is an explicit existing 2D/visual interval prior, not a new measurement.
        controls = {int(f): q for f, q in zip(qids, qvalues)}
        for interval in ann.get("folded_prior_intervals", []):
            start, end = interval["start_frame"], interval["end_frame"]
            controls = {f: q for f, q in controls.items() if not start <= f <= end}
            controls[start] = controls[end] = np.deg2rad(interval["main_pose_prior_deg"])
        qids = np.array(sorted(controls))
        qvalues = np.array([controls[int(f)] for f in qids])
    q = np.full((len(ids), 4), np.nan)
    q[:, :2] = PchipInterpolator(qids, qvalues, axis=0)(ids)
    prior_used = np.zeros(len(ids), bool)
    if a.folded_prior:
        for interval in ann.get("folded_prior_intervals", []):
            rows = (ids >= interval["start_frame"]) & (ids <= interval["end_frame"])
            q[rows, :2] = np.deg2rad(interval["main_pose_prior_deg"])
            prior_used |= rows
    valid = np.zeros_like(q, bool)
    for r in qrecords:
        if r["source_frame_idx"] in ids and not r["underconstrained"]:
            valid[ids == r["source_frame_idx"], :2] = True
    valid[prior_used, :2] = False  # Visual interval prior is not a fitted measurement.
    np.savez_compressed(out / "articulated_initial.npz", source_frame_idx=ids, K_px=K,
                        T_camera_base=np.repeat(T[None], len(ids), axis=0),
                        T_world_camera=np.linalg.inv(T), object_joint_q_rad=q,
                        object_joint_valid=valid, interpolated=~valid,
                        q_used_for_visualization=np.nan_to_num(q),
                        hook_nominal_assumption=np.ones((len(ids), 2), bool), folded_visual_prior_used=prior_used)
    save_json(out / "initial_report.json", {"method": "new PnP + multistart bounded two-axis nonlinear fit + PCHIP",
              "source_2d_annotations": cfg["object_2d_annotations"],
              "annotation_sha256": sha256(cfg["object_2d_annotations"]),
              "old_object_track_loaded": False, "old_hand_loaded": False,
              "base_pose_camera": T.tolist(), "base_corner_error_px": np.linalg.norm(project(transform(local, T), K) - obs, axis=-1).tolist(),
              "heldout_source_frames": sorted(heldout), "fitted_keyframes": qrecords,
              "folded_visual_prior_enabled": a.folded_prior,
              "limitations": ["Static base initialization; base sliding is not yet fitted.",
                  "Between sparse observations main-axis motion is interpolated, not a fresh dense measurement.",
                  "Unknown hooks drawn at nominal zero, never marked observed.",
                  "Known CAD geometry, not SAM3D generated geometry."]})
    print("Independent object initialization", out, flush=True)


if __name__ == "__main__":
    main()
