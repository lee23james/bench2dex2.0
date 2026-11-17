"""Inspect static table and held-out object-annotation compatibility."""
import argparse
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import cv2
import numpy as np
from omnihoi_recon.common import config, save_json, sha256
from omnihoi_recon.geometry import Asset, transform, project


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="pilot_v1")
    a = p.parse_args()
    run = ROOT / "runs" / a.run
    track = np.load(run / "objects/articulated_initial.npz")
    idx = {int(f): k for k, f in enumerate(track["source_frame_idx"])}
    align = json.loads((run / "scene_alignment.json").read_text())
    gauge = np.array(align["T_camera_ref_map"])
    mask = cv2.imread(str(run / "initialization/table_roi.png"), 0) > 0
    rows = []
    for record in align["table_alignment"]:
        f = record["source_frame_idx"]
        pm = np.load(run / "pointmaps" / f"{f:06d}.npz")
        pts = pm["points"][mask & pm["valid"]][::10]
        T = np.array(record["T_ref_frame"])
        pts = record["scale"] * pts @ T[:3, :3].T + T[:3, 3]
        pts = align["pointmap_metric_scale"] * pts @ gauge[:3, :3].T + gauge[:3, 3]
        world = transform(pts, np.linalg.inv(track["T_camera_base"][idx[f]]))
        eigenvalues, eigenvectors = np.linalg.eigh(np.cov(world.T))
        normal = eigenvectors[:, 0]
        rows.append({"source_frame_idx": f,
            "angle_to_assumed_table_up_deg": float(np.rad2deg(np.arccos(np.clip(abs(normal[2]), 0, 1)))),
            "height_p05_p50_p95_mm": np.percentile(world[:, 2]*1000, [5,50,95]).tolist(),
            "plane_rms_mm": float(np.sqrt(eigenvalues[0])*1000)})
    ann = json.loads(Path(config()["object_2d_annotations"]).read_text())
    excluded = json.loads((run / "objects/initial_report.json").read_text())["heldout_source_frames"]
    keyframes = [r for r in ann["keyframes"] if r["frame"] in excluded] + ann.get("heldout_validation_keyframes", [])
    asset = Asset()
    error_records = []
    for item in keyframes:
        f = item["frame"]
        if f not in idx:
            continue
        k = idx[f]
        poses = asset.poses(track["object_joint_q_rad"][k])
        errors = {}
        for name, xy in item["points"].items():
            feature = ann["features"][name]
            point = transform(np.array(feature["local_xyz_m"])[None], track["T_camera_base"][k] @ poses[feature["body"]])
            errors[name] = float(np.linalg.norm(project(point, track["K_px"])[0] - xy))
        error_records.append({"source_frame_idx": f, "errors_px": errors,
                              "median_error_px": float(np.median(list(errors.values())))})
    out = run / "evaluation"
    out.mkdir(exist_ok=True)
    save_json(out / "scene_audit.json", {"table_pointmap_vs_new_CAD_gauge": rows, "object_2d_unused_by_new_fit": error_records,
        "caution": "Same shared monocular pointmap and approximate manual 2D observations; not independent metric validation.",
        "base_static": True, "camera_calibrated": False})
    save_json(out / "code_snapshot.json", {str(p.relative_to(ROOT)): sha256(p) for directory in ["scripts", "src", "configs", "tests", "envs"] for p in (ROOT/directory).rglob("*") if p.is_file() and "__pycache__" not in str(p)})
    print("Audited scene/table/unused 2D observations", flush=True)


if __name__ == "__main__":
    main()
