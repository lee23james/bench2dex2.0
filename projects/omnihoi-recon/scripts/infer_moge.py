"""Actual MoGe-3 ViT-G with three sparse refinement steps, resume-safe."""
import os
os.environ.setdefault("FLEX_GEMM_AUTOTUNE_MODE", "never")
os.environ.setdefault("OMP_NUM_THREADS", "4")
import argparse
import json
from pathlib import Path
import sys
import time
import warnings
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "third_party/MoGe")]
import cv2
import numpy as np
import torch
from omnihoi_recon.common import config, save_json, sha256


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="pilot_v1")
    p.add_argument("--all", action="store_true")
    a = p.parse_args()
    cfg = config()
    run = ROOT / "runs" / a.run
    out = run / "pointmaps"
    out.mkdir(exist_ok=True)
    source = json.loads((run / "inputs.json").read_text())
    checkpoint = ROOT / "weights/moge-3-vitg/model.pt"
    verify = json.loads(checkpoint.with_name("verification.json").read_text())
    if sha256(checkpoint) != verify["sha256"]:
        raise RuntimeError("Weights checksum mismatch")
    ids = [r["source_frame_idx"] for r in source["frames"]] if a.all else cfg["pilot_frames"]
    identity = {"model": cfg["moge_model"], "weights_sha256": verify["sha256"],
                "num_tokens": cfg["moge_tokens"], "refine_steps": cfg["moge_refine_steps"],
                "input_video_sha256": source["video_sha256"], "force_projection": False,
                "use_fp16": True, "apply_mask": True}
    log = out / "inference.json"
    manifest = json.loads(log.read_text()) if log.exists() else {"identity": identity, "frames": {}}
    if manifest["identity"] != identity:
        raise ValueError("Cannot resume different inference settings")
    from moge.model.v3 import MoGeModel
    torch.set_num_threads(4)
    torch.manual_seed(7)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=r".*parameter\(s\).*checkpoint.*")
        model = MoGeModel.from_pretrained(str(checkpoint)).eval().cuda()
    if not hasattr(model, "refiner"):
        raise RuntimeError("A genuine v3 sparse refiner is required")
    for f in ids:
        dest = out / f"{f:06d}.npz"
        image = run / "frames" / f"{f:06d}.png"
        image_hash = sha256(image)
        if str(f) in manifest["frames"] and dest.exists():
            if manifest["frames"][str(f)]["rgb_sha256"] != image_hash:
                raise ValueError("RGB changed since cached inference")
            continue
        rgb = cv2.cvtColor(cv2.imread(str(image)), cv2.COLOR_BGR2RGB)
        x = torch.from_numpy(rgb).permute(2, 0, 1).cuda().float() / 255
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        with torch.inference_mode():
            pred = model.infer(x, num_tokens=cfg["moge_tokens"], refine_steps=cfg["moge_refine_steps"],
                               force_projection=False, apply_mask=True, use_fp16=True,
                               return_per_step=True)
        torch.cuda.synchronize()
        points = pred["points"].float().cpu().numpy()
        valid = pred["mask"].cpu().numpy().astype(bool) & np.isfinite(points).all(-1) & (points[..., 2] > 0)
        H, W = rgb.shape[:2]
        K = pred["intrinsics"].float().cpu().numpy() * np.array([[W, W, W], [H, H, H], [1, 1, 1]])
        step0 = pred["points_per_step"][0].float().cpu().numpy()
        np.savez_compressed(dest, points=points, valid=valid, K_px=K, source_frame_idx=f,
                            initial_points=step0)
        common = valid & np.isfinite(step0).all(-1)
        manifest["frames"][str(f)] = {"rgb_sha256": image_hash, "seconds": time.monotonic() - start,
              "focal_px": float(K[0, 0]), "valid_fraction": float(valid.mean()),
              "peak_gpu_gib": torch.cuda.max_memory_allocated() / 1024**3,
              "refiner_mean_change_m": float(np.mean(np.linalg.norm(points[common] - step0[common], axis=-1)))}
        save_json(log, manifest)
        print("MoGe3 ViT-G", f, manifest["frames"][str(f)], flush=True)
    focal = float(np.median([np.load(out / f"{f:06d}.npz")["K_px"][0, 0] for f in cfg["intrinsics_frames"]]))
    K = [[focal, 0, 479.5], [0, focal, 269.5], [0, 0, 1]]
    save_json(run / "camera.json", {"K_px": K, "image_size_hw": [540, 960],
              "focal_source_frames": cfg["intrinsics_frames"], "status": "monocular estimate, not measured calibration",
              "principal_point": "center of pixel centers; ((W-1)/2,(H-1)/2)"})


if __name__ == "__main__":
    main()
