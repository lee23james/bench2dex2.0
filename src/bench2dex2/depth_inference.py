"""Run pinned public MoGe-2 weights locally on decoded video frames.

Outputs are dense, visible-surface model predictions. MoGe-2 predicts metric
scale, but no measured scale/camera calibration or temporal alignment is claimed.
The model mask is geometric validity, NOT a semantic hand/object segmentation.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
import time

import av
import cv2
import numpy as np
import torch


MOGE_COMMIT = "74fbce054ebed49800de42d0ad0e83495065719a"
UTILS_COMMIT = "62f09d58509485564e24d5d9f6aac9ee9ebc0c37"
MODEL_REVISION = "cb0e8bbd6b1e243589717c78e750b1ba4c093acf"
MODEL_ID = "Ruicheng/moge-2-vitl-normal"


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def commit(path: Path) -> str:
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()


def preview(rgb, depth, normal, mask, frame_index, timestamp_s):
    valid_depth = depth[mask & np.isfinite(depth)]
    lower, upper = np.percentile(valid_depth, [2, 98])
    normalized = np.nan_to_num((depth - lower) / max(upper - lower, 1e-8), nan=0, posinf=1, neginf=0)
    colored = cv2.applyColorMap(np.uint8(np.clip(1 - normalized, 0, 1) * 255), cv2.COLORMAP_TURBO)
    colored[~mask] = 0
    normals = np.uint8(np.clip(np.nan_to_num((normal + 1) * 127.5), 0, 255))[:, :, ::-1]
    normals[~mask] = 0
    source = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    panels = []
    for title, image in [("Source RGB", source), (f"MoGe-2 depth ({lower:.2f}-{upper:.2f} predicted m)", colored),
                         ("MoGe-2 camera normals", normals)]:
        image = cv2.resize(image, (480, 270))
        cv2.rectangle(image, (0, 0), (480, 31), (15, 15, 15), -1)
        cv2.putText(image, title, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        panels.append(image)
    strip = np.hstack(panels)
    cv2.putText(strip, f"frame {frame_index}, {timestamp_s:.3f}s | local model inference | learned metric scale, uncalibrated",
                (9, 262), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (255, 255, 255), 1, cv2.LINE_AA)
    return strip


def run(args):
    video, moge_root, utils_root, checkpoint, outdir = (
        Path(value).resolve() for value in (args.video, args.moge_root, args.utils_root, args.checkpoint, args.outdir)
    )
    for path, expected in ((moge_root, MOGE_COMMIT), (utils_root, UTILS_COMMIT)):
        actual = commit(path)
        if actual != expected:
            raise RuntimeError(f"Unexpected repository revision: {path} {actual}, expected {expected}")
    sys.path[:0] = [str(moge_root), str(utils_root)]
    from moge.model.v2 import MoGeModel

    if not torch.cuda.is_available():
        raise RuntimeError("This run requires CUDA")
    device = torch.device(args.device)
    total = torch.cuda.get_device_properties(device).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, args.max_gpu_gib * 1024**3 / total), device)
    torch.cuda.reset_peak_memory_stats(device)
    torch.set_grad_enabled(False)
    outdir.mkdir(parents=True, exist_ok=True)
    manifest_path = outdir / "manifest.json"
    old = json.loads(manifest_path.read_text()) if manifest_path.is_file() and args.resume else {}
    file_hash, model_hash = digest(video), digest(checkpoint)
    if old and (old["video_sha256"] != file_hash or old["model_sha256"] != model_hash or old["num_tokens"] != args.num_tokens):
        raise ValueError("Cannot resume outputs made with different video/model/token settings")
    manifest = {
        "schema": "bench2dex2.dense_depth.moge2.v1",
        "source_video": str(video), "video_sha256": file_hash,
        "model_id": MODEL_ID, "model_revision": MODEL_REVISION,
        "model_checkpoint": str(checkpoint), "model_sha256": model_hash,
        "moge_repository": "https://github.com/microsoft/MoGe", "moge_commit": MOGE_COMMIT,
        "utils3d_repository": "https://github.com/EasternJournalist/utils3d-moge", "utils3d_commit": UTILS_COMMIT,
        "inference": "local CUDA batch 1, MoGeModel v2.infer; no inference API",
        "num_tokens": args.num_tokens, "fp16": True,
        "max_gpu_gib": args.max_gpu_gib,
        "scale_semantics": "learned metric prediction in meters from MoGe-2 scale head; NOT measured/calibrated scene scale",
        "coordinates": "OpenCV camera axes: X right, Y down, Z forward; independently estimated per frame",
        "intrinsics_semantics": {
            "intrinsics_normalized": "MoGe normalized intrinsics for pixel centers (x+0.5)/W, (y+0.5)/H",
            "intrinsics_px": "diag(W,H,1) @ normalized intrinsics; pixel centers at x+0.5,y+0.5",
            "intrinsics_opencv_px": "pixel matrix with principal point reduced by 0.5 for integer-index OpenCV pixel centers",
        },
        "fields": {
            "rgb": "uint8 [H,W,3], source decoded RGB, no resize/rotation/mirroring",
            "points_camera_m": "float32 [H,W,3], predicted visible camera-space point map; invalid=NaN",
            "depth_m": "float32 [H,W], predicted camera Z; invalid=NaN",
            "normal_camera": "float32 [H,W,3], model camera-space unit normals; invalid=NaN",
            "mask": "bool [H,W], MoGe geometric validity AND finite/positive depth; NOT semantic segmentation",
            "intrinsics_normalized": "float32 [3,3], learned pinhole estimate",
            "intrinsics_px": "float32 [3,3], rescaled learned pinhole estimate",
            "intrinsics_opencv_px": "float32 [3,3], rescaled estimate for integer-centered pixel indices",
            "frame_index": "scalar int64 source frame index", "timestamp_s": "scalar float64 source PTS seconds",
        },
        "limitations": ["Visible surfaces only; no completion behind occlusions", "No semantic hand/object mask",
                        "No hand pose/MANO model or articulation tracking", "No temporal geometry optimization/fusion",
                        "Metric scale and intrinsics are model predictions, not calibrated truth",
                        "Specular/white/occluded thin structures may be inaccurate; inspect normals and dense points"],
        "versions": {name: importlib.metadata.version(name) for name in ("torch", "numpy", "av", "scipy")},
        "frames": dict(old.get("frames", {})),
    }
    selected = {int(value) for value in args.frames.split(",")} if args.frames else None
    print(json.dumps({"loading_model": str(checkpoint), "num_tokens": args.num_tokens}), flush=True)
    model = MoGeModel.from_pretrained(checkpoint).eval().to(device)
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        manifest["source_time_base"] = str(stream.time_base)
        for index, frame in enumerate(container.decode(stream)):
            if not ((selected is not None and index in selected) or (selected is None and index % args.stride == 0)):
                continue
            output = outdir / f"frame_{index:06d}.npz"
            if args.resume and output.is_file() and str(index) in manifest["frames"]:
                continue
            if frame.pts is None:
                raise ValueError(f"No source timestamp for frame {index}")
            rgb = frame.to_ndarray(format="rgb24")
            height, width = rgb.shape[:2]
            image = torch.from_numpy(rgb).permute(2, 0, 1).to(device=device, dtype=torch.float32) / 255
            started = time.monotonic()
            predicted = model.infer(image, num_tokens=args.num_tokens, use_fp16=True, apply_mask=True)
            torch.cuda.synchronize(device)
            elapsed = time.monotonic() - started
            arrays = {key: value.detach().float().cpu().numpy() for key, value in predicted.items()}
            if not {"points", "depth", "normal", "mask", "intrinsics"}.issubset(arrays):
                raise RuntimeError(f"Checkpoint/model missing expected outputs: {arrays.keys()}")
            points, depth, normal = (arrays[name].astype(np.float32) for name in ("points", "depth", "normal"))
            mask = arrays["mask"].astype(bool) & np.isfinite(points).all(-1) & np.isfinite(depth) & (depth > 0)
            mask &= np.isfinite(normal).all(-1)
            points[~mask], depth[~mask], normal[~mask] = np.nan, np.nan, np.nan
            intrinsics = arrays["intrinsics"].astype(np.float32)
            intrinsics_px = np.diag([width, height, 1.0]).astype(np.float32) @ intrinsics
            intrinsics_cv = intrinsics_px.copy(); intrinsics_cv[:2, 2] -= 0.5
            timestamp_s = float(frame.pts * frame.time_base)
            np.savez_compressed(output, rgb=rgb, points_camera_m=points, depth_m=depth, normal_camera=normal,
                                mask=mask, intrinsics_normalized=intrinsics, intrinsics_px=intrinsics_px,
                                intrinsics_opencv_px=intrinsics_cv, frame_index=np.int64(index),
                                timestamp_s=np.float64(timestamp_s))
            review = preview(rgb, depth, normal, mask, index, timestamp_s)
            cv2.imwrite(str(outdir / f"frame_{index:06d}_preview.jpg"), review)
            valid_depth = depth[mask]
            record = {"npz": output.name, "preview": f"frame_{index:06d}_preview.jpg",
                      "timestamp_s": timestamp_s, "image_size_wh": [width, height],
                      "valid_pixels": int(mask.sum()), "valid_fraction": float(mask.mean()),
                      "depth_m_p05_p50_p95": np.percentile(valid_depth, [5, 50, 95]).tolist(),
                      "intrinsics_opencv_px": intrinsics_cv.tolist(), "inference_s": elapsed,
                      "peak_gpu_allocated_gib": torch.cuda.max_memory_allocated(device) / 1024**3,
                      "peak_gpu_reserved_gib": torch.cuda.max_memory_reserved(device) / 1024**3}
            manifest["frames"][str(index)] = record
            manifest["processed_frames"] = sorted(int(key) for key in manifest["frames"])
            manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
            print(json.dumps({"frame": index, **record}), flush=True)
            del image, predicted
    manifest["processed_frames"] = sorted(int(key) for key in manifest["frames"])
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"complete": True, "frames": len(manifest["frames"]), "manifest": str(manifest_path)}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True)
    parser.add_argument("--moge-root", default="third_party/MoGe")
    parser.add_argument("--utils-root", default="third_party/utils3d-moge")
    parser.add_argument("--checkpoint", default="weights/moge-2-vitl-normal/model.pt")
    parser.add_argument("--outdir", default="runs/reconstruction_components/depth")
    parser.add_argument("--frames", help="Comma-separated source frame indices; otherwise use stride")
    parser.add_argument("--stride", type=int, default=15)
    parser.add_argument("--num-tokens", type=int, default=2500)
    parser.add_argument("--max-gpu-gib", type=float, default=16.0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.stride < 1 or args.num_tokens < 1 or not 0 < args.max_gpu_gib <= 16:
        parser.error("Positive stride/tokens and 0 < max-gpu-gib <= 16 are required")
    run(args)


if __name__ == "__main__":
    main()
