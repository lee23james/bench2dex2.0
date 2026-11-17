"""Decode exact source IDs and PTS; snapshot only known geometry, no old poses."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import argparse
import shutil
import av
import cv2
import numpy as np
from omnihoi_recon.common import ROOT, config, save_json, sha256


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="pilot_v1")
    a = p.parse_args()
    cfg = config()
    out = ROOT / "runs" / a.run
    frames = out / "frames"
    frames.mkdir(parents=True, exist_ok=True)
    first, last = cfg["source_frame_range_inclusive"]
    records = []
    with av.open(cfg["video"]) as reader:
        stream = reader.streams.video[0]
        stream_info = {"time_base": str(stream.time_base), "average_rate": str(stream.average_rate),
                       "metadata": dict(stream.metadata), "width": stream.width, "height": stream.height}
        for i, frame in enumerate(reader.decode(stream)):
            if i > last:
                break
            if i < first:
                continue
            im = frame.to_ndarray(format="bgr24")
            if im.shape != (540, 960, 3):
                raise ValueError(f"Unexpected decoded orientation/size: {im.shape}")
            path = frames / f"{i:06d}.png"
            if not cv2.imwrite(str(path), im):
                raise RuntimeError(f"Failed to save {path}")
            records.append({"source_frame_idx": i, "source_pts": frame.pts,
                            "timestamp_s": float(frame.pts * frame.time_base), "rgb_sha256": sha256(path)})
    if [r["source_frame_idx"] for r in records] != list(range(first, last + 1)):
        raise ValueError("Incomplete source frame interval")
    asset = ROOT / "assets/phone_stand"
    old = Path(cfg["baseline"]) / "asset"
    if not asset.exists():
        shutil.copytree(old, asset)
    files = {str(x.relative_to(asset)): sha256(x) for x in sorted(asset.rglob("*")) if x.is_file()}
    old_files = {str(x.relative_to(old)): sha256(x) for x in sorted(old.rglob("*")) if x.is_file()}
    if files != old_files:
        raise ValueError("Asset differs from frozen geometry; use a separately named revision")
    save_json(out / "inputs.json", {"video": cfg["video"], "video_sha256": sha256(cfg["video"]),
              "stream": stream_info, "frames": records, "image_size_hw": [540, 960],
              "image_transform": "identity; decoded video has no display rotation", "asset_hashes": files,
              "asset_source": str(old), "old_hand_or_object_motion_used": False,
              "masks_source": cfg["observation_masks"], "masks_sha256": sha256(cfg["observation_masks"]),
              "masks_version": cfg.get("masks_version", "existing SAM3, shared observation control; NOT SAM3.1")})
    np.savez_compressed(out / "timebase.npz", source_frame_idx=np.array([r["source_frame_idx"] for r in records]),
                        timestamp_s=np.array([r["timestamp_s"] for r in records]),
                        source_pts=np.array([r["source_pts"] for r in records]))
    print("Prepared", len(records), "frames at", out, flush=True)


if __name__ == "__main__":
    main()
