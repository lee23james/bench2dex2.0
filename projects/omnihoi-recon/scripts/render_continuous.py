"""Render only the new 3D reconstruction, with one sample per source frame."""
import os
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
os.environ.setdefault("OMP_NUM_THREADS", "4")
import argparse
import json
from pathlib import Path
import sys
import av
import cv2
import numpy as np
import pyrender
import trimesh

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from omnihoi_recon.common import save_json, sha256
from omnihoi_recon.geometry import Asset
from compare_pilot import render


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="continuous_v1")
    args = parser.parse_args()
    run = ROOT / "runs" / args.run
    hand_path = run / "refined_trusted/hands.npz"
    object_path = run / "objects/articulated_initial.npz"
    hands = np.load(hand_path)
    objects = np.load(object_path)
    timebase = np.load(run / "timebase.npz")
    inputs = json.loads((run / 'inputs.json').read_text())
    ids = hands["source_frame_idx"]
    expected = np.arange(80, 325)
    if not np.array_equal(ids, expected):
        raise ValueError("Requires every source frame 80..324; no keyframe holds allowed")
    if not np.array_equal(timebase["source_frame_idx"], ids):
        raise ValueError("Source timestamps do not match hand samples")
    if not np.allclose(np.diff(timebase["timestamp_s"]), 1 / 30, atol=1e-5):
        raise ValueError("30fps export requires a uniform 30fps source timebase")
    vertices = hands["vertices_camera_m"]
    if vertices.shape != (245, 2, 778, 3) or not np.isfinite(vertices).all():
        raise ValueError("Incomplete or invalid hand meshes")
    omap = {int(f): k for k, f in enumerate(objects["source_frame_idx"])}
    asset = Asset()
    out = ROOT / "output" / args.run
    out.mkdir(parents=True, exist_ok=True)
    path = out / "omnihoi_continuous_3d.mp4"
    renderer = pyrender.OffscreenRenderer(640, 360)
    changes = []
    previous = None
    try:
        with av.open(str(path), "w", options={"movflags": "+faststart"}) as writer:
            stream = writer.add_stream("libx264", rate=30)
            stream.width, stream.height = 1280, 416
            stream.pix_fmt = "yuv420p"
            stream.options = {"crf": "18", "preset": "fast"}
            for k, frame_id in enumerate(ids):
                oi = omap[int(frame_id)]
                cb = objects["T_camera_base"][oi]
                obj = asset.whole(objects["object_joint_q_rad"][oi], cb)
                meshes = [trimesh.Trimesh(vertices[k, h], hands[f"faces_{side}"], process=False)
                          for h, side in enumerate(["left", "right"])] + [obj]
                front, _ = render(meshes, renderer, view="front", T_world_camera=np.linalg.inv(cb))
                side, _ = render(meshes, renderer, view="side", T_world_camera=np.linalg.inv(cb))
                image = np.full((416, 1280, 3), 246, np.uint8)
                image[56:] = np.hstack([front, side])
                cv2.putText(image, "OmniHOI-guided reconstruction | Front view                         Side view",
                            (14, 23), cv2.FONT_HERSHEY_SIMPLEX, .58, (30, 40, 30), 1, cv2.LINE_AA)
                cv2.putText(image, f"30 fps | source frame {frame_id} | time {k/30:.2f}s | hands inferred per frame; CAD hinges fitted/interpolated",
                            (14, 46), cv2.FONT_HERSHEY_SIMPLEX, .46, (65, 70, 65), 1, cv2.LINE_AA)
                if int(frame_id) in [80, 145, 200, 270, 324]:
                    cv2.imwrite(str(out / f"preview_{int(frame_id):06d}.jpg"), image)
                if previous is not None:
                    changes.append(float(np.abs(image[56:].astype(float) - previous).mean()))
                previous = image[56:].astype(float)
                for packet in stream.encode(av.VideoFrame.from_ndarray(image, format="bgr24")):
                    writer.mux(packet)
                if k % 30 == 0:
                    print("Rendered", k + 1, "/", len(ids), flush=True)
            for packet in stream.encode():
                writer.mux(packet)
    finally:
        renderer.delete()
    with av.open(str(path)) as reader:
        decoded = list(reader.decode(video=0))
        assert len(decoded) == 245
        times = [float(f.pts * f.time_base) for f in decoded]
        assert np.allclose(np.diff(times), 1 / 30, atol=1e-5)
    assert np.count_nonzero(np.array(changes) > .01) >= 230, "Unexpected held frames"
    save_json(out / "validation.json", {
        "video": str(path), "decoded_frames": len(decoded), "fps": 30,
        "duration_seconds": 245 / 30, "source_frames": ids.tolist(),
        "continuous_source_timeline": True, "keyframe_hold": False,
        "fresh_hand_inference_frames": len(ids), "mesh_motion_is_interpolated_from_nine_frames": False,
        "hand_input": str(hand_path), "hand_sha256": sha256(hand_path),
        "object_input": str(object_path), "object_sha256": sha256(object_path),
        "masks_source": inputs['masks_source'], "masks_sha256": inputs['masks_sha256'],
        "masks_version": inputs['masks_version'],
        "limitations": ["Paper-guided partial implementation, not official OmniHOI.",
                        f"Segmentation: {inputs['masks_version']}; known articulated CAD used.",
                        "Object hinge trajectory uses sparse 2D fits and interpolation; not dense measured object tracking.",
                        "Unknown hooks shown at nominal zero; geometric/contact quality is not guaranteed."],
        "adjacent_render_change_mean": float(np.mean(changes)),
    })
    print("Validated", path, flush=True)


if __name__ == "__main__":
    main()
