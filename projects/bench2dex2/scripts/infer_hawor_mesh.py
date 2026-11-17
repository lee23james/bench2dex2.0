#!/usr/bin/env python3
"""Local HaWoR mesh inference using MANO buffers in the official checkpoint.

No MANO pickle is synthesized or downloaded. The upstream network is unchanged;
only its file-based MANO constructor is replaced with the checkpoint's own
complete tensor buffers. Left-hand surfaces explicitly mirror this right-hand
model. This is an adapted inference path, not the full upstream SLAM pipeline.
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import hashlib
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import types
import typing

import av
import cv2
import numpy as np
import torch
from smplx.lbs import lbs


OFFICIAL_SHA256 = "4d1cc43853c190d6f2c10d9b6295c73109f0faf9ef41ac817a2b31d94b4823f2"
ROOT = Path(__file__).resolve().parents[1]


class InertConfigMetadata:
    """Accept irrelevant OmegaConf metadata without invoking its implementation."""
    def __setstate__(self, state):
        if isinstance(state, dict):
            self.__dict__.update(state)
        else:
            self.state = state


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_official_state(path: Path) -> dict:
    actual = sha256(path)
    if actual != OFFICIAL_SHA256:
        raise ValueError(f"Only the verified official checkpoint is supported; SHA256={actual}")
    names = ("omegaconf.base.ContainerMetadata", "omegaconf.base.Metadata",
             "omegaconf.dictconfig.DictConfig", "omegaconf.listconfig.ListConfig", "omegaconf.nodes.AnyNode")
    allowed = [(InertConfigMetadata, name) for name in names]
    allowed += [collections.defaultdict, dict, list, int, typing.Any]
    with torch.serialization.safe_globals(allowed):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    state = checkpoint["state_dict"]
    expected = {"v_template": (778, 3), "faces_tensor": (1538, 3),
                "shapedirs": (778, 3, 10), "posedirs": (135, 2334),
                "J_regressor": (16, 778), "lbs_weights": (778, 16), "parents": (16,)}
    for name, shape in expected.items():
        tensor = state.get("mano." + name)
        if not torch.is_tensor(tensor) or tuple(tensor.shape) != shape:
            raise ValueError(f"Missing or unexpected official MANO buffer: {name}")
        if tensor.is_floating_point() and not torch.isfinite(tensor).all():
            raise ValueError(f"Nonfinite buffer {name}")
    return state


class CheckpointMANO(torch.nn.Module):
    """MANOLayer/query contract implemented with existing checkpoint tensors."""
    def __init__(self, state: dict):
        super().__init__()
        for key, value in state.items():
            if not key.startswith("mano.") or not torch.is_tensor(value):
                continue
            parts = key.removeprefix("mano.").split(".")
            module = self
            for part in parts[:-1]:
                if not hasattr(module, part):
                    module.add_module(part, torch.nn.Module())
                module = getattr(module, part)
            module.register_buffer(parts[-1], value.detach())

    @property
    def faces(self):
        return self.faces_tensor.detach().cpu().numpy()

    def forward(self, *, global_orient, hand_pose, betas, transl=None, **kwargs):
        full_pose = torch.cat((global_orient, hand_pose), dim=1)
        vertices, joints = lbs(betas, full_pose, self.v_template, self.shapedirs,
                               self.posedirs, self.J_regressor, self.parents,
                               self.lbs_weights, pose2rot=False)
        tips = vertices[:, self.extra_joints_idxs]
        joints = torch.cat((joints, tips), dim=1)[:, self.joint_map]
        if transl is not None:
            vertices = vertices + transl[:, None]
            joints = joints + transl[:, None]
        return types.SimpleNamespace(vertices=vertices, joints=joints, betas=betas)

    def query(self, output):
        rotations = output["pred_rotmat"].reshape(-1, 16, 3, 3)
        return self(global_orient=rotations[:, :1], hand_pose=rotations[:, 1:],
                    betas=output["pred_shape"].reshape(-1, 10))


def extract_frames(video: Path, output: Path, first: int, last: int):
    output.mkdir(parents=True, exist_ok=True)
    paths, timestamps, pts = [], [], []
    with av.open(str(video)) as container:
        for index, frame in enumerate(container.decode(video=0)):
            if index < first:
                continue
            if index > last:
                break
            image = frame.to_ndarray(format="rgb24")
            path = output / f"frame_{index:06d}.png"
            if not cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR)):
                raise OSError(f"Cannot save {path}")
            paths.append(str(path))
            pts.append(int(frame.pts) if frame.pts is not None else -1)
            timestamps.append(float(frame.pts * frame.time_base) if frame.pts is not None else float("nan"))
    if len(paths) != last - first + 1:
        raise ValueError("Requested frame range exceeds the source video")
    return paths, np.asarray(timestamps), np.asarray(pts)


def boxes_from_tracker(path: Path, indices: np.ndarray):
    with np.load(path, allow_pickle=False) as data:
        order = [str(value) for value in data["hand_order"]]
        lookup = {int(value): index for index, value in enumerate(data["frame_index"])}
        source_rows = np.asarray([lookup[int(value)] for value in indices])
        xy = data["image_xy_px"][source_rows]
        detected = data["detected"][source_rows]
        confidence = data["handedness_score"][source_rows]
        ambiguous = data["hand_identity_ambiguous"][source_rows]
    reorder = [order.index(side) for side in ("left", "right")]
    xy, detected, confidence = xy[:, reorder], detected[:, reorder], confidence[:, reorder]
    boxes = np.full((len(indices), 2, 4), np.nan, np.float32)
    for t in range(len(indices)):
        for side in range(2):
            points = xy[t, side]
            finite = np.isfinite(points).all(axis=1)
            if detected[t, side] and finite.sum() >= 8:
                boxes[t, side] = np.r_[points[finite].min(axis=0), points[finite].max(axis=0)]
    return boxes, confidence, ambiguous


def fill_boxes(boxes: np.ndarray, max_gap: int):
    observed = np.isfinite(boxes).all(axis=-1)
    filled = boxes.copy()
    for hand in range(2):
        valid = np.flatnonzero(observed[:, hand])
        if not len(valid):
            continue
        for t in range(len(boxes)):
            if observed[t, hand]:
                continue
            before, after = valid[valid < t], valid[valid > t]
            if len(before) and len(after) and after[0] - before[-1] - 1 <= max_gap:
                for coordinate in range(4):
                    filled[t, hand, coordinate] = np.interp(t, valid, boxes[valid, hand, coordinate])
            elif not len(before) and valid[0] - t <= min(max_gap, 15):
                filled[t, hand] = boxes[valid[0], hand]
            elif not len(after) and t - valid[-1] <= min(max_gap, 15):
                filled[t, hand] = boxes[valid[-1], hand]
    return filled, observed, np.isfinite(filled).all(axis=-1) & ~observed


def camera_estimates(directory: Path, indices: np.ndarray):
    source = []
    for path in sorted(directory.glob("frame_*.npz")):
        with np.load(path, allow_pickle=False) as data:
            if "intrinsics_opencv_px" in data:
                source.append((int(data["frame_index"]), data["intrinsics_opencv_px"].copy()))
    if not source:
        raise ValueError("No MoGe camera estimates found")
    frame_indices = np.asarray([row[0] for row in source])
    matrices = np.stack([row[1] for row in source])
    result = np.zeros((len(indices), 3, 3), np.float32)
    result[:, 2, 2] = 1
    for row, column in ((0, 0), (1, 1), (0, 2), (1, 2)):
        result[:, row, column] = np.interp(indices, frame_indices, matrices[:, row, column])
    return result, frame_indices


def contiguous_segments(mask):
    valid = np.flatnonzero(mask)
    return np.split(valid, np.flatnonzero(np.diff(valid) > 1) + 1) if len(valid) else []


def project(points: np.ndarray, K: np.ndarray):
    homogeneous = np.einsum("tij,tnj->tni", K, points)
    return homogeneous[..., :2] / homogeneous[..., 2:3]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, default=ROOT / "data/raw/phone_stand_side.qt")
    parser.add_argument("--tracker", type=Path, default=ROOT / "outputs/phone_stand_side/hands_temporal.npz")
    parser.add_argument("--depth-dir", type=Path, default=ROOT / "runs/reconstruction_components/depth")
    parser.add_argument("--first", type=int, default=330)
    parser.add_argument("--last", type=int, default=345)
    parser.add_argument("--max-bbox-gap", type=int, default=30)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/hawor_pilot16")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--focal-px", type=float,
                        help="Use one common fixed focal length instead of MoGe window medians (e.g. 768)")
    args = parser.parse_args()
    started = time.monotonic()
    torch.set_num_threads(4)
    if args.device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.48)
    repo = ROOT / "third_party/do-as-i-do/reconstruction/modules/HaWoR"
    checkpoint_path = ROOT / "weights/hawor/hawor.ckpt"
    state = load_official_state(checkpoint_path)
    sys.path.insert(0, str(repo))
    from hawor.configs import get_config
    module = importlib.import_module("lib.models.hawor")
    module.MANO = lambda **kwargs: CheckpointMANO(state)
    config = get_config(str(ROOT / "weights/hawor/model_config.yaml"), update_cachedir=False)
    config.defrost()
    config.MANO.MEAN_PARAMS = str(repo / "_DATA/data/mano_mean_params.npz")
    config.MODEL.BACKBONE.TORCH_COMPILE = 0
    config.freeze()
    model = module.HAWOR(config)
    incompatibility = model.load_state_dict(state, strict=False)
    if incompatibility.missing_keys or incompatibility.unexpected_keys:
        raise ValueError(f"State dict mismatch: {incompatibility}")
    model = model.to(args.device).eval()
    indices = np.arange(args.first, args.last + 1, dtype=np.int64)
    args.output.mkdir(parents=True, exist_ok=True)
    image_paths, timestamps, source_pts = extract_frames(args.video, args.output / "frames", args.first, args.last)
    image = cv2.imread(image_paths[0])
    height, width = image.shape[:2]
    boxes, confidence, ambiguous = boxes_from_tracker(args.tracker, indices)
    boxes, observed, interpolated = fill_boxes(boxes, args.max_bbox_gap)
    raw_K, camera_source_frames = camera_estimates(args.depth_dir, indices)
    count = len(indices)
    results = {"frame_index": indices, "timestamp_s": timestamps, "source_pts": source_pts,
               "hand_order": np.asarray(["left", "right"]), "image_size_wh": np.asarray([width, height]),
               "bbox_xyxy_px": boxes, "bbox_observed": observed, "bbox_interpolated": interpolated,
               "tracker_handedness_score": confidence, "hand_identity_ambiguous": ambiguous,
               "camera_K_interpolated_moge": raw_K, "camera_K_used": np.full((count, 2, 3, 3), np.nan, np.float32)}
    windows = []
    for hand_index, side in enumerate(("left", "right")):
        vertices = np.full((count, 778, 3), np.nan, np.float32)
        joints = np.full((count, 21, 3), np.nan, np.float32)
        rotations = np.full((count, 16, 3, 3), np.nan, np.float32)
        betas = np.full((count, 10), np.nan, np.float32)
        translations = np.full((count, 3), np.nan, np.float32)
        cams = np.full((count, 3), np.nan, np.float32)
        valid = np.zeros(count, bool)
        for segment in contiguous_segments(np.isfinite(boxes[:, hand_index]).all(axis=1)):
            for start in range(0, len(segment), 16):
                rows = segment[start:start + 16]
                local_K = np.median(raw_K[rows], axis=0)
                focal = float((local_K[0, 0] + local_K[1, 1]) / 2)
                if args.focal_px is not None:
                    if args.focal_px <= 0:
                        raise ValueError("--focal-px must be positive")
                    focal = args.focal_px
                local_K[0, 0] = local_K[1, 1] = focal
                output = model.inference([image_paths[i] for i in rows], boxes[rows, hand_index],
                                         img_focal=focal, img_center=[width / 2, height / 2],
                                         device=args.device, do_flip=side == "left")
                pose = output["pred_rotmat"].to(args.device)
                shape = output["pred_shape"].to(args.device)
                with torch.inference_mode():
                    surface = model.mano(global_orient=pose[:, :1], hand_pose=pose[:, 1:], betas=shape)
                verts = surface.vertices.cpu().numpy()
                keypoints = surface.joints.cpu().numpy()
                trans = output["pred_trans"].numpy().reshape(-1, 3)
                # The upstream model uses nominal image center W/2,H/2. Convert
                # translations to the supplied OpenCV principal point so the
                # predicted image projection is unchanged under this convention.
                trans[:, 0] += (width / 2 - local_K[0, 2]) * trans[:, 2] / focal
                trans[:, 1] += (height / 2 - local_K[1, 2]) * trans[:, 2] / focal
                if side == "left":
                    verts[..., 0] *= -1
                    keypoints[..., 0] *= -1
                vertices[rows] = verts + trans[:, None]
                joints[rows] = keypoints + trans[:, None]
                rotations[rows] = pose.cpu().numpy()
                betas[rows], translations[rows], cams[rows] = shape.cpu().numpy(), trans, output["pred_cam"].numpy()
                results["camera_K_used"][rows, hand_index] = local_K
                valid[rows] = np.isfinite(vertices[rows]).all(axis=(1, 2)) & (vertices[rows, :, 2] > 0).all(axis=1)
                windows.append({"hand": side, "first_frame": int(indices[rows[0]]), "last_frame": int(indices[rows[-1]]),
                                "input_frames": len(rows), "repeat_last_padding": 16 - len(rows), "focal_px": focal})
                print(f"{side}: source frames {indices[rows[0]]}..{indices[rows[-1]]}, valid {valid[rows].sum()}/{len(rows)}", flush=True)
        faces = state["mano.faces_tensor"].numpy().copy()
        if side == "left":
            faces = faces[:, [0, 2, 1]]
        results.update({f"{side}_vertices_camera_m": vertices, f"{side}_joints_camera_m": joints,
                        f"{side}_vertices_image_xy_px": project(vertices, results["camera_K_used"][:, hand_index]),
                        f"{side}_joints_image_xy_px": project(joints, results["camera_K_used"][:, hand_index]),
                        f"{side}_faces": faces, f"{side}_valid": valid,
                        f"{side}_rotmat_canonical_right": rotations, f"{side}_betas": betas,
                        f"{side}_translation_camera_m": translations, f"{side}_weak_perspective_cam": cams})
    results.update({"frame_indices": indices,
                    "vertices_camera_m": np.stack([results[f"{side}_vertices_camera_m"] for side in ("left", "right")], axis=1),
                    "joints_camera_m": np.stack([results[f"{side}_joints_camera_m"] for side in ("left", "right")], axis=1),
                    "valid": np.stack([results[f"{side}_valid"] for side in ("left", "right")], axis=1),
                    "faces_left": results["left_faces"], "faces_right": results["right_faces"]})
    results["camera_K"] = np.where(np.isfinite(results["camera_K_used"][:, 0]),
                                    results["camera_K_used"][:, 0], results["camera_K_used"][:, 1])
    output_path = args.output / "hand_meshes_camera.npz"
    np.savez_compressed(output_path, **results)
    commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    report = {"schema": "bench2dex2.hawor-checkpoint-buffer-mesh.v1",
              "created_at": dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat(timespec="seconds"),
              "source_video": str(args.video.resolve()), "video_sha256": sha256(args.video),
              "bbox_tracker": str(args.tracker.resolve()), "bbox_tracker_sha256": sha256(args.tracker),
              "bbox_source": "image_xy_px from visually audited identity-preserving temporal tracker; local_xyz_m NOT used",
              "hawor_commit": commit, "checkpoint_sha256": OFFICIAL_SHA256,
              "checkpoint_source": "https://huggingface.co/ThunderVVV/HaWoR/resolve/main/hawor/checkpoints/hawor.ckpt",
              "checkpoint_model_buffers": "13 mano.* tensors embedded in the official public checkpoint; no MANO pickle created/downloaded",
              "coordinate_frame": "OpenCV camera: X right, Y down, Z forward; units meters from learned MANO/camera model, not measured scene scale",
              "intrinsics": (f"Common focal length fixed at {args.focal_px} px, principal point from MoGe OpenCV K; provisional camera, not calibration"
                             if args.focal_px is not None else
                             "MoGe OpenCV K linearly interpolated from recorded source frames, then median focal/K per <=16-frame temporal window; not camera calibration"),
              "camera_source_frames": camera_source_frames.tolist(),
              "left_hand_geometry": "explicit X mirror of the checkpoint's RIGHT model, with triangle winding reversed; no separate MANO_LEFT template",
              "pose_parameter_semantics": "rotmat_canonical_right remains in the mirrored-input canonical right-hand representation; mirror is applied to output left geometry",
              "output": str(output_path.resolve()), "output_sha256": sha256(output_path), "windows": windows,
              "frame_count": count, "valid_frames": {side: int(results[f"{side}_valid"].sum()) for side in ("left", "right")},
              "bbox_observed_counts": observed.sum(axis=0).tolist(), "bbox_interpolated_counts": interpolated.sum(axis=0).tolist(),
              "elapsed_seconds": round(time.monotonic() - started, 3),
              "versions": {name: importlib.metadata.version(name) for name in ("torch", "torchvision", "numpy", "smplx", "pytorch-lightning", "timm", "av")},
              "limitations": ["Adapted local HaWoR core inference; no full official pipeline, SLAM, infiller, gravity/scene alignment, or contact optimization.",
                              "The 16-frame network provides a model-estimated surface, including hidden geometry; not a measured 3D scan or contact-force estimate.",
                              "Tracker-derived boxes may be interpolated; observation and interpolation masks are saved separately.",
                              "No world/robot coordinate transformation has been performed.",
                              "HaWoR model and MANO-related components retain their upstream license terms; public download does not replace those terms."],
              "license_sources": ["https://github.com/malik-group/HaWoR/blob/main/license.txt", "https://mano.is.tue.mpg.de/license.html"]}
    (args.output / "manifest.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output_path), "valid_frames": report["valid_frames"], "seconds": report["elapsed_seconds"]}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
