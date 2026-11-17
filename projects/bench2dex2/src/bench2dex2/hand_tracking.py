"""All-frame MediaPipe hand landmarks; a documented fallback, not HaWoR/MANO.

The two output slots are the subject's ``[left, right]`` hands according to the
model's handedness classifier, optionally swapped by the caller. Input pixels
are never mirrored. This convention must be checked against an overlay before
robot retargeting: classification alone cannot guarantee persistent identity.
The model's so-called world landmarks are stored as ``local_xyz_m`` because
their origin is each hand's geometric center, not the scene/world origin.

Missing detections remain NaN. A detected but occluded fingertip is still a
model prediction: MediaPipe does not supply per-keypoint visibility/accuracy.
No interpolation, manual landmarks, scene translation or contact is invented.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np


HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
)
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)
DOC_URL = "https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker/python"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def result_to_arrays(result: Any, width: int, height: int, swap: bool = False):
    """Use raw handedness, retaining the best candidate for duplicate labels.

    Duplicate label candidates are never silently relabelled as the other hand.
    Scores are handedness classification probabilities, not landmark confidence.
    """
    xy = np.full((2, 21, 2), np.nan, dtype=np.float32)
    xyz = np.full((2, 21, 3), np.nan, dtype=np.float32)
    detected = np.zeros(2, dtype=bool)
    scores = np.full(2, np.nan, dtype=np.float32)
    raw_labels = np.full(2, "", dtype="U5")
    duplicates = 0
    for index, (landmarks, categories) in enumerate(
        zip(result.hand_landmarks, result.handedness)
    ):
        if not categories or len(landmarks) != 21:
            continue
        category = max(categories, key=lambda category: category.score)
        label = category.category_name
        if label not in ("Left", "Right"):
            continue
        slot = (0 if label == "Left" else 1) ^ int(swap)
        score = float(category.score)
        if detected[slot]:
            duplicates += 1
            if score <= scores[slot]:
                continue
        xy[slot] = np.asarray([(point.x * width, point.y * height) for point in landmarks])
        xyz[slot] = np.nan
        if index < len(result.hand_world_landmarks):
            local_points = result.hand_world_landmarks[index]
            if len(local_points) == 21:
                xyz[slot] = np.asarray([(point.x, point.y, point.z) for point in local_points])
        scores[slot] = score
        raw_labels[slot] = label
        detected[slot] = True
    return xy, xyz, detected, scores, raw_labels, duplicates


def draw_overlay(frame, xy, detected, scores, timestamp_s, frame_index):
    import cv2

    image = frame.copy()
    colors = ((80, 220, 90), (40, 140, 255))
    for slot, (name, color) in enumerate(zip(("L", "R"), colors)):
        if not detected[slot]:
            continue
        points = np.round(xy[slot]).astype(int)
        for a, b in HAND_CONNECTIONS:
            cv2.line(image, tuple(points[a]), tuple(points[b]), color, 2, cv2.LINE_AA)
        for point in points:
            cv2.circle(image, tuple(point), 3, color, -1, cv2.LINE_AA)
        wrist = tuple(points[0] + np.array([6, -8]))
        cv2.putText(image, f"{name} class={scores[slot]:.2f}", wrist,
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    cv2.rectangle(image, (0, 0), (image.shape[1], 65), (24, 24, 24), -1)
    cv2.putText(image, f"MediaPipe fallback | frame {frame_index} | {timestamp_s:.3f}s",
                (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    status = f"L: {'detected' if detected[0] else 'missing'}   R: {'detected' if detected[1] else 'missing'}"
    cv2.putText(image, status + " | class score is not keypoint accuracy", (12, 49),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (210, 210, 210), 1, cv2.LINE_AA)
    return image


def track_video(
    video: str | Path,
    model: str | Path,
    output: str | Path,
    *,
    swap_handedness: bool = False,
    min_detection_confidence: float = 0.5,
    min_presence_confidence: float = 0.5,
    min_tracking_confidence: float = 0.5,
    overlay: bool = True,
) -> dict:
    """Decode every source frame and preserve actual presentation timestamps.

    ``output`` is a .npz filename, or a directory in which hands.npz is written.
    PyAV decodes coded pixels without resizing, mirroring or rotation. Metadata
    records this explicitly. Inspect/normalize nonzero display rotation before
    using this backend on a different video.
    """
    import av
    import mediapipe as mp

    video, model, output = Path(video).resolve(), Path(model).resolve(), Path(output).resolve()
    if output.suffix.lower() != ".npz":
        output = output / "hands.npz"
    if not video.is_file() or not model.is_file():
        raise FileNotFoundError(f"Video/model not found: {video}, {model}")
    output.parent.mkdir(parents=True, exist_ok=True)
    overlay_path = output.with_name(output.stem + "_overlay.mp4")
    metadata_path = output.with_suffix(".json")
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=min_detection_confidence,
        min_hand_presence_confidence=min_presence_confidence,
        min_tracking_confidence=min_tracking_confidence,
    )
    timestamps, pts, image_xy, local_xyz, masks, scores, labels, duplicate_counts = ([] for _ in range(8))
    encoder = None
    encoding_stream = None
    input_metadata = {}
    width = height = 0
    first_timestamp = None
    last_timestamp_ms = -1
    timestamp_adjustments = 0
    try:
        with av.open(str(video)) as container, mp.tasks.vision.HandLandmarker.create_from_options(options) as detector:
            stream = container.streams.video[0]
            rate = stream.average_rate or Fraction(30, 1)
            input_metadata = {
                "codec": stream.codec_context.name,
                "time_base": str(stream.time_base),
                "average_rate": str(stream.average_rate),
                "declared_frame_count": stream.frames,
                "stream_metadata": dict(stream.metadata),
                "frame_pixels": "native coded resolution; no resize/rotation/mirroring",
            }
            for index, frame in enumerate(container.decode(stream)):
                if frame.pts is None or frame.time_base is None:
                    raise ValueError(f"Frame {index} has no source PTS; refusing fabricated timestamps")
                timestamp_s = float(frame.pts * frame.time_base)
                if first_timestamp is None:
                    first_timestamp = timestamp_s
                relative_s = timestamp_s - first_timestamp
                if timestamps and timestamp_s <= timestamps[-1]:
                    raise ValueError(f"Source PTS is not increasing at frame {index}")
                timestamp_ms = int(round(relative_s * 1000))
                # MP requires strictly increasing integer milliseconds; NPZ keeps
                # unmodified source seconds even for sub-ms adjacent frames.
                if timestamp_ms <= last_timestamp_ms:
                    timestamp_ms = last_timestamp_ms + 1
                    timestamp_adjustments += 1
                last_timestamp_ms = timestamp_ms
                rgb = frame.to_ndarray(format="rgb24")
                current_height, current_width = rgb.shape[:2]
                if index == 0:
                    height, width = current_height, current_width
                    if overlay:
                        encoder = av.open(str(overlay_path), mode="w")
                        encoding_stream = encoder.add_stream("libx264", rate=rate)
                        encoding_stream.width, encoding_stream.height = width, height
                        encoding_stream.pix_fmt = "yuv420p"
                        encoding_stream.options = {"crf": "20", "preset": "veryfast"}
                elif (current_width, current_height) != (width, height):
                    raise ValueError("Variable resolution video is not supported")
                result = detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), timestamp_ms)
                xy, xyz, detected, score, raw_label, duplicate_count = result_to_arrays(
                    result, width, height, swap_handedness
                )
                timestamps.append(timestamp_s)
                pts.append(frame.pts)
                image_xy.append(xy)
                local_xyz.append(xyz)
                masks.append(detected)
                scores.append(score)
                labels.append(raw_label)
                duplicate_counts.append(duplicate_count)
                if encoder is not None:
                    bgr = rgb[:, :, ::-1].copy()
                    annotated = draw_overlay(bgr, xy, detected, score, relative_s, index)
                    rendered = av.VideoFrame.from_ndarray(annotated, format="bgr24")
                    rendered.pts = frame.pts - int(round(first_timestamp / float(frame.time_base)))
                    rendered.time_base = frame.time_base
                    for packet in encoding_stream.encode(rendered):
                        encoder.mux(packet)
                if index % 100 == 0:
                    print(json.dumps({"frame": index, "timestamp_s": timestamp_s,
                                      "detected": detected.tolist()}), flush=True)
            if encoder is not None:
                for packet in encoding_stream.encode():
                    encoder.mux(packet)
    finally:
        if encoder is not None:
            encoder.close()
    if not timestamps:
        raise ValueError("No decoded video frames")
    detected_array = np.stack(masks)
    np.savez_compressed(
        output,
        timestamp_s=np.asarray(timestamps, dtype=np.float64),
        timestamp_relative_s=np.asarray(timestamps, dtype=np.float64) - first_timestamp,
        frame_index=np.arange(len(timestamps), dtype=np.int64),
        source_pts=np.asarray(pts, dtype=np.int64),
        image_xy_px=np.stack(image_xy),
        local_xyz_m=np.stack(local_xyz),
        detected=detected_array,
        handedness_score=np.stack(scores),
        raw_handedness_label=np.stack(labels),
        duplicate_label_count=np.asarray(duplicate_counts, dtype=np.int8),
        image_size_wh=np.asarray([width, height], dtype=np.int64),
        hand_order=np.asarray(["left", "right"]),
    )
    metadata = {
        "schema": "bench2dex2.hand_landmarks.v1",
        "backend": "mediapipe_tasks_hand_landmarker_fallback",
        "source_video": str(video), "source_video_sha256": sha256_file(video),
        "model_path": str(model), "model_sha256": sha256_file(model),
        "model_official_url": MODEL_URL, "documentation": DOC_URL,
        "versions": {name: importlib.metadata.version(name) for name in ("mediapipe", "av", "numpy")},
        "output_npz": str(output),
        "overlay_video": str(overlay_path) if overlay else None,
        "frame_count": len(timestamps), "image_size_wh": [width, height],
        "input_video": input_metadata,
        "timestamp_s": "source presentation timestamp in seconds, not inferred from nominal FPS",
        "timestamp_relative_s": "source timestamp minus first decoded frame timestamp",
        "mediapipe_integer_timestamp_adjustments": timestamp_adjustments,
        "hand_order": ["left", "right"], "swap_handedness": swap_handedness,
        "identity_convention": "subject handedness classifier; no input mirroring; optional caller swap; temporal identity is not guaranteed",
        "duplicate_label_policy": "retain highest handedness score for that slot; never relabel a duplicate as the opposite hand",
        "duplicate_label_frames": int(np.count_nonzero(duplicate_counts)),
        "local_xyz_m": "MediaPipe hand_world_landmarks in meters, origin near each hand geometric center; no scene/world translation or calibrated scene scale",
        "image_xy_px": "model normalized x/y multiplied by decoded frame width/height; no clipping",
        "handedness_score": "raw left/right classification score, NOT per-keypoint confidence, visibility, metric accuracy or contact confidence",
        "missing_policy": "undetected slots remain NaN; detected fingers may be occluded model estimates; no interpolation",
        "detection_frames_left_right": detected_array.sum(axis=0).tolist(),
        "both_hands_frames": int(detected_array.all(axis=1).sum()),
        "neither_hand_frames": int((~detected_array.any(axis=1)).sum()),
        "thresholds": {"detection": min_detection_confidence, "presence": min_presence_confidence,
                       "tracking": min_tracking_confidence},
        "limitations": ["No MANO mesh or HaWoR temporal fitting", "No world/camera hand pose",
                        "No measured contact/force", "No occlusion visibility labels",
                        "Uncalibrated hand proportions and depth", "Handedness needs visual audit"],
    }
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(metadata, ensure_ascii=False, indent=2), flush=True)
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--swap-handedness", action="store_true",
                        help="Swap classifier Left/Right slots after visually confirming source convention")
    parser.add_argument("--min-detection-confidence", type=float, default=0.5)
    parser.add_argument("--min-presence-confidence", type=float, default=0.5)
    parser.add_argument("--min-tracking-confidence", type=float, default=0.5)
    parser.add_argument("--no-overlay", action="store_true")
    args = parser.parse_args()
    for value in (args.min_detection_confidence, args.min_presence_confidence, args.min_tracking_confidence):
        if not 0 <= value <= 1:
            parser.error("Confidence thresholds must be between zero and one")
    track_video(args.video, args.model, args.output, swap_handedness=args.swap_handedness,
                min_detection_confidence=args.min_detection_confidence,
                min_presence_confidence=args.min_presence_confidence,
                min_tracking_confidence=args.min_tracking_confidence,
                overlay=not args.no_overlay)


if __name__ == "__main__":
    main()
