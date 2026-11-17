"""Source-time validation and descriptive motion statistics (not accuracy)."""
import numpy as np


def validate_timebase(ids, timestamps):
    ids, timestamps = np.asarray(ids), np.asarray(timestamps)
    if ids.ndim != 1 or len(ids) < 3 or timestamps.shape != ids.shape:
        raise ValueError("Need matching frame/time arrays with at least three frames")
    if not np.all(np.diff(ids) == 1):
        raise ValueError("Source frames must be contiguous, ordered and unique")
    if not np.isfinite(timestamps).all() or not np.all(np.diff(timestamps) > 0):
        raise ValueError("Source timestamps must be finite and strictly increasing")


def motion_summary(joints, K, ids, timestamps):
    """Retain real fast motion: do not interpret these values as pure jitter."""
    validate_timebase(ids, timestamps)
    joints = np.asarray(joints)
    if joints.ndim != 4 or joints.shape[0] != len(ids) or joints.shape[-1] != 3:
        raise ValueError("Expected joints shaped [frames, hands, joints, 3]")
    if not np.isfinite(joints).all() or np.any(joints[..., 2] <= 0):
        raise ValueError("Nonfinite joints or nonpositive camera depth")
    K = np.asarray(K)
    if K.shape == (3, 3):
        K = np.repeat(K[None], len(ids), axis=0)
    if K.shape != (len(ids), 3, 3) or not np.isfinite(K).all():
        raise ValueError("Invalid camera intrinsics")
    pixels = np.einsum("thjc,tdc->thjd", joints, K)
    pixels = pixels[..., :2] / pixels[..., 2:3]
    steps = np.linalg.norm(np.diff(joints, axis=0), axis=-1) * 1000
    wrist_steps = steps[..., 0]
    relative = joints - joints[:, :, :1]
    second_difference = np.linalg.norm(np.diff(relative, n=2, axis=0), axis=-1) * 1000
    pixel_steps = np.linalg.norm(np.diff(pixels, axis=0), axis=-1)
    percentile = lambda x: np.percentile(x, [50, 95, 100]).tolist()
    largest = []
    mean_step = steps.mean(-1)
    for h in range(joints.shape[1]):
        for i in np.argsort(mean_step[:, h])[-5:][::-1]:
            largest.append({"hand_index": h, "source_frame_before": int(ids[i]),
                            "source_frame_after": int(ids[i+1]),
                            "mean_joint_step_mm": float(mean_step[i, h])})
    return {"camera_joint_step_mm_p50_p95_max": percentile(steps),
            "camera_wrist_step_mm_p50_p95_max": percentile(wrist_steps),
            "root_relative_joint_second_difference_mm_p50_p95_max": percentile(second_difference),
            "projected_joint_step_px_p50_p95_max": percentile(pixel_steps),
            "largest_steps": largest,
            "caution": "Descriptive per-frame differences contain actual motion and monocular scale/pose ambiguity; not a 3D accuracy or pure jitter metric."}
