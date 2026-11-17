"""Attach only proprioception, camera calibration and measured tactile maps."""
import numpy as np


def _numpy(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def enrich_observation(obs, frames, robot_art, active_info, joint_limits, robot_key, tactile_capture=None):
    if not joint_limits or joint_limits.get("soft") is None:
        raise ValueError("API policy requires runtime joint limits")
    names = list(robot_art.data.joint_names)
    indices = active_info.active_indices if active_info is not None else np.arange(len(names))
    lower, upper = joint_limits["soft"]
    obs["robot_state"] = {
        "robot_key": robot_key,
        "joint_names": [names[i] for i in indices],
        "qpos": _numpy(robot_art.data.joint_pos[0])[indices],
        "joint_limits": np.stack((lower, upper), axis=-1)[indices],
        "joint_limits_source": joint_limits.get("soft_source"),
    }
    # Use actual frames rather than the legacy runner's black-image fallbacks.
    obs["observation"] = {}
    for name, frame in frames.items():
        if frame is None or frame.rgb is None:
            continue
        calibration = {}
        for key in ("intrinsic", "cam_pos_w", "cam_quat_wxyz", "distortion_coefficients"):
            value = getattr(frame, key, None)
            if value is not None:
                calibration[key] = _numpy(value).tolist()
        calibration["camera_model"] = getattr(frame, "camera_model", "pinhole")
        obs["observation"][name] = {"rgb": frame.rgb, "calibration": calibration}
    if tactile_capture is not None:
        obs["tactile"] = tactile_capture["distance_along_normal_m"]
    return obs
