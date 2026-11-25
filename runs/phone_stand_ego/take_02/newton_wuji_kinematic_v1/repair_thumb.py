"""Fit the four Wuji thumb joints to the outside of the reference tray."""

import argparse
import json
from pathlib import Path

import numpy as np
from pxr import Usd, UsdPhysics
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from replay import ASSET_PATHS, TRAJECTORY, load_reference, sha256


def matrix(position, quat):
    result = np.eye(4)
    result[:3, 3] = position
    result[:3, :3] = Rotation.from_quat(quat).as_matrix()
    return result


def pose_matrix(pose):
    return matrix(pose[:3], pose[[4, 5, 6, 3]])


def joint_frame(joint, side):
    quat = getattr(joint, f"GetLocalRot{side}Attr")().Get()
    return matrix(getattr(joint, f"GetLocalPos{side}Attr")().Get(), [*quat.GetImaginary(), quat.GetReal()])


def repair(output):
    frames, qpos, _, order, columns, _, poses, tips, *_ = load_reference()
    hand = Usd.Stage.Open(str(ASSET_PATHS["right"]))
    stand = Usd.Stage.Open(str(ASSET_PATHS["stand"]))
    parts = hand.GetDefaultPrim()
    joints = [UsdPhysics.Joint(prim) for prim in hand.Traverse() if prim.IsA(UsdPhysics.Joint)]
    children = {joint.GetBody1Rel().GetTargets()[0].name: joint for joint in joints}
    chain = [children[name] for name in ("r_wrist", "r_thumb_proximal", "r_thumb_proximal_abd",
                                        "r_thumb_middle", "r_thumb_distal")]
    tip_joint = children["r_thumb_tip"]
    sensor_joint = children["r_thumb_tip_sensor_frame"]
    tip_local = joint_frame(tip_joint, 0) @ np.linalg.inv(joint_frame(tip_joint, 1))
    sensor_local = joint_frame(sensor_joint, 0) @ np.linalg.inv(joint_frame(sensor_joint, 1))
    fixed = joint_frame(chain[0], 0) @ np.linalg.inv(joint_frame(chain[0], 1))
    rotations = [UsdPhysics.RevoluteJoint(joint.GetPrim()) for joint in chain[1:]]
    names = [joint.GetPrim().GetName() for joint in rotations]
    indices = [columns[name] for name in names]
    limits = np.deg2rad([[joint.GetLowerLimitAttr().Get(), joint.GetUpperLimitAttr().Get()]
                        for joint in rotations])
    axes = np.eye(3)[["XYZ".index(joint.GetAxisAttr().Get()) for joint in rotations]]
    frames_a = [joint_frame(joint, 0) for joint in rotations]
    frames_b = [np.linalg.inv(joint_frame(joint, 1)) for joint in rotations]
    samples = []
    for name, local in (("r_thumb_tip_sensor_frame", sensor_local), ("r_thumb_distal", np.eye(4))):
        mesh = parts.GetChild(name).GetChild("visuals").GetChild(name).GetChild("mesh")
        vertices = np.unique(np.asarray(mesh.GetAttribute("points").Get()), axis=0)
        hull = vertices[ConvexHull(vertices).vertices]
        samples.append(hull @ local[:3, :3].T + local[:3, 3])
    cloud = np.concatenate(samples)
    tray = stand.GetDefaultPrim().GetChild("tray")
    bounds = []
    for name in ("shape_1", "shape_2"):
        points = np.asarray(tray.GetChild(name).GetAttribute("points").Get()) * 1000
        bounds.append((points.min(0), points.max(0)))

    def points_at(root, angles):
        transform = root @ fixed
        motion = np.eye(4)
        for left, right, rotation in zip(frames_a, frames_b, Rotation.from_rotvec(angles[:, None] * axes).as_matrix()):
            motion[:3, :3] = rotation
            transform = transform @ left @ motion @ right
        return ((cloud @ transform[:3, :3].T + transform[:3, 3]) * 1000,
                (transform @ tip_local)[:3, 3] * 1000)

    def plane_error(points, padding):
        terms = []
        for low, high in bounds:
            outside = np.maximum(np.maximum(low[:2] - points[:, :2], points[:, :2] - high[:2]), 0.)
            clearance = np.linalg.norm(outside, axis=1)
            terms.append(np.maximum(np.minimum(high[2] + padding - points[:, 2], 1. - clearance), 0.))
        return np.maximum(*terms)

    corrected = qpos.copy()
    corrected_tips = tips.copy()
    source_angles = qpos[:, indices]
    previous = np.zeros(4)
    for idx, angles in enumerate(source_angles):
        tray_pose = pose_matrix(poses[idx, 2])
        root = np.linalg.inv(tray_pose) @ pose_matrix(poses[idx, 1])
        original_points, original_tip = points_at(root, angles)
        world_tip = tray_pose[:3, :3] @ (original_tip / 1000) + tray_pose[:3, 3]
        if np.linalg.norm(world_tip - tips[idx, 1, 0]) > .0001:
            raise ValueError("Thumb FK does not match the recorded reference")
        active = np.any(plane_error(original_points, .15) > 0) and np.any(original_points[:, 2] > 1.)
        if not active and not np.any(abs(previous) > .002):
            previous[:] = 0
            continue
        def residual(candidate):
            points, tip = points_at(root, candidate)
            safety = plane_error(points, .20) if active else np.zeros(len(points))
            return np.r_[2.5 * safety, .12 * (tip - original_tip),
                         4. * (candidate - angles), 3.5 * (candidate - angles - previous)]
        initial = np.clip(angles + previous, *limits.T)
        candidate = least_squares(residual, initial, bounds=limits.T, max_nfev=40).x
        previous = candidate - angles
        corrected[idx, indices] = candidate
        _, tip = points_at(root, candidate)
        corrected_tips[idx, 1, 0] = tray_pose[:3, :3] @ (tip / 1000) + tray_pose[:3, 3]
    np.savez_compressed(output, frame_indices=frames, qpos_kinematic=corrected, qpos_order=np.asarray(order),
                        fingertip_pos_world_m=corrected_tips, source_sha256=sha256(TRAJECTORY))
    delta = np.rad2deg(corrected[:, indices] - source_angles)
    print(json.dumps({"thumb_joints": names, "changed_frames": int((abs(delta).max(axis=1) > .01).sum()),
                      "max_change_deg": abs(delta).max(axis=0).tolist()}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    repair(parser.parse_args().output)
