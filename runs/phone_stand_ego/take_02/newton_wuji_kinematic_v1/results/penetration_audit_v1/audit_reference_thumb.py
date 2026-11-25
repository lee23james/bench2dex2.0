"""Measure overlap between the kinematic right thumb and the visible tray shell."""

import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
from pxr import Usd, UsdPhysics
from scipy.spatial.transform import Rotation
import trimesh


HERE = Path(__file__).resolve().parent
TAKE = HERE.parents[2]
ASSETS = TAKE / "newton_two_finger_v1/results/wuji_corrected_replay"
REFERENCE = HERE.parent / "topo_wilor_base_visible/replay.npz"


def transform(position, rotation, count):
    matrix = np.tile(np.eye(4), (count, 1, 1))
    matrix[:, :3, :3] = rotation
    matrix[:, :3, 3] = position
    return matrix


def poses_to_matrix(poses):
    rotations = Rotation.from_quat(poses[:, [4, 5, 6, 3]]).as_matrix()
    return transform(poses[:, :3], rotations, len(poses))


def local_transform(position_attr, rotation_attr, count):
    quat = rotation_attr.Get()
    rotation = Rotation.from_quat([*quat.GetImaginary(), quat.GetReal()]).as_matrix()
    return transform(position_attr.Get(), rotation, count)


def thumb_poses(stage, reference):
    right = reference["hand_order"].tolist().index("right")
    poses = {"r_mount": poses_to_matrix(reference["wrist_pose_world_wxyz"][:, right])}
    count = len(poses["r_mount"])
    order = reference["qpos_order"].tolist()
    for prim in stage.Traverse():
        if not prim.IsA(UsdPhysics.Joint):
            continue
        joint = UsdPhysics.Joint(prim)
        child = joint.GetBody1Rel().GetTargets()[0].name
        if child != "r_wrist" and not child.startswith("r_thumb_"):
            continue
        parent = joint.GetBody0Rel().GetTargets()[0].name
        parent_local = local_transform(joint.GetLocalPos0Attr(), joint.GetLocalRot0Attr(), count)
        child_local = local_transform(joint.GetLocalPos1Attr(), joint.GetLocalRot1Attr(), count)
        angle = np.zeros((count, 3))
        if prim.IsA(UsdPhysics.RevoluteJoint):
            axis = UsdPhysics.RevoluteJoint(prim).GetAxisAttr().Get()
            angle[:, "XYZ".index(axis)] = reference["qpos_newton"][:, order.index(prim.GetName())]
        motion = transform([0, 0, 0], Rotation.from_rotvec(angle).as_matrix(), count)
        poses[child] = poses[parent] @ parent_local @ motion @ np.linalg.inv(child_local)
    thumb = reference["fingertip_order"].tolist().index("thumb")
    recorded = reference["fingertip_pos_world_m"][:, right, thumb]
    error_mm = np.linalg.norm(poses["r_thumb_tip"][:, :3, 3] - recorded, axis=1).max() * 1000
    if error_mm > 0.01:
        raise ValueError(f"Thumb FK differs from recorded Newton tip by {error_mm} mm")
    return poses, float(error_mm)


def audit_mesh(mesh, relative_poses, frames, pad_bounds, visible_shell):
    vertices = np.asarray(mesh.GetAttribute("points").Get())
    triangles = np.asarray(mesh.GetAttribute("faceVertexIndices").Get()).reshape(-1, 3)
    edges = triangles[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    low, high = pad_bounds
    shell_mid_z = visible_shell.bounds[:, 2].mean()
    occupied, crossing = [], []
    for frame, pose in zip(frames, relative_poses):
        points = vertices @ pose[:3, :3].T + pose[:3, 3]
        xy = points[:, :2]
        in_pad = ((xy > low[:2] + .001) & (xy < high[:2] - .001)).all(axis=1)
        inside = in_pad & (points[:, 2] > low[2]) & (points[:, 2] < visible_shell.bounds[1, 2])
        if inside.any() and visible_shell.contains(np.unique(points[inside], axis=0)).any():
            occupied.append(int(frame))
        under = in_pad & (points[:, 2] < low[2])
        over = in_pad & (points[:, 2] > high[2])
        start, end = edges.T
        traverses = (under[start] & over[end]) | (over[start] & under[end])
        if traverses.any():
            segments = points[edges[traverses]]
            delta = segments[:, 1] - segments[:, 0]
            fraction = (shell_mid_z - segments[:, 0, 2]) / delta[:, 2]
            midpoints = segments[:, 0] + delta * fraction[:, None]
            if visible_shell.contains(midpoints).any():
                crossing.append(int(frame))
    return {
        "frames_with_vertex_in_visible_shell_count": len(occupied),
        "frames_with_vertex_in_visible_shell": occupied,
        "frames_with_edge_crossing_both_pad_faces_and_visible_shell": crossing,
    }


def main():
    asset_paths = [ASSETS / "right_newton.usda", ASSETS / "stand_newton.usda"]
    hand, stand = [Usd.Stage.Open(str(path)) for path in asset_paths]
    tray = stand.GetDefaultPrim().GetChild("tray")
    shell = tray.GetChild("shape_0")
    visible = trimesh.Trimesh(np.asarray(shell.GetAttribute("points").Get()),
                             np.asarray(shell.GetAttribute("faceVertexIndices").Get()).reshape(-1, 3))
    if not visible.is_watertight or shell.GetDisplayName() != "continuous_t_shell":
        raise ValueError("Expected the watertight tray CAD shell")
    pad = tray.GetChild("shape_1")
    if pad.GetDisplayName() != "wide_pad_collision":
        raise ValueError("Unexpected tray collision geometry")
    points = np.asarray(pad.GetAttribute("points").Get())
    bounds = np.stack((points.min(axis=0), points.max(axis=0)))
    with np.load(REFERENCE) as reference:
        frames = reference["frame_indices"]
        poses, fk_error = thumb_poses(hand, reference)
        world_to_tray = np.linalg.inv(poses_to_matrix(reference["tray_pose_world_wxyz"]))
        results = {}
        for name in ["r_thumb_tip_sensor_frame", "r_thumb_distal"]:
            mesh = hand.GetDefaultPrim().GetChild(name).GetChild("visuals").GetChild(name).GetChild("mesh")
            results[name] = audit_mesh(mesh, world_to_tray @ poses[name], frames, bounds, visible)
    report = {
        "scope": "Kinematic reference, right thumb tactile pad and distal housing vs the rendered tray shell",
        "method": "At each pose, check visible mesh vertices within the wide pad footprint, inset 1 mm, against the watertight CAD shell. An edge crosses both pad faces if its endpoints are inside the inset XY footprint on opposite sides of the full pad, and the intersection with the shell midplane lies inside the visible shell. These counts are lower bounds.",
        "source_sha256": {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in [REFERENCE, *asset_paths]},
        "reference_frames": [int(frames[0]), int(frames[-1])],
        "sample_count": len(frames),
        "thumb_fk_tip_max_error_mm": fk_error,
        "wide_pad_collision_bounds_mm": (bounds * 1000).tolist(),
        "python": sys.executable,
        "SPATIALINDEX_C_LIBRARY": os.environ.get("SPATIALINDEX_C_LIBRARY"),
        "results": results,
    }
    (HERE / "kinematic_thumb_overlap.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
