#!/usr/bin/env python3
"""Check an exported r_mount trajectory against a supplied, calibrated arm URDF.

Dependencies: numpy, scipy. This program reads files and writes a report only.
"""

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class Joint:
    name: str
    kind: str
    origin: np.ndarray
    axis: np.ndarray
    lower: float = -np.inf
    upper: float = np.inf
    velocity: float = np.inf


def xyz(text):
    values = np.asarray([float(x) for x in text.split()])
    if values.shape != (3,) or not np.isfinite(values).all():
        raise ValueError(f"Expected finite xyz or rpy, got {text!r}")
    return values


def urdf_chain(path, base=None, tip=None):
    root = ET.parse(path).getroot()
    links = {link.attrib["name"] for link in root.findall("link")}
    by_child = {joint.find("child").attrib["link"]: joint for joint in root.findall("joint")}
    parents = {joint.find("parent").attrib["link"] for joint in by_child.values()}
    if base is None:
        roots = links - set(by_child)
        if len(roots) != 1:
            raise ValueError("Use --base-link to identify the kinematic root")
        base = roots.pop()
    if tip is None:
        leaves = links - parents
        if "r_mount" in links:
            tip = "r_mount"
        elif len(leaves) == 1:
            tip = leaves.pop()
        else:
            raise ValueError("Use --ee-link to identify the arm flange or r_mount")
    if not {base, tip} <= links or base == tip:
        raise ValueError(f"Invalid base/EE links {base!r}, {tip!r}")
    path_joints = []
    node = tip
    while node != base:
        if node not in by_child or len(path_joints) >= len(links):
            raise ValueError(f"{tip!r} is not downstream from {base!r}")
        joint = by_child[node]
        node = joint.find("parent").attrib["link"]
        path_joints.append(joint)
    chain = []
    for element in reversed(path_joints):
        name, kind = element.attrib["name"], element.attrib["type"]
        if kind not in ("fixed", "revolute", "continuous", "prismatic") or element.find("mimic") is not None:
            raise ValueError(f"Supply a serial arm chain without unsupported or mimic joint {name!r}")
        origin = np.eye(4)
        tag = element.find("origin")
        origin[:3, 3] = xyz(tag.get("xyz", "0 0 0")) if tag is not None else 0.
        if tag is not None:
            origin[:3, :3] = Rotation.from_euler("xyz", xyz(tag.get("rpy", "0 0 0"))).as_matrix()
        axis_tag = element.find("axis")
        axis = xyz(axis_tag.get("xyz", "1 0 0") if axis_tag is not None else "1 0 0")
        norm = np.linalg.norm(axis)
        if norm == 0:
            raise ValueError(f"Joint {name} has a zero axis")
        limit = element.find("limit")
        attrs = limit.attrib if limit is not None else {}
        lower, upper = -np.inf, np.inf
        if kind in ("revolute", "prismatic"):
            if not {"lower", "upper"} <= attrs.keys():
                raise ValueError(f"Joint {name} requires explicit position limits")
            lower, upper = (float(attrs[key]) for key in ("lower", "upper"))
            if not np.isfinite([lower, upper]).all() or lower >= upper:
                raise ValueError(f"Invalid position limits for {name}")
        velocity = float(attrs.get("velocity", np.inf))
        if not (velocity > 0):
            raise ValueError(f"Invalid velocity limit for {name}")
        chain.append(Joint(name, kind, origin, axis / norm, lower, upper, velocity))
    if all(joint.kind == "fixed" for joint in chain):
        raise ValueError("No movable joints in the selected chain")
    return base, tip, chain


def transform(path):
    matrix = np.asarray(json.loads(path.read_text()), dtype=float)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError(f"{path} must contain a finite 4×4 matrix")
    rotation = matrix[:3, :3]
    if (not np.allclose(matrix[3], [0., 0., 0., 1.], atol=1e-7)
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(rotation), 1., atol=1e-6)):
        raise ValueError(f"{path} must contain a proper rigid transform")
    return matrix


def forward(chain, q, ee_to_mount, jacobian=False):
    T = np.eye(4)
    axes = []
    values = iter(q)
    for joint in chain:
        T = T @ joint.origin
        if joint.kind == "fixed":
            continue
        angle = next(values)
        if jacobian:
            axes.append((joint.kind, T[:3, :3] @ joint.axis, T[:3, 3].copy()))
        if joint.kind == "prismatic":
            T[:3, 3] += T[:3, :3] @ (joint.axis * angle)
        else:
            T[:3, :3] = T[:3, :3] @ Rotation.from_rotvec(angle * joint.axis).as_matrix()
    T = T @ ee_to_mount
    if not jacobian:
        return T
    columns = []
    for kind, axis, origin in axes:
        columns.append(np.r_[axis, 0., 0., 0.] if kind == "prismatic"
                       else np.r_[np.cross(axis, T[:3, 3] - origin), axis])
    return T, np.asarray(columns).T


def sample_stats(values, frames):
    i = int(np.argmax(values))
    return {"mean": float(values.mean()), "p95": float(np.quantile(values, .95)), "max": float(values[i]),
            "source_frame_at_max": float(frames[i])}


def check(args):
    base, tip, chain = urdf_chain(args.urdf, args.base_link, args.ee_link)
    fixed_tool = args.T_ee_r_mount
    if tip != "r_mount" and fixed_tool is None:
        raise ValueError("Supply --T-ee-r-mount for a flange/tool link other than r_mount")
    tool = transform(fixed_tool) if fixed_tool is not None else np.eye(4)
    base_stand = transform(args.T_base_stand)
    with np.load(args.trajectory, allow_pickle=False) as archive:
        poses = archive["right_r_mount_stand_base_frame_xyzw"]
        times = archive["t_s"]
        frames = archive["source_frame"]
    if (poses.shape != (len(times), 7) or frames.shape != times.shape or len(times) < 3
            or not np.isfinite(poses).all() or not np.isfinite(times).all() or not np.isfinite(frames).all()
            or not (np.diff(times) > 0.).all()):
        raise ValueError("Invalid trajectory data or time base")
    targets = np.broadcast_to(np.eye(4), (len(poses), 4, 4)).copy()
    targets[:, :3, :3] = Rotation.from_quat(poses[:, 3:]).as_matrix()
    targets[:, :3, 3] = poses[:, :3]
    targets = base_stand @ targets
    movable = [j for j in chain if j.kind != "fixed"]
    lower = np.array([j.lower for j in movable])
    upper = np.array([j.upper for j in movable])
    midpoint = np.array([(a + b) / 2 if np.isfinite(a) and np.isfinite(b) else 0. for a, b in zip(lower, upper)])
    q = np.clip(np.zeros_like(midpoint), lower, upper)
    if args.q0:
        q = np.asarray(json.loads(args.q0.read_text()), dtype=float)
        if q.shape != lower.shape or not np.isfinite(q).all() or not ((q >= lower) & (q <= upper)).all():
            raise ValueError("--q0 must supply valid joint positions in base-to-tool chain order")
    q_path, residuals, smallest, solver = [], [], [], []
    for index, goal in enumerate(targets):
        desired_rotation = Rotation.from_matrix(goal[:3, :3])

        def pose_error(x):
            current = forward(chain, x, tool)
            orientation = (desired_rotation * Rotation.from_matrix(current[:3, :3]).inv()).as_rotvec()
            return np.r_[goal[:3, 3] - current[:3, 3], orientation]

        def objective(x):
            error = pose_error(x)
            error[3:] *= args.orientation_scale_m
            return error

        # Warm start expresses continuity. At frame 0, also try the joint mid-range if no start was supplied.
        initial = [q, midpoint] if index == 0 and not args.q0 else [q]
        fit = min((least_squares(objective, x, bounds=(lower, upper), max_nfev=120, ftol=1e-9, xtol=1e-9, gtol=1e-9)
                   for x in initial), key=lambda answer: np.linalg.norm(answer.fun))
        q = fit.x
        q_path.append(q)
        residuals.append(pose_error(q))
        _, jac = forward(chain, q, tool, jacobian=True)
        jac[3:] *= args.orientation_scale_m
        singular = np.linalg.svd(jac, compute_uv=False)
        smallest.append(float(singular[-1]) if len(singular) >= 6 else 0.)
        solver.append(int(fit.status))
    q_path, residuals, smallest = map(np.asarray, (q_path, residuals, smallest))
    p_error = np.linalg.norm(residuals[:, :3], axis=1)
    a_error = np.rad2deg(np.linalg.norm(residuals[:, 3:], axis=1))
    velocity = np.gradient(q_path, times, axis=0, edge_order=2)
    acceleration = np.gradient(velocity, times, axis=0, edge_order=2)
    margins = np.minimum(q_path - lower, upper - q_path)
    limits = np.array([j.velocity for j in movable])
    unsuitable = (p_error > args.pos_tol_m) | (a_error > args.rot_tol_deg) | (np.asarray(solver) <= 0)
    singular = smallest < args.min_jacobian_singular_value
    violations = np.abs(velocity) > limits[None]
    step = np.abs(np.diff(q_path, axis=0))
    jump_limits = np.array([args.jump_m if j.kind == "prismatic" else args.jump_rad for j in movable])
    jump_steps = (step > jump_limits).any(1)
    per_joint = []
    for j, item in enumerate(movable):
        position_unit = "m" if item.kind == "prismatic" else "rad"
        i = np.argmin(margins[:, j])
        per_joint.append({"name": item.name, "position_unit": position_unit,
                          "min_limit_margin": float(margins[i, j]) if np.isfinite(margins[i, j]) else None,
                          "min_limit_margin_source_frame": float(frames[i]) if np.isfinite(margins[i,j]) else None,
                          "peak_abs_velocity": sample_stats(np.abs(velocity[:, j]), frames),
                          "peak_abs_acceleration": sample_stats(np.abs(acceleration[:, j]), frames),
                          "urdf_velocity_limit": float(item.velocity) if np.isfinite(item.velocity) else None,
                          "max_adjacent_position_step": sample_stats(step[:, j], frames[1:]),
                          "velocity_limit_exceeded_frames": frames[violations[:, j]].tolist()})
    report = {
        "status": "kinematics_checked", "urdf": str(args.urdf.resolve()), "base_link": base, "ee_link": tip,
        "T_base_stand": base_stand.tolist(), "T_ee_r_mount": tool.tolist(), "samples": len(frames),
        "source_frames": frames.tolist(), "joint_positions_in_chain_order": q_path.tolist(),
        "pose_residual_position_m": sample_stats(p_error, frames), "pose_residual_angle_deg": sample_stats(a_error, frames),
        "per_frame_residual_position_m": p_error.tolist(), "per_frame_residual_angle_deg": a_error.tolist(),
        "pose_failure_source_frames": frames[unsuitable].tolist(), "solver_status_counts": dict(Counter(solver)),
        "min_scaled_jacobian_singular_value": float(smallest.min()), "near_singular_source_frames": frames[singular].tolist(),
        "joint_jump_frame_pairs": np.column_stack([frames[:-1], frames[1:]])[jump_steps].tolist(), "joints": per_joint,
        "thresholds": {"position_m": args.pos_tol_m, "orientation_deg": args.rot_tol_deg,
                       "jacobian_orientation_scale_m": args.orientation_scale_m,
                       "min_scaled_jacobian_singular_value": args.min_jacobian_singular_value,
                       "adjacent_revolute_rad": args.jump_rad, "adjacent_prismatic_m": args.jump_m},
        "kinematic_checks_passed": not (unsuitable.any() or singular.any() or jump_steps.any() or violations.any()),
        "collision_check_performed": False, "acceleration_limit_check_performed": False,
    }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("urdf", type=Path, help="Expanded target-arm URDF")
    parser.add_argument("--T-base-stand", required=True, type=Path, help="JSON row-major 4x4 of stand base in arm base")
    parser.add_argument("--T-ee-r-mount", type=Path, help="JSON row-major 4x4 of Wuji r_mount in selected flange/tool")
    parser.add_argument("--base-link")
    parser.add_argument("--ee-link")
    parser.add_argument("--q0", type=Path, help="Optional starting joint positions as a JSON list in chain order")
    parser.add_argument("--trajectory", type=Path, default=Path(__file__).with_name("trajectory_half_speed_30hz.npz"))
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("arm_ik_check.json"))
    parser.add_argument("--pos-tol-m", type=float, default=.002)
    parser.add_argument("--rot-tol-deg", type=float, default=2.)
    parser.add_argument("--orientation-scale-m", type=float, default=.10)
    parser.add_argument("--min-jacobian-singular-value", type=float, default=1e-3)
    parser.add_argument("--jump-rad", type=float, default=.20)
    parser.add_argument("--jump-m", type=float, default=.015)
    args = parser.parse_args()
    tolerances = (args.pos_tol_m, args.rot_tol_deg, args.orientation_scale_m, args.min_jacobian_singular_value,
                  args.jump_rad, args.jump_m)
    if not np.isfinite(tolerances).all() or min(tolerances) <= 0:
        parser.error("All tolerances must be positive and finite")
    try:
        result = check(args)
    except (ValueError, OSError, ET.ParseError) as error:
        parser.error(str(error))
    result["solver_status_counts"] = {int(k): v for k, v in result["solver_status_counts"].items()}
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"{args.out} | kinematic checks passed: {result['kinematic_checks_passed']}")
    raise SystemExit(0 if result["kinematic_checks_passed"] else 1)


if __name__ == "__main__":
    main()
