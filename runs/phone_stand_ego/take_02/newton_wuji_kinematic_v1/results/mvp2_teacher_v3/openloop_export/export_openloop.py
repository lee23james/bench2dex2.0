"""Export a measured Teacher v3 rollout without executing its policy."""

import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from xml.etree import ElementTree

import cv2
import mujoco
import numpy as np
import torch
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation, Slerp

import isaaclab.sim as sim_utils
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

from eval_step0_scene import config
from eval_suite import launch, write_json
from mvp2_v3_env import OUT as V3, TeacherSceneV3
from mvp2_v2_env import FIRST, LAST
from penetration import HAND_GROUPS, STAND_PARTS
from policy_v0 import RIGHT_TIPS
from reference_v2 import NativeGeometry, read_v2
import replay

OUT = V3 / "openloop_export"
FPS = 30.
GOAL = np.array([80., 64.])
Q_ORDER = ["x", "y", "z", "qx", "qy", "qz", "qw"]
ARM_EXAMPLES = {
    "IsaacLab Franka example": "envs/isaac-lab-3.0/IsaacLab/source/isaaclab/isaaclab/controllers/config/data/lula_franka_gen.urdf",
    "RoboSkills Franka with 2F-85": "runs/phone_stand_ego/retarget_sources/roboskills/src/roboskills/tools/mujoco/franka/panda_2f85.xml",
    "Do As I Do UR3e example": "third_party/do-as-i-do/deployment/mujoco_replay/assets/universal_robots_ur3e/ur3e.xml",
}
REPO = Path(replay.__file__).resolve().parents[4]
HAND_URDF = replay.TAKE.parents[0] / "retarget_sources/toporetarget/toporetarget/assets/wuji-description/hand2/hand2_2/body/urdf/right.urdf"


def selection():
    """Recompute physical criteria on the actual arrays and verify the archived scores."""
    dirs = {seed: V3 / "eval" / "E0" / str(seed) for seed in (83, 97)}
    candidates = []
    for seed, folder in dirs.items():
        case = json.loads((folder / "case.json").read_text())
        assert case["native_hinge_actuators_verified_zero"] and case["reference_window"] == [FIRST, LAST]
        with np.load(folder / "rollout.npz", allow_pickle=False) as data:
            contact = data["physical_opposing_tip_contact"]
            opposing = (contact[2:] & contact[1:-1] & contact[:-2]).any(axis=0)
            final_deg = np.rad2deg(data["angle_rad"][-1])
            within = (np.abs(final_deg - GOAL) <= 5.).all(axis=1)
            peaks = data["right_peak_mm"].max(axis=0)
            for world, logged in enumerate(case["per_episode"]):
                assert logged["episode_index"] == world
                assert logged["physical_opposing_tip_pinch"] == opposing[world]
                assert logged["final_within_5deg"] == within[world]
                assert abs(logged["right_episode_peak_depth_mm"] - peaks[world]) < 1e-7
                if opposing[world] and within[world] and peaks[world] <= 2.:
                    candidates.append({"suite": "E0", "seed": seed, "env": world, **logged})
    candidates.sort(key=lambda row: (row["right_episode_peak_depth_mm"], row["seed"], row["env"]))
    if not candidates:
        raise RuntimeError("No qualifying archived rollout")
    best = candidates[0]
    folder = dirs[best["seed"]]
    case = json.loads((folder / "case.json").read_text())
    with np.load(folder / "rollout.npz", allow_pickle=False) as data:
        raw = {key: data[key][:, best["env"]].copy() for key in data.files}
    assert np.array_equal(raw["phase"], np.arange(FIRST, LAST + 1))
    assert all(np.isfinite(value).all() for value in raw.values())
    return raw, case, candidates, dirs


def as_wxyz(pose):
    return pose[..., [0, 1, 2, 6, 3, 4, 5]]


def continuous_pose(pose):
    result = np.float64(pose).copy()
    result[:, 3:] = Rotation.from_quat(result[:, 3:]).as_quat()
    for i in range(1, len(result)):
        if np.dot(result[i - 1, 3:], result[i, 3:]) < 0:
            result[i, 3:] *= -1
    return result


def make_transform(pose):
    result = np.eye(4)
    result[:3, :3] = Rotation.from_quat(pose[3:]).as_matrix()
    result[:3, 3] = pose[:3]
    return result


def relative_pose(world, stand):
    world_rotation = Rotation.from_quat(world[:, 3:])
    stand_rotation = Rotation.from_quat(stand[3:])
    return continuous_pose(np.column_stack((stand_rotation.inv().apply(world[:, :3] - stand[:3]),
                                            (stand_rotation.inv() * world_rotation).as_quat())))


def derivative(values):
    return np.gradient(values, 1. / FPS, axis=0, edge_order=2)


def urdf_limits(names):
    joints = {joint.attrib["name"]: joint for joint in ElementTree.parse(HAND_URDF).getroot().findall("joint")}
    entries = []
    for name in names:
        joint = joints[name]
        bound = joint.find("limit").attrib
        entries.append({"joint": name, "position_rad": [float(bound["lower"]), float(bound["upper"])],
                        "velocity_rad_s": float(bound["velocity"]), "urdf_effort_nm": float(bound["effort"])})
    return entries


class DeskGeometry:
    """Exact support distance of the rollout's native convex mesh colliders to the base plane."""

    def __init__(self, scene, reference, q0):
        self.geometry = NativeGeometry(scene, reference)
        self.geometry.on_gpu(q0)
        self.model = self.geometry.model
        self.data = self.geometry.cpu
        self.data.qpos[:] = self.geometry.data.qpos.numpy()[0]
        self.data.mocap_pos[:] = self.geometry.data.mocap_pos.numpy()[0]
        self.data.mocap_quat[:] = self.geometry.data.mocap_quat.numpy()[0]
        mujoco.mj_kinematics(self.model, self.data)
        model = self.model
        joints = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(model.njnt)]
        self.joint_addresses = np.full(len(reference[3]), -1, dtype=int)
        for (asset, columns), side in zip(self.geometry.assets, ("left", "right", "stand")):
            for name, column in zip(asset.joint_names, columns):
                match = [i for i, native in enumerate(joints) if f"_{side}_" in native and native.endswith(f"_{name}")]
                if len(match) != 1:
                    raise RuntimeError(f"Expected one native joint for {side} {name}, got {match} from {joints}")
                self.joint_addresses[column] = model.jnt_qposadr[match[0]]
        assert (self.joint_addresses >= 0).all()
        np.testing.assert_allclose(self.data.qpos[self.joint_addresses], q0, atol=2e-7, rtol=0)
        body = {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i): i for i in range(model.nbody)}
        self.base = next(i for name, i in body.items() if name.endswith("_stand_base"))
        self.mount = next(i for name, i in body.items() if name.endswith("_right_r_mount"))
        self.base_rotation = self.data.xmat[self.base].reshape(3, 3).copy()
        self.base_pos = self.data.xpos[self.base].copy()
        self.base_pose = np.r_[self.base_pos, Rotation.from_matrix(self.base_rotation).as_quat()]
        self.table_normal = self.base_rotation[:, 2]
        self.geoms = np.flatnonzero(self.geometry.categories > len(HAND_GROUPS))
        self.names = [self.geom_name(i) for i in self.geoms]
        base_geoms = self.geometry.ids(-1 - STAND_PARTS.index("base"))
        assert len(self.geoms) == 27 and len(base_geoms) > 0
        self.vertices = {int(geom): self.mesh_vertices(geom) for geom in np.r_[self.geoms, base_geoms]}
        self.z_table = min(self.min_support(geom, self.table_normal, self.base_pos) for geom in base_geoms)
        self.base_geom_names = [self.geom_name(i) for i in base_geoms]

    def geom_name(self, geom):
        return mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, int(geom))

    def mesh_vertices(self, geom):
        model = self.model
        assert model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH
        mesh = model.geom_dataid[geom]
        start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
        return np.asarray(model.mesh_vert[start:start + count], dtype=float)

    def min_support(self, geom, normal, origin):
        direction = self.data.geom_xmat[geom].reshape(3, 3).T @ normal
        return (self.data.geom_xpos[geom] - origin) @ normal + (self.vertices[geom] @ direction).min()

    def set_qpos(self, row):
        self.data.qpos[self.joint_addresses] = row
        mujoco.mj_kinematics(self.model, self.data)

    def clearance(self, qpos, requested_mount):
        result = []
        center = (requested_mount[:, :3] - self.base_pos) @ self.table_normal - self.z_table
        target_rotations = Rotation.from_quat(requested_mount[:, 3:]).as_matrix()
        for row, position, rotation in zip(qpos, requested_mount[:, :3], target_rotations):
            self.set_qpos(row)
            # Align native kinematics to the actual exported r_mount, including Slerp resampling.
            relocate = rotation @ self.data.xmat[self.mount].reshape(3, 3).T
            offset = position - relocate @ self.data.xpos[self.mount]
            normal_native = relocate.T @ self.table_normal
            origin_native = relocate.T @ (self.base_pos - offset)
            result.append([self.min_support(geom, normal_native, origin_native) - self.z_table for geom in self.geoms])
        return 1000. * np.asarray(result), 1000. * center

    def closest_logged_pair(self, row, part, group):
        self.set_qpos(row)
        hand = self.geometry.ids(1 + len(HAND_GROUPS) + group)
        stand = self.geometry.ids(-1 - part)
        pairs = self.geometry.pairs(hand, stand)
        distance, a, b = min((mujoco.mj_geomDistance(self.model, self.data, a, b, .03, None), a, b)
                             for a, b in pairs)
        return {"right_geom": self.geom_name(a), "stand_geom": self.geom_name(b),
                "distance_mm_at_control_sample_fk": 1000. * distance}


def half_speed(fields):
    old_time = fields["t_s"]
    new_time = np.arange(2 * (len(old_time) - 1) + 1) / FPS
    original_time = new_time / 2.
    arrays = {**fields, "fps": np.asarray(FPS), "time_scale": np.asarray(.5), "t_s": new_time,
              "source_frame": fields["source_frame"][0] + original_time * FPS}
    pos_samples = ("qpos_sim_measured", "right_finger_pos_measured_rad", "right_finger_pos_target_rad",
                   "left_finger_pos_measured_rad", "hinge_rad")
    for key in pos_samples:
        arrays[key] = PchipInterpolator(old_time, fields[key], axis=0)(original_time)
    for key in ("right_r_mount_world", "left_l_mount_world", "tray_world"):
        pose = fields[key + "_xyzw"]
        values = np.column_stack((PchipInterpolator(old_time, pose[:, :3], axis=0)(original_time),
                                  Slerp(old_time, Rotation.from_quat(pose[:, 3:]))(original_time).as_quat()))
        arrays[key + "_xyzw"] = continuous_pose(values)
    stand = fields["stand_base_world_xyzw"][0]
    arrays["stand_base_world_xyzw"] = np.broadcast_to(stand, (len(new_time), 7))
    # Diagnostics are linearly resampled historical values and are never used as commands.
    for key in ("right_peak_penetration_mm", "right_depth_components_mm", "right_fingertip_normal_force_n",
                "right_hand_tray_normal_force_n"):
        value = fields[key]
        flat = value.reshape(len(old_time), -1)
        arrays[key] = np.stack([np.interp(original_time, old_time, v) for v in flat.T], axis=1).reshape(
            (len(new_time), *value.shape[1:]))
    return arrays


def update_derived(fields, stand):
    fields["right_r_mount_stand_base_frame_xyzw"] = relative_pose(fields["right_r_mount_world_xyzw"], stand)
    fields["left_l_mount_stand_base_frame_xyzw"] = relative_pose(fields["left_l_mount_world_xyzw"], stand)
    for key in list(fields):
        if key.endswith("_xyzw"):
            fields[key.removesuffix("_xyzw") + "_wxyz"] = as_wxyz(fields[key])
    for side, kinds in (("right", ("measured", "target")), ("left", ("measured",))):
        for kind in kinds:
            pos = fields[f"{side}_finger_pos_{kind}_rad"]
            fields[f"{side}_finger_vel_{kind}_rad_s"] = derivative(pos)
            fields[f"{side}_finger_acc_{kind}_rad_s2"] = derivative(derivative(pos))
    fields["hinge_deg"] = np.rad2deg(fields["hinge_rad"])


def motion_metrics(fields):
    pose = fields["right_r_mount_stand_base_frame_xyzw"]
    frame = fields["source_frame"]
    stamps = fields["t_s"]
    orientation = Rotation.from_quat(pose[:, 3:])
    between = (orientation[1:] * orientation[:-1].inv()).as_rotvec() * FPS
    angular = np.vstack((between[:1], .5 * (between[:-1] + between[1:]), between[-1:]))
    velocities = {"linear_velocity_m_s": derivative(pose[:, :3]), "angular_velocity_rad_s": angular}
    vectors = {**velocities, "linear_acceleration_m_s2": derivative(velocities["linear_velocity_m_s"]),
               "angular_acceleration_rad_s2": derivative(angular)}
    result = {}
    for key, vector in vectors.items():
        magnitudes = np.linalg.norm(vector, axis=-1)
        i = int(magnitudes.argmax())
        p95 = float(np.quantile(magnitudes, .95))
        percentile_frame = frame[np.argmin(np.abs(magnitudes - p95))]
        result[key] = {"mean": float(magnitudes.mean()), "p95": p95,
                       "source_frame_nearest_p95": float(percentile_frame),
                       "max": float(magnitudes[i]), "source_frame_at_max": float(frame[i]), "t_s_at_max": float(stamps[i])}
    lo, hi = pose[:, :3].min(axis=0), pose[:, :3].max(axis=0)
    result["stand_base_frame_envelope_m"] = dict(zip(("x", "y", "z"),
                                                  [{"min": float(a), "max": float(b), "span": float(b - a)}
                                                   for a, b in zip(lo, hi)]))
    return result


def minimum_record(margins, frames, names):
    i, j = np.unravel_index(margins.argmin(), margins.shape)
    return {"value": float(margins[i, j]), "source_frame": float(frames[i]), "joint": str(names[j])}


def finger_metrics(fields, hardware):
    names, frames = fields["right_finger_joint_names"], fields["source_frame"]
    speed_limits = np.array([j["velocity_rad_s"] for j in hardware])
    bounds = {"mvp2_command_soft": fields["right_finger_soft_pos_limits_rad"],
              "mvp2_sim_hard": fields["right_finger_hard_pos_limits_rad"],
              "wuji_hand2_2_urdf": fields["right_finger_wuji_urdf_pos_limits_rad"]}
    variants = {}
    for kind in ("measured", "target"):
        positions = fields[f"right_finger_pos_{kind}_rad"]
        velocities = np.abs(fields[f"right_finger_vel_{kind}_rad_s"])
        acceleration = np.abs(fields[f"right_finger_acc_{kind}_rad_s2"])
        lim_metrics = {}
        margins = {key: np.minimum(positions - limits[:, 0], limits[:, 1] - positions)
                   for key, limits in bounds.items()}
        for key, margin in margins.items():
            lim_metrics[key] = {"minimum_margin_rad": minimum_record(margin, frames, names),
                                "outside_limit_samples": int((margin < -1e-6).sum())}
        velocity_ratio = velocities / speed_limits
        vi, vj = np.unravel_index(velocities.argmax(), velocities.shape)
        ai, aj = np.unravel_index(acceleration.argmax(), acceleration.shape)
        variants[kind] = {"worst_position_margins": lim_metrics,
                          "max_speed_rad_s": {"value": float(velocities[vi,vj]), "source_frame": float(frames[vi]), "joint": str(names[vj])},
                          "max_acceleration_rad_s2": {"value": float(acceleration[ai,aj]), "source_frame": float(frames[ai]), "joint": str(names[aj])},
                          "wuji_urdf_speed_limit_ratio_max": float(velocity_ratio.max()),
                          "wuji_urdf_speed_limit_exceed_samples": int((velocity_ratio > 1.).sum()),
                          "per_joint": [
                              {"name": str(name), "max_abs_velocity_rad_s": float(velocities[:, j].max()),
                               "velocity_peak_frame": float(frames[velocities[:, j].argmax()]),
                               "max_abs_acceleration_rad_s2": float(acceleration[:, j].max()),
                               "acceleration_peak_frame": float(frames[acceleration[:, j].argmax()]),
                               "min_margin_rad": {key: float(value[:,j].min()) for key, value in margins.items()}}
                              for j, name in enumerate(names)]}
    return variants


def intervals(frames, delta):
    if not len(frames):
        return []
    return [[float(group[0]), float(group[-1])] for group in np.split(frames, np.flatnonzero(np.diff(frames) > delta + 1e-8) + 1)]


def table_metrics(fields, desk, columns):
    result = {}
    frames = fields["source_frame"]
    dt = float(frames[1] - frames[0])
    for kind in ("measured", "target"):
        qpos = fields["qpos_sim_measured"].copy()
        qpos[:, columns] = fields[f"right_finger_pos_{kind}_rad"]
        per_geom, mount = desk.clearance(qpos, fields["right_r_mount_world_xyzw"])
        i, j = np.unravel_index(per_geom.argmin(), per_geom.shape)
        k = int(mount.argmin())
        minima = per_geom.min(axis=1)
        risk = frames[minima < -1e-3]
        mount_risk = frames[mount < -1e-3]
        result[kind] = {"min_collider_clearance_mm": float(per_geom[i, j]), "worst_collider_name": desk.names[j],
                        "worst_collider_source_frame": float(frames[i]),
                        "r_mount_min_clearance_mm": float(mount[k]), "r_mount_worst_source_frame": float(frames[k]),
                        "collider_below_table_frame_count": len(risk), "collider_below_table_source_frames": risk.tolist(),
                        "collider_below_table_frame_ranges": intervals(risk, dt),
                        "r_mount_below_table_frame_count": len(mount_risk), "r_mount_below_table_source_frames": mount_risk.tolist(),
                        "r_mount_below_table_frame_ranges": intervals(mount_risk, dt)}
        fields[f"right_geom_clearance_{kind}_mm"] = per_geom
    fields["right_mount_desktop_clearance_mm"] = mount
    fields["right_geom_clearance_names"] = np.asarray(desk.names)
    return result


def penetration_metrics(raw, desk):
    depths = raw["right_depth_components_mm"]
    i, part, group = np.unravel_index(depths.argmax(), depths.shape)
    peak = raw["right_peak_mm"]
    np.testing.assert_allclose(peak, depths.max(axis=(1, 2)), atol=1e-7, rtol=0)
    changes = np.diff(peak)
    j = int(np.abs(changes).argmax())
    ranked = []
    for part_id, name in enumerate(STAND_PARTS):
        for group_id, finger in enumerate(HAND_GROUPS):
            time = int(depths[:, part_id, group_id].argmax())
            value = float(depths[time, part_id, group_id])
            if value > 0:
                ranked.append({"part": name, "group": finger, "peak_depth_mm": value, "source_frame": int(raw["phase"][time])})
    ranked.sort(key=lambda pair: -pair["peak_depth_mm"])
    return {"peak_depth_mm": float(peak[i]), "source_frame": int(raw["phase"][i]), "hand_group": HAND_GROUPS[group],
            "stand_part": STAND_PARTS[part], "nearest_geometry_pair_same_frame": desk.closest_logged_pair(raw["qpos"][i], part, group),
            "native_solver_original_observation": "per-control max over physics substeps grouped by hand and stand parts",
            "geometry_pair_note": "FK nearest native geometry at archived qpos; exact substep geometry IDs are not archived",
            "ranked_group_peaks": ranked, "p95_per_control_mm": float(np.quantile(peak, .95)),
            "max_abs_adjacent_change_mm": float(abs(changes[j])),
            "frames_at_max_adjacent_change": raw["phase"][j:j+2].tolist(),
            "peak_neighborhood": [{"frame": int(raw["phase"][k]), "peak_mm": float(peak[k])}
                                  for k in range(max(0, i - 2), min(len(peak), i + 3))],
            "samples_exceeding_2mm": int((peak > 2.).sum())}


def write_csv(fields):
    names = fields["right_finger_joint_names"]
    stem = [("right_r_mount_world_xyzw", [f"r_mount_world_{a}" for a in Q_ORDER]),
            ("right_r_mount_stand_base_frame_xyzw", [f"r_mount_stand_{a}" for a in Q_ORDER]),
            ("hinge_deg", ["lower_hinge_deg", "upper_hinge_deg"]),
            ("right_fingertip_normal_force_n", [f"{name}_normal_force_n" for name in RIGHT_TIPS])]
    for prefix, key in (("target_rad", "right_finger_pos_target_rad"), ("measured_rad", "right_finger_pos_measured_rad"),
                        ("target_rad_s", "right_finger_vel_target_rad_s"), ("measured_rad_s", "right_finger_vel_measured_rad_s")):
        stem.append((key, [f"{name}_{prefix}" for name in names]))
    with (OUT / "right_hand_30hz.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["frame", "t_s", "whole_right_peak_depth_mm", "right_mount_table_clearance_mm",
                         "min_right_collider_table_clearance_measured_mm", "min_right_collider_table_clearance_target_mm",
                         *[column for _, headers in stem for column in headers]])
        for i, frame in enumerate(fields["source_frame"]):
            values = [fields["t_s"][i], fields["right_peak_penetration_mm"][i], fields["right_mount_desktop_clearance_mm"][i],
                      fields["right_geom_clearance_measured_mm"][i].min(), fields["right_geom_clearance_target_mm"][i].min(),
                      *[x for key, _ in stem for x in fields[key][i]]]
            writer.writerow([int(frame), *[f"{x:.9f}" for x in values]])


@torch.inference_mode()
def export(device):
    raw, case, candidates, folders = selection()
    reference = read_v2()
    best = candidates[0]
    order = case["qpos_order"]
    assert order == reference[3]
    right_names = [name for name in order if name.startswith("r_")]
    left_names = [name for name in order if name.startswith("l_")]
    right_cols = [order.index(name) for name in right_names]
    left_cols = [order.index(name) for name in left_names]
    assert len(right_cols) == len(left_cols) == 20
    cfg = config(device, nconmax=512, cuda_graph=False)
    work = OUT / "model_work"
    work.mkdir(exist_ok=True)
    with launch(cfg, device):
        scene = TeacherSceneV3(cfg, device, best["seed"], 1, work, "E0")
        assert scene.servo_scale == 0. and scene.stand.is_fixed_base
        indices = [scene.right.joint_names.index(name) for name in right_names]
        soft = scene.right.data.soft_joint_pos_limits.torch[0]
        hard = scene.right.data.joint_pos_limits.torch[0]
        # Replay the saved effective control only through its affine map and the original per-joint clamp.
        ref_index = scene.tensor(raw["phase"] - scene.first).long()
        targets = (scene.ref["right"][ref_index] + scene.tensor(raw["ema_action"]) @ scene.action_map).clamp(*soft.unbind(-1))
        hardware = urdf_limits(right_names)
        urdf_position = np.array([joint["position_rad"] for joint in hardware])
        np.testing.assert_allclose(hard[indices].cpu().numpy(), urdf_position, atol=2e-7, rtol=0.)
        desk = DeskGeometry(scene, reference, raw["qpos"][0])
        stand = desk.base_pose
        fields = {"fps": np.asarray(FPS), "time_scale": np.asarray(1.), "t_s": np.arange(len(raw["phase"])) / FPS,
                  "source_frame": raw["phase"], "qpos_sim_measured": raw["qpos"], "qpos_sim_order": np.asarray(order),
                  "right_finger_joint_names": np.asarray(right_names), "left_finger_joint_names": np.asarray(left_names),
                  "right_finger_pos_measured_rad": raw["qpos"][:, right_cols],
                  "right_finger_pos_target_rad": targets[:, indices].cpu().numpy(),
                  "left_finger_pos_measured_rad": raw["qpos"][:, left_cols],
                  "right_finger_soft_pos_limits_rad": soft[indices].cpu().numpy(),
                  "right_finger_hard_pos_limits_rad": hard[indices].cpu().numpy(),
                  "right_finger_wuji_urdf_pos_limits_rad": urdf_position,
                  "right_finger_wuji_urdf_speed_limits_rad_s": np.array([joint["velocity_rad_s"] for joint in hardware]),
                  "right_r_mount_world_xyzw": continuous_pose(raw["wrist_pose_world_xyzw"][:, 1]),
                  "left_l_mount_world_xyzw": continuous_pose(raw["wrist_pose_world_xyzw"][:, 0]),
                  "tray_world_xyzw": continuous_pose(raw["tray_pose_world_xyzw"]),
                  "stand_base_world_xyzw": np.broadcast_to(stand, (len(raw["phase"]), 7)),
                  "T_world_stand_base": make_transform(stand), "z_table_stand_base_m": np.asarray(desk.z_table),
                  "hinge_rad": raw["angle_rad"], "hinge_order": np.asarray(replay.HINGES),
                  "right_peak_penetration_mm": raw["right_peak_mm"], "right_fingertip_normal_force_n": raw["fingertip_force_n"],
                  "right_hand_tray_normal_force_n": raw["right_hand_tray_normal_force_n"],
                  "right_fingertip_order": np.asarray(RIGHT_TIPS), "right_depth_components_mm": raw["right_depth_components_mm"],
                  "stand_parts": np.asarray(STAND_PARTS), "right_hand_groups": np.asarray(HAND_GROUPS),
                  "hinge_assist_kp_nm_per_rad": np.zeros(2), "hinge_assist_kv_nm_s_per_rad": np.zeros(2)}
        for sample in (0, len(raw["phase"])//2, len(raw["phase"])-1):
            desk.set_qpos(raw["qpos"][sample])
            np.testing.assert_allclose(desk.data.xpos[desk.mount], fields["right_r_mount_world_xyzw"][sample, :3], atol=3e-6, rtol=0)
            rot = Rotation.from_matrix(desk.data.xmat[desk.mount].reshape(3,3))
            assert (rot.inv() * Rotation.from_quat(fields["right_r_mount_world_xyzw"][sample, 3:])).magnitude() < 1e-5
        slow = half_speed(fields)
        reports = {}
        for label, variant in (("normal_30hz", fields), ("half_speed_30hz", slow)):
            update_derived(variant, stand)
            report = {"samples": len(variant["source_frame"]), "duration_s": float(variant["t_s"][-1]),
                      "wrist_kinematics": motion_metrics(variant), "finger_kinematics": finger_metrics(variant, hardware),
                      "desktop_clearance": table_metrics(variant, desk, right_cols)}
            reports[label] = report
        depth = penetration_metrics(raw, desk)
        desktop = {"model": str(replay.ASSET_PATHS["stand"].relative_to(REPO)),
                    "definition": "plane normal +Z of fixed stand/base through the minimum Z of native base collision meshes",
                    "z_table_stand_base_m": desk.z_table, "stand_base_pose_world_xyzw": stand.tolist(),
                    "base_collision_geoms": desk.base_geom_names, "checked_right_collision_geoms": desk.names,
                    "below_plane_numeric_tolerance_mm": .001}
    for key in ("right_finger_pos_target_rad", "right_finger_pos_measured_rad", "hinge_rad",
                "right_fingertip_normal_force_n", "right_peak_penetration_mm", "right_r_mount_world_xyzw"):
        np.testing.assert_allclose(slow[key][::2], fields[key], atol=1e-7, rtol=0.)
    assert len(slow["t_s"]) == 2 * len(fields["t_s"]) - 1 and slow["t_s"][-1] == 2 * fields["t_s"][-1]
    np.savez_compressed(OUT / "trajectory_30hz.npz", **fields)
    np.savez_compressed(OUT / "trajectory_half_speed_30hz.npz", **slow)
    write_csv(fields)
    meta = {"top1": best, "top3": candidates[:3], "alternatives_excluding_top1": candidates[1:4],
            "qualified_episodes": len(candidates), "checked_episodes": 96,
            "selection": "physical_opposing_tip_pinch && final_within_5deg && right_episode_peak_depth_mm <= 2",
            "source_rollouts": {seed: {"path": str((folder / "rollout.npz").relative_to(REPO)),
                                        "sha256": replay.sha256(folder / "rollout.npz")} for seed, folder in folders.items()},
            "checkpoint_sha256_in_record": case["checkpoint_sha256"], "checkpoint_loaded": False,
            "right_joint_order": right_names, "left_joint_order": left_names, "wuji_hand2_2_urdf_joints": hardware,
            "wuji_hand2_2_urdf": str(HAND_URDF.relative_to(REPO)), "wuji_urdf_sha256": replay.sha256(HAND_URDF),
            "right_target_derivation": "clip(ref[recorded phase] + recorded effective EMA action @ v3 action map, sim soft bounds)",
            "joint_velocity_provenance": "30 Hz numerical derivative of source positions; simulator instantaneous qvel was not archived",
            "units": {"finger_position": "rad", "finger_velocity": "rad/s", "pose_translation": "m", "force": "N", "penetration": "mm"},
            "coordinate_frames": {"world": "original simulator axes with vectorized environment origin subtracted", "stand_base_frame":
                "fixed simulator stand/base rigid body frame; T_arm_base_r_mount = T_arm_base_stand @ T_stand_r_mount",
                "xyzw_layout": Q_ORDER, "wxyz_layout": ["x", "y", "z", "qw", "qx", "qy", "qz"],
                "right_mount_link": "r_mount", "left_mount_link": "l_mount"},
            "half_speed": {"position": "shape-preserving piecewise cubic Hermite interpolation", "orientation": "SLERP",
                           "archive_diagnostics": "linear interpolation, not re-simulated", "fps": 30.,
                           "time_span_seconds_1x_0p5x": [float(fields["t_s"][-1]), float(slow["t_s"][-1])]},
            "files": ["trajectory_30hz.npz", "trajectory_half_speed_30hz.npz", "right_hand_30hz.csv",
                      "trajectory_meta.json", "openloop_safety_audit.json", "README.md", "check_arm_ik.py", "top1_replay.mp4"]}
    arm = {"status": "pending_target_arm_and_calibration",
           "found_matching_target_arm_urdf": False, "full_trajectory_ik_ran_on_target": False,
           "searched": ["/home/user/bench2dex2", "/home/user", "/opt", "/usr/local/share"],
           "candidate_demo_models": [{"label": label, "path": str(REPO / path)} for label, path in ARM_EXAMPLES.items()
                                     if (REPO / path).is_file()],
           "required_inputs": ["target arm URDF", "T_base_stand homogeneous transform",
                               "r_mount in URDF or tool link and calibrated T_ee_r_mount"],
           "checker": "check_arm_ik.py"}
    safe = {"top1": best, "scope": "offline geometry, sampled kinematics and model limits", "arm_ik": arm,
            "desktop": desktop, "variants": reports, "recorded_penetration": depth,
            "ready_for_hardware_openloop": False,
            "blocking_checks": ["right hand and r_mount cross the stand-bottom desktop plane at both rates",
                                "no target-arm model and measured base alignment for reachability, collision and limits",
                                "device-specific Wuji calibration and firmware limits are unverified"],
            "numeric_methods": {"wrist": "30 Hz second-order central position differences, one-sided at endpoints; "
                                "spatial rotation-log step rates averaged at sample times, finite-differenced acceleration",
                                "fingers": "30 Hz central differences, second-order one-sided at endpoints",
                                "desktop": "minimum exact convex-mesh support over 27 native colliders at each sample; "
                                "right-hand measured and target finger angles at exported wrist pose"}}
    write_json(OUT / "trajectory_meta.json", meta)
    write_json(OUT / "openloop_safety_audit.json", safe)


def render(device):
    raw, _, candidates, _ = selection()
    best = candidates[0]
    base = read_v2()
    frames = raw["phase"]
    poses = as_wxyz(np.concatenate((raw["wrist_pose_world_xyzw"], raw["tray_pose_world_xyzw"][:, None]), axis=1))
    bundle = (frames, raw["qpos"], *base[2:6], poses, raw["fingertip_pos_world_m"], *base[8:])
    directory = OUT / "render_work"
    directory.mkdir(exist_ok=True)
    cfg = replay.ReplaySceneCfg(num_envs=1, env_spacing=1., replicate_physics=True)
    asset = directory / "stand_render.usda"
    replay.stand_render_asset(asset)
    cfg.stand.spawn.usd_path = str(asset)
    sim_cfg = sim_utils.SimulationCfg(dt=1./30, device=device, create_stage_in_memory=True,
                                     physics=NewtonCfg(solver_cfg=MJWarpSolverCfg(), num_substeps=1, use_cuda_graph=False))
    args = SimpleNamespace(output=directory, mode="kinematic", device=device, thumb_reference=None)
    angles = np.rad2deg(raw["angle_rad"])
    force = raw["fingertip_force_n"].max(axis=1)

    def annotate(image, view, frame, _time, _angles, _ref):
        i = int(frame) - int(frames[0])
        img = image.copy()
        cv2.rectangle(img, (0, 0), (img.shape[1], 70), (26, 29, 35), -1)
        cv2.putText(img, f"Top 1 | E0 / seed {best['seed']} / env {best['env']} | {view}", (12, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, .62, (240, 242, 245), 1, cv2.LINE_AA)
        cv2.putText(img, f"Frame {frame} | Right depth {raw['right_peak_mm'][i]:.3f} mm | "
                    f"Tip max {force[i]:.2f} N | Hinges {angles[i, 0]:.1f}/{angles[i, 1]:.1f} deg | Kp=0",
                    (12, 54), cv2.FONT_HERSHEY_SIMPLEX, .52, (191, 242, 206), 1, cv2.LINE_AA)
        return img

    with launch(sim_cfg, device), patch.object(replay, "annotate", annotate):
        replay.replay(args, sim_cfg, cfg, bundle)
    (directory / "replay.mp4").replace(OUT / "top1_replay.mp4")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("export", "render"))
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    (export if args.task == "export" else render)(args.device)


if __name__ == "__main__":
    main()
