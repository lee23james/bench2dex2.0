"""Repair only the Wuji right ring finger and validate the reference_v2 rollout."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import mujoco
import mujoco_warp as mjw
import numpy as np
from scipy.optimize import LinearConstraint, minimize
import torch

import isaaclab.sim as sim_utils
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg, NewtonManager

from eval_step0_scene import THUMB_REF, config, scene_args
from eval_suite import launch, versions, write_json
from penetration import HAND_GROUPS, STAND_PARTS
import policy_v0
from policy_v0 import GraspScene
import replay
from step05_reference import compare_contacts, frame_ranges, run_assisted

OUT = Path(__file__).resolve().parent / "results" / "reference_v2"
EDIT_START, CORE_START, CORE_END, EDIT_END = 152, 159, 172, 179
CORE = np.arange(CORE_START, CORE_END + 1)
WINDOW = np.arange(EDIT_START, EDIT_END + 1)
RING = HAND_GROUPS.index("ring_finger")
HOOK = STAND_PARTS.index("hook_left")
RING_CATEGORY = 1 + len(HAND_GROUPS) + RING
TRAY = STAND_PARTS.index("tray")
DIGITS = ("index_finger", "thumb")
THRESHOLDS = (1., 2., 5., 8.)
GRASP = (129, 154)
OPENING = (155, 276)
CLEARANCE_MM = .07
TARGET_FULL_HAND_MM = .9


def parent_bundle():
    return replay.load_reference(THUMB_REF)


def ring_columns(order):
    ids = [i for i, name in enumerate(order) if name.startswith("r_ring_finger_")]
    if len(ids) != 4:
        raise ValueError("Expected the four Wuji right-ring joint channels")
    return ids


def read_v2():
    expected = parent_bundle()
    frames, parent, _, order, _, _, _, tips, trajectory_sha, _ = expected
    ids = ring_columns(order)
    untouched = [i for i in range(parent.shape[1]) if i not in ids]
    fixed_frames = (frames <= EDIT_START) | (frames >= EDIT_END)
    tip_ids = [i for i, name in enumerate(replay.TIPS) if name != "ring_finger"]
    with np.load(OUT / "reference.npz") as ref:
        pose, new_tips = ref["qpos_kinematic"], ref["fingertip_pos_world_m"]
        if (ref["parent_reference_sha256"].item() != replay.sha256(THUMB_REF)
                or ref["source_sha256"].item() != trajectory_sha
                or not np.array_equal(ref["frame_indices"], frames)
                or ref["qpos_order"].tolist() != order
                or pose.shape != parent.shape or new_tips.shape != tips.shape
                or not np.isfinite(pose).all() or not np.isfinite(new_tips).all()
                or not np.array_equal(pose[:, untouched], parent[:, untouched])
                or not np.array_equal(pose[fixed_frames], parent[fixed_frames])
                or not np.array_equal(new_tips[:, 0], tips[:, 0])
                or not np.array_equal(new_tips[:, 1, tip_ids], tips[:, 1, tip_ids])
                or not np.array_equal(new_tips[fixed_frames], tips[fixed_frames])):
            raise ValueError("reference_v2 must preserve the frozen parent outside the permitted ring channels")
    return (frames, pose, *expected[2:7], new_tips, *expected[8:])


def blend_weights():
    """Add raised-cosine corrections around a frame-by-frame core fit."""
    weights = np.zeros((len(WINDOW), len(CORE)))
    for i, frame in enumerate(WINDOW):
        if frame < CORE_START:
            t = (frame - EDIT_START) / (CORE_START - EDIT_START)
            weights[i, 0] = .5 - .5 * np.cos(np.pi * t)
        elif frame > CORE_END:
            t = (EDIT_END - frame) / (EDIT_END - CORE_END)
            weights[i, -1] = .5 - .5 * np.cos(np.pi * t)
        else:
            weights[i, frame - CORE_START] = 1.
    return weights


class NativeGeometry:
    """Shared compiled MuJoCo model and MJWarp collision-shape mapping."""

    def __init__(self, scene, bundle):
        self.scene = scene
        self.frames, self.source, _, self.order, columns, channels, *_ = bundle
        self.solver = NewtonManager._solver
        self.model = self.solver.mj_model
        self.mjw_model = self.solver.mjw_model
        self.data = self.solver.mjw_data
        self.newton = NewtonManager.get_model()
        self.categories = scene.penetration.category.numpy()[0]
        self.shape_mapping = self.solver.mjc_geom_to_newton_shape.numpy()[0]
        self.tips = scene.right.body_names.index("r_ring_finger_tip")
        self.assets = [
            (scene.scene[side], [columns[channels[side][name]] for name in scene.scene[side].joint_names])
            for side in ("left", "right", "stand")
        ]
        self.ring_ids = ring_columns(self.order)
        names = [mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, joint)
                 for joint in range(self.model.njnt)]
        ring_joint_ids = []
        for col in self.ring_ids:
            matched = [i for i, name in enumerate(names) if name and name.endswith("_" + self.order[col])]
            if len(matched) != 1:
                raise ValueError(f"Expected one native joint for {self.order[col]}")
            ring_joint_ids.extend(matched)
        self.ring_qpos = self.model.jnt_qposadr[ring_joint_ids]
        self.ring_limits = self.model.jnt_range[ring_joint_ids]
        self.ring_geom = self.ids(RING_CATEGORY)
        self.hook_geom = self.ids(-1 - HOOK)
        self.ring_hook_pairs = self.pairs(self.ring_geom, self.hook_geom)
        self.ring_other_pairs = self.pairs(self.ring_geom, np.flatnonzero((self.categories < 0)
                                                                        & (self.categories != -1 - HOOK)))
        self.cpu = mujoco.MjData(self.model)

    def ids(self, category):
        return np.flatnonzero(self.categories == category)

    def pairs(self, a_ids, b_ids):
        return [(int(a), int(b)) for a in a_ids for b in b_ids
                if self.model.geom_contype[a] & self.model.geom_conaffinity[b]
                or self.model.geom_contype[b] & self.model.geom_conaffinity[a]]

    def on_gpu(self, row):
        for asset, cols in self.assets:
            q = self.scene.tensor(row[cols][None])
            asset.write_joint_state_to_sim_index(position=q, velocity=torch.zeros_like(q))
        self.scene.sim.forward()
        self.solver._update_mjc_data(self.data, self.newton, NewtonManager.get_state_0())
        mjw.kinematics(self.mjw_model, self.data)

    def cpu_templates(self, indices):
        qpos = []
        for i in indices:
            self.on_gpu(self.source[i])
            qpos.append(self.data.qpos.numpy()[0])
        self.cpu.mocap_pos[:] = self.data.mocap_pos.numpy()[0]
        self.cpu.mocap_quat[:] = self.data.mocap_quat.numpy()[0]
        return np.asarray(qpos, dtype=np.float64)

    def ring_distances(self, template, angles, pairs):
        self.cpu.qpos[:] = template
        self.cpu.qpos[self.ring_qpos] = angles
        mujoco.mj_kinematics(self.model, self.cpu)
        return np.asarray([1000. * mujoco.mj_geomDistance(self.model, self.cpu, a, b, .025, None)
                           for a, b in pairs])


def fit_ring(geometry, original, fps):
    indices = WINDOW - geometry.frames[0]
    ref = original[indices, :][:, geometry.ring_ids]
    angle_step_cap = np.abs(np.diff(original[:, geometry.ring_ids], axis=0)).max(axis=0)
    templates = geometry.cpu_templates(indices)
    blend = blend_weights()
    velocity_matrix = np.kron(np.diff(blend, axis=0), np.eye(4))
    limit_matrix = np.kron(blend, np.eye(4))
    step = np.diff(ref, axis=0)
    lo, hi = geometry.ring_limits.T
    # Mechanical range and original full-length per-joint speed limit are both hard constraints.
    linear = [
        LinearConstraint(limit_matrix, (lo - ref).ravel(), (hi - ref).ravel()),
        LinearConstraint(velocity_matrix, (-angle_step_cap + 2e-7 - step).ravel(),
                         (angle_step_cap - 2e-7 - step).ravel()),
    ]
    pairs = geometry.ring_hook_pairs + geometry.ring_other_pairs
    n_hook = len(geometry.ring_hook_pairs)
    clearance = np.r_[np.full(n_hook, CLEARANCE_MM), np.full(len(pairs) - n_hook, -.84)]
    curvature = np.diff(blend, n=2, axis=0)
    regularizer = np.kron(blend.T @ blend + 16. * curvature.T @ curvature, np.diag([1., 1.5, 1., .7]))
    initial = np.zeros((len(CORE), 4))
    active = np.flatnonzero(blend.any(axis=1))
    cache = {}

    def objective(x):
        return .5 * x @ regularizer @ x

    def derivative(x):
        return regularizer @ x

    def distance_values(x):
        if "x" in cache and np.array_equal(cache["x"], x):
            return cache["distance"]
        angles = ref + blend @ x.reshape(-1, 4)
        distance = np.asarray([geometry.ring_distances(templates[i], angles[i], pairs) for i in active])
        cache.clear()
        cache.update(x=x.copy(), angles=angles, distance=distance)
        return distance

    def distance_gradients(x):
        distance_values(x)
        angles = cache["angles"]
        fd = 2e-5
        partials = []
        for i in active:
            angle = angles[i]
            partials.append(np.stack([
                (geometry.ring_distances(templates[i], angle + delta, pairs)
                 - geometry.ring_distances(templates[i], angle - delta, pairs)) / (2. * fd)
                for delta in np.eye(4) * fd
            ], axis=-1))
        return np.einsum("fpk,fj->fpjk", partials, blend[active]).reshape(-1, x.size)

    # Small directional warm starts find the lower-cost side of the hook when a mesh is deeply inside.
    norms = ((0., 0., 0., 0.), (12., -8., 12., 3.), (-18., 0., -15., -3.),
             (15., 11., 8., 2.), (-12., -10., -5., -3.), (9., 0., 24., 10.),
             (-7., 0., 20., 0.), (16., 0., -17., 0.), (-24., 0., 15., 0.))
    sine = np.sin(np.linspace(.30, np.pi - .30, len(CORE)))[:, None]
    candidates = []
    audits = []
    for seed in norms:
        result = minimize(objective, (initial + sine * np.deg2rad(seed)).ravel(), jac=derivative,
                          constraints=[*linear, {"type": "ineq",
                                                 "fun": lambda x: (distance_values(x) - clearance).ravel(),
                                                 "jac": distance_gradients}],
                          method="SLSQP", options={"maxiter": 85, "ftol": 1e-9})
        x = result.x
        signed = distance_values(x)
        remaining = float((signed - clearance).min())
        limits_ok = all((c.lb <= c.A @ x + 1e-8).all() and (c.A @ x <= c.ub + 1e-8).all() for c in linear)
        feasible = limits_ok and remaining >= -3e-4
        row = {"initial_offset_deg": list(seed), "iterations": int(result.nit),
               "solver_success": bool(result.success), "message": str(result.message),
               "objective": float(result.fun), "clearance_residual_mm": remaining,
               "minimum_hook_clearance_mm": float(signed[:, :n_hook].min()),
               "joint_limit_and_speed_constraints": bool(limits_ok), "feasible": bool(feasible)}
        audits.append(row)
        print("IK", row, flush=True)
        if feasible:
            candidates.append((result.fun, x.copy()))
    if not candidates:
        raise RuntimeError("No feasible ring-only IK trajectory met the clearance and per-joint speed bounds")
    cost, selected = min(candidates, key=lambda t: t[0])
    updated = original.copy()
    updated[np.ix_(indices, geometry.ring_ids)] = ref + blend @ selected.reshape(-1, 4)
    return updated, {"solver": "SLSQP with per-frame finite-difference Jacobians on compiled native convex geoms",
                     "minimum_hook_ik_margin_mm": CLEARANCE_MM, "ring_other_stand_depth_limit_mm": .84,
                     "input_per_joint_full_motion_speed_caps_deg_s": np.rad2deg(angle_step_cap * fps).tolist(),
                     "chosen_objective": float(cost), "multistart": audits}


def scan(geometry, motion):
    shape = (len(motion), 2, len(STAND_PARTS), len(HAND_GROUPS))
    depths = np.empty(shape, dtype=np.float32)
    tips = np.empty((len(motion), 3), dtype=np.float32)
    signed_hook = np.empty(len(motion), dtype=np.float64)
    # Distances are computed on the same compiled native convex mesh pieces that MJWarp
    # uses, keeping real positive separation rather than approximating it from fingertip markers.
    distance_mm = np.empty((len(motion), len(DIGITS)), dtype=np.float64)
    tip_sensor_mm = np.empty_like(distance_mm)
    tray = geometry.ids(-1 - TRAY)
    finger_pairs, sensor_pairs = [], []
    for name in DIGITS:
        ids = geometry.ids(1 + len(HAND_GROUPS) + HAND_GROUPS.index(name))
        sensor = [i for i in ids if f"/r_{name}_tip_sensor_frame/" in
                  geometry.newton.shape_label[geometry.shape_mapping[i]]]
        finger_pairs.append(geometry.pairs(ids, tray))
        sensor_pairs.append(geometry.pairs(sensor, tray))
    before = geometry.scene.sim.get_physics_step_count()
    monitor = geometry.scene.penetration
    for i, row in enumerate(motion):
        geometry.on_gpu(row)
        mjw.collision(geometry.mjw_model, geometry.data)
        monitor.peak.zero_()
        monitor.sample()
        if max(int(geometry.data.ncollision.numpy()[0]), int(geometry.data.nacon.numpy()[0])) > geometry.data.naconmax:
            raise RuntimeError("MJWarp geometry scan overflowed")
        depths[i] = monitor.tensor.cpu().numpy()[0]
        tips[i] = geometry.scene.right.data.body_link_pos_w.torch[0, geometry.tips].cpu().numpy()
        geometry.cpu.qpos[:] = geometry.data.qpos.numpy()[0]
        geometry.cpu.mocap_pos[:] = geometry.data.mocap_pos.numpy()[0]
        geometry.cpu.mocap_quat[:] = geometry.data.mocap_quat.numpy()[0]
        mujoco.mj_kinematics(geometry.model, geometry.cpu)

        def nearest(pairs):
            return min(1000. * mujoco.mj_geomDistance(geometry.model, geometry.cpu, a, b, .20, None)
                       for a, b in pairs)

        signed_hook[i] = nearest(geometry.ring_hook_pairs)
        for j, (group, sensor) in enumerate(zip(finger_pairs, sensor_pairs)):
            distance_mm[i, j] = nearest(group)
            tip_sensor_mm[i, j] = nearest(sensor)
    if geometry.scene.sim.get_physics_step_count() != before:
        raise RuntimeError("FK collision scan performed physics integration")
    np.testing.assert_allclose(np.maximum(-signed_hook, 0.), depths[:, 1, HOOK, RING], atol=.025)
    return depths, tips, signed_hook, distance_mm, tip_sensor_mm


def conditions(frames, mask, fps):
    frame_spans = frame_ranges(frames[mask])
    run = max(frame_spans, key=lambda a: a[1] - a[0], default=None)
    return {"valid_frames": int(mask.sum()), "frame_ranges": frame_spans,
            "first_frame": int(frame_spans[0][0]) if frame_spans else None,
            "last_frame": int(frame_spans[-1][1]) if frame_spans else None,
            "longest_contiguous_range": run,
            "longest_contiguous_frames": run[1] - run[0] + 1 if run else 0,
            "nominal_seconds": float(mask.sum() / fps)}


def summarize_masks(frames, distance, sensor, fps):
    def evaluate(data):
        summary = {}
        for threshold in THRESHOLDS:
            digit_mask = data <= threshold
            both = digit_mask.all(axis=1)
            phases = {}
            for label, (start, stop) in (("grasp", GRASP), ("opening", OPENING)):
                phase = (frames >= start) & (frames <= stop)
                phases[label] = {"frames_inclusive": [start, stop], "phase_frames": int(phase.sum()),
                                 "both": conditions(frames, both & phase, fps),
                                 "per_digit": {name: conditions(frames, digit_mask[:, i] & phase, fps)
                                               for i, name in enumerate(DIGITS)}}
            summary[str(int(threshold))] = {"threshold_mm": threshold,
                                         **{name: conditions(frames, digit_mask[:, i], fps)
                                            for i, name in enumerate(DIGITS)},
                                         "both": conditions(frames, both, fps), "phases": phases}
        return summary

    rows = evaluate(distance)
    acceptable = [int(t) for t, row in rows.items() if all(
        phase["both"]["valid_frames"] == phase["phase_frames"] for phase in row["phases"].values())]
    required_by_phase = {}
    for label, (a, b) in (("grasp", GRASP), ("opening", OPENING)):
        phase = (frames >= a) & (frames <= b)
        idx, digit = np.unravel_index(distance[phase].argmax(), distance[phase].shape)
        required_by_phase[label] = {"distance_mm": float(distance[phase].max()),
                                    "frame": int(frames[phase][idx]), "digit": DIGITS[digit]}
    return {
        "method": "minimum signed convex mesh distance over Wuji digit collision pieces and tray collision pieces "
                  "from the Newton MJWarp model (MuJoCo geomDistance); frame is active if distance <= threshold",
        "physical_distance_unit": "mm",
        "groups": list(DIGITS), "frames_inclusive": [int(frames[0]), int(frames[-1])],
        "thresholds": rows, "tip_sensor_only_sensitivity": evaluate(sensor),
        "smallest_threshold_covering_grasp_and_opening_mm": min(acceptable) if acceptable else None,
        "distance_required_for_complete_phase_by_geometry": required_by_phase,
        "per_frame": [{"frame": int(frame), "digit_distance_mm": distance[i].tolist(),
                       "tip_sensor_distance_mm": sensor[i].tolist()} for i, frame in enumerate(frames)],
    }


def peak_depth(depth, frames, mask, *, sides=(1,), groups=None):
    if groups is None:
        groups = tuple(range(len(HAND_GROUPS)))
    values = depth[mask][:, sides][:, :, :, groups]
    idx, side, part, group = np.unravel_index(values.argmax(), values.shape)
    return {"mm": float(values.max()), "frame": int(frames[mask][idx]),
            "side": ("left", "right")[sides[side]], "stand_part": STAND_PARTS[part],
            "hand_group": HAND_GROUPS[groups[group]]}


@torch.inference_mode()
def repair(device):
    bundle = parent_bundle()
    frames, original, fps, order, _, _, _, tips, source_hash, _ = bundle
    args = scene_args(device, 83, 1, 0., OUT)
    cfg = config(device, nconmax=1024, cuda_graph=False)
    with launch(cfg, device):
        scene = GraspScene(cfg, args)
        geometry = NativeGeometry(scene, bundle)
        qpos, fit = fit_ring(geometry, original, fps)
        before, _, before_signed, before_distance, before_sensor = scan(geometry, original)
        after, ring_tip, after_signed, after_distance, after_sensor = scan(geometry, qpos)
        collider_labels = {
            name: [geometry.newton.shape_label[geometry.shape_mapping[i]] for i in ids]
            for name, ids in (("right_ring_finger", geometry.ring_geom), ("left_hook", geometry.hook_geom))
        }
    ids = ring_columns(order)
    ring_delta = qpos[:, ids] - original[:, ids]
    changed = np.any(ring_delta != 0., axis=1)
    tips = tips.copy()
    tips[changed, 1, replay.TIPS.index("ring_finger")] = ring_tip[changed]
    np.savez_compressed(OUT / "reference.npz", frame_indices=frames, qpos_kinematic=qpos,
                        qpos_order=np.asarray(order), fingertip_pos_world_m=tips, source_sha256=source_hash,
                        parent_reference_sha256=replay.sha256(THUMB_REF))
    read_v2()
    np.testing.assert_allclose(before_distance, after_distance, rtol=0., atol=1e-7)
    np.testing.assert_allclose(before_sensor, after_sensor, rtol=0., atol=1e-7)
    nonring = [i for i in range(len(HAND_GROUPS)) if i != RING]
    np.testing.assert_allclose(before[:, 1, :, nonring], after[:, 1, :, nonring], rtol=0., atol=.003)
    np.testing.assert_allclose(before[:, 0], after[:, 0], rtol=0., atol=.003)
    core = (frames >= CORE_START) & (frames <= CORE_END)
    edit = (frames >= EDIT_START) & (frames <= EDIT_END)
    scores = {}
    for label, mask in (("core", core), ("with_blends", edit)):
        scores[label] = {
            "frame_range": [int(frames[mask][0]), int(frames[mask][-1])],
            "right_ring_left_hook_penetration_mm": {"before": float(before[mask, 1, HOOK, RING].max()),
                                                    "after": float(after[mask, 1, HOOK, RING].max())},
            "right_ring_left_hook_min_signed_mm": {"before": float(before_signed[mask].min()),
                                                   "after": float(after_signed[mask].min())},
            "right_hand_peak": {"before": peak_depth(before, frames, mask),
                                "after": peak_depth(after, frames, mask)},
            "right_nonedited_groups_peak": peak_depth(before, frames, mask, groups=nonring),
            "both_hands_peak": {"before": peak_depth(before, frames, mask, sides=(0, 1)),
                                "after": peak_depth(after, frames, mask, sides=(0, 1))},
            "right_hand_over_point9_frame_ranges": frame_ranges(frames[mask & (after[:, 1].max(axis=(1, 2)) > .9)]),
        }
    # Include every time interval touching the edit window, including the two outside joins.
    edit_edges = edit[1:] | edit[:-1]
    old_speed = np.abs(np.diff(original[:, ids], axis=0)) * fps
    new_speed = np.abs(np.diff(qpos[:, ids], axis=0)) * fps
    speed = {
        order[i]: {"original_full_peak_deg_s": float(np.rad2deg(old_speed[:, j].max())),
                   "v2_repair_peak_deg_s": float(np.rad2deg(new_speed[edit_edges, j].max())),
                   "v2_full_peak_deg_s": float(np.rad2deg(new_speed[:, j].max()))}
        for j, i in enumerate(ids)
    }
    speeds_ok = bool((new_speed[edit_edges].max(axis=0) <= old_speed.max(axis=0) + 1e-9).all())
    clearance_ok = bool(scores["with_blends"]["right_ring_left_hook_min_signed_mm"]["after"] >= 0.
                        and scores["with_blends"]["right_ring_left_hook_penetration_mm"]["after"] == 0.)
    full_ok = scores["with_blends"]["right_hand_peak"]["after"]["mm"] <= TARGET_FULL_HAND_MM
    provenance = {
        "input": str(THUMB_REF.relative_to(OUT.parent.parent)),
        "input_sha256": replay.sha256(THUMB_REF), "frozen_source_sha256": source_hash,
        "reference_sha256": replay.sha256(OUT / "reference.npz"),
        "changed_joint_names": [order[i] for i in ids],
        "changed_frame_ranges": frame_ranges(frames[changed]),
        "max_abs_change_deg_by_joint": dict(zip([order[i] for i in ids],
                                               np.rad2deg(np.abs(ring_delta).max(axis=0)).tolist())),
        "max_abs_change_deg": float(np.rad2deg(np.abs(ring_delta).max())),
        "core_frames": [CORE_START, CORE_END], "cosine_blend_ranges": [[EDIT_START, CORE_START], [CORE_END, EDIT_END]],
        "collision_geom_labels": collider_labels, "runtime": versions(), "fit": fit,
        "kinematic_validation": {"physics_steps": 0, "depth_backend": "MJWarp PenetrationMonitor",
                                 "scores": scores, "speed_deg_s": speed,
                                 "clearance_nonnegative": clearance_ok,
                                 "speed_at_or_below_parent_peaks": speeds_ok,
                                 "whole_right_hand_target_mm": TARGET_FULL_HAND_MM,
                                 "whole_right_hand_target_met": full_ok},
    }
    write_json(OUT / "provenance.json", provenance)
    write_json(OUT / "contact_masks.json", summarize_masks(frames, after_distance, after_sensor, fps))
    np.savez_compressed(OUT / "kinematic_scan.npz", frames=frames, before_mm=before, after_mm=after,
                        before_hook_signed_mm=before_signed, after_hook_signed_mm=after_signed,
                        index_thumb_distance_mm=after_distance)
    if not clearance_ok or not speeds_ok:
        raise RuntimeError("Local ring clearance or reference speed validation failed")
    print("Kinematic checks", scores, speed, flush=True)


def rendered_replay(device):
    """Use the original replay.py implementation with the checked ring-only bundle."""
    directory = OUT / "replay_fk"
    directory.mkdir(exist_ok=False)
    args = SimpleNamespace(output=directory, mode="kinematic", device=device, thumb_reference=THUMB_REF)
    cfg = replay.ReplaySceneCfg(num_envs=1, env_spacing=1., replicate_physics=True)
    stand = directory / "stand_render.usda"
    replay.stand_render_asset(stand)
    cfg.stand.spawn.usd_path = str(stand)
    bundle = read_v2()
    sim_cfg = sim_utils.SimulationCfg(
        dt=1. / bundle[2], device=device, create_stage_in_memory=True,
        physics=NewtonCfg(solver_cfg=MJWarpSolverCfg(), num_substeps=1, use_cuda_graph=False),
    )
    with launch(sim_cfg, device):
        replay.replay(args, sim_cfg, cfg, bundle)
    verification = json.loads((directory / "verification.json").read_text())
    verification["reference_v2_sha256"] = replay.sha256(OUT / "reference.npz")
    write_json(directory / "verification.json", verification)


def d2_ring_hook_peaks(prior, trial, directory):
    paths = (OUT.parent / "step05_diagnostics" / prior["raw_gain_grid"], directory / "gain_grid.npz")
    peaks = {}
    for label, path, case in zip(("before", "after"), paths, (prior, trial)):
        with np.load(path) as data:
            frames = data["frames"]
            window = (frames >= 100) & (frames <= 200)
            peaks[label] = float(data["depth_mm"][window, case["selected_gain_index"], 1, HOOK, RING].max())
    return peaks


def d2(device):
    directory = OUT / "d2"
    directory.mkdir(exist_ok=True)
    bundle = read_v2()
    with patch.object(policy_v0, "load_reference", lambda _: bundle):
        trial = compare_contacts(run_assisted(device, directory))
    prior_path = OUT.parent / "step05_diagnostics" / "reference_feasibility.json"
    prior = json.loads(prior_path.read_text())["hinge_pd_zero_residual"]
    groups = [g for g in HAND_GROUPS if g != "ring_finger"]
    key = "grasp_contact_by_right_hand_group"
    comparison = {}
    for group in groups:
        def count_actual(rows):
            return sum(group in frame["actual_tray_contacts"] for frame in rows
                       if 100 <= frame["frame"] <= 200)

        comparison[group] = {
            "hard_contact": {side: {"hit": data[key][group]["hit_frames"],
                                    "expected": data[key][group]["expected_frames"],
                                    "missed_frame_ranges": data[key][group]["missed_frame_ranges"]}
                             for side, data in (("before", prior), ("after", trial))},
            "actual_contact_frames_100_200": {"before": count_actual(prior["frames"]),
                                             "after": count_actual(trial["frames"])},
        }
        if group in DIGITS:
            comparison[group]["near_reference_0p5mm"] = {
                side: data["near_reference_sensitivity"]["by_digit"][group]
                for side, data in (("before", prior), ("after", trial))
            }
    all_metric = [
        (entry["hard_contact"]["before"]["hit"], entry["hard_contact"]["after"]["hit"])
        for entry in comparison.values()
    ] + [
        (comparison[group]["near_reference_0p5mm"]["before"]["hit_frames"],
         comparison[group]["near_reference_0p5mm"]["after"]["hit_frames"]) for group in DIGITS
    ]
    write_json(OUT / "d2_validation.json", {
        "baseline": str(prior_path.relative_to(OUT.parent.parent)),
        "baseline_sha256": replay.sha256(prior_path),
        "baseline_selected_gains": prior["gains_tried"][prior["selected_gain_index"]]["kp_nm_per_rad"],
        "baseline_max_hinge_errors_deg": prior["axis_max_error_deg"],
        "reference_v2_sha256": replay.sha256(OUT / "reference.npz"),
        "checked_non_ring_groups": comparison,
        "original_reference_contacts_hit_count_regressed": any(new < old for old, new in all_metric),
        "any_non_ring_actual_contact_frame_count_regressed": any(
            x["actual_contact_frames_100_200"]["after"] < x["actual_contact_frames_100_200"]["before"]
            for x in comparison.values()),
        "ring_hook_dynamic_peak_mm_100_200": d2_ring_hook_peaks(prior, trial, directory),
        "match_window_inclusive": [100, 200], "trial": trial,
    })


def report():
    from reference_v2_report import build
    build(OUT)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("repair", "replay", "d2", "report"))
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.task == "repair":
        repair(args.device)
    elif args.task == "replay":
        rendered_replay(args.device)
    elif args.task == "d2":
        d2(args.device)
    else:
        report()


if __name__ == "__main__":
    main()
