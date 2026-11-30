"""Separate passive and hinge-servo tests of the frozen Wuji reference."""

from functools import wraps
import subprocess
from unittest.mock import patch

import mujoco_warp as mjw
import numpy as np
from scipy.spatial.transform import Rotation
import torch
import warp as wp

from eval_step0_scene import config, scene_args
from eval_suite import launch, overflow_flags, versions, write_json
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab_newton.assets import Articulation
from isaaclab_newton.physics import NewtonManager
from penetration import HAND_GROUPS, STAND_PARTS
from policy_v0 import DECIMATION, DT, GraspScene
import policy_v0
from replay import articulation, sha256

FRAMES = np.arange(37, 361)
TRAY = STAND_PARTS.index("tray")
FINGERS = ("index_finger", "thumb")
REFERENCE_NEAR_M = .0005
GAIN_GRID = ((30., 10.), (40., 15.), (60., 20.), (80., 25.), (100., 35.),
             (120., 40.), (160., 50.), (200., 65.), (240., 80.), (320., 110.))


def frame_ranges(frames):
    values = np.asarray(frames, dtype=int)
    runs = np.split(values, np.flatnonzero(np.diff(values) > 1) + 1)
    return [[int(run[0]), int(run[-1])] for run in runs if run.size]


def passive_result(out):
    with np.load(out / "zero_passive" / "rollout.npz") as raw:
        data = {name: value[:, 0] for name, value in raw.items()}
    phase = data["phase"].astype(int)
    if not np.array_equal(phase, FRAMES):
        raise RuntimeError("Passive run did not execute frames 37–360 at unit pace")
    angles = np.rad2deg(data["angle"].astype(np.float64))
    both = data["edge_hit"].all(-1)
    depth = data["penetration_mm"].max(axis=(2, 3))
    lower_reached = bool((angles[:, 0] > 2.).any())
    return {
        "seed": 83, "num_envs": 1, "pace_grasp": False, "goal_release_mm": 0.,
        "existing_left_reference_hold_and_brace_feedback": True,
        "pinch_formed": bool(both.any()), "pinch_frames_inclusive": frame_ranges(FRAMES[both]),
        "first_lost_pinch_frames": FRAMES[1:][both[:-1] & ~both[1:]].tolist(),
        "grasp_window_no_pinch_frames_inclusive": frame_ranges(FRAMES[(FRAMES >= 100) & (FRAMES <= 200) & ~both]),
        "failure": "no_edge_pinch" if not both.any() else "lower_hinge_stayed_below_2deg" if not lower_reached else None,
        "nominal_acquire_deadline_frame": 136,
        "axis_max_deg": angles.max(axis=0).tolist(), "axis_absolute_max_deg": np.abs(angles).max(axis=0).tolist(),
        "axis_final_deg": angles[-1].tolist(), "right_peak_mm": float(depth[:, 1].max()),
        "left_peak_mm": float(depth[:, 0].max()), "both_hands_peak_mm": float(depth.max()),
        "right_peak_frame": int(FRAMES[depth[:, 1].argmax()]),
        "raw_rollout": "zero_passive/rollout.npz",
        "frames": [{"frame": int(f), "hinges_deg": angles[i].tolist(),
                    "right_depth_mm": float(depth[i, 1]), "left_depth_mm": float(depth[i, 0]),
                    "edge_hit_index_thumb": data["edge_hit"][i].tolist()}
                   for i, f in enumerate(FRAMES)],
    }


def stand_with_diagnostic_command(name, physics=False):
    cfg = articulation(name, physics=physics)
    if name == "stand":
        cfg.actuators = {"diagnostic_servo": ImplicitActuatorCfg(
            joint_names_expr=[".*_hinge"], stiffness=0., damping=0., effort_limit_sim=200.,
        )}
    return cfg


def configure_diagnostic_mode(original_modes):
    @wraps(original_modes)
    def configure(asset, event):
        servo = asset.cfg.actuators.get("diagnostic_servo")
        if servo is None:
            return original_modes(asset, event)
        # Reserve native position and velocity channels before model allocation.
        # Runtime gains are installed then validated once GraspScene confirms its passive setup.
        with patch.object(servo, "stiffness", 1.), patch.object(servo, "damping", 1.):
            return original_modes(asset, event)
    return configure


def pose_reference(scene, frame_indices):
    for name, asset in (("left", scene.left), ("right", scene.right), ("stand", scene.stand)):
        targets = scene.ref[name][frame_indices].contiguous()
        asset.write_joint_state_to_sim_index(position=targets, velocity=torch.zeros_like(targets))
    scene.sim.forward()


def contact_points(scene, maximum_clearance_m=0.):
    """Keep one deepest collision point per right-hand group, in tray coordinates."""
    data = scene.penetration.data
    count = int(data.nacon.numpy()[0])
    if count > data.naconmax:
        raise RuntimeError("Contact buffer overflow")
    contact = data.contact
    geom = wp.to_torch(contact.geom)[:count].cpu().numpy()
    worlds = wp.to_torch(contact.worldid)[:count].cpu().numpy()
    distances = wp.to_torch(contact.dist)[:count].cpu().numpy()
    categories = scene.debug_categories
    valid = (worlds >= 0) & (worlds < scene.n) & (geom >= 0).all(-1)
    a, b = categories[worlds[valid, None], geom[valid]].T
    group = np.maximum(a, b) - 1 - len(HAND_GROUPS)
    mask = (np.minimum(a, b) == -1 - TRAY) & (group >= 0) & (distances[valid] <= maximum_clearance_m)
    selected = np.flatnonzero(valid)[mask]
    point = wp.to_torch(contact.pos)[:count].cpu().numpy()[selected]
    tray = scene.stand.data.body_link_pose_w.torch[:, scene.tray_id].cpu().numpy()
    local = Rotation.from_quat(tray[worlds[selected], 3:]).inv().apply(point - tray[worlds[selected], :3]) if len(point) else point
    results = [dict() for _ in range(scene.n)]
    for contact_id, group_id, xyz in zip(selected, group[mask], local):
        index = worlds[contact_id]
        finger = HAND_GROUPS[group_id]
        depth = float(-1000. * distances[contact_id])
        previous = results[index].get(finger)
        if previous is None or previous["signed_distance_mm"] > -depth:
            results[index][finger] = {"tray_local_xyz_mm": (xyz * 1000.).tolist(),
                                      "depth_mm": max(0., depth), "signed_distance_mm": -depth}
    return results


def gain_candidates(scene):
    # Use the same three representative reference poses for each gain pair. Critical damping is local
    # to a diagonal inertia model. The passive joint viscous loss contributes to that damping.
    initial_indices = torch.zeros(scene.n, dtype=torch.long, device=scene.device)
    inertias = []
    for frame in (37, 155, 277):
        pose_reference(scene, initial_indices + (frame - int(FRAMES[0])))
        mass = scene.stand.data.mass_matrix.torch[:, scene.hinges][:, :, scene.hinges]
        inertias.append(mass[0].diagonal().clone())
    inertia = torch.stack(inertias).median(0).values
    passive = scene.stand.data.joint_viscous_friction_coeff.torch[:, scene.hinges].clone()
    kp = scene.tensor(GAIN_GRID)
    kv = (2. * (inertia * kp).sqrt() - passive).clamp_min(0.)
    scene.stand.write_joint_stiffness_to_sim_index(stiffness=kp, joint_ids=scene.hinges)
    scene.stand.write_joint_damping_to_sim_index(damping=kv, joint_ids=scene.hinges)
    return kp, kv, torch.stack(inertias), passive


def verify_native_gains(scene, kp, kv):
    solver = NewtonManager._solver
    model = solver.mj_model
    gains = solver.mjw_model.actuator_gainprm.numpy()[:, :, 0]
    biases = solver.mjw_model.actuator_biasprm.numpy()
    import mujoco
    stand_channels = []
    for name in ("lower_hinge", "upper_hinge"):
        joints = [i for i in range(model.njnt) if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) or "").endswith(name)]
        if len(joints) != 1:
            raise RuntimeError(f"Could not identify native joint {name}")
        actuator = np.flatnonzero((model.actuator_trnid[:, 0] == joints[0])
                                  & (model.actuator_trntype == mujoco.mjtTrn.mjTRN_JOINT))
        if len(actuator) != 2:
            raise RuntimeError(f"Expected position and velocity channels for {name}, got {actuator}")
        stand_channels.append(actuator)
    for col, (pos, vel) in enumerate(stand_channels):
        np.testing.assert_allclose(gains[:, pos], kp.cpu().numpy()[:, col], rtol=1e-5)
        np.testing.assert_allclose(gains[:, vel], kv.cpu().numpy()[:, col], rtol=1e-5)
        np.testing.assert_allclose(biases[:, pos, 1], -gains[:, pos], rtol=1e-5)
        np.testing.assert_allclose(biases[:, vel, 2], -gains[:, vel], rtol=1e-5)
    return np.asarray(stand_channels)


@torch.inference_mode()
def run_assisted(device, output):
    args = scene_args(device, 83, len(GAIN_GRID), 0., output)
    args.pace_grasp = False
    args.steps = len(FRAMES)
    cfg = config(device)
    torch.manual_seed(args.seed)
    with launch(cfg, device):
        original_modes = Articulation._configure_joint_target_modes
        with patch.object(policy_v0, "articulation", stand_with_diagnostic_command), patch.object(
            Articulation, "_configure_joint_target_modes", configure_diagnostic_mode(original_modes)
        ):
            scene = GraspScene(cfg, args)
        scene.debug_categories = scene.penetration.category.numpy()
        kp, kv, inertias, passive = gain_candidates(scene)
        scene.generator.manual_seed(args.seed + 1000)
        scene.reset()
        q = scene.right.data.joint_pos.torch[:1].expand(scene.n, -1).contiguous()
        scene.right.write_joint_state_to_sim_index(position=q, velocity=torch.zeros_like(q))
        scene.sim.forward()
        scene.measurement = scene.sample()
        scene.shape = scene.approach(scene.measurement)
        write = scene.scene.write_data_to_sim
        fractional_targets = torch.arange(1, DECIMATION + 1, device=device, dtype=torch.float32) / DECIMATION
        slot = 0

        def write_with_servo():
            nonlocal slot
            target, previous = scene.hinge_reference[scene.step_id], scene.hinge_reference[max(0, scene.step_id - 1)]
            velocity = (target - previous) / (DECIMATION * DT)
            position = torch.lerp(previous, target, fractional_targets[slot % DECIMATION])
            stand_targets = scene.stand.actuators.target_command
            stand_targets.set_position_index(value=position.expand(scene.n, -1).contiguous(), joint_ids=scene.hinges)
            stand_targets.set_velocity_index(value=velocity.expand(scene.n, -1).contiguous(), joint_ids=scene.hinges)
            slot += 1
            write()

        depths, angles, points, forces = [], [], [], []
        sample_penetration = scene.penetration.sample
        frame_contacts = []

        def sample_with_points():
            sample_penetration()
            for merged, current in zip(frame_contacts, contact_points(scene)):
                for group, point in current.items():
                    if group not in merged or merged[group]["depth_mm"] < point["depth_mm"]:
                        merged[group] = point

        with patch.object(scene.scene, "write_data_to_sim", write_with_servo), patch.object(
            scene.penetration, "sample", sample_with_points
        ):
            for _ in FRAMES:
                frame_contacts = [dict() for _ in range(scene.n)]
                scene.step(scene.zero)
                depths.append(scene.penetration.tensor.clone())
                angles.append(scene.angles().clone())
                forces.append(scene.measurement["right_force"].norm(dim=-1))
                points.append(frame_contacts)
        channels = verify_native_gains(scene, kp, kv)
        solver = NewtonManager._solver
        flags = overflow_flags(solver.mjw_data)
        if flags:
            raise RuntimeError(f"MJWarp flags during servo trial: {flags}")
        depth, angle, forces = (torch.stack(values).cpu().numpy() for values in (depths, angles, forces))
        ref = scene.hinge_reference.cpu().numpy()
        error = np.abs(np.rad2deg(angle - ref[:, None]))
        if not np.isfinite(error).all():
            raise RuntimeError("Nonfinite hinge tracking")
        worst = error.max(axis=(0, 2))
        eligible = np.flatnonzero(worst < 2.)
        selected = int(eligible[0] if eligible.size else np.argmin(worst))
        frame_indices = torch.arange(scene.n, device=device, dtype=torch.long)

        def scan_reference(clearance_m):
            hits = []
            for start in range(0, FRAMES.size, scene.n):
                indices = (frame_indices + start).clamp(max=FRAMES.size - 1)
                pose_reference(scene, indices)
                solver._update_mjc_data(solver.mjw_data, NewtonManager.get_model(), NewtonManager.get_state_0())
                mjw.kinematics(solver.mjw_model, solver.mjw_data)
                mjw.collision(solver.mjw_model, solver.mjw_data)
                if int(solver.mjw_data.ncollision.numpy()[0]) > solver.mjw_data.naconmax:
                    raise RuntimeError("Reference scan broadphase overflow")
                hits.extend(contact_points(scene, clearance_m))
            return hits[:FRAMES.size]

        references = scan_reference(0.)
        # Widen only the FK query after all physics ticks. Signed distances and simulated contacts
        # stay on their original scales.
        margins = wp.to_torch(solver.mjw_model.geom_margin)
        tray_ids = np.flatnonzero(scene.debug_categories[0] == -1 - TRAY)
        margins[:, tray_ids] += REFERENCE_NEAR_M
        near_references = scan_reference(REFERENCE_NEAR_M)
        for exact, near in zip(references, near_references):
            if not set(exact).issubset(near):
                raise RuntimeError("Near-contact FK query missed exact collision pairs")
        grasp = (FRAMES >= 100) & (FRAMES <= 200)
        gain_sensitivity = []
        for world_index in range(scene.n):
            act = [frame[world_index] for frame in points]
            refs = [references, near_references]
            counts = []
            for ref_points in refs:
                total = sum(g in ref_points[i] for i in np.flatnonzero(grasp) for g in FINGERS)
                hits = sum(g in ref_points[i] and g in act[i] for i in np.flatnonzero(grasp) for g in FINGERS)
                counts.append({"hit": hits, "expected": total})
            filtered = depth[:, world_index, 1].copy()
            filtered[(FRAMES >= 159) & (FRAMES <= 172), STAND_PARTS.index("hook_left"),
                     HAND_GROUPS.index("ring_finger")] = 0.
            gain_sensitivity.append({"exact_digit_frame_hits": counts[0], "near_digit_frame_hits": counts[1],
                                     "filtered_grasp_peak_mm": float(filtered[grasp].max())})
        if overflow_flags(solver.mjw_data):
            raise RuntimeError("Mesh reference scan overflowed")
        np.savez_compressed(output / "gain_grid.npz", frames=FRAMES, angle_rad=angle,
                            reference_angle_rad=ref, depth_mm=depth, right_tip_force_n=forces)
        trial = {
            "gains_tried": [{"kp_nm_per_rad": gain.tolist(), "kv_nm_s_per_rad": damping.tolist(),
                             "hinge_max_error_deg": err.max(axis=0).tolist(),
                             "hinge_mae_deg": err.mean(axis=0).tolist(), **sensitivity}
                            for gain, damping, err, sensitivity in zip(
                                kp.cpu().numpy(), kv.cpu().numpy(), error.transpose(1, 0, 2), gain_sensitivity)],
            "selected_gain_index": selected, "meets_under_2deg_both_axes_all_frames": bool(eligible.size),
            "axis_max_error_deg": error[:, selected].max(axis=0).tolist(),
            "axis_mae_deg": error[:, selected].mean(axis=0).tolist(),
            "nominal_diagonal_inertia_kg_m2_by_reference_pose": inertias.cpu().tolist(),
            "inertia_sample_frames": [37, 155, 277], "passive_joint_damping_nm_s_per_rad": passive[0].cpu().tolist(),
            "critical_damping": "2 sqrt(kp * median diagonal inertia) minus existing passive viscous damping",
            "native_mjwarp_pos_vel_actuator_ids_per_hinge": channels.tolist(),
            "raw_gain_grid": str((output / "gain_grid.npz").relative_to(output.parent)),
            "seed": args.seed, "right_residual": 0., "fixed_base": True,
            "physics_hz": 120, "mjwarp_internal_substeps": 2, "same_initial_wrist_jitter_across_gains": True,
        }
    return trial, depth[:, selected], angle[:, selected], error[:, selected], forces[:, selected], references, near_references, [
        frame[selected] for frame in points
    ]


def compare_contacts(assisted):
    trial, depth, angles, error, forces, expected, near, actual = assisted
    grasp = (FRAMES >= 100) & (FRAMES <= 200)
    filtered = depth[:, 1].copy()
    excluded = (FRAMES >= 159) & (FRAMES <= 172)
    filtered[excluded, STAND_PARTS.index("hook_left"), HAND_GROUPS.index("ring_finger")] = 0.
    right_peak = filtered.max(axis=(1, 2))
    by_group, both_expected, both_actual, any_expected, any_actual = {}, [], [], [], []
    for group in HAND_GROUPS:
        exp = np.array([group in contacts for contacts in expected])
        sim = np.array([group in contacts for contacts in actual])
        hit = grasp & exp & sim
        miss = grasp & exp & ~sim
        valid = int((grasp & exp).sum())
        xyz_errors = [float(np.linalg.norm(np.array(expected[i][group]["tray_local_xyz_mm"])
                                          - actual[i][group]["tray_local_xyz_mm"]))
                      for i in np.flatnonzero(hit)]
        by_group[group] = {
            "expected_frames": valid, "hit_frames": int(hit.sum()),
            "hit_rate": float(hit.sum() / valid) if valid else None,
            "missed_frame_ranges": frame_ranges(FRAMES[miss]),
            "extra_frame_ranges": frame_ranges(FRAMES[grasp & ~exp & sim]),
            "deepest_point_error_median_mm": float(np.median(xyz_errors)) if xyz_errors else None,
            "deepest_point_error_p95_mm": float(np.percentile(xyz_errors, 95)) if xyz_errors else None,
        }
        if group in FINGERS:
            both_expected.append(exp)
            both_actual.append(sim)
    for native, mask in ((expected, any_expected), (actual, any_actual)):
        mask.extend(bool(contacts) for contacts in native)
    both_ref = np.logical_and.reduce(both_expected)
    both_sim = np.logical_and.reduce(both_actual)
    any_ref, any_sim = np.array(any_expected), np.array(any_actual)
    pairs_total = sum(by_group[group]["expected_frames"] for group in FINGERS)
    pairs_hit = sum(by_group[group]["hit_frames"] for group in FINGERS)
    contact_rate = pairs_hit / pairs_total if pairs_total else None
    near_stats = {}
    for group in FINGERS:
        near_mask = grasp & np.array([group in contacts for contacts in near])
        actual_mask = np.array([group in contacts for contacts in actual])
        count, hit = int(near_mask.sum()), int((near_mask & actual_mask).sum())
        near_stats[group] = {"expected_frames": count, "hit_frames": hit,
                             "hit_rate": hit / count if count else None,
                             "missed_frame_ranges": frame_ranges(FRAMES[near_mask & ~actual_mask])}
    raw_right_peak = depth[:, 1].max(axis=(1, 2))
    deep = grasp & (right_peak > 5.)
    trial.update({
        "grasp_inclusive": [100, 200],
        "reference_contact_definition": "native MJWarp collision detection on frozen repaired mesh FK, signed distance <= 0, no dynamics",
        "actual_contact_definition": "signed distance <= 0 on any of four 120 Hz physics samples in a frame",
        "near_reference_sensitivity": {"fk_clearance_max_mm": REFERENCE_NEAR_M * 1000.,
                                       "actual_still_requires_contact": True, "by_digit": near_stats},
        "positions": "deepest contact per hand group, in each scene's instantaneous tray axes",
        "deep_penetration_definition": "right hand vs whole stand, frame peak over four 120 Hz physics samples, > 5 mm",
        "excluded_pair_only": {"frames_inclusive": [159, 172], "hand_group": "ring_finger", "stand_part": "hook_left"},
        "grasp_contact_by_right_hand_group": by_group,
        "grasp_index_thumb_group_frame_hits": {"hit": pairs_hit, "expected": pairs_total, "rate": contact_rate},
        "grasp_dual_index_thumb_reference_frames": int((grasp & both_ref).sum()),
        "grasp_dual_index_thumb_hit_frames": int((grasp & both_ref & both_sim).sum()),
        "grasp_dual_index_thumb_missed_frame_ranges": frame_ranges(FRAMES[grasp & both_ref & ~both_sim]),
        "grasp_any_right_tray_expected_frames": int((grasp & any_ref).sum()),
        "grasp_any_right_tray_hit_frames": int((grasp & any_ref & any_sim).sum()),
        "grasp_any_right_tray_missed_frame_ranges": frame_ranges(FRAMES[grasp & any_ref & ~any_sim]),
        "grasp_filtered_right_peak_mm": float(right_peak[grasp].max()),
        "grasp_filtered_right_peak_frame": int(FRAMES[np.flatnonzero(grasp)[right_peak[grasp].argmax()]]),
        "grasp_right_depth_over_5mm_frames": int(deep.sum()),
        "grasp_right_depth_over_5mm_ranges": frame_ranges(FRAMES[deep]),
        "grasp_raw_right_peak_mm": float(raw_right_peak[grasp].max()),
        "predeclared_alignment_rule": ">= 80% index/thumb digit-frame hits and zero nonexcluded grasp frames >5 mm",
        "alignment": ("mostly_aligned" if contact_rate is not None and contact_rate >= .8 and not deep.any()
                      else "contact_mismatch_or_deep_overlap"),
        "frames": [{"frame": int(f), "hinges_deg": np.rad2deg(angles[i]).tolist(),
                    "hinge_abs_error_deg": error[i].tolist(),
                    "right_peak_mm": float(raw_right_peak[i]), "filtered_right_peak_mm": float(right_peak[i]),
                    "right_tray_group_depth_mm": dict(zip(HAND_GROUPS, depth[i, 1, TRAY].tolist())),
                    "right_tray_sensor_force_n": forces[i].tolist(),
                    "reference_tray_contacts": expected[i], "near_reference_tray_contacts": near[i],
                    "actual_tray_contacts": actual[i]}
                   for i, f in enumerate(FRAMES)],
    })
    return trial


def ensure_passive_run(device, output):
    run = output / "zero_passive"
    if (run / "rollout.npz").is_file():
        return
    logs = output / "logs"
    logs.mkdir(exist_ok=True)
    command = [
        str(policy_v0.HERE / "policy_v0.sh"), "zero", "--full-motion", "--wrist", "--hold-brace",
        "--thumb-reference", "results/thumb_repair_v1/reference.npz", "--measure-penetration", "--stiff-stand",
        "--seed", "83", "--num-envs", "1", "--device", device, "--output", str(run),
    ]
    with (logs / "zero_passive.log").open("w") as log:
        subprocess.run(command, cwd=policy_v0.HERE, stdout=log, stderr=subprocess.STDOUT, check=True)


def run_reference(device, output):
    ensure_passive_run(device, output)
    passive = passive_result(output)
    guided = output / "hinge_servo"
    guided.mkdir(exist_ok=True)
    assisted = compare_contacts(run_assisted(device, guided))
    write_json(output / "reference_feasibility.json", {
        "passive_zero_residual": passive, "hinge_pd_zero_residual": assisted,
        "runtime": versions(), "reference_sha256": sha256(policy_v0.HERE / "results/thumb_repair_v1/reference.npz"),
    })
