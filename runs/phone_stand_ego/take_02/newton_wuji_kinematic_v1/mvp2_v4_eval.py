"""Zero-hinge-assist v4 evaluation, finite fixture clearance and 30 Hz exports."""

import argparse
import csv
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import torch

import isaaclab.sim as sim_utils
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

from eval_step0_scene import EPISODES, GOAL_DEG, SEEDS, config
from eval_suite import launch, write_json
from mvp2_env import TRAY
from mvp2_eval import SUITES, candidates, pose_world_local, pose_wxyz, scenario_dir
from mvp2_v3_eval import SCORING_ARRAYS, STRICT_DEFINITION, score as physical_score, tip_errors
from mvp2_train import create_policy, ieee_stats
from mvp2_v2_env import FIRST, HORIZON, LAST
from mvp2_v3_env import CONTACT_THRESHOLD_N
from mvp2_v4_env import (FIXTURE, FIXTURE_NAMES, OUT, PARTS, FixtureGeometry, TeacherSceneV4, add_fixtures,
                         read_v3, reference_metadata)
from penetration import HAND_GROUPS
from policy_v0 import GraspScene, RIGHT_TIPS
import replay

CLEARANCE_EPS_MM = .001
ARCHIVED_EXPORT = OUT.with_name("mvp2_teacher_v3") / "openloop_export"
COLLECTION_ARRAYS = (*SCORING_ARRAYS, "fixture_min_signed_mm")


def capacity():
    return json.loads((OUT / "preflight.json").read_text())["nconmax"]


def load_teacher(scene, root):
    checkpoint = torch.load(root / "policy.pt", map_location=scene.device, weights_only=True)
    if checkpoint["obs_mode"] != "privileged_teacher" or checkpoint["obs_schema"] != scene.schema:
        raise ValueError("Saved observation schema and Teacher evaluation scene disagree")
    if checkpoint["reference"] != reference_metadata(scene):
        raise ValueError("Checkpoint and evaluation reference identity disagree")
    policy = create_policy(scene.observations(), scene.device)
    policy.load_state_dict(checkpoint["model_state_dict"])
    for name in ("actor", "critic"):
        normalizer = getattr(policy, name + "_obs_normalizer").state_dict()
        expected = checkpoint["obs_normalizer"][name]
        if normalizer.keys() != expected.keys() or any(not torch.equal(v, expected[k]) for k, v in normalizer.items()):
            raise ValueError(f"Checkpoint {name} normalizer state mismatch")
    return policy.eval(), checkpoint["training"]


@torch.inference_mode()
def evaluate_case(device, suite, seed):
    root = OUT
    output = scenario_dir(root, suite, seed)
    if (output / "rollout.npz").exists() or (output / "case.json").exists():
        raise FileExistsError(f"Archived v4 evaluation is already present at {output}")
    output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    cfg = config(device, nconmax=capacity())
    with launch(cfg, device):
        scene = TeacherSceneV4(cfg, device, seed, EPISODES, output, suite)
        scene.generator.manual_seed(seed + 1000)
        scene.reset(scene.world_ids)
        jitter = scene.initial_wrist_jitter.cpu().tolist()
        policy, trained = load_teacher(scene, root)
        if scene.servo_scale != 0.:
            raise RuntimeError("Teacher evaluation must force zero virtual hinge PD")
        scene.apply_servo()
        bundle = read_v3()
        names, columns, channels = bundle[3:6]
        joint_maps = {side: [columns[channels[side][name]] for name in scene.scene[side].joint_names]
                      for side in ("left", "right", "stand")}
        tip_ids = [[asset.body_names.index(f"{side[0]}_{name}_tip") for name in replay.TIPS]
                   for side, asset in (("left", scene.left), ("right", scene.right))]
        wrist_ids = [scene.left.body_names.index("l_mount"), scene.right_mount]
        origins = scene.scene.env_origins
        rows = {}
        for _ in range(HORIZON):
            action = policy.act_inference(scene.observations())
            scene.advance(action, measure_reward=False)
            measurement = GraspScene.sample(scene)  # Original edge windows are scoring only.
            penetration = scene.penetration.tensor[:, 1]
            raw_force = measurement["right_force"]
            measured_opposition = ((raw_force[:, :2].norm(dim=-1) > .25).all(-1) &
                                   (torch.nn.functional.cosine_similarity(raw_force[:, 0], raw_force[:, 1]) < -.5))
            joint = torch.empty((scene.n, len(names)), device=device)
            for side, ids in joint_maps.items():
                joint[:, ids] = scene.scene[side].data.joint_pos.torch
            wrists = torch.stack([pose_world_local(hand.data.body_link_pose_w.torch[:, idx], origins)
                                  for hand, idx in zip((scene.left, scene.right), wrist_ids)], dim=1)
            tray = pose_world_local(scene.pose(), origins)
            tips = torch.stack([hand.data.body_link_pos_w.torch[:, ids] - origins[:, None, :]
                                for hand, ids in zip((scene.left, scene.right), tip_ids)], dim=1)
            sample = {"phase": scene.phase, "angle_rad": scene.angles(), "edge_hit": measurement["edge_hit"],
                      "brace_force_n": scene.brace_force, "fingertip_force_n": raw_force.norm(dim=-1),
                      "pinch_depth_mm": penetration[:, TRAY, [HAND_GROUPS.index(k) for k in RIGHT_TIPS[:2]]],
                      "right_peak_mm": penetration.flatten(1).amax(1),
                      "right_depth_components_mm": penetration, "physical_opposing_tip_contact": measured_opposition,
                      "right_hand_tray_normal_force_n": scene.contact_monitor.force_n,
                      "right_command": scene.right_command, "qpos": joint, "wrist_pose_world_xyzw": wrists, "tray_pose_world_xyzw": tray,
                      "fingertip_pos_world_m": tips, "raw_action": action, "ema_action": scene.prev}
            for key, value in sample.items():
                rows.setdefault(key, []).append(value.clone())
        actuator_zero = all(bool(torch.count_nonzero(value) == 0) for value in (
            scene.gain[:, scene.pos_drive, 0], scene.gain[:, scene.vel_drive, 0],
            scene.bias[:, scene.pos_drive, 1], scene.bias[:, scene.vel_drive, 2]))
        if not actuator_zero:
            raise RuntimeError("Native evaluation hinge actuator is not disabled")
        arrays = {key: torch.stack(values).cpu().numpy() for key, values in rows.items()}
        if (not all(np.isfinite(a).all() for a in arrays.values())
                or not (arrays["phase"] == np.arange(FIRST, LAST + 1)[:, None]).all()):
            raise RuntimeError("Nonfinite or incomplete Teacher evaluation")
        physics = ieee_stats(scene)
        if physics["overflow"]:
            raise RuntimeError(f"Incomplete evaluation collision data: {physics}")
        physics_parameters = scene.physics_parameters.cpu().tolist()
    arrays["grasp_tip_world_error_mm"] = tip_errors(arrays, bundle)
    np.savez_compressed(output / "rollout.npz", **arrays)
    write_json(output / "case.json", {
        "suite": suite, "seed": seed, "episodes": EPISODES, "control_steps": HORIZON, "reference_window": [FIRST, LAST], "fixed_base": True,
        "jitter_seed": seed + 1000, "initial_wrist_jitter_m": jitter, "evaluation_kp_nm_per_rad": [0., 0.],
        "evaluation_kv_nm_s_per_rad": [0., 0.], "native_hinge_actuators_verified_zero": actuator_zero,
        "left_hold_brace_script": True, "right_scripts": [],
        "training_checkpoint": trained, "checkpoint_sha256": replay.sha256(root / "policy.pt"),
        "physics": physics, "physics_randomization_per_episode": physics_parameters,
        "observation_mode": "privileged_teacher",
        "qpos_order": names, "right_command_joint_names": list(scene.right.joint_names),
        "fixture_config_sha256": replay.sha256(FIXTURE),
        "depth_parts": list(PARTS),
    })


def render_eval(device, suite, seed, world):
    root = OUT
    case = scenario_dir(root, suite, seed)
    tag = f"{suite}_seed{seed}_world{world:02d}"
    output = OUT / "eval" / "videos" / tag
    output.mkdir(parents=True, exist_ok=True)
    with np.load(case / "rollout.npz") as data:
        qpos = data["qpos"][:, world]
        phases = data["phase"][:, world]
        poses = np.concatenate((data["wrist_pose_world_xyzw"][:, world],
                                data["tray_pose_world_xyzw"][:, world, None]), axis=1)
        poses = pose_wxyz(poses)
        tips = data["fingertip_pos_world_m"][:, world]
        depth = data["right_peak_mm"][:, world]
        fingers = data["fingertip_force_n"][:, world].max(axis=-1)
    with np.load(case / "fixture_clearance.npz") as safety:
        fixture_series = safety["effective_min_signed_mm"][:, world]
    base = read_v3()
    angles = np.rad2deg(qpos[:, [base[4][name] for name in replay.HINGES]])
    bundle = (phases, qpos, *base[2:6], poses, tips, *base[8:])
    cfg = replay.ReplaySceneCfg(num_envs=1, env_spacing=1., replicate_physics=True)
    add_fixtures(cfg, visible=True)
    asset = output / "stand_render.usda"
    replay.stand_render_asset(asset)
    cfg.stand.spawn.usd_path = str(asset)
    sim_cfg = sim_utils.SimulationCfg(dt=1./30, device=device, create_stage_in_memory=True,
                                     physics=NewtonCfg(solver_cfg=MJWarpSolverCfg(), num_substeps=1,
                                                       use_cuda_graph=False))
    args = SimpleNamespace(output=output, mode="kinematic", device=device, thumb_reference=None)

    def annotate(image, view, frame, time, _, __):
        i = int(frame) - FIRST
        img = image.copy()
        cv2.rectangle(img, (0, 0), (img.shape[1], 94), (26, 29, 35), -1)
        color = (255, 179, 175) if depth[i] > 2. else (190, 242, 206)
        cv2.putText(img, f"Teacher v4 | {suite} / {seed} / env {world}  |  {view}", (12, 27),
                    cv2.FONT_HERSHEY_SIMPLEX, .62, (240, 240, 240), 1, cv2.LINE_AA)
        cv2.putText(img, f"Frame {frame}  |  Whole right depth {depth[i]:.2f} mm  |  "
                    f"Hinges {angles[i, 0]:.1f}/{angles[i, 1]:.1f} deg  |  Kp 0",
                    (12, 54), cv2.FONT_HERSHEY_SIMPLEX, .58, color, 1, cv2.LINE_AA)
        cv2.putText(img, f"Pedestal {fixture_series[i,0]:+.2f} mm | Table {fixture_series[i,1]:+.2f} mm | Tip {fingers[i]:.1f} N",
                    (12, 79), cv2.FONT_HERSHEY_SIMPLEX, .52, color, 1, cv2.LINE_AA)
        return img

    with launch(sim_cfg, device), patch.object(replay, "annotate", annotate):
        replay.replay(args, sim_cfg, cfg, bundle)




def score(arrays, suite):
    # Shared physical scorer sees the fixture-inclusive maximum. Its archived v3 geometry
    # labels are replaced here with the full v4 collider taxonomy.
    summary, episodes = physical_score({k: v for k, v in arrays.items() if k != "right_depth_components_mm"}, suite)
    depth = arrays["right_depth_components_mm"]
    fixture = arrays["fixture_min_signed_mm"]
    fixture_peak = depth[:, :, -2:].max(axis=(0, 3))
    lowest = fixture.min(axis=0)
    summary["fixture_clearance_mm"] = {
        name: {"min": float(lowest[:, i].min()), "median_episode_min": float(np.median(lowest[:, i])),
               "episodes_with_overlap": int((lowest[:, i] < -CLEARANCE_EPS_MM).sum()),
               "max_aggregate_control_step_depth_mm": float(fixture_peak[:, i].max())}
        for i, name in enumerate(FIXTURE_NAMES)
    }
    summary["right_episode_peak_collision_counts"] = {}
    for i, row in enumerate(episodes):
        row["right_fixture_clearance_mm"] = dict(zip(FIXTURE_NAMES, lowest[i].tolist()))
        row["right_fixture_depth_mm"] = dict(zip(FIXTURE_NAMES, fixture_peak[i].tolist()))
        if row["right_episode_peak_depth_mm"] <= 0:
            continue
        sample, part, hand = np.unravel_index(depth[:,i].argmax(), depth[:,i].shape)
        row["right_episode_peak_collision"] = {"frame": int(arrays["phase"][sample, i]),
                                               "stand_part": PARTS[part], "hand_group": HAND_GROUPS[hand]}
        count = summary["right_episode_peak_collision_counts"]
        key = f"{HAND_GROUPS[hand]}/{PARTS[part]}"
        count[key] = count.get(key, 0) + 1
    return summary, episodes


@torch.inference_mode()
def measure_clearance(device):
    bundle = read_v3()
    cfg = config(device, nconmax=capacity(), cuda_graph=False)
    work = OUT / "eval" / "clearance_work"
    work.mkdir(exist_ok=True, parents=True)
    with launch(cfg, device):
        scene = TeacherSceneV4(cfg, device, 83, 1, work, "E0")
        geo = FixtureGeometry(scene, bundle, bundle[1][FIRST-int(bundle[0][0])])
        for suite in SUITES:
            for seed in SEEDS:
                folder = scenario_dir(OUT, suite, seed)
                output = folder / "fixture_clearance.npz"
                if output.exists():
                    continue
                with np.load(folder / "rollout.npz", allow_pickle=False) as data:
                    poses = data["qpos"]
                    substep = data["right_depth_components_mm"][:, :, -2:].max(-1)
                    observed = np.array([geo.signed_mm(row).min(-1) for row in poses.reshape(-1, poses.shape[-1])])
                    observed = observed.reshape(*poses.shape[:2], 2)
                    signed = np.where(substep > 0., np.minimum(observed, -substep), observed)
                    np.savez_compressed(output, fixtures=np.asarray(FIXTURE_NAMES), effective_min_signed_mm=signed,
                                        sample_pose_min_signed_mm=observed, substep_penetration_mm=substep)
                    print(f"{suite}/{seed} signed fixture minima: {signed.min(axis=(0,1))}", flush=True)


def launch_child(device, name, *args):
    with (OUT / "logs" / f"{name}.log").open("w") as log:
        subprocess.run([sys.executable, str(Path(__file__).resolve()), *args, "--device", device],
                       check=True, stdout=log, stderr=subprocess.STDOUT)
    print(f"Completed {name}", flush=True)


def evaluation():
    status = json.loads((OUT / "training_status.json").read_text())
    if status["status"] != "completed":
        raise RuntimeError("Formal v4 training must finish before evaluation")
    return status


def motion_rank(row):
    return (not row["strict_success"]["1.5"], not row["strict_success"]["2.0"],
            not row["final_within_5deg"], not row["physical_opposing_tip_pinch"],
            row["right_episode_peak_depth_mm"], max(row["final_abs_error_deg"]))


def run_eval(device):
    status = evaluation()
    sha = replay.sha256(OUT / "policy.pt")
    for suite in SUITES:
        for seed in SEEDS:
            path = scenario_dir(OUT, suite, seed)
            if not (path / "case.json").exists():
                launch_child(device, f"eval_{suite}_{seed}", "eval-case", suite, str(seed))
    launch_child(device, "eval_fixture_clearance", "clearance")

    results, all_rows, movies = {}, [], []
    for suite in SUITES:
        by_seed, raw, pool = {}, [], []
        for seed in SEEDS:
            folder = scenario_dir(OUT, suite, seed)
            case = json.loads((folder/"case.json").read_text())
            assert case["checkpoint_sha256"] == sha and case["fixture_config_sha256"] == replay.sha256(FIXTURE)
            assert case["native_hinge_actuators_verified_zero"] and not case["physics"]["overflow"]
            with np.load(folder / "rollout.npz", allow_pickle=False) as data, np.load(folder / "fixture_clearance.npz") as safe:
                arrays = {key: data[key] for key in SCORING_ARRAYS}
                arrays["fixture_min_signed_mm"] = safe["effective_min_signed_mm"]
            summary, rows = score(arrays, suite)
            write_json(folder / "case.json", {**case, "policy_metrics": summary, "per_episode": rows})
            raw.append(arrays)
            pool.extend(candidates(suite, seed, rows))
            by_seed[str(seed)] = summary
        merged = {key: np.concatenate([x[key] for x in raw], axis=1) for key in COLLECTION_ARRAYS}
        results[suite] = {"pooled": score(merged, suite)[0], "by_seed": by_seed}
        all_rows.extend(pool)
        chosen = min(pool, key=motion_rank)
        seed, world = chosen["seed"], chosen["episode_index"]
        tag = f"{suite}_seed{seed}_world{world:02d}"
        video = OUT / "eval" / "videos" / tag / "replay.mp4"
        if not video.is_file():
            launch_child(device, f"video_{tag}", "render-eval", suite, str(seed), str(world))
        movies.append({"path": str(video.relative_to(OUT)), **chosen})

    qualified = [row for row in all_rows if row["strict_success"]["2.0"]]
    qualified.sort(key=lambda row: (row["right_episode_peak_depth_mm"], row["suite"], row["seed"], row["episode_index"]))
    write_json(OUT / "eval" / "qualified_episodes.json", qualified)
    write_json(OUT / "eval" / "comparison.json", {
        "training": status, "checkpoint_sha256": sha, "fixture_config_sha256": replay.sha256(FIXTURE),
        "evaluation_kp_nm_per_rad": [0., 0.], "evaluation_kv_nm_s_per_rad": [0., 0.],
        "frames_inclusive": [FIRST, LAST], "end_target_deg": list(GOAL_DEG), "evaluation_episodes_per_seed": EPISODES,
        "strict_score": STRICT_DEFINITION + " (including pedestal and tabletop)",
        "fixture_clearance_definition": "per-sample exact native mesh-to-finite-box signed distance combined with the recorded maximum MJWarp substep overlap",
        "e2_protocol": "original seeded E2 joint/contact randomization, with the fixture sharing its friction scale",
        "results": results, "selected_videos": movies, "qualified_episodes_le_2mm": len(qualified),
    })


def export_helpers():
    path = ARCHIVED_EXPORT / "export_openloop.py"
    spec = importlib.util.spec_from_file_location("wuji_export_helpers", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_episode(row, scene, helper):
    suite, seed, world = row["suite"], row["seed"], row["episode_index"]
    folder = scenario_dir(OUT, suite, seed)
    case = json.loads((folder / "case.json").read_text())
    with np.load(folder / "rollout.npz", allow_pickle=False) as data:
        arr = {key: data[key][:,world].copy() for key in data.files}
    assert case["native_hinge_actuators_verified_zero"] and len(arr["phase"]) == HORIZON
    names = case["qpos_order"]
    right = [name for name in names if name.startswith("r_")]
    left = [name for name in names if name.startswith("l_")]
    rid = [names.index(name) for name in right]
    lid = [names.index(name) for name in left]
    actuator_ids = [case["right_command_joint_names"].index(name) for name in right]
    runtime_ids = [scene.right.joint_names.index(name) for name in right]
    hardware = helper.urdf_limits(right)
    urdf_range = np.array([joint["position_rad"] for joint in hardware])
    hard = scene.right.data.joint_pos_limits.torch[0, runtime_ids].cpu().numpy()
    soft = scene.right.data.soft_joint_pos_limits.torch[0, runtime_ids].cpu().numpy()
    np.testing.assert_allclose(hard, urdf_range, atol=2e-7, rtol=0.)
    stand = scene.stand.data.body_link_pose_w.torch[0, scene.base_id].cpu().numpy()
    fields = {
        "fps": np.asarray(30.), "time_scale": np.asarray(1.), "t_s": np.arange(HORIZON) / 30.,
        "source_frame": arr["phase"], "qpos_sim_measured": arr["qpos"], "qpos_sim_order": np.asarray(names),
        "right_finger_joint_names": np.asarray(right), "left_finger_joint_names": np.asarray(left),
        "right_finger_pos_measured_rad": arr["qpos"][:,rid], "right_finger_pos_target_rad": arr["right_command"][:,actuator_ids],
        "left_finger_pos_measured_rad": arr["qpos"][:,lid], "right_finger_soft_pos_limits_rad": soft,
        "right_finger_hard_pos_limits_rad": hard, "right_finger_wuji_urdf_pos_limits_rad": urdf_range,
        "right_finger_wuji_urdf_speed_limits_rad_s": np.array([item["velocity_rad_s"] for item in hardware]),
        "right_r_mount_world_xyzw": helper.continuous_pose(arr["wrist_pose_world_xyzw"][:,1]),
        "left_l_mount_world_xyzw": helper.continuous_pose(arr["wrist_pose_world_xyzw"][:,0]),
        "tray_world_xyzw": helper.continuous_pose(arr["tray_pose_world_xyzw"]),
        "stand_base_world_xyzw": np.broadcast_to(stand, (HORIZON,7)),
        "T_world_stand_base": helper.make_transform(stand), "z_table_stand_base_m": np.asarray(-.060),
        "hinge_rad": arr["angle_rad"], "hinge_order": np.asarray(replay.HINGES),
        "right_peak_penetration_mm": arr["right_peak_mm"], "right_fingertip_normal_force_n": arr["fingertip_force_n"],
        "right_hand_tray_normal_force_n": arr["right_hand_tray_normal_force_n"],
        "right_fingertip_order": np.asarray(RIGHT_TIPS), "right_depth_components_mm": arr["right_depth_components_mm"],
        "stand_parts": np.asarray(PARTS), "right_hand_groups": np.asarray(HAND_GROUPS),
        "hinge_assist_kp_nm_per_rad": np.zeros(2), "hinge_assist_kv_nm_s_per_rad": np.zeros(2),
    }
    return fields, stand, hardware, rid


def check_variant(geo, helper, fields, stand, hardware, rid):
    helper.update_derived(fields, stand)
    names, frames = geo.names[0], fields["source_frame"]
    safety = {"wrist_kinematics": helper.motion_metrics(fields),
              "right_finger_kinematics": helper.finger_metrics(fields, hardware)}
    good, clearances = True, {}
    fields["fixture_names"] = np.asarray(FIXTURE_NAMES)
    fields["right_fixture_geoms"] = np.asarray(names)
    for mode in ("measured", "target"):
        q = fields["qpos_sim_measured"].copy()
        q[:, rid] = fields[f"right_finger_pos_{mode}_rad"]
        clearance = np.array([geo.signed_mm(row, mount_pose=mount) for row, mount in zip(q, fields["right_r_mount_world_xyzw"])])
        fields[f"right_fixture_clearance_{mode}_mm"] = clearance
        clearances[mode] = {}
        for i, name in enumerate(FIXTURE_NAMES):
            t, g = np.unravel_index(clearance[:,i].argmin(), clearance[:,i].shape)
            minimum = float(clearance[t,i,g])
            clearances[mode][name] = {"min_clearance_mm": minimum, "source_frame": float(frames[t]),
                                      "collider": names[g], "overlap_samples": int((clearance[:,i].min(1) < -CLEARANCE_EPS_MM).sum())}
            good &= minimum >= -CLEARANCE_EPS_MM
        stats = safety["right_finger_kinematics"][mode]
        good &= not any(x["outside_limit_samples"] for x in stats["worst_position_margins"].values())
        good &= stats["wuji_urdf_speed_limit_exceed_samples"] == 0
    # Left hand is exported for synchronized context, and its sampled fixture clearance is checked independently.
    left = np.array([geo.signed_mm(row, side=1, mount_pose=mount).min(1)
                     for row, mount in zip(fields["qpos_sim_measured"], fields["left_l_mount_world_xyzw"])])
    clearances["left_measured"] = {k: {"min_clearance_mm": float(left[:,i].min()),
                                       "source_frame": float(frames[left[:,i].argmin()])}
                                   for i,k in enumerate(FIXTURE_NAMES)}
    fields["left_fixture_clearance_measured_mm"] = left
    good &= bool((left >= -CLEARANCE_EPS_MM).all())
    return {"passed": bool(good), "fixture_clearance": clearances, **safety}


def write_export_csv(path, fields):
    names = fields["right_finger_joint_names"]
    values = []
    head = ["source_frame","t_s"]
    for mode in ("measured","target"):
        for kind, unit in (("pos","rad"),("vel","rad_s")):
            head.extend(f"{name}_{kind}_{mode}_{unit}" for name in names)
            values.append(fields[f"right_finger_{kind}_{mode}_{unit}"])
    for frame in ("world", "stand_base_frame"):
        head.extend(f"r_mount_{frame}_{axis}" for axis in ("x","y","z","qx","qy","qz","qw"))
        values.append(fields[f"right_r_mount_{frame}_xyzw"])
    with path.open("w",newline="") as file:
        writer=csv.writer(file,lineterminator="\n")
        writer.writerow(head)
        writer.writerows(np.column_stack((fields["source_frame"],fields["t_s"],*values)))


@torch.inference_mode()
def export(device):
    qualified = json.loads((OUT / "eval" / "qualified_episodes.json").read_text())
    root = OUT / "openloop_export"
    root.mkdir(exist_ok=True)
    if not qualified:
        write_json(root / "openloop_safety_audit.json", {"selected": None, "offline_fixture_checks_passed": False,
                                                        "reason": "No E0/E2 physical strict success at 2.0 mm"})
        return
    bundle = read_v3()
    work = root / "geometry_work"
    work.mkdir(exist_ok=True)
    cfg = config(device, nconmax=capacity(), cuda_graph=False)
    helper = export_helpers()
    best = None
    trials = []
    with launch(cfg, device):
        scene = TeacherSceneV4(cfg, device, 83, 1, work, "E0")
        geo = FixtureGeometry(scene, bundle, bundle[1][FIRST-int(bundle[0][0])])
        for rank, row in enumerate(qualified, 1):
            fixture_pass = min(row["right_fixture_clearance_mm"].values()) >= -CLEARANCE_EPS_MM
            if not fixture_pass and rank > 1:
                continue
            fields, stand, hardware, ids = read_episode(row, scene, helper)
            slow = helper.half_speed(fields)
            variants = {"original": check_variant(geo,helper,fields,stand,hardware,ids),
                        "half_speed": check_variant(geo,helper,slow,stand,hardware,ids)}
            passed = fixture_pass and all(value["passed"] for value in variants.values())
            trials.append({"rank": rank, "suite": row["suite"], "seed": row["seed"], "env": row["episode_index"],
                           "peak_mm": row["right_episode_peak_depth_mm"], "offline_checks_passed": passed})
            if best is None or passed:
                best = (rank,row,fields,slow,variants,passed,hardware)
            if passed:
                break
    rank,row,fields,slow,variants,passed,hardware = best
    for key in ("right_finger_pos_target_rad","right_finger_pos_measured_rad","right_r_mount_world_xyzw"):
        np.testing.assert_allclose(slow[key][::2],fields[key],atol=1e-7,rtol=0)
    np.savez_compressed(root/"trajectory_30hz.npz", **fields)
    np.savez_compressed(root/"trajectory_half_speed_30hz.npz", **slow)
    write_export_csv(root/"right_hand_30hz.csv", fields)
    report = {"selected": row, "physical_rank": rank, "offline_fixture_and_joint_checks_passed": passed,
              "active_fixture": json.loads(FIXTURE.read_text()), "variants": variants, "tested_candidates": trials,
              "hardware_openloop_authorized": False, "arm_ik": "pending exact arm URDF and installation calibration",
              "notes": "Offline signed distances are sampled at 30 Hz. Joint velocities are finite differences, and model limits are not firmware limits."}
    write_json(root/"openloop_safety_audit.json", report)
    write_json(root/"trajectory_meta.json", {"selected": row,"physical_rank":rank,"joint_order":fields["right_finger_joint_names"].tolist(),
                                             "reference":reference_metadata(scene),"urdf_limits":hardware,
                                             "pose": "xyz in m with named xyzw and wxyz variants",
                                             "half_speed": "piecewise cubic Hermite + quaternion SLERP", "evaluation_kp_kv_zero": True})
    shutil.copy2(ARCHIVED_EXPORT/"check_arm_ik.py", root/"check_arm_ik.py")
    tag = f"{row['suite']}_seed{row['seed']}_world{row['episode_index']:02d}"
    video = OUT / "eval" / "videos" / tag / "replay.mp4"
    if not video.is_file():
        launch_child(device, f"video_openloop_{tag}", "render-eval", row["suite"], str(row["seed"]), str(row["episode_index"]))
    shutil.copy2(video,root/"top1_replay.mp4")
    (root/"README.md").write_text(
        f"# Wuji v4 open-loop review\n\n"
        f"{row['suite']} seed {row['seed']} environment {row['episode_index']}, physical rank {rank}. "
        f"Offline joint and fixture checks {'passed' if passed else 'failed'}.\n\n"
        "The package stores right-hand measured and commanded angles with mount poses in world and stand coordinates. "
        "The 30 Hz half-speed variant uses cubic Hermite position interpolation and quaternion SLERP. "
        "Arm IK and calibration must be checked on the selected installation before playback.\n\n"
        "[Safety data](openloop_safety_audit.json) · [Original](trajectory_30hz.npz) · "
        "[Half-speed](trajectory_half_speed_30hz.npz) · [Replay](top1_replay.mp4)\n")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action",required=True)
    for task in ("eval","eval-case","render-eval","clearance","export"):
        parser = sub.add_parser(task)
        parser.add_argument("--device",default="cuda:0")
        if task in ("eval-case","render-eval"):
            parser.add_argument("suite",choices=SUITES)
            parser.add_argument("seed",type=int,choices=SEEDS)
        if task == "render-eval":
            parser.add_argument("world",type=int)
    opts=cli.parse_args()
    if opts.action == "eval":
        run_eval(opts.device)
    elif opts.action == "eval-case":
        evaluate_case(opts.device,opts.suite,opts.seed)
    elif opts.action == "clearance":
        measure_clearance(opts.device)
    elif opts.action == "export":
        export(opts.device)
    else:
        render_eval(opts.device,opts.suite,opts.seed,opts.world)


if __name__ == "__main__":
    main()
