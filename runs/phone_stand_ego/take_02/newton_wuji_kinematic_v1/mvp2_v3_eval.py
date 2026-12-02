"""Evaluate the MVP-2 v3 final checkpoint with native hinge PD forced to zero."""

import argparse
import json
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import torch

import isaaclab.sim as sim_utils
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

from eval_step0_scene import EPISODES, GOAL_DEG, SEEDS, config
from eval_suite import launch, write_json
from mvp2_env import NCONMAX, TRAY
from mvp2_eval import (SUITES, TOLS, candidates, pose_world_local, pose_wxyz, save_trajectory,
                       scenario_dir, score as score_step0)
from mvp2_train import create_policy, ieee_stats
from mvp2_v2_env import FIRST, HORIZON, LAST
from mvp2_v3_env import CONTACT_THRESHOLD_N, OUT, TeacherSceneV3, reference_metadata
from penetration import HAND_GROUPS
from policy_v0 import GraspScene, RIGHT_TIPS
from reference_v2 import read_v2
import replay

AUDIT_EVAL = OUT.with_name("reference_v3_audit") / "eval"
STRICT_DEFINITION = "physical opposing index/thumb tray contact for 3 consecutive steps (each >0.25 N, cosine <-0.5), both final hinges within 5 deg, whole-right peak depth <= threshold"
SCORING_ARRAYS = ("phase", "angle_rad", "edge_hit", "brace_force_n", "fingertip_force_n", "right_peak_mm",
                  "pinch_depth_mm", "physical_opposing_tip_contact", "right_depth_components_mm",
                  "grasp_tip_world_error_mm", "raw_action", "right_hand_tray_normal_force_n")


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
        raise FileExistsError(f"Archived v3 evaluation is already present at {output}")
    output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    cfg = config(device, nconmax=NCONMAX)
    with launch(cfg, device):
        scene = TeacherSceneV3(cfg, device, seed, EPISODES, output, suite)
        scene.generator.manual_seed(seed + 1000)
        scene.reset(scene.world_ids)
        jitter = scene.initial_wrist_jitter.cpu().tolist()
        policy, trained = load_teacher(scene, root)
        if scene.servo_scale != 0.:
            raise RuntimeError("Teacher evaluation must force zero virtual hinge PD")
        scene.apply_servo()
        bundle = read_v2()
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
                      "qpos": joint, "wrist_pose_world_xyzw": wrists, "tray_pose_world_xyzw": tray,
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
    summary, episodes = score(arrays, suite)
    write_json(output / "case.json", {
        "suite": suite, "seed": seed, "episodes": EPISODES, "control_steps": HORIZON, "reference_window": [FIRST, LAST], "fixed_base": True,
        "jitter_seed": seed + 1000, "initial_wrist_jitter_m": jitter, "evaluation_kp_nm_per_rad": [0., 0.],
        "evaluation_kv_nm_s_per_rad": [0., 0.], "native_hinge_actuators_verified_zero": actuator_zero,
        "left_hold_brace_script": True, "right_scripts": [],
        "training_checkpoint": trained, "checkpoint_sha256": replay.sha256(root / "policy.pt"),
        "physics": physics, "physics_randomization_per_episode": physics_parameters,
        "observation_mode": "privileged_teacher",
        "qpos_order": names, "policy_metrics": summary, "per_episode": episodes,
    })


def tip_errors(arrays, reference):
    reference_frames, reference_tips = reference[0], reference[7]
    selected = (reference_frames >= FIRST) & (reference_frames <= LAST)
    ids = [replay.TIPS.index(name) for name in RIGHT_TIPS[:2]]
    targets = reference_tips[selected, 1][:, ids]
    actual = arrays["fingertip_pos_world_m"][:, :, 1][:, :, ids]
    return 1000. * np.linalg.norm(actual - targets[:, None], axis=-1)


def score(arrays, suite):
    summary, episodes = score_step0(arrays, suite)
    actions = np.abs(arrays["raw_action"])
    phases = arrays["phase"]
    grasp = (phases >= 100) & (phases <= 200)
    errors = arrays["grasp_tip_world_error_mm"][grasp]
    lower_peak = np.rad2deg(arrays["angle_rad"][:, :, 0].max(0))
    summary.update(
        mean_raw_action_abs=float(actions.mean()),
        raw_action_saturated_fraction=float((actions > 1.).mean()),
        raw_action_saturated_fraction_through_frame_145=float((actions[phases <= 145] > 1.).mean()),
        grasp_tip_world_error_median_mm=dict(zip(RIGHT_TIPS[:2], np.median(errors, axis=0).tolist())),
        lower_hinge_peak_median_deg=float(np.median(lower_peak)),
        lower_hinge_peak_at_least_40_deg={"n": int((lower_peak >= 40.).sum()), "rate": float((lower_peak >= 40.).mean())},
    )
    any_contact = (arrays["right_hand_tray_normal_force_n"] > CONTACT_THRESHOLD_N).any(axis=0)
    opposing = np.array([row["physical_opposing_tip_pinch"] for row in episodes], dtype=bool)
    final = np.array([row["final_within_5deg"] for row in episodes], dtype=bool)
    peak = arrays["right_peak_mm"].max(axis=0)
    strict = {str(limit): opposing & final & (peak <= limit) for limit in TOLS}
    summary["historical_cad_strict_success"] = summary["strict_success"]
    summary["strict_success"] = {limit: {"n": int(mask.sum()), "rate": float(mask.mean())}
                                 for limit, mask in strict.items()}
    without_pinch = any_contact & ~opposing
    contact_count = int(any_contact.sum())
    summary["right_hand_tray_contact"] = {"n": contact_count, "rate": float(any_contact.mean())}
    summary["right_hand_tray_contact_without_opposing_pinch"] = {
        "n": int(without_pinch.sum()), "rate": float(without_pinch.mean()),
        "rate_among_contact_episodes": float(without_pinch.sum() / contact_count) if contact_count else None}
    for i, row in enumerate(episodes):
        row["historical_cad_strict_success"] = row["strict_success"]
        row["strict_success"] = {limit: bool(mask[i]) for limit, mask in strict.items()}
        row.update(right_hand_tray_contact=bool(any_contact[i]),
                   right_hand_tray_contact_without_opposing_pinch=bool(without_pinch[i]),
                   peak_right_hand_tray_normal_force_n=float(arrays["right_hand_tray_normal_force_n"][:, i].max()))
    return summary, episodes


def run_eval():
    """Re-score frozen rollouts and export the cleanest passing E0 trace in the audit directory."""
    AUDIT_EVAL.mkdir(exist_ok=True, parents=True)
    status = json.loads((OUT / "training_status.json").read_text())
    if status["status"] != "completed":
        raise RuntimeError("Formal MVP-2 v3 training must finish before evaluation")
    sha = replay.sha256(OUT / "policy.pt")
    results, nominal = {}, []
    for suite in SUITES:
        by_seed, raw = {}, []
        for seed in SEEDS:
            source = scenario_dir(OUT, suite, seed)
            case = json.loads((source / "case.json").read_text())
            assert case["checkpoint_sha256"] == sha and case["reference_window"] == [FIRST, LAST]
            assert case["native_hinge_actuators_verified_zero"]
            with np.load(source / "rollout.npz", allow_pickle=False) as archive:
                arrays = {key: archive[key] for key in SCORING_ARRAYS}
            raw.append(arrays)
            summary, episodes = score(arrays, suite)
            by_seed[str(seed)] = summary
            if suite == "E0":
                nominal.extend(candidates(suite, seed, episodes))
            target = AUDIT_EVAL / suite / str(seed)
            target.mkdir(parents=True, exist_ok=True)
            write_json(target / "case.json", {**case, "policy_metrics": summary, "per_episode": episodes,
                                            "strict_score": STRICT_DEFINITION,
                                            "source_rollout_sha256": replay.sha256(source / "rollout.npz")})
        merged = {key: np.concatenate([case[key] for case in raw], axis=1) for key in SCORING_ARRAYS}
        results[suite] = {"pooled": score(merged, suite)[0], "by_seed": by_seed}

    eligible = [row for row in nominal if row["strict_success"]["2.0"]]
    chosen = min(eligible, key=lambda row: (row["right_episode_peak_depth_mm"], row["seed"], row["episode_index"])) if eligible else None
    trajectory = save_trajectory(OUT, chosen, output_dir=AUDIT_EVAL)
    write_json(AUDIT_EVAL / "comparison.json", {
        "training": status, "checkpoint_sha256": sha, "evaluation_kp_nm_per_rad": [0., 0.],
        "evaluation_kv_nm_s_per_rad": [0., 0.], "frames_inclusive": [FIRST, LAST],
        "end_target_deg": list(GOAL_DEG), "evaluation_episodes_per_seed": EPISODES,
        "e2_protocol": "Step 0 E2 physical randomization", "strict_score": STRICT_DEFINITION,
        "historical_cad_score": "legacy shallow pinch as a separate historical comparator",
        "results": results, "strict_success_trajectory": trajectory,
    })


def render_eval(device, suite, seed, world):
    root = OUT
    case = scenario_dir(root, suite, seed)
    tag = f"{suite}_seed{seed}_world{world:02d}"
    output = AUDIT_EVAL / "videos" / tag
    output.mkdir(parents=True, exist_ok=True)
    with np.load(case / "rollout.npz") as data:
        qpos = data["qpos"][:, world]
        phases = data["phase"][:, world]
        poses = np.concatenate((data["wrist_pose_world_xyzw"][:, world],
                                data["tray_pose_world_xyzw"][:, world, None]), axis=1)
        poses = pose_wxyz(poses)
        tips = data["fingertip_pos_world_m"][:, world]
        depth = data["right_peak_mm"][:, world]
    base = read_v2()
    angles = np.rad2deg(qpos[:, [base[4][name] for name in replay.HINGES]])
    bundle = (phases, qpos, *base[2:6], poses, tips, *base[8:])
    cfg = replay.ReplaySceneCfg(num_envs=1, env_spacing=1., replicate_physics=True)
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
        cv2.rectangle(img, (0, 0), (img.shape[1], 70), (26, 29, 35), -1)
        color = (255, 179, 175) if depth[i] > 2. else (190, 242, 206)
        cv2.putText(img, f"Teacher v3 | {suite} / {seed} / env {world}  |  {view}", (12, 27),
                    cv2.FONT_HERSHEY_SIMPLEX, .62, (240, 240, 240), 1, cv2.LINE_AA)
        cv2.putText(img, f"Frame {frame}  |  Whole right depth {depth[i]:.2f} mm  |  "
                    f"Hinges {angles[i, 0]:.1f}/{angles[i, 1]:.1f} deg  |  Kp 0",
                    (12, 54), cv2.FONT_HERSHEY_SIMPLEX, .58, color, 1, cv2.LINE_AA)
        return img

    with launch(sim_cfg, device), patch.object(replay, "annotate", annotate):
        replay.replay(args, sim_cfg, cfg, bundle)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    evaluation = sub.add_parser("eval")
    case = sub.add_parser("eval-case")
    video = sub.add_parser("render-eval")
    for command in (evaluation, case, video):
        command.add_argument("--device", default="cuda:0")
    for command in (case, video):
        command.add_argument("suite", choices=SUITES)
        command.add_argument("seed", type=int, choices=SEEDS)
    video.add_argument("world", type=int)
    args = parser.parse_args()
    if args.action == "eval":
        run_eval()
    elif args.action == "eval-case":
        evaluate_case(args.device, args.suite, args.seed)
    else:
        render_eval(args.device, args.suite, args.seed, args.world)


if __name__ == "__main__":
    main()
