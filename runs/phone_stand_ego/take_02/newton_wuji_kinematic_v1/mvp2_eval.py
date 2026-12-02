"""Run the unified Step 0 metrics on a final, zero-PD MVP-2 Teacher checkpoint."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import torch

import isaaclab.sim as sim_utils
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

from eval_step0_report import aggregate
from eval_step0_scene import EPISODES, SEEDS, config
from eval_suite import launch, write_json
from mvp2_env import NCONMAX, OUT, TRAY, TeacherScene, reference_metadata
from mvp2_train import create_policy, ieee_stats
from penetration import HAND_GROUPS, STAND_PARTS
import replay
from policy_v0 import GraspScene, RIGHT_TIPS
from reference_v2 import read_v2

SUITES = ("E0", "E2")
TOLS = (1.5, 2.)
HORIZON = 324
BASE = Path(__file__).resolve().parent


def nominal_root(diagnostic):
    return OUT / "half_weight_diagnostic" if diagnostic else OUT


def scenario_dir(root, suite, seed):
    return root / "eval" / suite / str(seed)


def load_teacher(scene, root):
    checkpoint = torch.load(root / "policy.pt", map_location=scene.device, weights_only=True)
    if checkpoint["obs_mode"] != "privileged_teacher" or checkpoint["obs_schema"] != scene.schema:
        raise ValueError("Saved observation schema and Teacher evaluation scene disagree")
    if checkpoint["reference"] != reference_metadata():
        raise ValueError("Checkpoint and evaluation reference identity disagree")
    policy = create_policy(scene.observations(), scene.device)
    policy.load_state_dict(checkpoint["model_state_dict"])
    for name in ("actor", "critic"):
        normalizer = getattr(policy, name + "_obs_normalizer").state_dict()
        expected = checkpoint["obs_normalizer"][name]
        if normalizer.keys() != expected.keys() or any(not torch.equal(v, expected[k]) for k, v in normalizer.items()):
            raise ValueError(f"Checkpoint {name} normalizer state mismatch")
    return policy.eval(), checkpoint["training"]


def pose_world_local(value, origins):
    return torch.cat((value[:, :3] - origins, value[:, 3:]), dim=-1)


def pose_wxyz(value):
    return value[..., [0, 1, 2, 6, 3, 4, 5]]


@torch.inference_mode()
def evaluate_case(device, root, suite, seed):
    output = scenario_dir(root, suite, seed)
    if (output / "case.json").exists():
        return
    output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    cfg = config(device, nconmax=NCONMAX)
    with launch(cfg, device):
        scene = TeacherScene(cfg, device, seed, EPISODES, output, suite)
        scene.generator.manual_seed(seed + 1000)
        scene.reset(scene.world_ids)
        jitter = scene.initial_wrist_jitter.cpu().tolist()
        policy, trained = load_teacher(scene, root)
        if scene.servo_scale != 0.:
            raise RuntimeError("Teacher evaluation must force zero virtual hinge PD")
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
                      "qpos": joint, "wrist_pose_world_xyzw": wrists, "tray_pose_world_xyzw": tray,
                      "fingertip_pos_world_m": tips, "action": action, "ema_action": scene.prev}
            for key, value in sample.items():
                rows.setdefault(key, []).append(value.clone())
        actuator_zero = all(bool(torch.count_nonzero(value) == 0) for value in (
            scene.gain[:, scene.pos_drive, 0], scene.gain[:, scene.vel_drive, 0],
            scene.bias[:, scene.pos_drive, 1], scene.bias[:, scene.vel_drive, 2]))
        if not actuator_zero:
            raise RuntimeError("Native evaluation hinge actuator is not disabled")
        arrays = {key: torch.stack(values).cpu().numpy() for key, values in rows.items()}
        if not all(np.isfinite(a).all() for a in arrays.values()) or not (arrays["phase"][-1] == 360).all():
            raise RuntimeError("Nonfinite or incomplete Teacher evaluation")
        physics = ieee_stats(scene)
        if physics["overflow"]:
            raise RuntimeError(f"Incomplete evaluation collision data: {physics}")
        physics_parameters = scene.physics_parameters.cpu().tolist()
    np.savez_compressed(output / "rollout.npz", **arrays)
    summary, episodes = score(arrays, suite)
    write_json(output / "case.json", {
        "suite": suite, "seed": seed, "episodes": EPISODES, "control_steps": HORIZON, "fixed_base": True,
        "jitter_seed": seed + 1000, "initial_wrist_jitter_m": jitter, "evaluation_kp_nm_per_rad": [0., 0.],
        "evaluation_kv_nm_s_per_rad": [0., 0.], "native_hinge_actuators_verified_zero": actuator_zero,
        "left_hold_brace_script": True, "right_scripts": [],
        "training_checkpoint": trained, "checkpoint_sha256": replay.sha256(root / "policy.pt"),
        "physics": physics, "physics_randomization_per_episode": physics_parameters,
        "observation_mode": "privileged_teacher",
        "qpos_order": names, "policy_metrics": summary, "per_episode": episodes,
    })


def score(arrays, suite):
    summary, episodes = aggregate(arrays, e0=(suite == "E0"), thresholds_mm=TOLS)
    contact = arrays["physical_opposing_tip_contact"]
    opposing = (contact[2:] & contact[1:-1] & contact[:-2]).any(axis=0)
    peak = arrays["right_peak_mm"].max(0)
    final = np.array([row["final_within_5deg"] for row in episodes])
    summary["physical_opposing_tip_pinch"] = {"n": int(opposing.sum()), "rate": float(opposing.mean())}
    summary["physical_pinch_and_terminal_open"] = {"n": int((opposing & final).sum()),
                                                   "rate": float((opposing & final).mean())}
    summary["physical_pinch_and_terminal_open_depth_le_2_mm"] = int((opposing & final & (peak <= 2.)).sum())
    counts = {}
    component_depth = arrays.get("right_depth_components_mm")
    for i, (row, touch) in enumerate(zip(episodes, opposing)):
        row["physical_opposing_tip_pinch"] = bool(touch)
        if component_depth is not None and peak[i] > 0.:
            sample = component_depth[:, i]
            tick, part, group = np.unravel_index(sample.argmax(), sample.shape)
            label = f"{HAND_GROUPS[group]}/{STAND_PARTS[part]}"
            row["right_episode_peak_collision"] = {"frame": int(arrays["phase"][tick, i]),
                                                   "hand_group": HAND_GROUPS[group], "stand_part": STAND_PARTS[part]}
            counts[label] = counts.get(label, 0) + 1
    summary["right_episode_peak_collision_counts"] = counts
    return summary, episodes


def child(root, name, device, *args, diagnostic=False):
    log = root / "logs"
    log.mkdir(exist_ok=True, parents=True)
    with (log / f"{name}.log").open("w") as stream:
        command = [sys.executable, str(BASE / "eval_suite.py"), "teacher", *args, "--device", device]
        if diagnostic:
            command.append("--diagnostic")
        subprocess.run(command, check=True, stdout=stream, stderr=subprocess.STDOUT)
    print(f"Completed {name}", flush=True)


def candidates(suite, seed, episodes):
    return [{"suite": suite, "seed": seed, **x} for x in episodes]


def render_priority(row):
    return (not row["strict_success"]["1.5"], not row["strict_success"]["2.0"],
            not row["final_within_5deg"], not row["physical_opposing_tip_pinch"],
            max(row["final_abs_error_deg"]), row["right_episode_peak_depth_mm"])


def save_trajectory(root, chosen, *, output_dir=None):
    if chosen is None:
        return None
    case = scenario_dir(root, chosen["suite"], chosen["seed"])
    with np.load(case / "rollout.npz") as data:
        w = chosen["episode_index"]
        fields = {key: data[key][:, w] for key in ("phase", "qpos", "wrist_pose_world_xyzw",
                                                   "tray_pose_world_xyzw", "right_peak_mm", "angle_rad")}
    name = "success_trajectory_30hz.npz"
    joints = json.loads((case / "case.json").read_text())["qpos_order"]
    target = root / "eval" if output_dir is None else output_dir
    np.savez_compressed(target / name, **fields, joint_names=np.asarray(joints), fps=30.,
                        t_s=np.arange(len(fields["phase"])) / 30.,
                        hand_order=np.asarray(["left", "right"]), hinge_assist_kp_nm_per_rad=[0., 0.])
    return {"file": name, **chosen, "units": "joint rad/m, wrist position m and quaternion xyzw",
            "coordinate_system": "original world axes with simulator environment layout origin subtracted",
            "wrist_frame": "Wuji left/right mount frames"}


def run_eval(device, root, diagnostic=False):
    cases = (("E0", 83),) if diagnostic else [(suite, seed) for suite in SUITES for seed in SEEDS]
    for suite, seed in cases:
        if not (scenario_dir(root, suite, seed) / "case.json").exists():
            child(root, f"eval_{suite}_{seed}", device, "eval-case", suite, str(seed), diagnostic=diagnostic)
    results, selected, rollout_candidates = {}, [], []
    for suite in dict.fromkeys(case[0] for case in cases):
        raw, by_seed, pool = [], {}, []
        for _, seed in (c for c in cases if c[0] == suite):
            out = scenario_dir(root, suite, seed)
            cell = json.loads((out / "case.json").read_text())
            by_seed[str(seed)] = cell["policy_metrics"]
            pool.extend(candidates(suite, seed, cell["per_episode"]))
            with np.load(out / "rollout.npz") as data:
                keyset = ("phase", "angle_rad", "edge_hit", "brace_force_n", "fingertip_force_n", "right_peak_mm",
                          "pinch_depth_mm", "physical_opposing_tip_contact", "right_depth_components_mm")
                raw.append({key: data[key] for key in keyset})
        merged = {key: np.concatenate([case[key] for case in raw], axis=1) for key in raw[0]}
        results[suite] = {"pooled": score(merged, suite)[0], "by_seed": by_seed}
        rollout_candidates.extend(pool)
        selected.append(min(pool, key=render_priority))
    strict = [x for x in rollout_candidates if x["strict_success"]["2.0"]]
    trajectory = save_trajectory(root, min(strict, key=render_priority) if strict and not diagnostic else None)
    movies = []
    if not diagnostic:
        for row in selected:
            suite, seed, world = (row[key] for key in ("suite", "seed", "episode_index"))
            tag = f"{suite}_seed{seed}_world{world:02d}"
            directory = root / "eval" / "videos" / tag
            if not ((directory / "replay.mp4").is_file() and (directory / "verification.json").is_file()):
                child(root, f"video_{tag}", device, "render-eval", suite, str(seed), str(world))
            movies.append({"path": f"videos/{tag}/replay.mp4", **row})
    training_status = json.loads((root / "training_status.json").read_text())
    report = {"training": training_status, "evaluation_kp_nm_per_rad": [0., 0.],
              "evaluation_kv_nm_s_per_rad": [0., 0.], "evaluation_episodes_per_seed": EPISODES,
              "strict_score": "Step 0 three-sample shallow pinch + both terminal hinges within 5 deg + right peak tolerance",
              "full_rollout": "folded frame 37 through 360, 324 controls, no resets within measured rollout",
              "unbanded_contact_complement": "three consecutive samples both physically contacting tray above 0.25 N and cosine < -0.5",
              "e2_protocol": "exact Step 0 E2 randomization",
              "results": results, "selected_videos": movies, "strict_success_trajectory": trajectory}
    write_json(root / "eval" / "comparison.json", report)


def render_eval(device, root, suite, seed, world):
    case = scenario_dir(root, suite, seed)
    tag = f"{suite}_seed{seed}_world{world:02d}"
    output = root / "eval" / "videos" / tag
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
        i = int(frame) - 37
        img = image.copy()
        cv2.rectangle(img, (0, 0), (img.shape[1], 70), (26, 29, 35), -1)
        color = (255, 179, 175) if depth[i] > 2. else (190, 242, 206)
        cv2.putText(img, f"Teacher | {suite} / {seed} / env {world}  |  {view}", (12, 27),
                    cv2.FONT_HERSHEY_SIMPLEX, .62, (240, 240, 240), 1, cv2.LINE_AA)
        cv2.putText(img, f"Frame {frame}  |  Whole right depth {depth[i]:.2f} mm  |  "
                    f"Hinges {angles[i, 0]:.1f}/{angles[i, 1]:.1f} deg  |  Kp 0",
                    (12, 54), cv2.FONT_HERSHEY_SIMPLEX, .58, color, 1, cv2.LINE_AA)
        return img

    with launch(sim_cfg, device), patch.object(replay, "annotate", annotate):
        replay.replay(args, sim_cfg, cfg, bundle)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    ev = sub.add_parser("eval")
    case = sub.add_parser("eval-case")
    vid = sub.add_parser("render-eval")
    for option in (ev, case, vid):
        option.add_argument("--device", default="cuda:0")
        mode = option.add_mutually_exclusive_group()
        mode.add_argument("--diagnostic", action="store_true")
        mode.add_argument("--same-budget-main", action="store_true")
    for option in (case, vid):
        option.add_argument("suite", choices=SUITES)
        option.add_argument("seed", type=int, choices=SEEDS)
    vid.add_argument("world", type=int)
    args = parser.parse_args(argv)
    if args.same_budget_main and args.action != "eval-case":
        parser.error("--same-budget-main is for a single diagnostic case")
    root = OUT / "same_budget_main_diagnostic" if args.same_budget_main else nominal_root(args.diagnostic)
    if args.action == "eval":
        run_eval(args.device, root, args.diagnostic)
    elif args.action == "eval-case":
        evaluate_case(args.device, root, args.suite, args.seed)
    else:
        render_eval(args.device, root, args.suite, args.seed, args.world)
