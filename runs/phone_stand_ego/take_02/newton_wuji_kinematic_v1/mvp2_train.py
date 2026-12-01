"""Train one residual privileged Teacher with the official RSL-RL PPO algorithm."""

import argparse
from pathlib import Path
from time import monotonic
import json

import numpy as np
import torch
from torch import nn
from rsl_rl.algorithms import PPO
from rsl_rl.modules import ActorCritic

from eval_step0_scene import config
from eval_suite import launch, versions, write_json
from mvp2_env import (NCONMAX, NUM_ENVS, OBS_GROUPS, OUT, REWARD_NAMES, TERM_NAMES, TRAIN_SEED,
                      TeacherEnv, TeacherScene, reference_metadata)

ACTOR = [512, 256, 128]
CRITIC = [512, 512, 256, 128]
STEPS = 32
MINIBATCHES = 32
EPOCHS = 4
MAX_ITER = 1500
MAX_SECONDS = 10800
SAVE_EVERY = 50
INIT_NOISE = .55


def create_policy(obs, device):
    policy = ActorCritic(obs, OBS_GROUPS, 12, actor_obs_normalization=True, critic_obs_normalization=True,
                         actor_hidden_dims=ACTOR, critic_hidden_dims=CRITIC,
                         activation="elu", init_noise_std=INIT_NOISE, noise_std_type="log").to(device)
    last = [layer for layer in policy.actor.modules() if isinstance(layer, nn.Linear)][-1]
    with torch.no_grad():
        last.weight.zero_()
        last.bias.zero_()
    return policy


def settings(worlds, penalty):
    return {"seed": TRAIN_SEED, "num_envs": worlds, "nconmax": NCONMAX, "actor_hidden_dims": ACTOR,
            "critic_hidden_dims": CRITIC, "num_minibatches": MINIBATCHES, "epochs": EPOCHS,
            "lr": 1e-4, "entropy_coefficient": .001, "steps_per_env": STEPS, "iteration_limit": MAX_ITER,
            "wall_clock_limit_s": MAX_SECONDS, "checkpoint_interval": SAVE_EVERY,
            "action_ema": .3, "residual_head": "zero initialized", "initial_log_std_exp": INIT_NOISE,
            "rsi_start_frames_inclusive": [37, 340], "grace_steps": 10, "episode_step_limit": 414,
            "hinge_tracking_sigma_deg": 10., "fingertip_tracking_sigma_m": {"index_thumb": .02, "others_palm": .01},
            "joint_angle_sigma_deg": 15., "r_con": "active digits score true nonzero tray normal force, opposite dual contact "
            "adds a half-credit (cosine < -0.5); normalized by active maximum, zero in a mask gap",
            "termination": {"hinge_error_deg": 20., "fingertip_error_m": .04, "penetration_mm": 5.},
            "reward_weights": {"r_task": 1., "r_imi": .2, "r_bc": .1, "r_con": .2, "r_smooth": -.01,
                               "penetration": penalty, "free_penetration_mm": .4},
            "physics_randomization_per_world_at_startup": {"sliding_friction_scale": [.85, 1.15],
                                                          "finger_pd_gain_scales": [.85, 1.15],
                                                          "stand_hinge_viscous_damping_scales": [.5, 2.]},
            "curriculum": {"full_pd_rsi_steps_while_active": 20, "initial_kp_nm_per_rad": [30, 10],
                           "decay_factor": .8, "min_kp_nm_per_rad": .01, "completed_episode_reward_gate": .6,
                           "r_con_gate_uses_eligible_mask_steps": True},
            "fixed_base": True, "left_hold_brace_script": True, "right_scripts": [],
            "reference": reference_metadata(), "runtime": versions()}


def save_checkpoint(scene, alg, path, it, elapsed, diagnostics=False):
    metadata = {"iteration": it, "elapsed_s": elapsed,
                "curriculum_scale": scene.servo_scale,
                "curriculum_kp_nm_per_rad": (scene.kp * scene.servo_scale).tolist(),
                "curriculum_kv_nominal_for_worlds_nm_s_per_rad":
                (scene.kv.mean(dim=0) * scene.servo_scale).tolist()}
    payload = {"model_state_dict": alg.policy.state_dict(),
               "optimizer_state_dict": alg.optimizer.state_dict(),
               "iteration": it, "training": metadata, "obs_mode": "privileged_teacher",
               "obs_schema": scene.schema,
               "obs_normalizer": {"actor": alg.policy.actor_obs_normalizer.state_dict(),
                                  "critic": alg.policy.critic_obs_normalizer.state_dict()},
               "reference": reference_metadata(), "network": {"actor": ACTOR, "critic": CRITIC},
               "diagnostic_run": diagnostics}
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)
    return metadata


def ieee_stats(scene):
    flags = scene.ieee_flags.cpu().numpy()
    from mujoco_warp._src.types import OverflowType
    present = int(np.bitwise_or.reduce(flags, initial=0))
    capacity = int(scene.physics_data.naconmax)
    counts = {"peak_active_contacts": int(scene.observed_max_contacts),
              "peak_broadphase_pairs": int(scene.observed_max_pairs), "global_contact_capacity": capacity}
    flags = [flag.name for flag in OverflowType if flag.value & present]
    overflow = any(name not in ("ITERATIONS", "LS_ITERATIONS") for name in flags)
    return {**counts, "mjwarp_flags": flags, "overflow": overflow
            or max(counts["peak_active_contacts"], counts["peak_broadphase_pairs"]) > capacity}


@torch.no_grad()
def half_reset_test(scene):
    if scene.n % 2:
        raise ValueError("The reset isolation test requires an even batch")
    # Give each selected/complement world nonzero runtime state first.
    for _ in range(3):
        scene.advance(torch.full_like(scene.zero, .1))
    frozen = scene.world_ids[1::2]
    selected = scene.world_ids[::2]
    buffers = {name: getattr(scene, name) for name in ("phase", "episode_length_buf", "time_started",
                "brace_offset", "prev", "contact_force", "brace_force", "right_command", "episode_terms",
                "episode_contact_steps", "initial_wrist_jitter", "physics_parameters", "physics_flags",
                "ieee_flags", "gain", "bias")}
    buffers["penetration"] = scene.penetration.tensor
    for side in ("left", "right", "stand"):
        asset = scene.scene[side]
        for field in ("joint_pos", "joint_vel", "joint_pos_target", "joint_vel_target", "joint_effort_target"):
            buffers[f"{side}/{field}"] = getattr(asset.data, field).torch
    snapshot = {name: value[frozen].clone() for name, value in buffers.items()}
    obs = {name: value[frozen].clone() for name, value in scene.observations().items()}
    scene.reset(selected)
    for name, value in buffers.items():
        if not torch.equal(value[frozen].contiguous().view(torch.uint8),
                           snapshot[name].contiguous().view(torch.uint8)):
            raise RuntimeError(f"Partial reset modified the unselected worlds at {name}")
    for name, value in scene.observations().items():
        if not torch.equal(value[frozen].contiguous().view(torch.uint8), obs[name].contiguous().view(torch.uint8)):
            raise RuntimeError(f"Partial reset modified unselected observations at {name}")
    if (scene.episode_length_buf[selected] != 0).any() or (scene.prev[selected] != 0.).any():
        raise RuntimeError("The selected worlds did not reset")
    return {"passed": True, "reset_worlds": int(selected.numel()), "unchanged_worlds": int(frozen.numel()),
            "bitwise_equal_fields": list(buffers) + list(obs)}


def isolation_check(scene):
    pre_deploy, pre_privilege = scene.observation_fields()
    saved = scene.angles().clone()
    positions = scene.stand.data.joint_pos.torch.clone()
    velocity = scene.stand.data.joint_vel.torch.clone()
    moved = positions.clone()
    moved[:, scene.hinges] += .01
    scene.stand.write_joint_state_to_sim_index(position=moved, velocity=velocity)
    scene.sim.forward()
    after_deploy, after_privilege = scene.observation_fields()
    intact = all(torch.equal(pre_deploy[k], after_deploy[k]) for k in pre_deploy)
    changed = not torch.equal(pre_privilege["live_hinge_position"], after_privilege["live_hinge_position"])
    tray_changed = not torch.equal(pre_privilege["live_tray_pose"], after_privilege["live_tray_pose"])
    scene.stand.write_joint_state_to_sim_index(position=positions, velocity=velocity)
    scene.sim.forward()
    if not (intact and changed and tray_changed and torch.equal(scene.angles(), saved)):
        raise RuntimeError("Deployment observations depend on live hinge/tray state")
    return {"passed": True, "perturbed_live_hinges_and_tray": True, "deploy_bitwise_unchanged": True}


def rollout_stats(records):
    terms = torch.stack([x["components"].mean(0) for x in records]).mean(0)
    negative = torch.stack([(x["components"][:, -1] < 0.).float().mean() for x in records]).mean()
    max_depth = torch.stack([x["depth"].amax() for x in records]).amax()
    finite = all(bool(torch.isfinite(x["components"]).all()) for x in records)
    reasons = torch.stack([x["reasons"].sum(0) for x in records]).sum(0)
    term_count = sum(int(x["reasons"].any(-1).sum()) for x in records)
    timeouts = sum(int(x["time_outs"].sum()) for x in records)
    lengths = torch.cat([x["finished_lengths"] for x in records])
    episode_values = torch.cat([x["finished_means"] for x in records])
    valid = torch.cat([x["finished_contact_valid"] for x in records])
    reward_rate = [None] * 4
    if len(episode_values):
        reward_rate[:3] = episode_values[:, :3].mean(0).tolist()
    if valid.any():
        reward_rate[3] = float(episode_values[valid, 3].mean())
    return {"mean": dict(zip(REWARD_NAMES, terms.tolist())), "negative_reward_step_fraction": float(negative),
            "max_right_hand_penetration_mm": float(max_depth), "finite_reward": finite,
            "early_terminated": term_count, "time_outs": timeouts,
            "finished_episodes": len(lengths), "finished_episode_mean_length": float(lengths.float().mean()) if len(lengths) else None,
            "completed_episode_reward_means": dict(zip(REWARD_NAMES[:4], reward_rate)),
            "eligible_contact_completed_episodes": int(valid.sum()),
            "termination_reasons_count": dict(zip(TERM_NAMES, reasons.tolist())),
            "termination_reason_fraction_of_early_terminations": dict(zip(TERM_NAMES, (reasons / max(term_count, 1)).tolist()))}


@torch.inference_mode()
def smoke(device, worlds, root):
    work = root / "preflight"
    work.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(TRAIN_SEED)
    cfg = config(device, nconmax=NCONMAX)
    start = monotonic()
    with launch(cfg, device):
        scene = TeacherScene(cfg, device, TRAIN_SEED, worlds, work, "train")
        reset_check = half_reset_test(scene)
        separation_check = isolation_check(scene)
        scene.reset(scene.world_ids)
        env = TeacherEnv(scene)
        policy = create_policy(env.obs, device)
        zero_head = bool((policy.act_inference(env.obs) == 0.).all())
        if not zero_head:
            raise RuntimeError("Initial deterministic residual head is not zero")
        results = {}
        for mode in ("zero_mean_head", "initial_exploration"):
            records = []
            finite = True
            grace_count = 0
            for _ in range(STEPS):
                age = scene.episode_length_buf.clone()
                action = policy.act_inference(env.obs) if mode == "zero_mean_head" else policy.act(env.obs)
                obs, _, _, extras = env.step(action)
                records.append(extras)
                finite &= all(bool(torch.isfinite(value).all()) for value in obs.values())
                grace_count += int((extras["reasons"].any(-1) & (age < 10)).sum())
            results[mode] = {**rollout_stats(records), "finite_obs": finite,
                             "early_terminations_during_first_10_steps": grace_count}
        contact_capacity = ieee_stats(scene)
    passed = (not contact_capacity["overflow"] and all(r["finite_obs"] and r["finite_reward"]
              and r["early_terminations_during_first_10_steps"] == 0 and r["mean"]["total"] > 0.
              for r in results.values()))
    write_json(root / "preflight.json", {"passed": passed, "elapsed_s": monotonic() - start,
                                        "num_envs": worlds, "half_reset": reset_check,
                                        "obs_isolation": separation_check, "zero_mean_initial_residual": zero_head,
                                        "physics": contact_capacity, "arm": results})
    if not passed:
        raise RuntimeError("MVP-2 preflight failed; see preflight.json")


def train(device, root, *, penalty=.08, diagnostic=False):
    preflight = json.loads((OUT / "preflight.json").read_text())
    if not preflight.get("passed") or preflight.get("num_envs") != NUM_ENVS:
        raise RuntimeError("Run the passing full-size preflight before training")
    root.mkdir(parents=True, exist_ok=True)
    status_path = root / "training_status.json"
    log = root / "training.jsonl"
    if log.exists() or (root / "policy.pt").exists():
        raise FileExistsError(f"Existing training artifacts in {root}")
    checkpoints = root / "checkpoints"
    checkpoints.mkdir(exist_ok=True)
    experiment = settings(NUM_ENVS, penalty)
    experiment["diagnostic_run"] = diagnostic
    if diagnostic:
        experiment.update(iteration_limit=100, wall_clock_limit_s=1200)
    write_json(root / "training_config.json", experiment)
    torch.manual_seed(TRAIN_SEED)
    torch.set_float32_matmul_precision("high")
    cfg = config(device, nconmax=NCONMAX)
    start = monotonic()
    metadata, completed = None, 0
    with launch(cfg, device), log.open("w", buffering=1) as stream:
        with torch.no_grad():
            scene = TeacherScene(cfg, device, TRAIN_SEED, NUM_ENVS, root, "train", penalty=penalty)
            env = TeacherEnv(scene)
        policy = create_policy(env.obs, device)
        alg = PPO(policy, num_learning_epochs=EPOCHS, num_mini_batches=MINIBATCHES, learning_rate=1e-4,
                  entropy_coef=.001, schedule="fixed", device=device)
        alg.init_storage("rl", NUM_ENVS, STEPS, env.obs, [12])
        write_json(root / "obs_schema.json", scene.schema)
        anchor = monotonic()
        stop = "iteration_limit"
        for it in range(1, experiment["iteration_limit"] + 1):
            elapsed = monotonic() - start
            # Keep enough room to finish and persist one whole PPO update before the absolute deadline.
            reserve = max(15., 3. * (monotonic() - anchor) / max(completed, 1))
            if elapsed + reserve >= experiment["wall_clock_limit_s"]:
                stop = "wall_clock_limit"
                break
            started = monotonic()
            scene.ieee_flags.zero_()
            scene.observed_max_contacts.zero_()
            scene.observed_max_pairs.zero_()
            records = []
            with torch.inference_mode():
                for _ in range(STEPS):
                    actions = alg.act(env.obs)
                    obs, reward, dones, extras = env.step(actions)
                    timeout = extras["time_outs"]
                    if timeout.any():
                        # rsl_rl adds the value at the acted-on state for timeouts. Correct this to
                        # the final observation before the indexed reset, leaving early failures unbootstrapped.
                        target = alg.policy.evaluate(extras["late_observations"]).flatten()
                        reward = reward + alg.gamma * (target - alg.transition.values.flatten()) * timeout
                    alg.process_env_step(obs, reward, dones, {"time_outs": timeout})
                    records.append({k: v for k, v in extras.items() if k != "late_observations"})
                alg.compute_returns(env.obs)
            collection = monotonic() - started
            stats = rollout_stats(records)
            physics = ieee_stats(scene)
            if physics["overflow"] or not stats["finite_reward"] or not all(
                bool(torch.isfinite(v).all()) for v in env.obs.values()
            ):
                write_json(status_path, {"status": "rollout_failure", "iteration": it, "completed_iterations": completed,
                                         "physics": physics, "rollout": stats})
                raise RuntimeError(f"Invalid formal rollout at iteration {it}")
            losses = alg.update()
            if not all(np.isfinite(value) for value in losses.values()):
                raise RuntimeError(f"Nonfinite PPO update at iteration {it}: {losses}")
            old_kp = (scene.kp * scene.servo_scale).tolist()
            if scene.servo_scale and all(value is not None and value >= .6
                                         for value in stats["completed_episode_reward_means"].values()):
                scene.servo_scale *= .8
                if scene.servo_scale * 30. < .01:
                    scene.servo_scale = 0.
            completed = it
            packet = {"iteration": it, "elapsed_s": monotonic() - start, "iteration_s": monotonic() - started,
                      "rollout_s": collection, "kp_used_nm_per_rad": old_kp,
                      "kp_next_nm_per_rad": (scene.kp * scene.servo_scale).tolist(),
                      "ppo": losses, "physics": physics, **stats}
            stream.write(json.dumps(packet, allow_nan=False) + "\n")
            if it == 1 or it % 10 == 0:
                print(f"iteration {it}: {packet['iteration_s']:.2f}s reward={stats['mean']['total']:.3f} "
                      f"early={stats['early_terminated']} kp={packet['kp_next_nm_per_rad']}", flush=True)
            if it % SAVE_EVERY == 0:
                metadata = save_checkpoint(scene, alg, checkpoints / f"iteration_{it:04d}.pt", it,
                                           packet["elapsed_s"], diagnostic)
            if it == 1 or it % 10 == 0:
                write_json(status_path, {"status": "training", **packet})
        if completed == 0:
            raise RuntimeError("Training completed no full update")
        metadata = save_checkpoint(scene, alg, root / "policy.pt", completed, monotonic() - start, diagnostic)
        write_json(status_path, {"status": "completed", "stop_reason": stop, **metadata,
                                 "measured_total_wall_clock_s": monotonic() - start,
                                 "rsi_counts_frames_37_to_340": scene.rsi_histogram.int().tolist(),
                                 "periodic_checkpoint_count": len(list(checkpoints.glob("*.pt"))),
                                 "diagnostic_run": diagnostic})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("smoke", "train", "half-weight-diagnostic"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--smoke-envs", type=int, default=NUM_ENVS)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.task == "smoke":
        root = OUT if args.smoke_envs == NUM_ENVS else OUT / "preview_smoke"
        root.mkdir(exist_ok=True)
        smoke(args.device, args.smoke_envs, root)
    elif args.task == "train":
        train(args.device, OUT)
    else:
        train(args.device, OUT / "half_weight_diagnostic", penalty=.04, diagnostic=True)


if __name__ == "__main__":
    main()
