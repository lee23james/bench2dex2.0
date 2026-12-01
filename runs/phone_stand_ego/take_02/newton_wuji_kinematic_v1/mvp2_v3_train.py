"""Run the full-size preflight and single fresh MVP-2 v3 PPO seed."""

import argparse
import json
from time import monotonic

import numpy as np
import torch
from rsl_rl.algorithms import PPO

from eval_step0_scene import config
from eval_suite import launch, write_json
from mvp2_env import NCONMAX, NUM_ENVS, TRAIN_SEED
from mvp2_train import (ACTOR, CRITIC, EPOCHS, MINIBATCHES, SAVE_EVERY, STEPS, create_policy, half_reset_test,
                        ieee_stats, isolation_check, rollout_stats, settings as v1_settings)
from mvp2_v2_env import EARLY_START_LAST, EPISODE_LIMIT, FIRST, LAST, LOWER_GATE_DEG, RSI_LAST, WRIST_ROTATION_SCALE, terminal_status
from mvp2_v2_train import action_stats, settings as v2_settings
from mvp2_v3_env import (CONTACT_GATE, CONTACT_THRESHOLD_N, CONTACT_WEIGHT, COOLDOWN, IMITATION_WEIGHT,
                         MISS_WEIGHT, OUT, TASK_GATE, ZERO_KP, TeacherEnvV3, TeacherSceneV3,
                         cooldown_remaining, early_start_stats, reference_metadata)
from reference_v2 import read_v2


def settings(scene):
    values = v2_settings()
    values.update(reference=reference_metadata(scene), contact_windows=scene.window_metadata)
    values["r_con"] = "any part of the right hand contacting the tray via summed solver normal force"
    values["right_hand_tray_contact_threshold_n"] = CONTACT_THRESHOLD_N
    values["reward_weights"].update(r_con=CONTACT_WEIGHT, r_imi=IMITATION_WEIGHT, r_miss=-MISS_WEIGHT)
    values["curriculum"].pop("completed_episode_reward_gate")
    values["curriculum"].pop("r_con_gate_uses_eligible_mask_steps")
    values["curriculum"].update(
        min_kp_nm_per_rad=ZERO_KP, r_task_gate=TASK_GATE, miss_window_contact_hit_rate_gate=CONTACT_GATE,
        cooldown_ppo_updates=COOLDOWN, exclude_episodes_started_prior_to_current_kp=True,
        miss_window_contact_aggregation="pooled valid contact samples across completed early-start cohort",
    )
    return values


def checkpoint(scene, alg, path, iteration, elapsed):
    policy = alg.policy
    metadata = {"iteration": iteration, "elapsed_s": elapsed, "curriculum_scale": scene.servo_scale, "curriculum_generation": scene.kp_generation,
                "curriculum_kp_nm_per_rad": (scene.kp * scene.servo_scale).tolist(),
                "curriculum_kv_nominal_for_worlds_nm_s_per_rad":
                (scene.kv.mean(dim=0) * scene.servo_scale).tolist()}
    payload = {"model_state_dict": policy.state_dict(), "optimizer_state_dict": alg.optimizer.state_dict(),
               "iteration": iteration, "training": metadata, "obs_mode": "privileged_teacher",
               "obs_schema": scene.schema, "obs_normalizer": {
                   "actor": policy.actor_obs_normalizer.state_dict(), "critic": policy.critic_obs_normalizer.state_dict()},
               "reference": reference_metadata(scene), "network": {"actor": ACTOR, "critic": CRITIC}}
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)
    return metadata


def boundary_probe(scene, start, observe_first, observe_last, solver_checks=None):
    scene.reset(scene.world_ids, probe_start_frame=start)
    samples = []
    for frame in range(start, LAST + 1):
        components, reasons, timeout, _, _, _ = scene.advance(scene.zero)
        if solver_checks is not None and len(solver_checks) < 12 and bool((scene.contact_monitor.force_n > CONTACT_THRESHOLD_N).any()):
            sample = scene.contact_monitor.crosscheck()
            if sample:
                solver_checks.append({"frame": frame, **sample})
        if not observe_first <= frame <= observe_last:
            continue
        right_tips = scene.right.data.body_link_pos_w.torch[:, scene.right_tips] - scene.scene.env_origins[:, None]
        ref = scene.goal_tip_world[frame - scene.first]
        error_mm = 1000. * (right_tips - ref).norm(dim=-1).amax(-1)
        samples.append({"frame": frame, "max_actual_tip_error_mm": float(error_mm.max()),
                        "tip_error_threshold_worlds_before_terminal_precedence": int((error_mm > 40.).sum()),
                        "finite": bool(torch.isfinite(components).all() & torch.isfinite(error_mm).all()),
                        "tip_early_termination_worlds": int(reasons[:, 1].sum()), "timeout_worlds": int(timeout.sum())})
    return samples


@torch.inference_mode()
def smoke(device, worlds, root):
    work = root / "preflight"
    work.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(TRAIN_SEED)
    cfg = config(device, nconmax=NCONMAX)
    started = monotonic()
    with launch(cfg, device):
        scene = TeacherSceneV3(cfg, device, TRAIN_SEED, worlds, work, "train")
        reset_check = half_reset_test(scene)
        coverage = scene.contact_monitor.coverage()
        curriculum_check = test_curriculum_reset(scene, reset_check)
        print(json.dumps({"contact_windows": scene.window_metadata, "contact_force_coverage": coverage}), flush=True)
        separation = isolation_check(scene)

        assert torch.isclose(scene.action_map[9:, scene.right_wrist[3:]].diagonal(),
                             scene.zero.new_full((3,), WRIST_ROTATION_SCALE)).all()
        phase = torch.tensor([LAST - 1, LAST, LAST - 1], device=device)
        age = torch.tensor([20, 20, EPISODE_LIMIT], device=device)
        flags = torch.ones((3, 3), dtype=torch.bool, device=device)
        early, timeout = terminal_status(phase, age, flags)
        assert early[:, 1].tolist() == [True, False, False] and timeout.tolist() == [False, True, True]
        bundle = read_v2()
        frames, tips = bundle[0], bundle[7][:, 1]
        distance = 1000. * np.linalg.norm(np.diff(tips, axis=0), axis=-1).max(-1)
        target = frames[1:]
        jump_sizes = {name: float(distance[(lo <= target) & (target <= hi)].max())
                      for name, lo, hi in (("removed_start_38_40_mm", 38, 40), ("retained_start_42_51_mm", 42, 51),
                                           ("retained_end_342_351_mm", 342, 351), ("removed_end_352_360_mm", 352, 360))}
        solver_checks = []
        full = boundary_probe(scene, FIRST, FIRST, LAST, solver_checks)
        prefix = [row for row in full if row["frame"] <= FIRST + 10]
        full_tail = [row for row in full if row["frame"] >= LAST - 10]
        isolated_tail = boundary_probe(scene, LAST - 21, LAST - 10, LAST)
        boundary_ok = all(row["tip_error_threshold_worlds_before_terminal_precedence"] == 0
                          for row in prefix + isolated_tail)
        assert full[-1]["timeout_worlds"] == isolated_tail[-1]["timeout_worlds"] == worlds
        assert all(row["timeout_worlds"] == 0 for row in full[:-1])

        scene.reset(scene.world_ids)
        assert FIRST <= int(scene.time_started.min()) <= int(scene.time_started.max()) <= RSI_LAST
        env = TeacherEnvV3(scene)
        policy = create_policy(env.obs, device)
        zero_head = bool((policy.act_inference(env.obs) == 0.).all())
        smoke_records = {}
        for mode in ("zero_mean_head", "initial_exploration"):
            scene.reset(scene.world_ids)
            env.obs = scene.observations()
            records = []
            finite = True
            grace = 0
            for _ in range(STEPS):
                age = scene.episode_length_buf.clone()
                action = policy.act_inference(env.obs) if mode == "zero_mean_head" else policy.act(env.obs)
                obs, _, _, extra = env.step(action)
                records.append(extra)
                finite &= all(bool(torch.isfinite(value).all()) for value in obs.values())
                grace += int((extra["reasons"].any(-1) & (age < 10)).sum())
            smoke_records[mode] = {**rollout_stats(records), **action_stats(records), "finite_obs": finite,
                                   "early_terminations_during_first_10_steps": grace}
        physics = ieee_stats(scene)
    passed = (zero_head and boundary_ok and all(row["finite"] for row in full + isolated_tail) and not physics["overflow"]
              and any(row["worlds_above_threshold"] for row in solver_checks)
              and all(row["finite_obs"] and row["finite_reward"] and row["mean"]["total"] > .5
                      and not row["early_terminations_during_first_10_steps"]
                      for row in smoke_records.values()))
    result = {"passed": passed, "elapsed_s": monotonic() - started, "num_envs": worlds, "half_reset": reset_check,
              "obs_isolation": separation, "physics": physics, "zero_mean_initial_residual": zero_head,
              "reference_window": [FIRST, LAST], "arm": smoke_records,
              "contact_windows": scene.window_metadata, "contact_force_coverage": coverage,
              "contact_force_solver_crosschecks": solver_checks, "curriculum_reset_test": curriculum_check,
              "boundary": {"passed": boundary_ok, "reference_tip_max_step_mm": jump_sizes,
                           "full_zero_residual_rollout_length": len(full), "head_from_frame_41": prefix,
                           "tail_from_frame_41": full_tail, "tail_from_frame_330": isolated_tail,
                           "timeout_priority_verified": True, "full_zero_residual_rollout_by_frame": full}}
    write_json(root / "preflight.json", result)
    if not passed:
        raise RuntimeError("MVP-2 v3 preflight failed; see preflight.json")
    print(f"Passed full-size preflight: {result['elapsed_s']:.2f}s", flush=True)


def test_curriculum_reset(scene, reset_check):
    frozen, reset_ids = scene.world_ids[1::2], scene.world_ids[::2]
    scene.episode_contact_hits.fill_(3)
    scene.episode_miss_window_steps.fill_(5)
    scene.contact_monitor.force_n.fill_(.3)
    buffers = {"episode_peak_lower": scene.episode_peak_lower, "episode_kp_generation": scene.episode_kp_generation,
               "episode_contact_hits": scene.episode_contact_hits, "episode_miss_window_steps": scene.episode_miss_window_steps,
               "part_contact_force": scene.contact_monitor.force_n}
    unchanged = {key: value[frozen].contiguous().view(torch.uint8).clone() for key, value in buffers.items()}
    scene.kp_generation += 1
    scene.reset(reset_ids)
    for key, values in buffers.items():
        assert torch.equal(values[frozen].contiguous().view(torch.uint8), unchanged[key]), key
    assert (scene.episode_kp_generation[reset_ids] == 1).all() and (scene.episode_kp_generation[frozen] == 0).all()
    assert torch.equal(scene.episode_peak_lower[reset_ids],
                       scene.hinge_reference[scene.time_started[reset_ids] - scene.first, 0])
    assert all(not values[reset_ids].count_nonzero() for key, values in buffers.items()
               if key not in ("episode_kp_generation", "episode_peak_lower"))
    reset_check["bitwise_equal_fields"].extend(buffers)
    scene.kp_generation = 0
    scene.reset(scene.world_ids)
    assert all(cooldown_remaining(it, 5) > 0 for it in range(6, 6 + COOLDOWN))
    assert cooldown_remaining(6 + COOLDOWN, 5) == 0
    sample = {"finished_start_frames": torch.tensor([140, 140, 141]),
              "finished_generation": torch.tensor([1, 0, 1]),
              "finished_lengths": torch.tensor([200, 100, 150]),
              "finished_peak_lower_deg": torch.tensor([41., 0., 0.]),
              "finished_means": torch.tensor([[.9, 0., 0., 0.], [.1, 1., 1., 1.], [.1, 1., 1., 1.]]),
              "finished_miss_window_steps": torch.tensor([10, 100, 100]),
              "finished_miss_window_hits": torch.tensor([5, 0, 0])}
    metrics = early_start_stats([sample], 1)
    assert metrics["decay_gate_met"] and metrics["finished_episodes"] == 1
    assert metrics["prior_generation_early_episodes_excluded"] == 1 and metrics["miss_window_frames"] == 10
    return {"passed": True, "excluded_pre_decay_and_late_start_episodes": True,
            "cooldown_ppo_updates": COOLDOWN, "r_imi_and_r_bc_are_not_gates": True}


def train(device, root):
    preflight = json.loads((root / "preflight.json").read_text())
    if not preflight["passed"] or preflight["num_envs"] != NUM_ENVS:
        raise RuntimeError("Run the passing full-size preflight before training")
    status_path = root / "training_status.json"
    log = root / "training.jsonl"
    if log.exists() or (root / "policy.pt").exists():
        raise FileExistsError(f"Existing training artifacts in {root}")
    checkpoints = root / "checkpoints"
    checkpoints.mkdir(exist_ok=True)
    torch.manual_seed(TRAIN_SEED)
    torch.set_float32_matmul_precision("high")
    cfg = config(device, nconmax=NCONMAX)
    start = monotonic()
    completed = 0
    with launch(cfg, device), log.open("w", buffering=1) as stream:
        with torch.no_grad():
            scene = TeacherSceneV3(cfg, device, TRAIN_SEED, NUM_ENVS, root, "train")
            env = TeacherEnvV3(scene)
        experiment = settings(scene)
        write_json(root / "training_config.json", experiment)
        print(json.dumps({"contact_windows": scene.window_metadata}), flush=True)
        policy = create_policy(env.obs, device)
        alg = PPO(policy, num_learning_epochs=EPOCHS, num_mini_batches=MINIBATCHES, learning_rate=1e-4,
                  entropy_coef=.001, schedule="fixed", device=device)
        alg.init_storage("rl", NUM_ENVS, STEPS, env.obs, [12])
        write_json(root / "obs_schema.json", scene.schema)
        anchor = monotonic()
        stop = "iteration_limit"
        last_decay = None
        for it in range(1, experiment["iteration_limit"] + 1):
            reserve = max(15., 3. * (monotonic() - anchor) / max(completed, 1))
            if monotonic() - start + reserve >= experiment["wall_clock_limit_s"]:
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
                    timeout = extras.pop("time_outs")
                    terminal = extras.pop("late_observations")
                    if timeout.any():
                        # RSL-RL adds the value of the acted-on state; use the last pre-reset state instead.
                        target = alg.policy.evaluate(terminal).flatten()
                        reward = reward + alg.gamma * (target - alg.transition.values.flatten()) * timeout
                    alg.process_env_step(obs, reward, dones, {"time_outs": timeout})
                    records.append({"time_outs": timeout, **extras})
                alg.compute_returns(env.obs)
            collection = monotonic() - started
            stats = rollout_stats(records)
            physics = ieee_stats(scene)
            if physics["overflow"] or not stats["finite_reward"] or not all(
                bool(torch.isfinite(v).all()) for v in env.obs.values()
            ):
                write_json(status_path, {"status": "rollout_failure", "iteration": it, "physics": physics, "rollout": stats})
                raise RuntimeError(f"Invalid formal rollout at iteration {it}")
            losses = alg.update()
            if not all(np.isfinite(value) for value in losses.values()):
                raise RuntimeError(f"Nonfinite PPO update at iteration {it}: {losses}")
            action_log = action_stats(records)
            stats["mean"]["r_miss"] = action_log["r_miss"]
            generation_used = scene.kp_generation
            early = early_start_stats(records, generation_used)
            blocked_by_cooldown = cooldown_remaining(it, last_decay)
            old_kp = (scene.kp * scene.servo_scale).tolist()
            if scene.servo_scale and not blocked_by_cooldown and early["decay_gate_met"]:
                scene.servo_scale *= .8
                if scene.servo_scale * 30. < ZERO_KP:
                    scene.servo_scale = 0.
                scene.kp_generation += 1
                last_decay = it
            completed = it
            packet = {"iteration": it, "elapsed_s": monotonic() - start, "iteration_s": monotonic() - started,
                      "rollout_s": collection, "kp_used_nm_per_rad": old_kp,
                      "kp_next_nm_per_rad": (scene.kp * scene.servo_scale).tolist(),
                      "kp_generation_used": generation_used, "kp_generation_next": scene.kp_generation,
                      "kp_cooldown_updates_remaining": blocked_by_cooldown,
                      "ppo": losses, "physics": physics, **stats, **action_log, "early_start": early}
            stream.write(json.dumps(packet, allow_nan=False) + "\n")
            if it == 1 or it % 10 == 0 or it == last_decay:
                print(f"iteration {it}: {packet['iteration_s']:.2f}s reward={stats['mean']['total']:.3f} "
                      f"saturation={packet['raw_action_saturated_fraction']:.3f} kp={packet['kp_next_nm_per_rad']} "
                      f"early_start={early}", flush=True)
                write_json(status_path, {"status": "training", **packet})
            if it % SAVE_EVERY == 0:
                checkpoint(scene, alg, checkpoints / f"iteration_{it:04d}.pt", it, packet["elapsed_s"])
        if not completed:
            raise RuntimeError("Training completed no full update")
        metadata = checkpoint(scene, alg, root / "policy.pt", completed, monotonic() - start)
        write_json(status_path, {"status": "completed", "stop_reason": stop, **metadata,
                                 "measured_total_wall_clock_s": monotonic() - start,
                                 "rsi_frames_inclusive": [FIRST, RSI_LAST], "rsi_frame_counts": scene.rsi_histogram.int().tolist(),
                                 "rsi_fixed_start_draws": int(scene.rsi_fixed_start_count),
                                 "periodic_checkpoint_count": len(list(checkpoints.glob("*.pt")))})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("smoke", "train"))
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.task == "smoke":
        smoke(args.device, NUM_ENVS, OUT)
    else:
        train(args.device, OUT)


if __name__ == "__main__":
    main()
