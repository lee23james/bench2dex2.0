"""Preflight and train one 2,000-update MVP-2 v4 seed."""

import argparse
import json
from time import monotonic

import mujoco_warp
import numpy as np
import torch

from eval_step0_scene import config
from eval_suite import launch, write_json
from mvp2_v4_env import (OUT, FixtureGeometry, TeacherSceneV4, FIXTURE_NAMES, NCONMAX, prepare, read_v3)
from mvp2_v2_env import FIRST, LAST, RSI_LAST
from mvp2_env import NUM_ENVS, TRAIN_SEED
from mvp2_train import (ACTOR, CRITIC, EPOCHS, MINIBATCHES, SAVE_EVERY, STEPS, create_policy, half_reset_test,
                        ieee_stats, isolation_check, rollout_stats)
from mvp2_v2_train import action_stats
from mvp2_v3_env import TeacherEnvV3, cooldown_remaining, early_start_stats, ZERO_KP
from mvp2_v3_train import boundary_probe, settings as v3_settings, test_curriculum_reset
from mvp2_v4_env import (FIXTURE, FRICTION_RANGE, KP_RANGE, KD_RANGE, HINGE_DAMPING_RANGE,
                          LOWER_HINGE_FRICTION_NM, ENCODER_BIAS_RANGE, W_PEN, reference_metadata)
from rsl_rl.algorithms import PPO
from replay import sha256


@torch.inference_mode()
def audit(device):
    prepare()
    cfg = config(device, nconmax=NCONMAX, cuda_graph=False)
    work = OUT / "reference_scan"
    work.mkdir(exist_ok=True, parents=True)
    bundle = read_v3()
    mask = (bundle[0] >= FIRST) & (bundle[0] <= LAST)
    frames, qpos = bundle[0][mask], bundle[1][mask]
    signed = []
    left = []
    monitor_peaks = []
    with launch(cfg, device):
        scene = TeacherSceneV4(cfg, device, 83, 1, work, "E0")
        geo = FixtureGeometry(scene, bundle, qpos[0])
        start = scene.sim.get_physics_step_count()
        for row in qpos:
            signed.append(geo.signed_mm(row))
            left.append(geo.signed_mm(row, side=1))
            geo.native.on_gpu(row)
            mujoco_warp.collision(geo.native.mjw_model, geo.native.data)
            scene.penetration.peak.zero_()
            scene.penetration.sample()
            monitor_peaks.append(scene.penetration.tensor[0, 1, -2:].amax(-1).clone())
        peaks = torch.stack(monitor_peaks).cpu().numpy()
        assert scene.sim.get_physics_step_count() == start
        signed, left = np.asarray(signed), np.asarray(left)
        np.testing.assert_allclose(np.maximum(-signed.min(2), 0.), peaks, atol=.03, rtol=0)
        np.savez_compressed(OUT / "reference_clearance_41_351.npz", frames=frames, right_signed_mm=signed,
                            left_signed_mm=left, right_collision_geoms=np.asarray(geo.names[0]),
                            fixtures=np.asarray(FIXTURE_NAMES), mjwarp_right_peak_mm=peaks)
        result = {}
        for i, name in enumerate(FIXTURE_NAMES):
            f, g = np.unravel_index(signed[:,i].argmin(), signed[:,i].shape)
            result[name] = {"min_clearance_mm": float(signed[f,i,g]), "frame": int(frames[f]),
                            "collider": geo.names[0][g], "right_penetration_frames": frames[(signed[:,i]<-.001).any(1)].tolist(),
                            "left_min_clearance_mm": float(left[:,i].min()), "mjwarp_max_right_depth_mm": float(peaks[:,i].max())}
    passed = all(x["min_clearance_mm"] >= -.001 and x["mjwarp_max_right_depth_mm"] <= .001 for x in result.values())
    write_json(OUT / "reference_clearance.json", {"passed":passed, "frames":[FIRST,LAST],"right_colliders":27,"fixtures":result})
    print(json.dumps(result), flush=True)
    if not passed:
        raise RuntimeError("The frozen reference contacts the fixture; see reference_clearance.json")


def settings(scene, nconmax):
    values = v3_settings(scene)
    values.update(reference=reference_metadata(scene), iteration_limit=2000, nconmax=nconmax,
                  fixture=json.loads(FIXTURE.read_text()),
                  physics_randomization_per_world_at_startup={
                      "sliding_friction_scale": FRICTION_RANGE,
                      "finger_pd_stiffness_scale_log_uniform": KP_RANGE,
                      "finger_pd_damping_scale_log_uniform": KD_RANGE,
                      "hinge_viscous_damping_scale": HINGE_DAMPING_RANGE,
                      "lower_hinge_dry_friction_nm_e2": LOWER_HINGE_FRICTION_NM,
                      "right_angular_encoder_bias_rad": ENCODER_BIAS_RANGE,
                  })
    assert values["reward_weights"]["penetration"] == W_PEN
    return values


def isolation_and_ranges(scene):
    report = isolation_check(scene)
    report["encoder_bias_expected_deploy_effect"] = True
    deploy, privilege = scene.observation_fields()
    saved = scene.physics_parameters.clone()
    scene.physics_parameters.add_(.02)
    new_deploy, new_privilege = scene.observation_fields()
    assert all(torch.equal(deploy[key], new_deploy[key]) for key in deploy)
    assert not torch.equal(saved, new_privilege["physics_randomization"])
    scene.physics_parameters.copy_(saved)
    prismatic = scene.joint_ids["right"]["prismatic"]
    assert not bool(scene.encoder_bias[:, prismatic].any())
    torch.testing.assert_close(saved[:, 7:], scene.encoder_bias, rtol=0, atol=0)
    report["raw_randomization_vector_bitwise_isolated"] = True
    report["encoder_bias_exposed_to_critic_and_actor_privileged_and_applied_to_encoder_readout"] = True
    report["observed_randomization_ranges"] = {
        name: [float(saved[:, i].min()), float(saved[:, i].max())]
        for i, name in enumerate(scene.schema["physics_randomization_parameter_order"])
    }
    return report


@torch.inference_mode()
def smoke(device, nconmax):
    audit = json.loads((OUT / "reference_clearance.json").read_text())
    if not audit["passed"]:
        raise ValueError("The frozen reference must clear the new fixture before preflight")
    work = OUT / "preflight"
    work.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(TRAIN_SEED)
    cfg = config(device, nconmax=nconmax)
    start = monotonic()
    with launch(cfg, device):
        scene = TeacherSceneV4(cfg, device, TRAIN_SEED, NUM_ENVS, work, "train")
        reset = half_reset_test(scene)
        curriculum_reset = test_curriculum_reset(scene, reset)
        isolation = isolation_and_ranges(scene)
        coverage = scene.contact_monitor.coverage()
        solver = []
        full = boundary_probe(scene, FIRST, FIRST, LAST, solver)
        assert len(full) == LAST - FIRST + 1 and full[-1]["timeout_worlds"] == NUM_ENVS
        env = TeacherEnvV3(scene)
        policy = create_policy(env.obs, device)
        zero_head = bool((policy.act_inference(env.obs) == 0.).all())
        modes = {}
        fixture_depth = {}
        for mode in ("zero_mean_head", "initial_exploration"):
            scene.reset(scene.world_ids)
            env.obs = scene.observations()
            records = []
            finite = True
            fixture_peak = torch.zeros(2, device=device)
            for _ in range(STEPS):
                action = policy.act_inference(env.obs) if mode == "zero_mean_head" else policy.act(env.obs)
                obs, _, _, extra = env.step(action)
                records.append(extra)
                finite &= all(bool(torch.isfinite(value).all()) for value in obs.values())
                fixture_peak = torch.maximum(fixture_peak, scene.penetration.tensor[:, 1, -2:].amax(dim=(0, 2)))
            modes[mode] = {**rollout_stats(records), **action_stats(records), "finite_obs": finite}
            fixture_depth[mode] = dict(zip(FIXTURE_NAMES, fixture_peak.tolist()))
        physics = ieee_stats(scene)
        fixture_geoms = scene.penetration.fixture_geom_count
    passed = (zero_head and not physics["overflow"] and all(row["finite"] for row in full)
              and any(row["worlds_above_threshold"] for row in solver)
              and all(row["finite_obs"] and row["finite_reward"] and row["mean"]["total"] > .5 for row in modes.values()))
    result = {"passed": passed, "elapsed_s": monotonic() - start, "num_envs": NUM_ENVS, "nconmax": nconmax,
              "half_reset": reset, "curriculum_reset_test": curriculum_reset, "obs_isolation": isolation,
              "zero_mean_initial_residual": zero_head, "physics": physics, "arm": modes,
              "contact_force_coverage": coverage, "contact_force_solver_crosschecks": solver,
              "fixture_geom_count": fixture_geoms, "fixture_config_sha256": sha256(FIXTURE),
              "fixture_smoke_depth_mm": fixture_depth, "full_zero_residual_boundary_probe": full,
              "reference_clearance": audit}
    write_json(OUT / "preflight.json", result)
    print(json.dumps({"passed": passed, "elapsed_s": result["elapsed_s"], "physics": physics,
                      "reward_mean": {name: row["mean"]["total"] for name, row in modes.items()}}), flush=True)
    if not passed:
        raise RuntimeError("Full-batch v4 preflight failed; see preflight.json")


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


def train(device, root):
    preflight = json.loads((root / "preflight.json").read_text())
    if not preflight["passed"] or preflight["num_envs"] != NUM_ENVS:
        raise RuntimeError("Run the passing full-size preflight before training")
    if preflight["fixture_config_sha256"] != sha256(FIXTURE):
        raise ValueError("Fixture changed after preflight")
    status_path = root / "training_status.json"
    log = root / "training.jsonl"
    if log.exists() or (root / "policy.pt").exists():
        raise FileExistsError(f"Existing training artifacts in {root}")
    checkpoints = root / "checkpoints"
    checkpoints.mkdir(exist_ok=True)
    torch.manual_seed(TRAIN_SEED)
    torch.set_float32_matmul_precision("high")
    cfg = config(device, nconmax=preflight["nconmax"])
    start = monotonic()
    completed = 0
    with launch(cfg, device), log.open("w", buffering=1) as stream:
        with torch.no_grad():
            scene = TeacherSceneV4(cfg, device, TRAIN_SEED, NUM_ENVS, root, "train")
            env = TeacherEnvV3(scene)
        experiment = settings(scene, preflight["nconmax"])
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
    parser.add_argument("task", choices=("audit", "smoke", "train"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--nconmax", type=int, default=NCONMAX)
    args = parser.parse_args()
    if args.task == "audit":
        audit(args.device)
    elif args.task == "smoke":
        smoke(args.device, args.nconmax)
    else:
        train(args.device, OUT)


if __name__ == "__main__":
    main()
