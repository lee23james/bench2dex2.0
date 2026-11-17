"""Physics smoke/reset test; optional dynamic left-joint target execution.

No door state writes occur after each episode's initialization. No opening
trajectory is invented: without --targets this only tests the scene at home.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--robot-usd", type=Path, required=True)
    p.add_argument("--task", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--steps", type=int, default=120)
    p.add_argument("--resets", type=int, default=2)
    p.add_argument("--targets", type=Path)
    # Keep Boost/Python registration before Isaac startup, as in v1.
    try:
        import pinocchio  # noqa: F401
    except ImportError:
        pass
    from isaaclab.app import AppLauncher
    AppLauncher.add_app_launcher_args(p)
    a = p.parse_args()
    launcher = AppLauncher(a)
    app = launcher.app
    try:
        sys.path.insert(0, str(a.repo.resolve()))
        import numpy as np
        import torch
        import yaml
        import isaaclab.sim as sim_utils
        # Explicitly select the paper's robot; main.py otherwise defaults to Wuji.
        from robots import multi_ur5_schunk_hand_with_flange as spawner
        spawner.ROBOT_USD_PATH = a.robot_usd.resolve()
        from build import build_scene
        from utils.episode_runtime import initialize_scene_runtime_state
        from utils.runtime_helpers import update_sim_objects, write_articulation_targets
        from utils.seed_policy import seed_everything
        seed_everything(0)
        task = yaml.safe_load(a.task.read_text())
        sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=1 / 60, device=a.device))
        sim.set_camera_view([1.7, -1.8, 1.8], [0, 0.2, 0.9])
        runtime = build_scene(task, str(a.task.parent),
                              robot_key="multi_ur5_schunk_hand_with_flange",
                              generalization_enabled=False)
        objects = runtime["interactive_objects"]
        robot = objects["global_robot"]
        door = objects["obj_104_microwave_2"]
        raw = task["metrics"]["terminal"]["raw_condition"]
        dt = sim.get_physics_dt()
        summaries = []
        with (a.output / "trace.csv").open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["episode", "step", "time_s", "door_angle_rad", "door_velocity_rad_s",
                             "open", "stable_open", "max_robot_tracking_error_rad"])
            for episode in range(a.resets):
                _, controlled, _, _, holds = initialize_scene_runtime_state(
                    sim=sim, physics_dt=dt, interactive_objects=objects, collector=None,
                    app_running_state_fn=app.is_running)
                names = list(robot.joint_names)
                door_index = list(door.joint_names).index(raw["joint"])
                home = robot.data.default_joint_pos.clone()
                indices, reference = [], None
                if a.targets:
                    with np.load(a.targets, allow_pickle=False) as data:
                        supplied = data["joint_names"].astype(str).tolist()
                        reference = np.asarray(data["targets"], dtype=np.float32)
                        ref_dt = float(data["dt"])
                    if (not supplied or len(set(supplied)) != len(supplied)
                            or any(n not in names or not n.startswith(("L_arm_", "left_hand_")) for n in supplied)):
                        raise ValueError("Targets must name unique, existing LEFT joints only.")
                    if reference.ndim != 2 or reference.shape[0] < 1 or reference.shape[1] != len(supplied):
                        raise ValueError("targets must be a nonempty [T, J_left] array")
                    if not np.isfinite(reference).all() or not np.isfinite(ref_dt) or ref_dt <= 0:
                        raise ValueError("Non-finite targets or invalid dt")
                    indices = [names.index(n) for n in supplied]
                    limits = robot.data.joint_pos_limits[0, indices].cpu().numpy()
                    if ((reference < limits[:, 0]) | (reference > limits[:, 1])).any():
                        raise ValueError("Reference exceeds physical joint limits; fix the input first.")
                    if np.max(np.abs(reference[0] - home[0, indices].cpu().numpy())) > 0.2:
                        raise ValueError("Reference must start within 0.2 rad of home; add an approach ramp.")
                initial = float(door.data.joint_pos[0, door_index])
                if abs(initial) >= raw["tolerance"]:
                    raise RuntimeError(f"Reset did not close door: {initial}")
                dwell, stable, count, max_angle = 0.0, False, 0, abs(initial)
                start = robot.data.joint_pos[0].cpu().numpy()
                np.savez_compressed(a.output / f"initial_{episode}.npz", robot_qpos=start,
                                    joint_names=np.asarray(names), door_angle=initial)
                q_before, q_after, targets = [], [], []
                for step in range(a.steps):
                    if not app.is_running():
                        break
                    target = home.clone()  # right side always holds home
                    if reference is not None:
                        frame = min(int(round(step * dt / ref_dt)), len(reference) - 1)
                        target[0, indices] = torch.as_tensor(reference[frame], device=target.device)
                    q_before.append(robot.data.joint_pos[0].cpu().numpy().copy())
                    holds[id(robot)] = target
                    for hook in runtime["robot_runtime"].get("pre_step_hooks", []):
                        hook()
                    write_articulation_targets(controlled, holds)
                    sim.step(render=not a.headless)
                    update_sim_objects(objects.values(), dt)
                    q = robot.data.joint_pos
                    if not torch.isfinite(q).all() or not torch.isfinite(door.data.joint_pos).all():
                        raise RuntimeError("Non-finite articulation state")
                    angle = float(door.data.joint_pos[0, door_index])
                    velocity = float(door.data.joint_vel[0, door_index])
                    is_open = abs(angle) > raw["tolerance"]
                    dwell = dwell + dt if is_open else 0.0
                    stable = stable or dwell + 1e-9 >= task["metrics"]["terminal"]["dwell_time_s"]
                    max_angle = max(max_angle, abs(angle))
                    count += 1
                    writer.writerow([episode, step, (step + 1) * dt, angle, velocity, is_open, stable,
                                     float((q - target).abs().max())])
                    targets.append(target[0].cpu().numpy().copy())
                    q_after.append(q[0].cpu().numpy().copy())
                np.savez_compressed(a.output / f"episode_{episode}.npz", joint_names=np.asarray(names),
                                    qpos_before=np.asarray(q_before), commanded=np.asarray(targets),
                                    qpos_after=np.asarray(q_after), dt=dt)
                summaries.append({"episode": episode, "steps": count, "initial_door_angle": initial,
                                  "max_abs_door_angle": max_angle, "stable_open": stable})
        report = {"mode": "left_joint_execution" if a.targets else "home_hold_smoke",
                  "backend": "existing Bench2Dex PhysX (not Newton)",
                  "robot": runtime["robot_key"], "episodes": summaries,
                  "status": "completed" if all(e["steps"] == a.steps for e in summaries) else "interrupted",
                  "note": "Smoke readiness is not opening success. Threshold inherited from v1: 0.15 rad for 0.5 s."
                  " No camera/video recording, contact-force or slip validation in this first runner."}
        (a.output / "simulation_result.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))
    finally:
        app.close()


if __name__ == "__main__":
    main()
