from __future__ import annotations

import csv
import json
import math
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import mjlab.tasks  # noqa: F401
import supermimic.tasks  # noqa: F401

from supermimic.runners.supermimic_runner import build_actor, build_world_model
from supermimic.scripts.train import TrainConfig
from supermimic.scripts.train_utils import create_env, setup_device
from supermimic.tasks.task_spec import build_actor_obs_td


WS = Path.home() / "supermimic_ws"
TASK = "SuperMimic-GenCoord-G1"
MOTION_DIR = WS / "motions/lafan1/supermimic"
CHECKPOINT_DIR = (
    WS / "supermimic/logs/SuperMimic-GenCoord-G1/2026-11-15_20-40-12/checkpoints"
)
OUTPUT_DIR = WS / "experiments/full_lafan1_evaluation_baseline01_corrected"

TERMINATION_NAMES = ("motion_end", "anchor_pos", "anchor_ori", "time_out")

PER_MOTION_FIELDS = [
    "checkpoint_iteration", "completed_iterations", "motion_name",
    "motion_category", "episode_return", "normalized_return",
    "episode_steps", "expected_steps", "episode_seconds", "success",
    "failure_reason", "motion_end", "anchor_pos_failure",
    "anchor_ori_failure", "time_out",
]
SUMMARY_FIELDS = [
    "checkpoint_iteration", "completed_iterations", "num_motions",
    "success_count", "failure_count", "success_rate", "failure_rate",
    "mean_normalized_return", "median_normalized_return",
    "mean_episode_return", "mean_episode_steps", "evaluation_seconds",
]


def category_for(name: str) -> str:
    n = name.lower()
    prefixes = (
        ("fallandgetup", "fall_recovery"),
        ("fightandsports", "fight_sports"),
        ("dance", "dancing"),
        ("sprint", "sprinting"),
        ("run", "running"),
        ("walk", "walking"),
        ("jump", "jumping"),
        ("fight", "fighting"),
    )
    for prefix, category in prefixes:
        if n.startswith(prefix):
            return category
    return "other"


def append_rows(path: Path, fields: list[str], rows: list[dict]) -> None:
    first_write = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if first_write:
            writer.writeheader()
        writer.writerows(rows)
        f.flush()


def completed_checkpoints(per_motion_path: Path, motion_count: int) -> set[int]:
    if not per_motion_path.exists():
        return set()
    by_checkpoint: dict[int, set[str]] = defaultdict(set)
    with per_motion_path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            by_checkpoint[int(row["checkpoint_iteration"])].add(row["motion_name"])
    return {
        iteration
        for iteration, names in by_checkpoint.items()
        if len(names) == motion_count
    }


def reset_to_clip_starts(raw_env, command, starts: torch.Tensor, device: str):
    """Reset all envs, then place each env at its own clip's exact first frame."""
    raw_env.reset()
    ids = torch.arange(raw_env.num_envs, dtype=torch.long, device=device)
    motion = command.motion

    command.set_time_steps(ids, starts)
    command._write_reference_state_to_sim(
        ids,
        motion.root_pos_w[starts] + raw_env.scene.env_origins[ids],
        motion.root_quat_w[starts],
        motion.root_lin_vel_w[starts],
        motion.root_ang_vel_w[starts],
        motion.joint_pos[starts],
        motion.joint_vel[starts],
    )
    raw_env.sim.forward()
    command.update_relative_body_poses()
    raw_env.sim.sense()

    obs = raw_env.observation_manager.compute(update_history=True, env_ids=ids)
    raw_env.obs_buf = obs
    return obs


def build_actor_input(obs, command, wm, actor, runner_cfg, active_task_specs, raw_env, device):
    """Mirror SuperMimicRunner._build_sim_obs_td using the repository's own APIs."""
    full_state = obs["full_state"].to(device)
    sim_actor_obs = obs["actor"].to(device)
    motion_times = command.time_steps.to(device).clone()

    representation = wm.representation
    rep_state = representation.represent(full_state)
    aux_state = representation.extract_aux_state(full_state)
    sim_context = wm.sim_context.read(raw_env)

    proprio = runner_cfg.actor_obs == "proprio"
    sensor = representation.compute_actor_sensor(
        rep_state,
        sim_context,
        aux_state=aux_state,
        sim_actor_obs=sim_actor_obs if proprio else None,
    )

    goals = {
        task_spec.name: task_spec.extract_training_goal(
            command.motion, motion_times, aux_state
        )
        for task_spec in active_task_specs
    }
    actor_td = build_actor_obs_td(goals, sensor.unsqueeze(1))
    return actor(actor_td)


def evaluate_checkpoint(
    checkpoint: Path,
    iteration: int,
    raw_env,
    command,
    wm,
    actor,
    runner_cfg,
    active_task_specs,
    starts: torch.Tensor,
    clip_lengths: list[int],
    motion_names: list[str],
    step_dt: float,
    max_positive_reward_rate: float,
    device: str,
) -> tuple[list[dict], dict]:
    started = time.time()

    wm_bundle = torch.load(
        checkpoint / "world_model.pt", map_location=device, weights_only=True
    )
    actor_state = torch.load(
        checkpoint / "actor.pt", map_location=device, weights_only=True
    )
    wm.load_bundle(wm_bundle)
    actor.load_state_dict(actor_state, strict=True)
    wm.dynamics.eval()
    actor.eval()

    obs = reset_to_clip_starts(raw_env, command, starts, device)
    num_envs = raw_env.num_envs
    active = torch.ones(num_envs, dtype=torch.bool, device=device)
    returns = torch.zeros(num_envs, dtype=torch.float64, device=device)
    steps = torch.zeros(num_envs, dtype=torch.long, device=device)
    term_flags = {
        name: torch.zeros(num_envs, dtype=torch.bool, device=device)
        for name in TERMINATION_NAMES
    }

    # Every clip has its own known end frame. The extra margin catches off-by-one
    # or missing termination behavior without allowing an env to wrap into a new clip.
    for _ in range(max(clip_lengths) + 2):
        if not bool(active.any()):
            break

        with torch.inference_mode():
            actions = build_actor_input(
                obs, command, wm, actor, runner_cfg,
                active_task_specs, raw_env, device,
            )
            actions = torch.where(
                active.unsqueeze(-1), actions, torch.zeros_like(actions)
            )

        next_obs, reward, terminated, truncated, _extras = raw_env.step(actions)

        active_before = active.clone()
        returns += reward.reshape(-1).to(torch.float64) * active_before
        steps += active_before.to(torch.long)

        done = terminated.reshape(-1).bool() | truncated.reshape(-1).bool()
        just_done = done & active_before

        manager = raw_env.termination_manager
        for name in TERMINATION_NAMES:
            value = manager.get_term(name).reshape(-1).bool().clone()
            term_flags[name][just_done] = value[just_done]

        active[just_done] = False

        # auto_reset=False requires explicit reset before the next vector step.
        # These envs are already inactive; resetting only clears the pending-reset
        # guard while the remaining episodes continue.
        if bool(done.any()):
            done_ids = done.nonzero(as_tuple=False).squeeze(-1)
            raw_env.reset(env_ids=done_ids)
            obs = raw_env.get_observations()
        else:
            obs = next_obs

    rows: list[dict] = []
    normalized_returns: list[float] = []
    raw_returns: list[float] = []
    success_count = 0

    for i, motion_name in enumerate(motion_names):
        expected = clip_lengths[i]
        actual = int(steps[i].item())
        episode_return = float(returns[i].item())
        max_episode_return = expected * step_dt * max_positive_reward_rate
        normalized_return = episode_return / max_episode_return

        motion_end = bool(term_flags["motion_end"][i].item())
        anchor_pos = bool(term_flags["anchor_pos"][i].item())
        anchor_ori = bool(term_flags["anchor_ori"][i].item())
        time_out = bool(term_flags["time_out"][i].item())

        success = (
            motion_end
            and not anchor_pos
            and not anchor_ori
            and not time_out
            and actual == expected
        )
        success_count += int(success)

        if success:
            reason = "completed_motion_end"
        else:
            reasons = []
            if anchor_pos:
                reasons.append("anchor_pos")
            if anchor_ori:
                reasons.append("anchor_ori")
            if time_out:
                reasons.append("time_out")
            if motion_end:
                reasons.append("motion_end_with_failure")
            if actual != expected:
                reasons.append("incomplete")
            reason = "+".join(reasons) if reasons else "unknown"

        rows.append({
            "checkpoint_iteration": iteration,
            "completed_iterations": iteration + 1,
            "motion_name": motion_name,
            "motion_category": category_for(motion_name),
            "episode_return": episode_return,
            "normalized_return": normalized_return,
            "episode_steps": actual,
            "expected_steps": expected,
            "episode_seconds": actual * step_dt,
            "success": int(success),
            "failure_reason": reason,
            "motion_end": int(motion_end),
            "anchor_pos_failure": int(anchor_pos),
            "anchor_ori_failure": int(anchor_ori),
            "time_out": int(time_out),
        })
        normalized_returns.append(normalized_return)
        raw_returns.append(episode_return)

    ordered = sorted(normalized_returns)
    middle = len(ordered) // 2
    median = (
        ordered[middle]
        if len(ordered) % 2
        else (ordered[middle - 1] + ordered[middle]) / 2
    )

    summary = {
        "checkpoint_iteration": iteration,
        "completed_iterations": iteration + 1,
        "num_motions": num_envs,
        "success_count": success_count,
        "failure_count": num_envs - success_count,
        "success_rate": success_count / num_envs,
        "failure_rate": 1.0 - success_count / num_envs,
        "mean_normalized_return": sum(normalized_returns) / num_envs,
        "median_normalized_return": median,
        "mean_episode_return": sum(raw_returns) / num_envs,
        "mean_episode_steps": sum(int(x) for x in steps.tolist()) / num_envs,
        "evaluation_seconds": time.time() - started,
    }
    return rows, summary


def make_plots(output_dir: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"[WARN] matplotlib unavailable; CSV files remain available: {exc}")
        return

    summary_path = output_dir / "checkpoint_summary.csv"
    per_motion_path = output_dir / "per_motion_results.csv"

    with summary_path.open(newline="", encoding="utf-8") as f:
        summary = sorted(
            csv.DictReader(f), key=lambda row: int(row["checkpoint_iteration"])
        )

    x = [int(row["completed_iterations"]) for row in summary]
    y = [float(row["mean_normalized_return"]) for row in summary]
    failure = [float(row["failure_rate"]) for row in summary]

    fig, ax = plt.subplots()
    ax.plot(x, y, marker=".", markersize=4)
    ax.axhline(0.82, linestyle="--", label="Paper reference: 0.82")
    ax.set(
        xlabel="Completed training iterations",
        ylabel="Mean normalized return (40 motions)",
        ylim=(-0.05, 1.05),
    )
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "normalized_return_vs_iterations.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots()
    ax.plot(x, failure, marker=".", markersize=4)
    ax.set(
        xlabel="Completed training iterations",
        ylabel="Failure rate (40 motions)",
        ylim=(0, 1),
    )
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "failure_rate_vs_iterations.png", dpi=180)
    plt.close(fig)

    with per_motion_path.open(newline="", encoding="utf-8") as f:
        per_motion = list(csv.DictReader(f))

    grouped: dict[tuple[int, str], list[float]] = defaultdict(list)
    for row in per_motion:
        key = (int(row["checkpoint_iteration"]), row["motion_category"])
        grouped[key].append(float(row["normalized_return"]))

    category_rows = []
    category_curves: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for (iteration, category), values in grouped.items():
        mean_value = sum(values) / len(values)
        category_rows.append({
            "checkpoint_iteration": iteration,
            "completed_iterations": iteration + 1,
            "motion_category": category,
            "num_motions": len(values),
            "mean_normalized_return": mean_value,
        })
        category_curves[category].append((iteration + 1, mean_value))

    if category_rows:
        category_path = output_dir / "category_summary.csv"
        with category_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(category_rows[0]))
            writer.writeheader()
            writer.writerows(category_rows)

        fig, ax = plt.subplots()
        for category, values in sorted(category_curves.items()):
            values.sort()
            ax.plot(
                [point[0] for point in values],
                [point[1] for point in values],
                marker=".",
                label=category,
            )
        ax.set(
            xlabel="Completed training iterations",
            ylabel="Mean normalized return",
            ylim=(-0.05, 1.05),
        )
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(output_dir / "motion_category_analysis.png", dpi=180)
        plt.close(fig)


def main() -> None:
    device = setup_device()
    if not device.startswith("cuda"):
        raise RuntimeError("CUDA device required for the 40-environment evaluation.")

    motion_files = sorted(MOTION_DIR.glob("*.npz"))
    if len(motion_files) != 40:
        raise RuntimeError(
            f"Expected exactly 40 LAFAN1 NPZ files, found {len(motion_files)} in {MOTION_DIR}"
        )

    checkpoints = sorted(
        (path for path in CHECKPOINT_DIR.glob("iteration_*") if path.is_dir()),
        key=lambda path: int(re.search(r"iteration_(\d+)", path.name).group(1)),
    )
    if len(checkpoints) != 81:
        raise RuntimeError(
            f"Expected 81 checkpoint directories, found {len(checkpoints)} in {CHECKPOINT_DIR}"
        )

    config = TrainConfig.from_task(TASK)
    runner_cfg = config.runner
    if runner_cfg.history_length != 1:
        raise RuntimeError(
            "This evaluator currently mirrors the verified training setup with history_length=1."
        )

    config.num_envs = len(motion_files)
    env_cfg = config.env
    env_cfg.commands["motion"].motion_file = [str(path) for path in motion_files]
    env_cfg.commands["motion"].sampling_mode = "start"
    env_cfg.commands["motion"].pose_range = {}
    env_cfg.commands["motion"].velocity_range = {}
    env_cfg.commands["motion"].joint_position_range = (0.0, 0.0)
    env_cfg.commands["motion"].debug_vis = False
    env_cfg.auto_reset = False
    env_cfg.episode_length_s = int(1e9)

    # Deterministic evaluation context: remove training-time randomization.
    env_cfg.events["base_com"].params["ranges"] = {
        0: (0.0, 0.0), 1: (0.0, 0.0), 2: (0.0, 0.0)
    }
    env_cfg.events["encoder_bias"].params["bias_range"] = (0.0, 0.0)
    env_cfg.events["foot_friction"].params["ranges"] = (1.0, 1.0)
    for group in env_cfg.observations.values():
        group.enable_corruption = False

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    per_motion_path = OUTPUT_DIR / "per_motion_results.csv"
    summary_path = OUTPUT_DIR / "checkpoint_summary.csv"
    completed = completed_checkpoints(per_motion_path, len(motion_files))

    env = None
    try:
        env = create_env(env_cfg, len(motion_files), device)
        raw_env = env.unwrapped

        # Build exactly the architecture/configuration used by the training run.
        wm = build_world_model(runner_cfg, env, device)
        actor = build_actor(runner_cfg, wm, device)
        active_task_specs = [
            spec for spec in actor.task_specs
            if runner_cfg.slot_mix.get(spec.name, 0.0) > 0.0
        ]

        command = raw_env.command_manager.get_term("motion")
        motion_ends = [
            int(value)
            for value in command.motion.motion_ends.detach().cpu().tolist()
        ]
        if len(motion_ends) != len(motion_files):
            raise RuntimeError(
                f"MotionLoader returned {len(motion_ends)} clips; expected {len(motion_files)}."
            )

        starts_list = [0] + motion_ends[:-1]
        clip_lengths = [
            end - start for start, end in zip(starts_list, motion_ends, strict=True)
        ]
        starts = torch.tensor(starts_list, dtype=torch.long, device=device)

        source_frame_counts = []
        source_fps = []
        for path in motion_files:
            with np.load(path, allow_pickle=False) as data:
                source_frame_counts.append(int(data["root_pos_w"].shape[0]))
                source_fps.append(float(np.asarray(data["fps"]).reshape(-1)[0]))

        if source_frame_counts != clip_lengths:
            raise RuntimeError(
                "MotionLoader clip lengths do not match NPZ frame counts. "
                f"Loader={clip_lengths}; files={source_frame_counts}"
            )

        step_dt = float(raw_env.step_dt)
        if any(abs((1.0 / fps) - step_dt) > 1e-4 for fps in source_fps):
            raise RuntimeError(
                f"Motion FPS {sorted(set(source_fps))} does not match env step_dt={step_dt}"
            )

        max_positive_reward_rate = sum(
            max(float(term.weight), 0.0) for term in env_cfg.rewards.values()
        )
        if not math.isclose(max_positive_reward_rate, 5.0, abs_tol=1e-6):
            raise RuntimeError(
                "Unexpected positive reward weight sum; review normalization: "
                f"{max_positive_reward_rate}"
            )

        evaluation_config = {
            "task": TASK,
            "device": device,
            "num_envs": len(motion_files),
            "checkpoint_count": len(checkpoints),
            "planned_episodes": len(checkpoints) * len(motion_files),
            "auto_reset": False,
            "motion_start": "first frame of each clip",
            "observation_corruption": False,
            "base_com_offset": [0.0, 0.0, 0.0],
            "encoder_bias": [0.0, 0.0],
            "foot_friction": 1.0,
            "motion_pose_range": {},
            "motion_velocity_range": {},
            "motion_joint_position_range": [0.0, 0.0],
            "step_dt": step_dt,
            "motion_fps": sorted(set(source_fps)),
            "positive_reward_weight_sum": max_positive_reward_rate,
            "normalized_return_definition": (
                "undiscounted episode reward sum divided by the maximum possible "
                "sum: clip_frames * step_dt * sum_of_positive_reward_weights"
            ),
            "motions": [path.stem for path in motion_files],
            "checkpoint_dir": str(CHECKPOINT_DIR),
        }
        (OUTPUT_DIR / "evaluation_config.json").write_text(
            json.dumps(evaluation_config, indent=2), encoding="utf-8"
        )

        print("===== FULL LAFAN1 CHECKPOINT EVALUATION (CORRECTED V3) =====", flush=True)
        print("Motions:", len(motion_files), flush=True)
        print("Checkpoints:", len(checkpoints), flush=True)
        print("Planned episodes:", len(motion_files) * len(checkpoints), flush=True)
        print("Output:", OUTPUT_DIR, flush=True)
        print("Already completed checkpoints:", len(completed), flush=True)

        for checkpoint in checkpoints:
            match = re.search(r"iteration_(\d+)", checkpoint.name)
            if match is None:
                raise RuntimeError(f"Unrecognized checkpoint directory: {checkpoint}")
            iteration = int(match.group(1))

            if iteration in completed:
                print(f"[SKIP] {checkpoint.name}: already complete", flush=True)
                continue

            for filename in ("world_model.pt", "actor.pt"):
                if not (checkpoint / filename).is_file():
                    raise FileNotFoundError(checkpoint / filename)

            print(f"\n[START] {checkpoint.name}", flush=True)
            rows, summary = evaluate_checkpoint(
                checkpoint=checkpoint,
                iteration=iteration,
                raw_env=raw_env,
                command=command,
                wm=wm,
                actor=actor,
                runner_cfg=runner_cfg,
                active_task_specs=active_task_specs,
                starts=starts,
                clip_lengths=clip_lengths,
                motion_names=[path.stem for path in motion_files],
                step_dt=step_dt,
                max_positive_reward_rate=max_positive_reward_rate,
                device=device,
            )
            append_rows(per_motion_path, PER_MOTION_FIELDS, rows)
            append_rows(summary_path, SUMMARY_FIELDS, [summary])
            completed.add(iteration)

            print(
                f"[DONE] iteration={iteration} "
                f"mean_normalized_return={summary['mean_normalized_return']:.4f} "
                f"success={summary['success_count']}/{len(motion_files)} "
                f"elapsed={summary['evaluation_seconds']:.1f}s",
                flush=True,
            )

        make_plots(OUTPUT_DIR)
        print("\n===== EVALUATION COMPLETE =====", flush=True)
        print("Results:", OUTPUT_DIR, flush=True)
    finally:
        if env is not None:
            env.close()


if __name__ == "__main__":
    main()
