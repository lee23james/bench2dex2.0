"""Verify and summarize the MVP-2 v3 training, curriculum and unassisted assessment."""

from collections import Counter
from pathlib import Path
import subprocess

import numpy as np

from eval_suite import write_json
from mvp2_env import REWARD_NAMES
from mvp2_report import get, training_rows
from mvp2_v2_env import EARLY_START_LAST, FIRST, HORIZON, LAST, LOWER_GATE_DEG
from mvp2_v2_report import curriculum_audit as base_audit
from mvp2_v3_env import CONTACT_GATE, COOLDOWN, OUT, TASK_GATE, ZERO_KP
from replay import sha256


def curriculum_audit(rows):
    audit = base_audit(rows)
    changes = [r for r in rows if r["kp_generation_next"] > r["kp_generation_used"]]
    audit["decay_trace"] = [
        {"iteration": r["iteration"], "generation": r["kp_generation_next"], "kp_before": r["kp_used_nm_per_rad"],
         "kp_after": r["kp_next_nm_per_rad"], "r_task": r["early_start"]["component_reward_means"]["r_task"],
         "miss_window_contact_rate": r["early_start"]["component_reward_means"]["r_con"],
         "mean_lower_hinge_peak_deg": r["early_start"]["mean_lower_hinge_peak_deg"]} for r in changes]
    audit["zero_kp_training_updates"] = sum(r["kp_used_nm_per_rad"] == [0., 0.] for r in rows)
    audit["kp_zeroed_after_iteration"] = next((r["iteration"] for r in changes if r["kp_next_nm_per_rad"] == [0., 0.]), None)
    audit["pre_decay_episodes_excluded"] = sum(r["early_start"]["prior_generation_early_episodes_excluded"] for r in rows)
    return audit


def verify(root, comparison, settings, rows, preflight):
    import cv2
    import torch

    assert preflight["passed"] and preflight["num_envs"] == settings["num_envs"] == 1024
    assert preflight["half_reset"]["unchanged_worlds"] == 512 and preflight["boundary"]["passed"]
    assert preflight["curriculum_reset_test"]["passed"]
    assert preflight["contact_force_coverage"]["all_right_hand_collision_shapes_mapped"]
    assert preflight["contact_force_coverage"]["all_tray_collision_shapes_mapped"]
    assert preflight["contact_windows"] == settings["contact_windows"]
    train = comparison["training"]
    count = train["iteration"]
    assert 1 <= count <= settings["iteration_limit"]
    assert train["measured_total_wall_clock_s"] <= settings["wall_clock_limit_s"]
    assert [r["iteration"] for r in rows] == list(range(1, count + 1))
    assert all(r["finite_reward"] and not r["physics"]["overflow"] for r in rows)
    last_decay, expected_generation = -COOLDOWN - 1, 0
    for row in rows:
        assert row["kp_generation_used"] == expected_generation
        assert row["kp_cooldown_updates_remaining"] == max(0, COOLDOWN + 1 - (row["iteration"] - last_decay))
        if row["kp_used_nm_per_rad"] != row["kp_next_nm_per_rad"]:
            assert row["early_start"]["decay_gate_met"] and row["kp_cooldown_updates_remaining"] == 0
            output = np.asarray(row["kp_used_nm_per_rad"]) * .8
            np.testing.assert_allclose(row["kp_next_nm_per_rad"], output if output[0] >= ZERO_KP else [0., 0.], rtol=1e-6)
            last_decay = row["iteration"]
            expected_generation += 1
        assert row["kp_generation_next"] == expected_generation
    assert train["curriculum_generation"] == expected_generation
    interval = settings["checkpoint_interval"]
    assert train["periodic_checkpoint_count"] == count // interval
    assert all((root / "checkpoints" / f"iteration_{it:04d}.pt").is_file() for it in range(interval, count + 1, interval))
    checkpoint = torch.load(root / "policy.pt", map_location="cpu", weights_only=True)
    assert checkpoint["obs_mode"] == "privileged_teacher" and checkpoint["iteration"] == count
    assert checkpoint["obs_schema"]["reference_frames_inclusive"] == [FIRST, LAST]
    expected_samples = count * settings["num_envs"] * settings["steps_per_env"]
    assert set(checkpoint["obs_normalizer"]) == {"actor", "critic"}
    for normalizer in checkpoint["obs_normalizer"].values():
        assert normalizer["count"].item() == expected_samples
        assert all(torch.isfinite(value).all() for value in normalizer.values())

    assert comparison["checkpoint_sha256"] == sha256(root / "policy.pt")
    assert comparison["evaluation_kp_nm_per_rad"] == comparison["evaluation_kv_nm_s_per_rad"] == [0., 0.]
    for seed in (83, 97):
        nominal, perturbed = [get(root / "eval" / suite / str(seed) / "case.json") for suite in ("E0", "E2")]
        assert nominal["initial_wrist_jitter_m"] == perturbed["initial_wrist_jitter_m"]
        for case in (nominal, perturbed):
            assert case["episodes"] == 48 and case["control_steps"] == HORIZON
            assert case["checkpoint_sha256"] == comparison["checkpoint_sha256"]
            assert case["native_hinge_actuators_verified_zero"] and not case["physics"]["overflow"]
            assert case["training_checkpoint"]["iteration"] == count
        assert nominal["physics_randomization_per_episode"] != perturbed["physics_randomization_per_episode"]
    assert all(item["pooled"]["episodes"] == 96 for item in comparison["results"].values())

    videos = comparison["selected_videos"]
    assert 2 <= len(videos) <= 3
    for video in videos:
        capture = cv2.VideoCapture(str(root / "eval" / video["path"]))
        try:
            assert capture.isOpened() and capture.get(cv2.CAP_PROP_FPS) == 30.
            assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == HORIZON and capture.read()[0]
            capture.set(cv2.CAP_PROP_POS_FRAMES, HORIZON - 1)
            assert capture.read()[0]
        finally:
            capture.release()
    n = sum(r["pooled"]["strict_success"]["2.0"]["n"] for r in comparison["results"].values())
    motion = comparison["strict_success_trajectory"]
    assert bool(motion) == (n > 0)
    if motion:
        with np.load(root / "eval" / motion["file"]) as data:
            assert float(data["fps"]) == 30. and np.array_equal(data["phase"], np.arange(FIRST, LAST + 1))
            assert data["qpos"].shape[0] == data["wrist_pose_world_xyzw"].shape[0] == HORIZON

    for manifest in (root / "prior_artifacts.sha256", Path("results/refactor_step0/protected_inputs.sha256"),
                     Path("results/step05_diagnostics/protected_inputs.sha256")):
        subprocess.run(["sha256sum", "--quiet", "-c", manifest], check=True)
    return {"verified_training_updates": count, "verified_checkpoints": train["periodic_checkpoint_count"],
            "verified_eval_rollouts": 192, "verified_videos": len(videos),
            "successful_trajectory_export_verified": bool(motion), "protected_artifact_hashes_verified": True}


def plot_training(root, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    updates = [r["iteration"] for r in rows]
    fig, ax = plt.subplots(4, 1, figsize=(9.0, 8.8), sharex=True, layout="constrained")
    palette = ["#176f83", "#a23c54", "#41794a", "#89722e"]
    for name, color in zip(REWARD_NAMES[:4], palette):
        ax[0].plot(updates, [r["early_start"]["component_reward_means"][name] for r in rows],
                   label=name, color=color, linewidth=.8)
    ax[0].axhline(TASK_GATE, color=palette[0], linewidth=.8, linestyle="--")
    ax[0].axhline(CONTACT_GATE, color=palette[3], linewidth=.8, linestyle="--")
    ax[0].set(ylabel="Early-start reward", ylim=(0, 1.05))
    ax[0].legend(loc="center right", ncol=2, frameon=False)
    ax[1].plot(updates, [r["early_start"]["mean_lower_hinge_peak_deg"] for r in rows],
               color=palette[0], linewidth=.8)
    ax[1].axhline(LOWER_GATE_DEG, color="#5d6873", linewidth=.8, linestyle="--")
    ax[1].set(ylabel="Mean lower-hinge\npeak (deg)")
    for index, label in enumerate(("Lower hinge", "Upper hinge")):
        ax[2].step(updates, [r["kp_next_nm_per_rad"][index] for r in rows], where="post",
                   color=palette[index], label=label)
    ax[2].set(ylabel="Curriculum Kp\n(N m/rad)")
    ax[2].legend(loc="upper right", frameon=False)
    ax[3].plot(updates, [100 * r["raw_action_saturated_fraction"] for r in rows], color=palette[1], linewidth=.8)
    ax[3].set(xlabel="PPO update", ylabel="Raw channels\nabove limit (%)", ylim=(0, None))
    for axis in ax:
        axis.spines[["top", "right"]].set_visible(False)
    fig.savefig(root / "training_curves.png", dpi=150)
    plt.close(fig)


def report():
    from mvp2_v3_eval import AUDIT_EVAL

    comparison = get(AUDIT_EVAL / "comparison.json")
    text = ["# Teacher v3 archived evaluation with physical scoring", "",
            "Strict success requires three consecutive opposing index/thumb contacts, both terminal hinges within 5°,"
            " and the listed whole-right-hand peak penetration cap.", "",
            "| Suite | Physical pinch | Both terminal hinges | Strict ≤1.5 mm | Strict ≤2.0 mm |",
            "|---|---:|---:|---:|---:|"]

    def rate(item, size):
        return f"{item['n']}/{size} ({item['rate']:.2%})"

    for suite, result in comparison["results"].items():
        pooled = result["pooled"]
        count = pooled["episodes"]
        text.append(f"| {suite} | {rate(pooled['physical_opposing_tip_pinch'], count)} | "
                    f"{rate(pooled['final_within_5deg'], count)} | {rate(pooled['strict_success']['1.5'], count)} | "
                    f"{rate(pooled['strict_success']['2.0'], count)} |")
    text += ["", "## Historical CAD comparator", "",
             "| Suite | Legacy shallow pinch | Legacy strict ≤1.5 mm | Legacy strict ≤2.0 mm |",
             "|---|---:|---:|---:|"]
    for suite, result in comparison["results"].items():
        pooled = result["pooled"]
        count = pooled["episodes"]
        old = pooled["historical_cad_strict_success"]
        text.append(f"| {suite} | {rate(pooled['shallow_pinch'], count)} | {rate(old['1.5'], count)} | "
                    f"{rate(old['2.0'], count)} |")
    if trajectory := comparison["strict_success_trajectory"]:
        text += ["", f"[Lowest-penetration qualifying E0 trajectory]({trajectory['file']}) from "
                 f"seed {trajectory['seed']}, environment {trajectory['episode_index']} at 30 Hz."]
    text += ["", "[Seed and episode results](comparison.json)", ""]
    (AUDIT_EVAL / "summary.md").write_text("\n".join(text))


if __name__ == "__main__":
    report()
