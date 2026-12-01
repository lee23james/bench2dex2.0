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
    root = OUT
    settings = get(root / "training_config.json")
    comparison = get(root / "eval" / "comparison.json")
    preflight = get(root / "preflight.json")
    rows = training_rows(root)
    audit = curriculum_audit(rows)
    validation = verify(root, comparison, settings, rows, preflight)
    plot_training(root, rows)
    train = comparison["training"]
    fixed_rate = train["rsi_fixed_start_draws"] / sum(train["rsi_frame_counts"])
    write_json(root / "summary.json", {"preflight": "preflight.json", "training_config": "training_config.json",
               "training": train, "rsi_fixed_branch_fraction": fixed_rate, "curriculum_audit": audit,
               "evaluation": comparison, "artifact_validation": validation})

    def rate(x):
        return f"{100*x['rate']:.2f}% ({x['n']}/96)"

    kp = train["curriculum_kp_nm_per_rad"]
    windows = settings["contact_windows"]
    positive = windows["contact_reward_mask"]["frames_inclusive"]
    negative = windows["contact_miss_mask"]["frames_inclusive"]
    coverage = preflight["contact_force_coverage"]
    gains = audit["decay_trace"]
    head = max(row["max_actual_tip_error_mm"] for row in preflight["boundary"]["head_from_frame_41"])
    tail = max(row["max_actual_tip_error_mm"] for row in preflight["boundary"]["tail_from_frame_41"])
    text = ["# MVP-2 v3 Wuji 特权 Teacher", "",
            f"种子 {settings['seed']}，{settings['num_envs']} 个环境，{train['iteration']} 次 PPO 更新，"
            f"墙钟 {train['measured_total_wall_clock_s']/60:.2f} 分钟，"
            f"保存 {train['periodic_checkpoint_count']} 个定期 checkpoint。"
            f"训练末下轴 / 上轴 kp 为 {kp[0]:.5f} / {kp[1]:.5f} N·m/rad。",
            f"半批重置测试的 512 个互补环境逐位不变。零残差完整回放首尾区间最大指尖误差 "
            f"{head:.2f} / {tail:.2f} mm，第 {LAST} 帧为超时。检查通过，无 NaN 或溢出。",
            f"RSI 实测固定起步分支占 {100*fixed_rate:.2f}%。"
            f"腕部旋转残差尺度为 {settings['wrist_rotation_residual_rad']:.2f} rad。"
            f"自动奖励窗口 {positive}，漏接触窗口 {negative}。"
            f"法向力汇总覆盖每环境 {coverage['right_hand_collision_geoms_per_world']} 个右手碰撞体与 "
            f"{coverage['tray_collision_geoms_per_world']} 个托盘碰撞体。"
            f"确定性零残差 / 随机探索 smoke 每步奖励均值 "
            f"{preflight['arm']['zero_mean_head']['mean']['total']:.3f} / "
            f"{preflight['arm']['initial_exploration']['mean']['total']:.3f}。", "",
            f"## 零辅助正式评估（{FIRST}–{LAST} 帧）", "",
            "| 套件 | 严格 ≤1.5 mm | 严格 ≤2.0 mm | 浅对夹 | 末端双轴合格 | 下 / 上轴末角中位数（°） |",
            "|---|---:|---:|---:|---:|---:|"]
    for suite, item in comparison["results"].items():
        score = item["pooled"]
        lower, upper = score["final_median_deg"]
        text.append(f"| {suite} | {rate(score['strict_success']['1.5'])} | {rate(score['strict_success']['2.0'])} | "
                    f"{rate(score['shallow_pinch'])} | {rate(score['final_within_5deg'])} | {lower:.2f} / {upper:.2f} |")
    text += ["", "| 套件 | 穿透峰值中位数 / p95（mm） | 指尖力 p99 / max（N） | 抓取段食指 / 拇指误差中位数（mm） |"
             " raw_action 饱和 | 至第 145 帧饱和 | 下轴峰值达 40° |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for suite, item in comparison["results"].items():
        score = item["pooled"]
        depth, force = score["right_episode_peak_depth_mm"], score["tip_force_n"]
        tips = score["grasp_tip_world_error_median_mm"]
        text.append(f"| {suite} | {depth['median']:.3f} / {depth['p95']:.3f} | "
                    f"{force['pooled_p99']:.3f} / {force['pooled_max']:.3f} | "
                    f"{tips['index_finger']:.2f} / {tips['thumb']:.2f} | "
                    f"{100*score['raw_action_saturated_fraction']:.2f}% | "
                    f"{100*score['raw_action_saturated_fraction_through_frame_145']:.2f}% | "
                    f"{rate(score['lower_hinge_peak_at_least_40_deg'])} |")
    text += ["", "| 套件 | 右手碰到托盘 | 形成相向对夹 | 接触但无相向对夹（全部回合） | 仅已接触回合 |",
             "|---|---:|---:|---:|---:|"]
    for suite, item in comparison["results"].items():
        score = item["pooled"]
        miss = score["right_hand_tray_contact_without_opposing_pinch"]
        conditional = miss["rate_among_contact_episodes"]
        text.append(f"| {suite} | {rate(score['right_hand_tray_contact'])} | {rate(score['physical_opposing_tip_pinch'])} | "
                    f"{rate(miss)} | " + (f"{100*conditional:.2f}% |" if conditional is not None else "— |"))
    last = audit["last_window_early_start"]
    means = ", ".join(f"{name}={value:.3f}" if value is not None else f"{name}=无样本"
                      for name, value in last["component_reward_means"].items())
    blocked = ", ".join(f"{name} {count} 次" for name, count in
                        sorted(last["blocked_iterations_by_metric"].items(), key=lambda row: -row[1])) or "无"
    length = last["mean_episode_length"]
    peak = last["mean_lower_hinge_peak_deg"]
    length_text = f"{length:.1f} 步" if length is not None else "无样本"
    peak_text = f"{peak:.2f}°" if peak is not None else "无样本"
    text += ["", "## 早起始课程", "",
             f"起始帧 ≤{EARLY_START_LAST} 的回合，末 50 次更新中每次平均完结 "
             f"{last['mean_finished_episodes_per_update']:.1f} 回合，平均长度 {length_text}，"
             f"下轴峰角均值 {peak_text}。分项均值 {means}。",
             f"衰减 {len(audit['decay_iterations'])} 次，末档 kp 自第 {audit['final_kp_used_from_iteration']} 次更新起生效。"
             f"末 50 次各项卡住衰减的次数为 {blocked}。"
             f"零辅助训练 {audit['zero_kp_training_updates']} 次更新，排除了 "
             f"{audit['pre_decay_episodes_excluded']} 个旧 kp 的早起始回合。", "",
             "[训练日志](training.jsonl) · [预检 JSON](preflight.json) · [评估 JSON](eval/comparison.json) · "
             "[课程和动作曲线](training_curves.png) · [模型](policy.pt)", ""]
    if gains:
        text += ["| 衰减更新 | 下 / 上轴 kp（N·m/rad） | r_task | 漏接触窗口命中率 | 下轴峰角均值 |",
                 "|---:|---:|---:|---:|---:|"]
        for move in gains:
            kp_after = move["kp_after"]
            text.append(f"| {move['iteration']} | {kp_after[0]:.4f} / {kp_after[1]:.4f} | {move['r_task']:.3f} | "
                        f"{move['miss_window_contact_rate']:.3f} | {move['mean_lower_hinge_peak_deg']:.2f}° |")
        text.append("")
    for video in comparison["selected_videos"]:
        text.append(f"- [{video['suite']} / seed {video['seed']} 穿透叠加回放](eval/{video['path']})")
    if motion := comparison["strict_success_trajectory"]:
        text.append(f"- [严格成功回合 30 Hz 轨迹](eval/{motion['file']})")
    text += ["", "说明：零辅助评估每组包含种子 83、97 各 48 回合。"
             "抓取段误差按 100–200 帧在世界系计算。"
             "接触但无相向对夹按每回合是否出现过部件级接触和是否持续三步出现相向双指接触计算。"
             + ("" if comparison["strict_success_trajectory"] else "严格成功回合为零，未导出 30 Hz 成功轨迹。"), ""]
    (root / "summary.md").write_text("\n".join(text))


if __name__ == "__main__":
    report()
