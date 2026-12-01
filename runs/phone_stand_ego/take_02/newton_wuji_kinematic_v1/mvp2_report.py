"""Build the MVP-2 assessment from the immutable main training and evaluation logs."""

import json
from pathlib import Path

import numpy as np


def get(path):
    return json.loads(path.read_text())


def training_rows(root):
    return [json.loads(line) for line in (root / "training.jsonl").read_text().splitlines() if line.strip()]


def checkpoint_audit(rows):
    end = rows[-min(len(rows), 50):]
    start = rows[:min(len(rows), 50)]
    specs = {
        "early_count": lambda r: r["early_terminated"],
        "timeout_count": lambda r: r["time_outs"],
        "finished_episode_length": lambda r: r["finished_episode_mean_length"],
        "negative_reward_step_fraction": lambda r: r["negative_reward_step_fraction"],
        "total_reward": lambda r: r["mean"]["total"],
        "penetration_penalty": lambda r: r["mean"]["penetration_penalty"],
    }

    def summarize(group):
        values = {}
        for name, fn in specs.items():
            valid = [fn(r) for r in group if fn(r) is not None]
            values[name] = float(np.mean(valid)) if valid else None
        early = sum(x["early_terminated"] for x in group)
        reasons = group[0]["termination_reasons_count"].keys()
        values["termination_reason_fraction"] = {
            reason: sum(x["termination_reasons_count"][reason] for x in group) / max(1, early)
            for reason in reasons
        }
        values["iterations"] = [group[0]["iteration"], group[-1]["iteration"]]
        return values

    decays = [x["iteration"] for x in rows if x["kp_used_nm_per_rad"] != x["kp_next_nm_per_rad"]]
    gate = {}
    for key in rows[0]["completed_episode_reward_means"]:
        values = [x["completed_episode_reward_means"][key] for x in end
                  if x["completed_episode_reward_means"][key] is not None]
        gate[key] = {"mean_last_window": float(np.mean(values)) if values else None,
                     "last_iteration": rows[-1]["completed_episode_reward_means"][key],
                     "last_window_above_gate_count": sum(x >= .6 for x in values)}
    zeroed_at = next((r["iteration"] for r in rows if r["kp_next_nm_per_rad"] == [0., 0.]), None)
    return {"first_window": summarize(start), "last_window": summarize(end),
            "kp_decay_iterations": decays, "kp_zeroed_after_iteration": zeroed_at,
            "last_window_curriculum_gate": gate}


def inadequate(evaluation):
    return not all(s["pooled"]["strict_success"]["1.5"]["n"] > 0 for s in evaluation["results"].values())


def grasp_tracking(root):
    from replay import TIPS

    with np.load(root.parent / "reference_v2" / "reference.npz") as ref:
        frames = ref["frame_indices"]
        grasp = (100 <= frames) & (frames <= 200)
        fingertips = [TIPS.index(name) for name in ("index_finger", "thumb")]
        reference = ref["fingertip_pos_world_m"][grasp, 1][:, fingertips]
    results = {}
    for suite in ("E0", "E2"):
        measurements = []
        for seed in (83, 97):
            with np.load(root / "eval" / suite / str(seed) / "rollout.npz") as run:
                assert (run["phase"] == frames[:, None]).all()
                measurements.append(run["fingertip_pos_world_m"][grasp, :, 1][:, :, fingertips])
        errors = 1000. * np.linalg.norm(np.concatenate(measurements, axis=1) - reference[:, None], axis=-1)
        results[suite] = {name: {"median_mm": float(np.median(err)), "p95_mm": float(np.quantile(err, .95))}
                          for name, err in zip(("index_finger", "thumb"), errors.transpose(2, 0, 1))}
    return {"frame_range_inclusive": [100, 200], "coordinate_system": "fixed stand world", "suites": results}


def plot_training(root, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    iterations = [r["iteration"] for r in rows]
    fig, axes = plt.subplots(3, 1, figsize=(9.5, 7.0), sharex=True, layout="constrained")
    colors = ("#1d6f83", "#457d49", "#937434", "#a23c54")
    for key, color in zip(("r_task", "r_imi", "r_bc", "r_con"), colors):
        values = [r["completed_episode_reward_means"][key] for r in rows]
        axes[0].plot(iterations, [np.nan if x is None else x for x in values], linewidth=1.,
                     label=key, color=color)
    axes[0].axhline(.6, linestyle="--", color="#59636a", linewidth=.7, label="Decay gate")
    axes[0].set(ylim=(0., 1.05), ylabel="Completed-episode\nreward means")
    axes[0].legend(loc="center right", frameon=False, ncol=2)
    for i, name in enumerate(("Lower hinge", "Upper hinge")):
        axes[1].plot(iterations, [r["kp_next_nm_per_rad"][i] for r in rows],
                     label=name, color=colors[i], linewidth=1.25)
    axes[1].set(ylabel="Curriculum Kp\n(N m/rad)")
    axes[1].legend(loc="upper right", frameon=False)
    axes[2].plot(iterations, [100. * r["negative_reward_step_fraction"] for r in rows],
                 linewidth=.9, color=colors[3])
    axes[2].set(xlabel="PPO update", ylabel="Negative reward\nsamples (%)", ylim=(0., None))
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(root / "training_curves.png", dpi=150)
    plt.close(fig)


def verify(root, evaluation, settings, rows):
    import cv2
    import torch
    from replay import sha256

    train = evaluation["training"]
    expected = train["iteration"]
    assert 1 <= expected <= settings["iteration_limit"]
    assert train["measured_total_wall_clock_s"] <= settings["wall_clock_limit_s"]
    assert [r["iteration"] for r in rows] == list(range(1, expected + 1))
    assert all(not r["physics"]["overflow"] and r["finite_reward"] for r in rows)
    assert all((root / "checkpoints" / f"iteration_{it:04d}.pt").exists() for it in range(50, expected + 1, 50))
    data = torch.load(root / "policy.pt", map_location="cpu", weights_only=True)
    assert data["iteration"] == expected and data["obs_mode"] == "privileged_teacher"
    assert set(data["obs_normalizer"]) == {"actor", "critic"}
    assert all(v["count"].item() == settings["steps_per_env"] * settings["num_envs"] * expected
               for v in data["obs_normalizer"].values())
    assert evaluation["evaluation_kp_nm_per_rad"] == evaluation["evaluation_kv_nm_s_per_rad"] == [0., 0.]
    assert set(evaluation["results"]) == {"E0", "E2"}
    assert all(c["pooled"]["episodes"] == 96 and set(c["by_seed"]) == {"83", "97"}
               for c in evaluation["results"].values())
    weights_hash = sha256(root / "policy.pt")
    for seed in ("83", "97"):
        nominal, perturbed = (get(root / "eval" / suite / seed / "case.json") for suite in ("E0", "E2"))
        assert nominal["initial_wrist_jitter_m"] == perturbed["initial_wrist_jitter_m"]
        for case in (nominal, perturbed):
            assert case["native_hinge_actuators_verified_zero"] and not case["physics"]["overflow"]
            assert case["training_checkpoint"]["iteration"] == expected and case["checkpoint_sha256"] == weights_hash
    for entry in evaluation["selected_videos"]:
        cap = cv2.VideoCapture(str(root / "eval" / entry["path"]))
        try:
            assert cap.isOpened() and cap.get(cv2.CAP_PROP_FPS) == 30.
            assert cap.get(cv2.CAP_PROP_FRAME_COUNT) == 324
            assert cap.read()[0]
            cap.set(cv2.CAP_PROP_POS_FRAMES, 323)
            assert cap.read()[0]
        finally:
            cap.release()
    assert 2 <= len(evaluation["selected_videos"]) <= 3
    success = sum(c["pooled"]["strict_success"]["2.0"]["n"] for c in evaluation["results"].values())
    out = evaluation["strict_success_trajectory"]
    assert bool(out) == (success > 0)
    if out:
        with np.load(root / "eval" / out["file"]) as trajectory:
            assert trajectory["qpos"].shape[0] == trajectory["wrist_pose_world_xyzw"].shape[0] == 324
            assert float(trajectory["fps"]) == 30.
    return {"complete_training_and_checkpoints": True, "verified_training_updates": expected,
            "verified_eval_rollouts": 192, "verified_videos": len(evaluation["selected_videos"]),
            "successful_trajectory_export_verified": out is not None}


def report(root):
    from eval_suite import write_json

    settings = get(root / "training_config.json")
    preflight = get(root / "preflight.json")
    raw = get(root / "eval" / "comparison.json")
    train = raw["training"]
    rows = training_rows(root)
    audit = checkpoint_audit(rows)
    validation = verify(root, raw, settings, rows)
    plot_training(root, rows)
    weak = inadequate(raw)
    half_path = root / "half_weight_diagnostic" / "eval" / "comparison.json"
    half = get(half_path) if half_path.exists() else None
    equal_path = root / "same_budget_main_diagnostic" / "eval" / "E0" / "83" / "case.json"
    matched_case = get(equal_path) if equal_path.exists() else None
    matched = matched_case["policy_metrics"] if matched_case else None
    if half and matched_case:
        half_case = get(half_path.parent / "E0" / "83" / "case.json")
        assert half_case["initial_wrist_jitter_m"] == matched_case["initial_wrist_jitter_m"]
        for case in (half_case, matched_case):
            assert case["training_checkpoint"]["iteration"] == half["training"]["iteration"]
            assert case["native_hinge_actuators_verified_zero"] and not case["physics"]["overflow"]
    d = {"training": train, "training_config": "training_config.json", "preflight": preflight,
         "training_audit": audit, "evaluation": raw, "artifact_validation": validation,
         "weak_result_troubleshooting_triggered": weak}
    if weak:
        d["grasp_tracking_against_reference"] = grasp_tracking(root)
    if half:
        d["half_weight_control"] = half
    if matched:
        d["same_budget_original_weight_control"] = matched
    write_json(root / "summary.json", d)

    lines = ["# MVP-2 Wuji 特权 Teacher", "",
             "单策略、固定底座、原左手 hold-brace。右手使用 12 维协同残差和 0.3 EMA。", "",
             f"训练种子 {settings['seed']}，{settings['num_envs']} 环境，"
             f"{train['iteration']} 次 PPO 更新，墙钟 {train['measured_total_wall_clock_s'] / 60.:.2f} 分钟。"
             f"训练末课程 kp 为 {train['curriculum_kp_nm_per_rad'][0]:.5f} / "
             f"{train['curriculum_kp_nm_per_rad'][1]:.5f} N·m/rad。评估 kp、kv 均为 0。",
             f"半批独立重置核查 {preflight['half_reset']['unchanged_worlds']} 个未重置环境，"
             "观测隔离、零残差头和无溢出检查通过。", "",
             "## 零辅助正式评估", "",
             "| 套件 | 回合 | 严格 1.5 mm | 严格 2.0 mm | E0 宽松 | 每回合峰值穿透中位 / p95（mm） | 指尖力 p99 / max（N） | 末端双轴合格 | 相向双指接触 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for suite, result in raw["results"].items():
        m = result["pooled"]
        size = m["episodes"]
        strict = [m["strict_success"][limit]["n"] for limit in ("1.5", "2.0")]
        loose = f"{m['e0_loose']['n']}/{size}" if m["e0_loose"] else "—"
        depth = m["right_episode_peak_depth_mm"]
        force = m["tip_force_n"]
        lines.append(f"| {suite} | {size} | {strict[0]}/{size}（{100.*strict[0]/size:.2f}%） | "
                     f"{strict[1]}/{size}（{100.*strict[1]/size:.2f}%） | {loose} | "
                     f"{depth['median']:.3f} / {depth['p95']:.3f} | "
                     f"{force['pooled_p99']:.3f} / {force['pooled_max']:.3f} | "
                     f"{m['final_within_5deg']['n']}/{size} | {m['physical_opposing_tip_pinch']['n']}/{size} |")
    lines += ["", "分母为全回合数。严格成功沿用 Step 0 浅对夹与末端双轴条件，增加 1.5 mm 档。"
              "相向双指接触由仿真接触力单独统计。", "",
              "[评估 JSON](eval/comparison.json) · [逐迭代训练日志](training.jsonl) · "
              "[开训前检查](preflight.json) · [观测 schema](obs_schema.json) · "
              "[训练曲线](training_curves.png)", ""]
    for movie in raw["selected_videos"]:
        lines.append(f"- [{movie['suite']} / seed {movie['seed']} / world {movie['episode_index']} 穿透叠加回放]"
                     f"(eval/{movie['path']})。")
    if motion := raw.get("strict_success_trajectory"):
        lines.append(f"- [零辅助严格成功回合 30 Hz 轨迹](eval/{motion['file']})。")
    if weak:
        start, end = audit["first_window"], audit["last_window"]
        gate = audit["last_window_curriculum_gate"]
        lines += ["", "## 固定顺序排查", "",
                  f"1. 负奖励与提前终止。首段与末段的总奖励均值为 {start['total_reward']:.4f} / {end['total_reward']:.4f}，"
                  f"负值步占比为 {100*start['negative_reward_step_fraction']:.2f}% / "
                  f"{100*end['negative_reward_step_fraction']:.2f}%。"
                  f"末段每迭代早终止 {end['early_count']:.1f} 个、超时 {end['timeout_count']:.1f} 个，"
                  f"其中 {100*end['termination_reason_fraction']['fingertip_error']:.2f}% 的早停涉及指尖偏差。"]
        if half:
            reduced = half["results"]["E0"]["pooled"]
            ref = matched or raw["results"]["E0"]["by_seed"]["83"]
            lines.append(f"2. 权重减半对照。相同 seed 的 E0 seed 83，原权重 / 减半权重的相向双指接触 "
                         f"{ref['physical_opposing_tip_pinch']['n']}/{ref['episodes']} / "
                         f"{reduced['physical_opposing_tip_pinch']['n']}/{reduced['episodes']}，"
                         f"浅对夹 {ref['shallow_pinch']['n']} / {reduced['shallow_pinch']['n']}，"
                         f"严格 2.0 mm {ref['strict_success']['2.0']['n']} / {reduced['strict_success']['2.0']['n']}。"
                         f"减半支线共 {half['training']['iteration']} 次更新。")
        else:
            lines.append("2. 权重减半对照的结果尚未齐备。")
        formatted = ", ".join(f"{key}={vals['mean_last_window']:.3f}" if vals["mean_last_window"] is not None
                              else f"{key}=无有效回合" for key, vals in gate.items())
        blockers = [key for key, val in gate.items() if not val["last_window_above_gate_count"]]
        zeroed = audit["kp_zeroed_after_iteration"]
        gate_status = f"在第 {zeroed} 次更新后归零" if zeroed is not None else "到预算结束仍有辅助"
        lines += [f"3. 课程共衰减 {len(audit['kp_decay_iterations'])} 次，{gate_status}。"
                  f"末段完结回合分项均值为 {formatted}。"
                  f"末段连续低于 0.6 的项为 {'、'.join(blockers) or '无'}。"]
        nominal_counts = raw["results"]["E0"]["pooled"]["right_episode_peak_collision_counts"]
        worst_groups = sorted(nominal_counts.items(), key=lambda entry: -entry[1])[:3]
        contacts = "、".join(f"{label} {count} 回合" for label, count in worst_groups)
        if contacts:
            lines.append(f"   E0 每回合峰值最常出现在 {contacts}。")
        zero_pinches = half is not None and half["results"]["E0"]["pooled"]["shallow_pinch"]["n"] == 0
        tracking = d["grasp_tracking_against_reference"]["suites"]["E0"]
        lines += ["4. SPIDER 建议。E0 抓取段（100–200 帧）食指、拇指相对参考的世界系位置误差中位数为 "
                  f"{tracking['index_finger']['median_mm']:.1f} / {tracking['thumb']['median_mm']:.1f} mm。"
                  + ("减半对照的浅对夹仍为零，下一轮优先做抓取段物理化验证。"
                     if zero_pinches else "先复核对夹保持和双轴驱动，再决定抓取段物理化。")]
    notes = ["说明：严格口径使用旧边缘带作离线评分，训练奖励与右手控制仅使用指定输入。"]
    if not raw.get("strict_success_trajectory"):
        notes.append("正式评估没有严格成功回合，因而没有可导出的成功轨迹。")
    notes.append("训练与评估结果均为本次固定底座仿真实测。")
    lines += ["", " ".join(notes), ""]
    (root / "summary.md").write_text("\n".join(lines))


if __name__ == "__main__":
    import argparse
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    report(cli.parse_args().output)
