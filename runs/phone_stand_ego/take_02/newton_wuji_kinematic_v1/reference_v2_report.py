"""Summarize the measured ring repair, geometry checks and contact-mask preflight."""

import json

import numpy as np


def ranges(spans):
    return "、".join(str(a) if a == b else f"{a}–{b}" for a, b in spans) or "无"


def plot_depth(root, provenance):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with np.load(root / "kinematic_scan.npz") as data:
        frames, before, after = data["frames"], data["before_mm"], data["after_mm"]
        ring_before, ring_after = before[:, 1, 3, 3], after[:, 1, 3, 3]
        right_before, right_after = before[:, 1].max(axis=(1, 2)), after[:, 1].max(axis=(1, 2))
    fig, axes = plt.subplots(2, 1, figsize=(9.8, 5.4), sharex=True, layout="constrained")
    for ax, title, originals, repaired in zip(
        axes,
        ("Right ring finger / left hook", "Whole right hand / stand"),
        (ring_before, right_before), (ring_after, right_after),
    ):
        ax.axvspan(152, 179, color="#e7eaef", alpha=.55)
        ax.axvspan(159, 172, color="#c8d2dd", alpha=.3)
        ax.plot(frames, originals, color="#a1384b", label="Thumb-repaired parent", linewidth=1.6)
        ax.plot(frames, repaired, color="#245d78", label="reference_v2", linewidth=1.5)
        ax.set(title=title, ylabel="Penetration (mm)", xlim=(150, 181), ylim=(-.40, 12.3))
        ax.legend(loc="upper right", frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
    axes[1].axhline(.9, color="#767676", linewidth=.8, linestyle="--", label="0.9 mm target")
    axes[1].legend(loc="upper right", frameon=False)
    peak = provenance["kinematic_validation"]["scores"]["core"]["right_hand_peak"]["after"]
    axes[1].annotate(f"Frame {peak['frame']} · {peak['mm']:.2f} mm\nIndex finger / stand arm",
                     (peak["frame"], peak["mm"]), xytext=(151.3, 10.65), va="top",
                     arrowprops={"arrowstyle": "-", "color": "#646a73", "linewidth": .8})
    axes[-1].set(xlabel="Reference frame (30 Hz)", xticks=(152, 159, 164, 172, 179))
    fig.savefig(root / "penetration_comparison.png", dpi=160)
    plt.close(fig)


def pair(data, suffix=""):
    return f"{data['before']:.3f}{suffix} → {data['after']:.3f}{suffix}"


def build(root):
    p, masks, d, replay = [json.loads((root / name).read_text()) for name in (
        "provenance.json", "contact_masks.json", "d2_validation.json", "replay_fk/verification.json"
    )]
    plot_depth(root, p)
    v = p["kinematic_validation"]
    motion = v["scores"]["with_blends"]
    trial = d["trial"]
    rows = ["# reference_v2 · 局部修复和接触掩码预检", "",
            "[修复参考](reference.npz) · [来源与运动学验收](provenance.json) · "
            "[穿透曲线](penetration_comparison.png) · [运动学回放报告](replay_fk/verification.json) · "
            "[D② 复测](d2_validation.json) · [掩码 JSON](contact_masks.json)", "",
            "## 局部 IK 与运动学验收", "",
            f"改动限于第 {ranges(p['changed_frame_ranges'])} 帧的右无名指四个关节。"
            f"最大单关节角度改变量 {p['max_abs_change_deg']:.3f}°。"
            "使用第 159–172 帧的逐帧碰撞约束，以及前后各 7 帧余弦拼接。", "",
            "| 项目（152–179 帧） | 修复前 → 修复后（mm） |",
            "|---|---:|",
            f"| 右无名指–左挂钩最大穿透 | {pair(motion['right_ring_left_hook_penetration_mm'])} |",
            f"| 右无名指–左挂钩最小有符号距离 | {pair(motion['right_ring_left_hook_min_signed_mm'])} |",
            f"| 整只右手对支架最大穿透 | {pair({k: v['mm'] for k, v in motion['right_hand_peak'].items()})} |",
            f"| 双手对支架最大穿透 | {pair({k: v['mm'] for k, v in motion['both_hands_peak'].items()})} |", "",
            f"0.9 mm 右手整手判据仍超标，超标帧段为 {ranges(motion['right_hand_over_point9_frame_ranges'])}。"
            "剩余峰值位于第 159 帧的食指–支架臂。"
            f"原 replay.py 完整回放 {replay['frames']} 帧，物理积分 {replay['physics_steps']} 步，"
            f"右无名指指尖 FK 最大校验差 {replay['fingertip_comparison_mm']['right']['ring_finger']:.4f} mm。", "",
            "| 无名指关节 | 原参考全程峰值（°/s） | 修复区间峰值（°/s） |",
            "|---|---:|---:|"]
    for joint, speed in v["speed_deg_s"].items():
        rows.append(f"| {joint.removeprefix('r_ring_finger_')} | "
                    f"{speed['original_full_peak_deg_s']:.2f} | {speed['v2_repair_peak_deg_s']:.2f} |")
    rows += ["", "## D② · 强铰链 PD 零残差", "",
             f"复测下轴 / 上轴最大跟踪误差为 {trial['axis_max_error_deg'][0]:.2f}° / "
             f"{trial['axis_max_error_deg'][1]:.2f}°。表以第 100–200 帧为比较窗口。", "",
             "| 观测 | 父参考 → reference_v2 |",
             "|---|---:|"]
    for name, entry in d["checked_non_ring_groups"].items():
        hard = entry["hard_contact"]
        counts = entry["actual_contact_frames_100_200"]
        rows.append(f"| {name} 几何硬接触命中 | {hard['before']['hit']}/{hard['before']['expected']} → "
                    f"{hard['after']['hit']}/{hard['after']['expected']} |")
        if near := entry.get("near_reference_0p5mm"):
            rows.append(f"| {name} 几何近接触（≤0.5 mm）命中 | "
                        f"{near['before']['hit_frames']}/{near['before']['expected_frames']} → "
                        f"{near['after']['hit_frames']}/{near['after']['expected_frames']} |")
        rows.append(f"| {name} 仿真接触出现帧 | {counts['before']} → {counts['after']} |")
    rows += ["", f"D② 动态抓取段的无名指–左挂钩峰值为 "
             f"{pair(d['ring_hook_dynamic_peak_mm_100_200'], ' mm')}。", "",
             "## r_con · 双指接触掩码", "",
             "每个手指取该指所有原生碰撞体到托盘碰撞体的最小有符号距离。"
             "抓取为第 129–154 帧，展开为第 155–276 帧，起止帧均包含。", "",
             "| 阈值（mm） | 食指有效帧 | 食指连续帧段 | 拇指有效帧 | 拇指连续帧段 | 双指有效帧 | 双指共同抓取 / 展开 |",
             "|---:|---:|---|---:|---|---:|---:|"]
    for threshold, row in masks["thresholds"].items():
        index, thumb = row["index_finger"], row["thumb"]
        both = row["both"]
        grasp, opening = (row["phases"][name] for name in ("grasp", "opening"))
        rows.append(f"| {threshold} | {index['valid_frames']} | {ranges(index['frame_ranges'])} | "
                    f"{thumb['valid_frames']} | {ranges(thumb['frame_ranges'])} | {both['valid_frames']} | "
                    f"{grasp['both']['valid_frames']}/{grasp['phase_frames']} / "
                    f"{opening['both']['valid_frames']}/{opening['phase_frames']} |")
    best = masks["thresholds"]["8"]
    rows += ["", "8 mm 在四档中覆盖最多。其双指共同最长连续区间在抓取段为 "
             f"{ranges([best['phases']['grasp']['both']['longest_contiguous_range']])}，展开段为 "
             f"{ranges([best['phases']['opening']['both']['longest_contiguous_range']])}。"
             "四档均未连续覆盖两个完整阶段。"
             f"单纯用距离覆盖整段，抓取要达到 "
             f"{masks['distance_required_for_complete_phase_by_geometry']['grasp']['distance_mm']:.2f} mm，"
             f"展开要达到 {masks['distance_required_for_complete_phase_by_geometry']['opening']['distance_mm']:.2f} mm。",
             "",
             "说明：本轮只写入了右无名指修复及其验证产物。当前整手阈值仍受冻结的其他关节轨迹限制。"
             "掩码是纯运动学距离标签。未训练，等待 MVP-2 指令。", ""]
    (root / "summary.md").write_text("\n".join(rows))
