"""Render the Step 0.5 engineering summary from the three measured JSON files."""

import json


def ranges(pairs):
    return "、".join(str(a) if a == b else f"{a}–{b}" for a, b in pairs) or "无"


def pair(values, precision=2):
    return " / ".join(f"{x:.{precision}f}" for x in values)


def reference_plot(passive, guided, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (depth_ax, contact_ax) = plt.subplots(2, 1, figsize=(10, 5.4), sharex=True,
                                             gridspec_kw={"height_ratios": [3, 2]}, layout="constrained")
    for name, source, key, color in (
        ("Passive · right hand", passive, "right_depth_mm", "#555c64"),
        ("Passive · left hand", passive, "left_depth_mm", "#9f865e"),
        ("Hinge PD · right hand", guided, "right_peak_mm", "#93384a"),
        ("Hinge PD · right hand, known hook pair removed", guided, "filtered_right_peak_mm", "#356d81"),
    ):
        depth_ax.plot([row["frame"] for row in source["frames"]], [row[key] for row in source["frames"]],
                      label=name, color=color, linewidth=1.1)
    for threshold in (2., 5.):
        depth_ax.axhline(threshold, color="#7c7f84", linestyle="--", linewidth=.7)
    depth_ax.set(ylabel="Peak penetration (mm)", xlim=(37, 360))
    depth_ax.set_ylim(bottom=-.20, top=max(6., depth_ax.get_ylim()[1] + .6))
    depth_ax.legend(frameon=False, ncol=2, loc="upper right", fontsize=8)
    depth_ax.axvspan(159, 172, color="#8c8593", alpha=.12)
    for i, finger in enumerate(("thumb", "index_finger")):
        for j, (field, marker, label, color) in enumerate((
            ("reference_tray_contacts", "|", "Frozen FK contact", "#3e5979"),
            ("near_reference_tray_contacts", ".", "Frozen FK within 0.5 mm", "#97876d"),
            ("actual_tray_contacts", "x", "Hinge PD contact", "#94394b"),
        )):
            hits = [row["frame"] for row in guided["frames"] if finger in row[field]]
            contact_ax.scatter(hits, [i + .23 * (j - 1)] * len(hits), marker=marker, s=10, c=color,
                               label=label if i == 0 else None)
    contact_ax.axvspan(100, 200, color="#8c8593", alpha=.10)
    contact_ax.set(yticks=[0, 1], yticklabels=["Thumb", "Index"], ylim=(-.65, 1.65),
                   xlabel="Reference frame (30 Hz)", xlim=(37, 360))
    contact_ax.legend(frameon=False, ncol=3, loc="upper right", fontsize=8)
    fig.savefig(output, dpi=155)
    plt.close(fig)


def build_report(root):
    c, d, e = [json.loads((root / name).read_text()) for name in
               ("solver_floor.json", "reference_feasibility.json", "reward_sign.json")]
    passive, guided = d["passive_zero_residual"], d["hinge_pd_zero_residual"]
    reference_plot(passive, guided, root / "reference_feasibility.png")
    rows = ["# Step 0.5 · Wuji 固定底座诊断", "",
            "[C 求解器静压](solver_floor.json) · [D 参考可执行性](reference_feasibility.json) · "
            "[E 旧奖励分布](reward_sign.json) · [参考曲线](reference_feasibility.png)", "",
            "## C · MJWarp 静压穿透下限", "",
            "保留 Wuji 指尖与托盘原碰撞网格。托盘固定，指尖只沿托盘法线移动。滑块有效质量取实际 Wuji "
            "模型在第 137 帧指尖接触点的法向有效质量。每档加载后稳态采样 1 秒，共 240 点。",
            "表格为中位数 / 最大值，单位 mm。实际解出的轴向接触反力用于验收加载，JSON 保留反力、"
            "最大滑速、接触法向和生效的接触时间常数。", "",
            "| 目标法向力（N） | stiff 食指 | stiff 拇指 | 默认食指 | 默认拇指 |",
            "|---:|---:|---:|---:|---:|"]
    by_case = {(x["profile"], x["digit"], x["target_normal_n"]): x for x in c["cases"]}
    for force in (1, 2, 5, 10):
        values = [by_case[profile, digit, force]["depth_mm"] for profile in ("stiff", "default")
                  for digit in ("index_finger", "thumb")]
        rows.append(f"| {force} | " + " | ".join(pair((v["median"], v["max"]), 3) for v in values) + " |")
    threshold = c["recommended_threshold"]
    rows += ["", f"**分叉建议**　stiff 10 N 两指的较大稳态中位数为 "
             f"{threshold['10n_floor_worst_digit_median_mm']:.3f} mm。加 1 mm，再向上取到 0.5 mm 刻度，"
             f"推荐严格阈值 **{threshold['recommended_strict_mm']:.1f} mm**。"
             "以 stiff 配置继续评估，现有 Step 0 表仍可作历史对照。", "",
             "## D · 零残差参考可执行性", "",
             "| 条件 | 对夹 / 跟踪 | 下轴 / 上轴（°） | 抓取段右手穿透 |",
             "|---|---|---:|---|"]
    hit = guided["grasp_index_thumb_group_frame_hits"]
    rows.append(f"| ① 被动铰链 | {'形成对夹' if passive['pinch_formed'] else '未形成对夹'} | "
                f"最大值 {pair(passive['axis_max_deg'], 4)} | "
                f"全程右手峰值 {passive['right_peak_mm']:.3f} mm（第 {passive['right_peak_frame']} 帧） |")
    rows.append(f"| ② 铰链 PD | 食指与拇指命中 {hit['hit']}/{hit['expected']} | "
                f"最大跟踪误差 {pair(guided['axis_max_error_deg'])} | "
                f"排除已知挂钩对后峰值 {guided['grasp_filtered_right_peak_mm']:.3f} mm，"
                f">5 mm 共 {guided['grasp_right_depth_over_5mm_frames']} 帧 |")
    gains = guided["gains_tried"][guided["selected_gain_index"]]
    index = guided["grasp_contact_by_right_hand_group"]["index_finger"]
    thumb = guided["grasp_contact_by_right_hand_group"]["thumb"]
    near = guided["near_reference_sensitivity"]["by_digit"]
    best = max(guided["gains_tried"], key=lambda g: g["exact_digit_frame_hits"]["hit"])
    best_hit = best["exact_digit_frame_hits"]
    rows += ["", f"① 指定命令从第 37 帧跑到第 360 帧。第 "
             f"{ranges(passive['grasp_window_no_pinch_frames_inclusive'])} 帧未形成对夹。"
             f"左手峰值 {passive['left_peak_mm']:.3f} mm，掉夹事件 {len(passive['first_lost_pinch_frames'])} 次。",
             f"② 选用下轴 / 上轴 kp = {pair(gains['kp_nm_per_rad'], 0)} N·m/rad，"
             f"kv = {pair(gains['kv_nm_s_per_rad'], 4)} N·m·s/rad。"
             "临界阻尼按三个参考姿态的关节对角惯量中位数计算，并扣除既有被动黏性阻尼。",
             f"100–200 帧里，原位几何接触食指命中 {index['hit_frames']}/{index['expected_frames']}，"
             f"漏接 {ranges(index['missed_frame_ranges'])}。拇指原位硬接触参考帧数为 {thumb['expected_frames']}。"
             f"把参考距离放宽到 0.5 mm 后，食指命中 {near['index_finger']['hit_frames']}/{near['index_finger']['expected_frames']}，"
             f"拇指命中 {near['thumb']['hit_frames']}/{near['thumb']['expected_frames']}，"
             f"拇指漏接 {ranges(near['thumb']['missed_frame_ranges'])}。"
             f"增益扫描中，硬接触最佳一组也仅 {best_hit['hit']}/{best_hit['expected']}。",
             "",
             "**分叉建议**　优先修复 reference_v2 的抓取几何和双指接触时序。排除 159–172 帧的无名指–左挂钩后，"
             "主要问题仍是接触落空。优先核对食指漏接区间和拇指 169–173 帧的近接触区间。", "",
             "## E · B0 旧奖励每步分布", "",
             "E0、种子 83、48 回合、每回合 414 步。总分由现有 policy_v0.py 实际返回，"
             f"分项复加最大误差 {e['reconstruction_max_abs_error']:.2g}。", "",
             "| 阶段 | 样本 | 均值 | 中位数 | 最小值 | 负值步占比 | 风险触发 | 最小 b |",
             "|---|---:|---:|---:|---:|---:|---|---:|"]
    for stage, data in e["stages"].items():
        t = data["statistics"]["total"]
        rows.append(f"| {stage} | {data['samples']:,} | {t['mean']:.5f} | {t['median']:.5f} | "
                    f"{t['minimum']:.5f} | {100*t['negative_fraction']:.2f}% | "
                    f"{'是' if t['risk_trigger'] else '否'} | "
                    f"{t['minimum_alive_bias_for_nonnegative_mean']:.5f} |")
    old = e["stages"]["approach"]["statistics"]["continuation_total"]
    rows += ["", f"同一轨迹重加旧续训的 0.007 拇指穿透项后，approach 负值步占比仍为 "
             f"{100*old['negative_fraction']:.2f}%，均值 {old['mean']:.5f}，四阶段最小共同生存偏置仍为 "
             f"{e['minimum_constant_bias_all_stage_means']['continuation_total']:.5f}。", "",
             "**分叉建议**　approach 触发负值步占比检查。按均值非负要求取 b = 0。B1a 增加提前终止时，"
             "把 approach 的提前终止与继续存活回报单列核对。", "",
             "## 复跑", "",
             "在 newton_wuji_kinematic_v1 目录依次执行以下命令。", "",
             "    ./step05.sh solver",
             "    ./step05.sh reference",
             "    ./step05.sh reward",
             "    ./step05.sh report", "",
             "说明：C 是隔离法向的固定托盘夹具测量。D 的接触命中是冻结碰撞网格与当前仿真的配对结果。"
             "E 是 B0 轨迹测得的风险信号。旧训练入口、参考轨迹、冻结文件和 Step 0 产物保持原样，"
             "本轮未启动训练。进入 reference_v2 前等待确认。", ""]
    (root / "summary.md").write_text("\n".join(rows))
