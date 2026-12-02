"""Write the offline reference audit from verified results."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent


def read(file):
    return json.loads((OUT / file).read_text())


def frame_ranges(frames):
    values = np.asarray(frames)
    groups = np.split(values, np.flatnonzero(np.diff(values) != 1) + 1)
    return "、".join(str(int(g[0])) if len(g) == 1 else f"{g[0]}–{g[-1]}" for g in groups if len(g)) or "无"


def summarize():
    scoring, ring, table = (read(path) for path in ("eval/comparison.json", "ring_repair.json", "tabletop_audit.json"))
    with np.load(OUT / "ring_scan.npz", allow_pickle=False) as raw, np.load(OUT / "tabletop_distances.npz", allow_pickle=False) as desk:
        frames = raw["frames"]
        np.testing.assert_array_equal(frames, desk["frames"])
        # Published PenetrationMonitor axis order has tray on 2 and ring on 3.
        other = [0, 1, 2, 4, 5]
        np.testing.assert_allclose(raw["before_depth_mm"][:, 1, 2, other], raw["after_depth_mm"][:, 1, 2, other],
                                  atol=1e-5, rtol=0.)
        before, after = raw["before_hook_signed_mm"], raw["after_hook_signed_mm"]
        focus = {int(f): (before[f - 41], after[f - 41]) for f in (240, 241, 242, 243, 244, 349, 350, 351)}
        fig, axes = plt.subplots(2, 1, figsize=(10.4, 5.4), sharex=True, layout="constrained")
        axes[0].plot(frames, np.minimum(before, 6.), color="#a54b45", label="reference_v2")
        axes[0].plot(frames, np.minimum(after, 6.), color="#257480", label="Ring-only candidate")
        axes[0].axhline(.5, linestyle="--", linewidth=.8, color="#545d6a", label="+0.5 mm clearance")
        axes[0].set(ylabel="Ring–hook distance\n(mm, clipped at +6)")
        axes[0].legend(loc="lower left", ncols=3, frameon=False)
        axes[1].fill_between(frames, 0., np.maximum(-desk["signed_box_mm"].min(axis=1), 0.), color="#a54b45", alpha=.85)
        axes[1].set(xlabel="Reference frame", ylabel="Max tabletop\npenetration (mm)", xlim=(41,351))
        for axis in axes:
            axis.axvline(129, color="#545d6a", linewidth=.9, linestyle="--")
            axis.spines[["top", "right"]].set_visible(False)
        fig.savefig(OUT / "audit_curves.png", dpi=160)
        plt.close(fig)

    a, g = (table["segments"][key] for key in ("approach", "grasp_and_unfold"))
    stop = any(not x["clears_box_with_pad_gap_constraint"] for x in table["wrist_feasibility"]["frames"].values())
    assert stop
    join = table["join_126_130"]
    text = ["# Wuji 参考轨迹与桌面审计", "",
            "本轮完成旧回合物理重计分、无名指几何修复以及有限桌面复扫。",
            "桌面相交横跨进场与抓取交界，抓取段仍有保留两指接触几何时无法通过的小幅腕部变换。"
            "保留独立的 ring-only 候选，停在最终参考与训练之前。", "",
            "## 物理主评分", "",
            "| 套件 | 实测相向对夹 | 两轴末角合格 | 严格 ≤1.5 mm | 严格 ≤2.0 mm |",
            "|---|---:|---:|---:|---:|"]
    for key, suite in scoring["results"].items():
        m = suite["pooled"]
        counts = [m["physical_opposing_tip_pinch"], m["final_within_5deg"],
                  m["strict_success"]["1.5"], m["strict_success"]["2.0"]]
        text.append(f"| {key} | " + " | ".join(f"{row['n']}/{m['episodes']}（{row['rate']:.2%}）" for row in counts) + " |")
    trace = scoring["strict_success_trajectory"]
    text += ["", "新版评分使用食指和拇指对托盘法向力均 >0.25 N、力向余弦 <−0.5 连续三步，"
             "叠加两轴末角误差和整个右手峰值穿透门槛。旧 CAD 浅对夹列入历史附表。",
             f"归档 E0 最低穿透合格轨迹为 seed {trace['seed']} / env {trace['episode_index']}，"
             f"峰值 {trace['right_episode_peak_depth_mm']:.3f} mm。"
             "这是已评估模型的归档仿真轨迹，可供对照。"
             " [新评分与历史附表](eval/summary.md) · [归档 30 Hz 轨迹](eval/success_trajectory_30hz.npz)", "",
             "## 无名指—左挂钩", "",
             f"全扫 41–351 帧。原始穿透帧为 {frame_ranges(ring['frames_penetrating_before'])}，"
             f"最小有符号距离 {ring['worst_before_signed_mm']:.3f} mm（{ring['worst_before_frame']} 帧）。"
             f"修复后全程最小距离 **+{ring['worst_after_signed_mm']:.3f} mm**，穿透帧为零。"
             f"最大角改变量 {max(x['max_abs_change_deg'] for x in ring['solver_blocks']):.3f}°。",
             "四个无名指关节的速度峰值均不超过原参考对应关节的上限。"
             "全部非无名指关节逐位一致，食指与拇指—托盘及传感碰撞体距离的最大变化为 0 mm。"
             "末端修复在源参考的非活动尾帧中平滑接回，活动区间仍为 41–351 帧。",
             "", "| 核查帧 | 修复前距离（mm） | 修复后距离（mm） |", "|---:|---:|---:|"]
    for frame, (b, c) in focus.items():
        text.append(f"| {frame} | {b:+.3f} | {c:+.3f} |")
    text += ["", "[无名指候选](reference_ring_only.npz) · [修复审计](ring_repair.json) · [逐帧距离曲线](audit_curves.png)",
             "", "## 有限桌面", "",
             "使用 **900 × 750 × 60 mm** 的固定长方体，顶面在支架底座局部系 z=0。"
             "长宽和厚度为覆盖操作区域的审计配置，照片用于核对台面顶面与支架底面的关系。",
             " [桌面配置](tabletop_config.json) · [MJCF 碰撞体](tabletop_box.xml)", "",
             f"**进场 41–128 帧**。{a['colliding_frames']}/88 帧进入桌面体积。"
             "法兰、掌腕、拇指和小指均有碰撞。下面按碰撞体列出区间。",
             "", "| 碰撞体 | 进入区间 | 最深（mm） | 帧号 |", "|---|---|---:|---:|"]
    for item in a["ranges"][0]["colliders"]:
        intervals = "、".join(str(u) if u == v else f"{u}–{v}" for u,v in item["frame_ranges"])
        text.append(f"| `{item['collider'].split('/')[0]}` | {intervals} | "
                    f"{item['box_peak_overlap_mm']:.3f} | {item['deepest_frame']} |")
    text += ["", f"第 128 / 129 帧原位仍重叠 {-join['128']['min_box_signed_mm']:.3f} / "
             f"{-join['129']['min_box_signed_mm']:.3f} mm，复位与全段净空条件冲突。",
             "", f"**抓取与展开 129–351 帧**。{g['colliding_frames']}/223 帧进入桌面体积。"
             "逐帧测试固定食指与拇指指尖中心的腕部旋转。对固定手指构型，这个刚体自由度是绕两指连线旋转。"
             "测试 ±20°，要求两指传感碰撞体到托盘的距离变化 ≤0.5 mm。",
             "", "| 进入区间 | 碰撞体 | 最深（mm） | 峰值帧 | 腕部微调后仍相交的帧 | 最坏残余（mm） |",
             "|---|---|---:|---:|---|---:|"]
    for item in g["ranges"]:
        u,v = item["frames"]
        peak, twist = item["peak"], item["wrist_only_probe"]
        names = "、".join(f"`{c['collider'].split('/')[0]}`" for c in item["colliders"])
        text.append(f"| {u if u == v else f'{u}–{v}'} | {names} | {peak['box_peak_overlap_mm']:.3f} | "
                    f"{peak['deepest_frame']} | {frame_ranges(twist['unclearable_frames'])} | "
                    f"{twist['worst_remaining_overlap_with_pad_gap_constraint_mm']:.3f} |")
    text += ["", "纯抬腕会把两指接触点同步向上平移。抓取最深帧仅靠抬腕需约 29.91 mm，无法保持原接触位置。",
             "第 159–160、165、228、232 帧的旋转结果可作为后续局部改腕的起点，"
             "逐帧可行的结果仍需验证整段连续性和掌指碰撞。",
             "", "## 待选择的方案", "",
             "- 优先复核支架底面、手腕安装法兰和重建的相对高度，确认桌面零位及几何模型。",
             "- 若台面零位准确，可评估仿真垫台并重做新布置的接触与可达性检查。"
             "原抓取姿态的几何抬高下界约 29.91 mm，覆盖全程约 48.54 mm，均未计余量。",
             "- 若保持原桌面布局，可联合调整早段腕部姿态与手指构型并保持托盘接触。局部腕部小调整只覆盖部分帧。",
             "", "[逐区段与逐碰撞体桌面审计](tabletop_audit.json) · [全程有符号距离](tabletop_distances.npz)", "",
             "说明：本轮为运动学几何检查，接触复核依据同一碰撞几何与指尖位置。"
             "归档轨迹筛选与桌面净空是独立检查。保留历史产物，未生成最终 reference_v3 或运行训练。", ""]
    (OUT / "README.md").write_text("\n".join(text))


if __name__ == "__main__":
    summarize()
