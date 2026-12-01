"""Pool paired evaluation rollouts and render the Step 0 scorecards."""

import json

import numpy as np

from eval_step0_scene import E3_NOISE, EPISODES, GOAL_DEG, HISTORY, RELEASE_MM, SEEDS
from eval_suite import SUITES, write_json
from policy_v0 import RIGHT_TIPS

THRESHOLDS_MM = (2., 1., .5)


def read_json(path):
    return json.loads(path.read_text())


def aggregate(arrays, e0, thresholds_mm=THRESHOLDS_MM):
    angles = np.rad2deg(arrays["angle_rad"])
    phase = arrays["phase"]
    pinch = (arrays["edge_hit"].all(-1) & (arrays["brace_force_n"] >= .25)
             & (angles[..., 0] > 2.) & (phase >= 106.) & (phase <= 195.)
             & (arrays["pinch_depth_mm"] <= 2.).all(-1))
    shallow = (pinch[2:] & pinch[1:-1] & pinch[:-2]).any(0)
    final_error = np.abs(angles[-1] - GOAL_DEG)
    final_open = (final_error <= 5.).all(-1)
    combined = shallow & final_open
    peak = arrays["right_peak_mm"].max(0)
    strict = {str(limit): combined & (peak <= limit) for limit in thresholds_mm}
    forces = arrays["fingertip_force_n"]
    tracking = {key: values.mean(0) for key, values in arrays.items()
                if key.endswith(("_reference", "_command"))}

    def rate(values):
        return {"n": int(values.sum()), "rate": float(values.mean())}

    summary = {
        "episodes": int(peak.size),
        "e0_loose": rate(combined) if e0 else None,
        "strict_success": {limit: rate(values) for limit, values in strict.items()},
        "shallow_pinch": rate(shallow),
        "final_within_5deg": rate(final_open),
        "final_median_deg": np.median(angles[-1], axis=0).tolist(),
        "final_abs_error_median_deg": np.median(final_error, axis=0).tolist(),
        "right_episode_peak_depth_mm": {"median": float(np.median(peak)),
                                       "p95": float(np.percentile(peak, 95))},
        "thumb_tray_control_samples_above_2mm_rate": float((arrays["pinch_depth_mm"][..., 1] > 2.).mean()),
        "tip_force_n": {
            "pooled_p99": float(np.percentile(forces, 99)), "pooled_max": float(forces.max()),
            "by_fingertip": {name: {"p99": float(np.percentile(forces[..., i], 99)),
                                  "max": float(forces[..., i].max())} for i, name in enumerate(RIGHT_TIPS)},
        },
        "tracking_mae": {key: float(values.mean()) for key, values in tracking.items()},
    }
    force_p99 = np.percentile(forces, 99, axis=(0, 2))
    force_max = forces.max(axis=(0, 2))
    episodes = [{
        "episode_index": i, "shallow_pinch": bool(shallow[i]), "final_within_5deg": bool(final_open[i]),
        "e0_loose": bool(combined[i]) if e0 else None,
        "strict_success": {limit: bool(values[i]) for limit, values in strict.items()},
        "right_episode_peak_depth_mm": float(peak[i]), "final_deg": angles[-1, i].tolist(),
        "final_abs_error_deg": final_error[i].tolist(),
        "fingertip_force_p99_n": float(force_p99[i]), "fingertip_force_max_n": float(force_max[i]),
        "tracking_mae": {key: float(values[i]) for key, values in tracking.items()},
    } for i in range(peak.size)]
    return summary, episodes


def historical_check(root, seed, current, current_summary):
    old = read_json(HISTORY / "comparison.json")[f"after{seed}"]["depth_limited_pinch"]["2.0"]
    found = {"historical_e0_loose_n": old["end_within_5_degrees_and_early_pinch"],
             "new_e0_loose_n": current_summary["e0_loose"]["n"]}
    for source, path in (("archived", HISTORY / f"after{seed}" / "rollout.npz"),
                         ("same_runtime_legacy_cli", root / f"legacy_recheck{seed}" / "rollout.npz"),
                         ("same_runtime_legacy_cli_repeat", root / f"legacy_repeat{seed}" / "rollout.npz")):
        if path.is_file():
            with np.load(path) as other:
                metrics = {
                    "action": other["action"], "angle_rad": other["angle"], "phase": other["phase"],
                    "right_peak_mm": other["penetration_mm"][:, :, 1].max(axis=(-1, -2)),
                    "fingertip_force_n": np.linalg.norm(other["right_force"], axis=-1),
                }
                recheck_arrays = {
                    "angle_rad": other["angle"], "phase": other["phase"], "edge_hit": other["edge_hit"],
                    "brace_force_n": other["brace_force"], "right_peak_mm": metrics["right_peak_mm"],
                    "pinch_depth_mm": other["penetration_mm"][:, :, 1, 2, :2],
                    "fingertip_force_n": metrics["fingertip_force_n"],
                }
                old_score, _ = aggregate(recheck_arrays, e0=True)
                found[f"{source}_e0_loose_n"] = old_score["e0_loose"]["n"]
                found[source] = {key: {
                    "max_abs_diff": float(np.abs(current[key] - ref).max()),
                    "first_step_max_abs_diff": float(np.abs(current[key][0] - ref[0]).max()),
                    "mean_abs_diff": float(np.abs(current[key] - ref).mean()),
                } for key, ref in metrics.items()}
    return found


def paired_inputs(groups):
    by_suite_seed = {}
    for (suite, _), cells in groups.items():
        for case, _ in cells:
            by_suite_seed.setdefault((suite, case["seed"]), []).append(case)
    records = []
    for (suite, seed), cells in sorted(by_suite_seed.items()):
        first = cells[0]
        matched = all(cell["jitter_seed"] == first["jitter_seed"]
                      and np.allclose(cell["right_wrist_initial_jitter_m"], first["right_wrist_initial_jitter_m"],
                                      rtol=0., atol=2e-7)
                      and cell["perturbations"] == first["perturbations"] for cell in cells)
        if not matched:
            raise RuntimeError(f"Paired scenario inputs differ in {suite}, seed {seed}")
        records.append({"suite": suite, "seed": seed, "matched": matched,
                        "policies": sorted(case["policy"] for case in cells)})
    return records


def rate_text(value):
    return "—" if value is None else f"{value['n']} ({100*value['rate']:.1f}%)"


def cells_text(metrics):
    m = metrics
    d, f, t = m["right_episode_peak_depth_mm"], m["tip_force_n"], m["tracking_mae"]
    counts = " | ".join(rate_text(m["strict_success"][str(x)]) for x in THRESHOLDS_MM)
    return (f"{m['episodes']} | {rate_text(m['e0_loose'])} | {counts} | "
            f"{m['shallow_pinch']['n']} / {m['final_within_5deg']['n']} | "
            f"{d['median']:.2f} / {d['p95']:.2f} | {f['pooled_p99']:.2f} / {f['pooled_max']:.2f} | "
            f"{t['right_finger_reference']:.2f} / {t['left_finger_reference']:.2f} | "
            f"{100*m['thumb_tray_control_samples_above_2mm_rate']:.2f}%")


def matrix_markdown(results, checks):
    header = ("回合 | E0 宽松 | 严格 ≤2 mm | 严格 ≤1 mm | 严格 ≤0.5 mm | 浅对夹 / 末端合格 | "
              "深度中位 / p95 (mm) | 指尖力 p99 / max (N) | 手指 MAE 右 / 左 (°) | 拇指 >2 mm")
    rows = [
        "# Step 0 固定底座统一评测", "",
        "每套件用种子 83、97，各 48 个配对回合。每回合从第 37 帧执行 414 个控制步至第 360 帧。",
        "严格成功要求浅对夹、末端同时达到下轴 80° ±5° / 上轴 64° ±5°、全程右手所有部位对支架五个部件的峰值穿透不超过列阈值。",
        "浅对夹在第 106–195 帧内连续三个控制采样满足双指对应边缘、双指各自托板穿透 ≤2 mm、左手支撑力 ≥0.25 N、下轴 >2°。",
        "E0 宽松成功采用相同浅对夹和末端目标。拇指托板 >2 mm 的历史控制采样占比单列。",
        "深度先取每回合最大值再跨回合求中位数和 p95。力为五个右手指尖与托板的法向合力模长，每控制步末采样，跨回合、时间及指尖汇总 p99 / 最大值。",
        "手指 MAE 按控制步、手指关节及回合平均，顺序为右手 / 左手，以参考为目标。", "",
        f"| 套件 | 策略 | {header} | 观测 | 左手脚本 / 撤手 (mm) |",
        "|---|---|" + "---:|" * 10 + "---|---|",
    ]
    for group in results:
        policy = group["policy"].replace("B0prime", "B0′")
        rows.append(f"| {group['suite']} | {policy} | {cells_text(group['pooled'])} | "
                    f"{group['observation_mode']} | 是 / {group['scripted_assistance']['goal_release_mm']:.0f} |")
    rows += ["", "## 分种子结果", "", f"| 套件 | 策略 | 种子 | {header} |",
             "|---|---|---:|" + "---:|" * 10]
    for group in results:
        policy = group["policy"].replace("B0prime", "B0′")
        for cell in group["by_seed"]:
            rows.append(f"| {group['suite']} | {policy} | {cell['seed']} | {cells_text(cell['summary'])} |")
    rows += ["", "## 双轴、关节指令与指尖力", "",
             "| 套件 | 策略 | 末端角度中位 下 / 上 (°) | 手指对指令 MAE 右 / 左 (°) | 腕平移对参考 MAE 右 / 左 (mm) | 腕旋转对参考 MAE 右 / 左 (°) | 食指 p99 / max (N) | 拇指 p99 / max (N) |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for group in results:
        m = group["pooled"]
        track, forces = m["tracking_mae"], m["tip_force_n"]["by_fingertip"]
        final = " / ".join(f"{x:.2f}" for x in m["final_median_deg"])

        def sides(group_name, target):
            return " / ".join(f"{track[f'{side}_{group_name}_{target}']:.2f}" for side in ("right", "left"))

        tip_values = " | ".join(f"{forces[tip]['p99']:.2f} / {forces[tip]['max']:.2f}"
                                for tip in ("index_finger", "thumb"))
        policy = group["policy"].replace("B0prime", "B0′")
        rows.append(f"| {group['suite']} | {policy} | {final} | {sides('finger', 'command')} | "
                    f"{sides('prismatic', 'reference')} | {sides('angular_wrist', 'reference')} | {tip_values} |")
    rows += ["", "## 随机化与观测", "",
             "- E0 用历史 CUDA 生成器 eval_seed + 1000 采样右腕初态世界系平移，每轴均匀 ±1.5 mm。",
             "- E1 在每个环境的世界轴中独立采样 XYZ 平移每轴 ±1 cm，以及绕底座原点的世界 Z 偏航 ±10°。默认双手参考固定于世界，--e1-transform-ref 使用同一刚体变换移动双手参考。",
             "- E2 每回合滑动摩擦系数缩放 0.7–1.3，作用于手和支架的几何体。双手 PD 增益按回合共享，刚度 0.75–1.5、微分阻尼 0.3–3.0，按对数均匀分布采样。同一阻尼倍率也应用于双手非零的被动关节阻尼。右手角度编码器固定偏置 ±0.01 rad。被动下铰链摩擦 0.52–0.78 N·m，上铰链维持 0.18 N·m。",
             "- E3 对下列字段加高斯噪声，同一回合的传感器包共享一次延迟抽样，按环境和控制步均匀选 0、1、2 步。参考、相位和上一动作保留当前值。Teacher 同时接收未扰动的仿真接触、几何和穿透。旧策略的几何和编码器特征由同一扰动包重建，原有接触特征沿用当前值。", ""]
    rows += [f"  - {field}，σ = {json.dumps(sigma, ensure_ascii=False)}" for field, sigma in E3_NOISE.items()]
    rows += ["", "## 历史口径核对", ""]
    for seed, found in checks.items():
        rows.append(f"- 种子 {seed} 的历史宽松成功为 {found['historical_e0_loose_n']}/48，本轮为 {found['new_e0_loose_n']}/48。")
        if direct := found.get("same_runtime_legacy_cli"):
            rows.append(f"  同环境直接运行旧入口时，整段两轴角度平均绝对差 "
                        f"{np.rad2deg(direct['angle_rad']['mean_abs_diff']):.4f}°，首步动作最大绝对差 "
                        f"{direct['action']['first_step_max_abs_diff']:.6f}，宽松成功 "
                        f"{found['same_runtime_legacy_cli_e0_loose_n']}/48。")
        if "same_runtime_legacy_cli_repeat" in found:
            rows.append(f"  再次运行旧入口得到 {found['same_runtime_legacy_cli_repeat_e0_loose_n']}/48。")
    rows += ["", "## 复跑和策略适配", "",
             "在 newton_wuji_kinematic_v1 目录执行。复跑需要本机 Isaac Lab 3.0 CUDA 环境、Wuji 资产、"
             "冻结参考及原 B0 的 grasp_train/policy.pt 和 finish_train/policy.pt。"
             "已测结果可以直接查看本目录的 Markdown 和 JSON。", "",
             "    ./eval_suite.sh matrix",
             "    ./eval_suite.sh diagnostics",
             "    ./eval_suite.sh matrix --e1-transform-ref", "",
             "后续适配器由 module:factory 加载。工厂接收 device、num_envs、num_actions、right_joint_names，"
             "返回声明 observation_mode 的 callable。输入始终包含 deploy_obs、privileged_obs、legacy_obs 三个键。"
             "deploy_student 读取 deploy_obs，privileged_teacher 同时读取 deploy_obs 和 privileged_obs，legacy 读取 legacy_obs。"
             "各自输出同一形状的 12 通道残差动作。使用 case E0 module:factory 83 等命令生成单元，再用 report 聚合。", "",
             "右手穿透按历史 PenetrationMonitor 的 120 Hz 采样。固定底座约束反力和力矩没有直接记录。"
             "JSON 保留逐回合得分、五个指尖的力统计和两种跟踪目标的误差。", ""]
    return "\n".join(rows)


def diagnosis_markdown(scan, benchmarks):
    rows = ["# Step 0 前置诊断", ""]
    if scan:
        rows += ["## A · 纯运动学参考穿透", "",
                 "采用 replay.py 的轨迹映射和固定底座资产，用 MJWarp 碰撞检测及 PenetrationMonitor "
                 "逐帧扫描第 37–360 帧，共 324 帧，零物理积分步。帧段含两端。", "",
                 "| 参考 | 峰值 (mm) | 峰值帧 | 对应部位 | >2 mm 帧数 | >2 mm 帧段 | >5 mm 帧数 | >5 mm 帧段 |",
                 "|---|---:|---:|---|---:|---|---:|---|"]
        for key, v in scan["variants"].items():
            def ranges(threshold):
                return "、".join(str(a) if a == b else f"{a}–{b}" for a, b in v[f"above_{threshold}mm_inclusive"])
            label = {"frozen_source": "原始冻结参考", "repaired_thumb": "B0 使用的拇指修正参考"}[key]
            rows.append(f"| {label} | {v['max_mm']:.2f} | {v['peak_frame']} | "
                        f"{v['peak_hand_group']} / {v['peak_stand_part']} | "
                        f"{v['frames_above_2mm']} | {ranges(2)} | {v['frames_above_5mm']} | {ranges(5)} |")
        rows += ["", "修正参考从第 159 帧开始出现 >2 mm 的连续区间，距第 37 帧 122 个参考间隔（4.07 s）。"
                 "第 159–172 帧持续穿透，后段还有零散超阈值。B1 若需要宽限，可按参考相位标记并优先检查无名指与挂钩，"
                 "因为对夹会改变控制步与参考相位的对应关系。", ""]
    if benchmarks:
        rows += ["## B · MJWarp 吞吐与接触容量", "",
                 "使用 E0/B0、种子 83，先预热 32 步，再从初态计时 414 个控制步。"
                 "每控制步含四次 120 Hz 更新与穿透监测。吞吐按设备同步计时，显存为每 250 ms 采样的本进程峰值。", "",
                 "| 环境数 | 分配 | 请求 / 实际预算 | 峰值显存 (MiB) | 控制批次/s | 环境控制步/s | 环境物理步/s | 全局接触峰值 | 宽相对数峰值 | 全局容量 | 接触溢出 |",
                 "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
        for b in benchmarks:
            rows.append(f"| {b['num_envs']} | {b['allocation_mode']} | "
                        f"{b['nconmax_requested']} / {b['nconmax_actual_per_world_budget']:.0f} | "
                        f"{b['gpu_process_mib_peak_sampled']} | {b['control_batches_per_s']:.1f} | "
                        f"{b['env_control_steps_per_s']:.0f} | {b['env_physics_steps_per_s']:.0f} | "
                        f"{b['max_active_contacts_global']} | {b['max_broadphase_pairs_global']} | "
                        f"{b['global_contact_capacity']} | {'有' if b['contact_overflow'] else '无'} |")
        rows += ["", "Newton 的默认分配受 CPU 初始化模板的接触数下限影响。exact 行在诊断进程内"
                 "跳过模板接触缓存复制，按请求容量分配，然后从第 37 帧正常求解。"
                 "全局预算由所有环境共享，计数覆盖每个 120 Hz 更新，MJWarp 溢出位覆盖内部子步。", ""]
        recommendation = recommend(benchmarks)
        if recommendation:
            rows += [f"B1 建议先用 {recommendation['num_envs']} 个环境、"
                     f"nconmax={recommendation['nconmax']}。"
                     "以无溢出的最高实测聚合吞吐选环境数，以约 25% 宽相余量和原生分配下限选接触预算。"
                     "该测速覆盖 B0 执行、穿透监测与接触计数。", ""]
    return "\n".join(rows)


def recommend(benchmarks):
    exact = [b for b in benchmarks if b["allocation_mode"] == "exact" and not b["contact_overflow"]
             and not b["mjwarp_flags"] and b["all_worlds_reached_frame_360"]]
    if not exact:
        return None
    fastest = max(exact, key=lambda b: b["env_control_steps_per_s"])
    per_world_pairs = fastest["max_broadphase_pairs_global"] / fastest["num_envs"]
    template_floor = fastest.get("cpu_template_contacts", 0)
    budget = int(np.ceil(max(per_world_pairs / .75, template_floor) / 32) * 32)
    return {"num_envs": fastest["num_envs"], "nconmax": budget}


def reference_plot(scan, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9.6, 3.8), layout="constrained")
    for key, label, color in (("frozen_source", "Original reference", "#536878"),
                              ("repaired_thumb", "Thumb-repaired reference", "#a83242")):
        samples = scan["variants"][key]["frames"]
        ax.plot([row["frame"] for row in samples], [row["right_peak_mm"] for row in samples],
                label=label, color=color, linewidth=1.3)
    for threshold in (2, 5):
        ax.axhline(threshold, color="#919191", linewidth=.8, linestyle="--")
    peak = scan["variants"]["repaired_thumb"]
    ax.annotate(f"Frame {peak['peak_frame']} · {peak['max_mm']:.2f} mm",
                (peak["peak_frame"], peak["max_mm"]), xytext=(12, -14), textcoords="offset points")
    ax.set(xlabel="Reference frame (30 Hz)", ylabel="Right hand–stand maximum penetration (mm)",
           xlim=(37, 360), ylim=(0., 11.3))
    ax.legend(loc="upper right", frameon=False)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def build_reports(root):
    groups = {}
    checks = {}
    for path in sorted(root.glob("cases/*/*/*/case.json")):
        case = read_json(path)
        with np.load(path.with_name("rollout.npz")) as raw:
            groups.setdefault((path.parents[2].name, case["policy"]), []).append((case, dict(raw)))
    paired = paired_inputs(groups)
    results = []
    for (suite, policy), cells in sorted(groups.items()):
        first = cells[0][0]
        pooled = {key: np.concatenate([arrays[key] for _, arrays in cells], axis=1) for key in cells[0][1]}
        summary, _ = aggregate(pooled, suite == "E0")
        seeds = []
        for case, arrays in cells:
            metrics, episodes = aggregate(arrays, suite == "E0")
            seeds.append({**case, "summary": metrics, "per_episode": episodes})
            if (suite, policy) == ("E0", "B0"):
                checks[str(case["seed"])] = historical_check(root, case["seed"], arrays, metrics)
        results.append({"suite": suite, "policy": policy, "observation_mode": first["observation_mode"],
                        "scripted_assistance": first["scripted_assistance"], "pooled": summary, "by_seed": seeds})
    if results:
        missing = sorted({(suite, policy, seed) for suite in SUITES for policy in RELEASE_MM for seed in SEEDS}
                         - {(suite, policy, case["seed"]) for (suite, policy), cells in groups.items()
                            for case, _ in cells})
        report = {"schema_version": 1, "baseline_grid_complete": not missing, "missing_baseline_cases": missing,
                  "paired_inputs": paired, "episodes_per_seed": EPISODES, "historical_e0": checks,
                  "score_definition": {"goal_deg": GOAL_DEG, "angle_tolerance_deg": 5.,
                                       "strict_right_episode_peak_thresholds_mm": THRESHOLDS_MM,
                                       "shallow_pinch": {"index_and_thumb_tray_max_mm_each": 2.,
                                                         "inclusive_reference_frames": [106, 195],
                                                         "left_brace_force_min_n": .25,
                                                         "lower_axis_angle_min_exclusive_deg": 2.,
                                                         "consecutive_control_steps": 3},
                                       "force_sampling_hz": 30, "penetration_sampling_hz": 120},
                  "results": results}
        write_json(root / "comparison.json", report)
        (root / "comparison.md").write_text(matrix_markdown(results, checks))
    scan_path = root / "diagnostic_a" / "scan.json"
    scan = read_json(scan_path) if scan_path.exists() else None
    benchmarks = sorted([read_json(path) for path in root.glob("diagnostic_b/*/benchmark.json")],
                        key=lambda b: (b["num_envs"], b["allocation_mode"]))
    if scan:
        reference_plot(scan, root / "diagnostic_a" / "reference_penetration.png")
    if scan or benchmarks:
        write_json(root / "diagnostics.json", {"reference_penetration": scan, "mjwarp_benchmarks": benchmarks,
                                               "b1_recommendation": recommend(benchmarks)})
        (root / "diagnostics.md").write_text(diagnosis_markdown(scan, benchmarks))
