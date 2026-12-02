"""Verify v4 checkpoints, the physical scorecard and the selected open-loop package."""

import json
import subprocess

import cv2
import numpy as np
import torch

from eval_suite import write_json
from mvp2_report import get, training_rows
from mvp2_v2_env import FIRST, HORIZON, LAST
from mvp2_v3_report import curriculum_audit, plot_training
from mvp2_v4_env import FIXTURE, FIXTURE_NAMES, OUT, W_PEN
from replay import sha256


def video_check(path):
    cap = cv2.VideoCapture(str(path))
    try:
        assert cap.get(cv2.CAP_PROP_FRAME_COUNT) == HORIZON and cap.get(cv2.CAP_PROP_FPS) == 30.
        assert cap.read()[0]
        cap.set(cv2.CAP_PROP_POS_FRAMES, HORIZON-1)
        assert cap.read()[0]
    finally:
        cap.release()


def check(rows, settings, preflight, comparison, exported):
    train = comparison["training"]
    n = train["iteration"]
    assert 1 <= n <= 2000 and train["measured_total_wall_clock_s"] <= 10800
    assert train["periodic_checkpoint_count"] == n // 50
    assert settings["num_envs"] == preflight["num_envs"] == 1024
    assert settings["nconmax"] == preflight["nconmax"] and preflight["passed"]
    assert settings["reward_weights"]["penetration"] == W_PEN
    assert [r["iteration"] for r in rows] == list(range(1,n+1))
    assert all(r["finite_reward"] and not r["physics"]["overflow"] for r in rows)
    assert all((OUT/"checkpoints"/f"iteration_{k:04d}.pt").exists() for k in range(50,n+1,50))
    last = torch.load(OUT/"policy.pt",map_location="cpu",weights_only=True)
    assert last["iteration"] == n and last["obs_schema"]["version"] == 4
    assert all(v["count"].item() == n*1024*32 for v in last["obs_normalizer"].values())
    assert comparison["checkpoint_sha256"] == sha256(OUT/"policy.pt")
    assert comparison["fixture_config_sha256"] == sha256(FIXTURE)
    assert comparison["evaluation_kp_nm_per_rad"] == comparison["evaluation_kv_nm_s_per_rad"] == [0.,0.]
    assert comparison["frames_inclusive"] == [FIRST,LAST]
    for seed in (83,97):
        cases = [get(OUT/"eval"/suite/str(seed)/"case.json") for suite in ("E0","E2")]
        assert cases[0]["initial_wrist_jitter_m"] == cases[1]["initial_wrist_jitter_m"]
        for case in cases:
            assert case["native_hinge_actuators_verified_zero"] and not case["physics"]["overflow"]
            assert case["episodes"] == 48 and case["control_steps"] == HORIZON
            assert all("right_fixture_clearance_mm" in row for row in case["per_episode"])
    for entry in comparison["selected_videos"]:
        video_check(OUT/entry["path"])
    if exported["selected"]:
        root = OUT/"openloop_export"
        assert exported["selected"]["strict_success"]["2.0"]
        for file, frames in (("trajectory_30hz.npz",311),("trajectory_half_speed_30hz.npz",621)):
            with np.load(root/file,allow_pickle=False) as data:
                assert len(data["t_s"]) == frames and float(data["fps"]) == 30.
                assert data["right_finger_pos_target_rad"].shape == (frames,20)
        video_check(root/"top1_replay.mp4")
    assert bool(exported["selected"]) == bool(comparison["qualified_episodes_le_2mm"])
    for manifest in (OUT/"protected_history.sha256",OUT.parent/"refactor_step0/protected_inputs.sha256",
                     OUT.parent/"step05_diagnostics/protected_inputs.sha256"):
        subprocess.run(["sha256sum","--quiet","-c",manifest],check=True)
    return {"training_updates": n, "eval_rollouts":192, "training_contacts_overflow_free":True,
            "videos_verified": len(comparison["selected_videos"])+int(bool(exported["selected"])),
            "historical_hashes_verified":True,"openloop_package_verified":bool(exported["selected"])}


def summarize():
    settings = get(OUT/"training_config.json")
    preflight = get(OUT/"preflight.json")
    comparison = get(OUT/"eval/comparison.json")
    exported = get(OUT/"openloop_export/openloop_safety_audit.json")
    rows = training_rows(OUT)
    verify = check(rows,settings,preflight,comparison,exported)
    curriculum = curriculum_audit(rows)
    train = comparison["training"]
    plot_training(OUT,rows)
    physics = {
        key: max(x["physics"][key] for x in rows)
        for key in ("peak_active_contacts","peak_broadphase_pairs","global_contact_capacity")
    }
    effective_capacity, remainder = divmod(physics["global_contact_capacity"], settings["num_envs"])
    assert remainder == 0
    physics.update(configured_nconmax=settings["nconmax"], effective_contact_capacity_per_env=effective_capacity)
    write_json(OUT/"summary.json", {"training":train,"curriculum":curriculum,"evaluation":comparison,
                                   "openloop":exported,"training_peak_physics":physics,"verification":verify})
    initial = preflight["reference_clearance"]["fixtures"]
    text = [
        "# Wuji MVP-2 v4",
        "",
        f"种子 {settings['seed']}，1024 环境，{train['iteration']} 次 PPO 更新，"
        f"耗时 {train['measured_total_wall_clock_s']/60:.2f} 分钟，保存 {train['periodic_checkpoint_count']} 个定期 checkpoint。",
        f"60 mm 垫台使用 100 × 60 mm 足迹。900 × 750 × 60 mm 有限桌面顶面位于支架系 −60 mm。"
        f"参考全程右手净空为垫台 {initial['pedestal']['min_clearance_mm']:.3f} mm、桌面 {initial['tabletop']['min_clearance_mm']:.3f} mm。",
        f"配置 nconmax={settings['nconmax']}，MJWarp 实际每环境分配 {effective_capacity} 个接触槽。"
        f"预检通过，训练宽相峰值 {physics['peak_broadphase_pairs']}，"
        f"激活接触峰值 {physics['peak_active_contacts']}，全局容量 {physics['global_contact_capacity']}。"
        f"穿透权重 {settings['reward_weights']['penetration']:.2f}。",
        "",
        "## 纯物理主评分",
        "",
        "评估两轴 kp、kv 均为 0。每套件 96 回合，seed 83 与 97 各 48 回合。"
        "严格成功要求实测相向双指连续三步、末端双轴误差均 ≤5°，以及全右手峰值穿透符合门槛。",
        "",
        "| 套件 | 严格 ≤1.5 mm | 严格 ≤2.0 mm | 实测相向对夹 | 末端双轴合格 | 峰值穿透 p50 / p95（mm） | 指尖力 p99 / max（N） |",
        "|---|---:|---:|---:|---:|---:|---:|"
    ]

    def rate(value):
        return f"{value['n']}/96（{value['rate']:.2%}）"

    for name, case in comparison["results"].items():
        m = case["pooled"]
        d, f = m["right_episode_peak_depth_mm"],m["tip_force_n"]
        text.append(f"| {name} | {rate(m['strict_success']['1.5'])} | {rate(m['strict_success']['2.0'])} | "
                    f"{rate(m['physical_opposing_tip_pinch'])} | {rate(m['final_within_5deg'])} | {d['median']:.3f} / "
                    f"{d['p95']:.3f} | {f['pooled_p99']:.3f} / {f['pooled_max']:.3f} |")
    text += ["", "| 套件 | 右手垫台最小净空（mm） | 相交回合 | 右手桌面最小净空（mm） | 相交回合 |",
             "|---|---:|---:|---:|---:|"]
    for name, case in comparison["results"].items():
        p,t = (case["pooled"]["fixture_clearance_mm"][x] for x in FIXTURE_NAMES)
        text.append(f"| {name} | {p['min']:+.3f} | {p['episodes_with_overlap']}/96 | {t['min']:+.3f} | "
                    f"{t['episodes_with_overlap']}/96 |")
    text += ["", "## 课程", "",
             f"共衰减 {len(curriculum['decay_iterations'])} 次，衰减更新序号为 "
             f"{'、'.join(map(str,curriculum['decay_iterations'])) or '无'}。"]
    zero = curriculum["kp_zeroed_after_iteration"]
    text += [f"第 {zero} 次更新后归零，随后完成 {curriculum['zero_kp_training_updates']} 次零辅助更新。"
             if zero is not None else f"末期两轴 kp 为 {train['curriculum_kp_nm_per_rad']} N·m/rad。",
             "", "[课程曲线](training_curves.png) · [预检](preflight.json) · [全轨迹参考扫描](reference_clearance.json)",
             "", "## 开环包", ""]
    if choice := exported["selected"]:
        text.append(f"{choice['suite']} / seed {choice['seed']} / env {choice['episode_index']}，"
                    f"峰值穿透 {choice['right_episode_peak_depth_mm']:.3f} mm，按物理严格候选穿透排序第 {exported['physical_rank']}。")
        if exported["offline_fixture_and_joint_checks_passed"]:
            text.append("原速与半速的测量和指令角限位、速度及全部右手碰撞体净空检查均通过。")
        else:
            text.append("体检仍有失败项，轨迹保留供离线检查。")
        text += ["", "[原速](openloop_export/trajectory_30hz.npz) · "
                 "[半速](openloop_export/trajectory_half_speed_30hz.npz) · "
                 "[安全审计](openloop_export/openloop_safety_audit.json) · [Top-1 回放](openloop_export/top1_replay.mp4)"]
    else:
        text.append("两套件均无 2.0 mm 物理严格成功回合。")
    for video in comparison["selected_videos"]:
        text.append(f"- [{video['suite']} 代表性回放]({video['path']})")
    text += ["", "## 历史 CAD 口径附表", "", "| 套件 | 浅对夹 | 旧严格 ≤1.5 mm | 旧严格 ≤2.0 mm |",
             "|---|---:|---:|---:|"]
    for name, case in comparison["results"].items():
        m = case["pooled"]
        old = m["historical_cad_strict_success"]
        text.append(f"| {name} | {rate(m['shallow_pinch'])} | {rate(old['1.5'])} | {rate(old['2.0'])} |")
    text += ["", "说明：净空为原生有限长方体的仿真检查。真机可执行性仍需以实际机械臂 IK、标定和固件限位为准。", ""]
    (OUT/"summary.md").write_text("\n".join(text))


if __name__ == "__main__":
    summarize()
