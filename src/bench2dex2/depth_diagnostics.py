"""Audit independent MoGe frame predictions against sourced visible hinge caps.

This is a diagnostic, not a calibration or an evaluation against 3D truth. It
never changes predicted maps and never fills missing/occluded feature positions.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stats(values):
    values = np.asarray(values, dtype=float)
    return {"n": len(values), "min": float(values.min()), "median": float(np.median(values)),
            "max": float(values.max()), "mean": float(values.mean()), "std": float(values.std()),
            "coefficient_of_variation": float(values.std() / abs(values.mean()))}


def sample(points, xy):
    x, y = np.asarray(xy, dtype=float)
    x0, y0 = int(np.floor(x)), int(np.floor(y))
    if not (0 <= x0 < points.shape[1] - 1 and 0 <= y0 < points.shape[0] - 1):
        return None
    a, b = x - x0, y - y0
    corners = points[y0:y0+2, x0:x0+2]
    if not np.isfinite(corners).all():
        return None
    return (corners[0,0]*(1-a)*(1-b) + corners[0,1]*a*(1-b) +
            corners[1,0]*(1-a)*b + corners[1,1]*a*b)


def audit(args):
    depth_root, feature_file, segmentation, design_file = map(Path, (args.depth, args.features, args.segmentation, args.design))
    features, segments = np.load(feature_file), np.load(segmentation)
    # NPZ access decompresses an entire member: load dense masks once, not once
    # per feature/sample (the stride-3 member is about 300 MB uncompressed).
    segmentation_masks, segmentation_valid = segments["masks"], segments["valid"]
    design = json.loads(design_file.read_text())
    seg_lookup = {int(frame): i for i, frame in enumerate(segments["frame_indices"])}
    class_names = segments["class_names"].tolist()
    stand_slot = class_names.index("stand")
    hand_slots = [class_names.index(name) for name in ("left_hand", "right_hand")]
    axis_distance = design["dimensions_m"]["axis_distance"]
    cap_offset_difference = (design["parameters"]["upper_hinge_width"] - design["parameters"]["lower_hinge_width"]) / 2
    known_cap_distance = float(np.hypot(axis_distance, cap_offset_difference))
    records, omitted, focals, normal_error, projection_error = [], [], [], [], []
    for file in sorted(depth_root.glob("frame_*.npz")):
        data = np.load(file)
        frame, timestamp = int(data["frame_index"]), float(data["timestamp_s"])
        points, depth, normals, valid, K = (data[name] for name in ("points_camera_m", "depth_m", "normal_camera", "mask", "intrinsics_opencv_px"))
        # Algebraic consistency only, independent of actual scale or accuracy.
        h, w = depth.shape
        yy, xx = np.mgrid[:h:8, :w:8]
        selected = points[::8, ::8]
        projected = selected @ K.T
        uv = projected[..., :2] / projected[..., 2:]
        projection_error.append(float(np.nanmax(np.linalg.norm(uv - np.stack((xx, yy), -1), axis=-1))))
        normal_error.append(float(np.nanmax(abs(np.linalg.norm(normals[valid], axis=-1) - 1))))
        assert np.array_equal(points[..., 2], depth, equal_nan=True)
        assert points.shape == (540, 960, 3) and normals.shape == points.shape
        assert np.isfinite(points[valid]).all() and (depth[valid] > 0).all()
        focals.append({"frame_index": frame, "timestamp_s": timestamp, "fx_px": float(K[0,0]), "fy_px": float(K[1,1])})
        source = features["feature_source"][frame, :2]
        xy = features["feature_xy_px"][frame, :2]
        if not ((source > 0).all() and np.isfinite(xy).all()):
            omitted.append({"frame_index": frame, "reason": "one_or_both_hinge_features_have_no_observation_source",
                            "feature_source": source.tolist()})
            continue
        samples, details = [], []
        for name, position, feature_source, fb in zip(("lower", "upper"), xy, source, features["feature_fb_error_px"][frame,:2]):
            xyz = sample(points, position)
            if xyz is None:
                break
            samples.append(xyz)
            x, y = np.rint(position).astype(int)
            patch = depth[max(y-2,0):y+3,max(x-2,0):x+3]
            patch = patch[np.isfinite(patch)]
            semantic = None
            if frame in seg_lookup:
                j = seg_lookup[frame]
                semantic = {"stand_mask_at_pixel": bool(segmentation_masks[j,stand_slot,y,x]),
                            "hand_mask_at_pixel": bool(segmentation_masks[j,hand_slots,y,x].any()),
                            "stand_mask_valid": bool(segmentation_valid[j,stand_slot])}
            details.append({"feature": name, "image_xy_px": position.tolist(),
                            "feature_source": int(feature_source), "source_name": "manual" if feature_source == 1 else "local_LK",
                            "forward_backward_error_px": float(fb),
                            "sampled_point_camera_predicted_m": xyz.tolist(),
                            "local_5x5_depth_p05_p95_predicted_m": np.percentile(patch,[5,95]).tolist(),
                            "segmentation_check": semantic})
        if len(samples) != 2:
            omitted.append({"frame_index": frame, "reason": "invalid_dense_sample_at_sourced_feature"})
            continue
        distance = float(np.linalg.norm(samples[1] - samples[0]))
        semantic_clear = all(detail["segmentation_check"] is not None and
                             detail["segmentation_check"]["stand_mask_valid"] and
                             detail["segmentation_check"]["stand_mask_at_pixel"] and
                             not detail["segmentation_check"]["hand_mask_at_pixel"] for detail in details)
        records.append({"frame_index": frame, "timestamp_s": timestamp, "features": details,
                        "both_semantic_checks_pass": semantic_clear,
                        "manual_pair": bool((source == 1).all()),
                        "cap_distance_predicted_m": distance,
                        "known_to_predicted_scale_factor": known_cap_distance / distance})
    summary = {}
    for name, select in (
        ("all_sourced_pairs", lambda row: True),
        ("sourced_and_semantic_clear", lambda row: row["both_semantic_checks_pass"]),
        ("manual_pairs", lambda row: row["manual_pair"]),
        ("folded_static_frames_0_to_140", lambda row: row["frame_index"] <= 140),
        ("released_static_frames_at_or_after_468", lambda row: row["frame_index"] >= 468),
    ):
        chosen = [row for row in records if select(row)]
        if not chosen:
            continue
        distances = np.asarray([row["cap_distance_predicted_m"] for row in chosen])
        factor = float(known_cap_distance * distances.sum() / np.sum(distances**2))
        residual = factor * distances - known_cap_distance
        positions = np.asarray([[point["sampled_point_camera_predicted_m"] for point in row["features"]] for row in chosen])
        summary[name] = {"frame_indices": [row["frame_index"] for row in chosen],
                         "cap_distance_predicted_m": stats(distances),
                         "least_squares_single_scale_factor": factor,
                         "single_scale_cap_distance_residual_rms_m": float(np.sqrt(np.mean(residual**2))),
                         "single_scale_cap_distance_residual_max_abs_m": float(abs(residual).max()),
                         "lower_cap_camera_z_predicted_m": stats(positions[:,0,2]),
                         "upper_cap_camera_z_predicted_m": stats(positions[:,1,2]),
                         "lower_cap_3d_spread_max_pairwise_m": float(np.linalg.norm(positions[:,0,None]-positions[None,:,0],axis=-1).max()),
                         "upper_cap_3d_spread_max_pairwise_m": float(np.linalg.norm(positions[:,1,None]-positions[None,:,1],axis=-1).max())}
    first = {row["frame_index"]: row for row in records}
    static_example = {}
    if 0 in first and 120 in first:
        for label, idx in (("lower", 0), ("upper", 1)):
            a, b = (np.asarray(first[frame]["features"][idx]["sampled_point_camera_predicted_m"]) for frame in (0,120))
            sa, sb = (first[frame]["known_to_predicted_scale_factor"] for frame in (0,120))
            static_example[label] = {"raw_3d_change_m": float(np.linalg.norm(b-a)),
                                     "raw_z_change_m": float(b[2]-a[2]),
                                     "per_frame_axis_scale_corrected_z_change_m": float(b[2]*sb-a[2]*sa)}
    output = {
        "status": "diagnostic_only_no_calibration_applied", "depth_maps_modified": False,
        "depth_manifest": str(depth_root/"manifest.json"),
        "source_features": str(feature_file), "source_features_sha256": sha(feature_file),
        "source_segmentation": str(segmentation), "source_segmentation_sha256": sha(segmentation),
        "design": str(design_file), "design_sha256": sha(design_file),
        "reference_axis_distance_m": axis_distance,
        "reference_cap_center_distance_m": known_cap_distance,
        "reference_note": "110mm axis distance plus known-asset near cap offsets differing 2mm; dimensions/correspondences are approximate, not surveyed 3D truth",
        "sampling": "bilinear point-map sample only when both original feature_source values >0; no inferred feature locations used",
        "source_codes": {"1": "manual visible feature annotation", "2": "local LK track with FB rejection; not an occlusion proof"},
        "semantic_check_note": "SAM2 estimated stand/hand mask at rounded source pixel; mask agreement is additional evidence, not segmentation truth. Missing semantic checks are recorded per feature.",
        "intrinsics_fx_px": stats([row["fx_px"] for row in focals]),
        "data_validation": {"frames_checked": len(focals), "maximum_opencv_reprojection_error_px": max(projection_error),
                            "maximum_normal_norm_error": max(normal_error), "depth_equals_point_z": True},
        "groups": summary, "static_frame_0_vs_120": static_example,
        "conclusion": "Individual frame visible surfaces are available, but independent focal/depth/scale predictions cannot be assumed to share one calibrated scene. A single global similarity is not established across the full clip; the released static segment is more stable. Use measured/shared camera calibration plus robust multi-frame known-asset alignment before fusion or contact claims.",
        "limitations": [f"Only {len(records)} of {len(focals)} sampled frames have both sourced hinge-cap locations; the active lower hinge is mostly hand-occluded",
                        "Cap surface points, approximate asset offsets and source pixel error bias scale diagnostics",
                        "Predicted image validity and SAM mask agreement do not certify true surface identity",
                        "Object feature positions and camera/base assumptions originate from the earlier manual-assisted prototype",
                        "No depth color range, reprojection residual or axis-distance fit measures hand-object contact precision"],
        "records": records, "omitted_frames": omitted, "intrinsics_by_frame": focals,
    }
    (depth_root/"depth_stability.json").write_text(json.dumps(output,indent=2)+"\n")
    all_group = summary["all_sourced_pairs"]
    released = summary.get("released_static_frames_at_or_after_468")
    estimate = all_group["cap_distance_predicted_m"]
    focal = output["intrinsics_fx_px"]
    text = [
        "# MoGe-2 跨帧深度与尺度审查\n",
        "这些结果来自本地公开作者权重推理，没有调用推理 API。`points_camera_m` / `depth_m` 是 MoGe-2 的学习式米制预测，未做实测尺度或相机标定。本审查不修改深度，也不把彩色深度图的显示范围当成手物接触精度。\n",
        f"本次检查 {len(focals)} 帧，其中只有 {len(records)} 帧上下轴端盖都有 `feature_source > 0` 的图像观测；其余帧不填补，不用模型投影替代。{len(summary.get('sourced_and_semantic_clear',{}).get('frame_indices',[]))} 帧还通过了对应 SAM2 stand 像素命中及无手 mask 重叠检查。LK 和 SAM 一致仍不证明可见性或对应关系绝对正确。\n",
        "参考是用户提供的 110 mm 主轴距离。由于近侧上下端盖中心的模型 Y 偏置相差 2 mm，本次比较的端盖间几何距离为 110.018 mm；端盖表面、资产尺寸和标点均有近似误差，不能解释为精确 3D 真值。\n",
        "## 量化结果\n",
        f"- 端盖间预测距离：中位 {estimate['median']*1000:.2f} mm，范围 {estimate['min']*1000:.2f}–{estimate['max']*1000:.2f} mm，变异系数 {estimate['coefficient_of_variation']*100:.2f}%。",
        f"- 用所有已观测轴距拟合单个比例因子为 {all_group['least_squares_single_scale_factor']:.4f}；缩放后轴距残差 RMS {all_group['single_scale_cap_distance_residual_rms_m']*1000:.2f} mm，最大绝对值 {all_group['single_scale_cap_distance_residual_max_abs_m']*1000:.2f} mm。这只是沿已知结构的尺度诊断，未应用该比例因子。",
        f"- 独立帧预测焦距 fx：中位 {focal['median']:.2f} px，范围 {focal['min']:.2f}–{focal['max']:.2f} px。源视频使用静态相机假设，但模型没有共享固定相机标定。",
    ]
    if released:
        z = released['lower_cap_camera_z_predicted_m']
        rd = released['cap_distance_predicted_m']
        text += [f"- 撤手后静态片段（>=15.6 s）有 {rd['n']} 个带观测的样本，轴距范围 {rd['min']*1000:.2f}–{rd['max']*1000:.2f} mm，变异系数 {rd['coefficient_of_variation']*100:.2f}%；下端盖 Z 的标准差为 {z['std']*1000:.2f} mm。这个片段相对稳定，仍不是已标定准确度。"]
    if static_example:
        ex = static_example['lower']
        text += [f"- 同为折叠静置的第 0 与 120 帧，下端盖预测 Z 改变 {ex['raw_z_change_m']*1000:.2f} mm；即便每帧分别用 110 mm 轴距缩放，下端盖 Z 仍改变 {ex['per_frame_axis_scale_corrected_z_change_m']*1000:.2f} mm。这个量不能由一个固定的全局刚性变换消除。"]
    text += [
        "\n## 对统一尺度与相机对齐的判断\n",
        "可以把单帧 dense pointmap 作为可见表面和联合优化的初值；尚不能假设整段已经处于同一个标定相机和统一世界尺度，也不能直接合并多帧表面来宣称物体三维重建完成。撤手后片段更适合做初步尺度/相机对齐，但需要独立验收。\n",
        "下一步应使用共享实测或联合估计的相机内参、已知轴距/底座几何和可靠可见对应，联合求相机/物体位姿及稳健的尺度修正；遮挡时保留未知，并以未参与拟合的对应或多视角观测验证。两点只约束一条长度，不能确定完整 6D 相机外参。\n",
        "本报告的轴距、静态漂移与代数投影检查均不是手物接触距离、力学正确性或机器人可执行性评测。详细取样来源、mask 检查及每帧数值见同目录 `depth_stability.json`。\n",
    ]
    (depth_root/"STABILITY_REVIEW.md").write_text("\n".join(text))
    # Replaces earlier 42-frame algebra check with all 43 completed outputs.
    (depth_root/"data_validation.json").write_text(json.dumps(output["data_validation"],indent=2)+"\n")
    fig, axes = plt.subplots(3,1,figsize=(11,8),sharex=True)
    axes[0].plot([row["timestamp_s"] for row in focals],[row["fx_px"] for row in focals],"o-",ms=3)
    axes[0].set_ylabel("Predicted fx (px)")
    axes[1].scatter([row["timestamp_s"] for row in records],[row["cap_distance_predicted_m"]*1000 for row in records],label="Sourced caps")
    axes[1].axhline(known_cap_distance*1000,color="red",ls="--",label="Known-asset prior ~110 mm")
    axes[1].set_ylabel("Cap distance (mm)"); axes[1].legend()
    for feature,label in ((0,"lower cap"),(1,"upper cap")):
        axes[2].scatter([row["timestamp_s"] for row in records],
                        [row["features"][feature]["sampled_point_camera_predicted_m"][2] for row in records],label=label)
    axes[2].set_ylabel("Predicted camera Z (m)"); axes[2].set_xlabel("Source time (s)"); axes[2].legend()
    fig.suptitle("MoGe-2 independent-frame diagnostics: NOT calibrated depth/contact accuracy")
    fig.tight_layout(); fig.savefig(depth_root/"depth_stability.png",dpi=160);plt.close(fig)
    print(json.dumps({"groups":summary,"static_frame_0_vs_120":static_example,"fx":output["intrinsics_fx_px"]},indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--depth",default="runs/reconstruction_components/depth")
    parser.add_argument("--features",default="runs/20261112_phone_stand_v1/object_track.npz")
    parser.add_argument("--segmentation",default="runs/reconstruction_components/segmentation/pilot15/masks.npz")
    parser.add_argument("--design",default="assets/phone_stand_v5/design.json")
    audit(parser.parse_args())


if __name__ == "__main__":
    main()
