# 人手—支架HOI重建复核

用户要求先退回HOI，查看重建后再进行retarget。机器人实验保留对照，当前不推进。

- `hoi_review.mp4`：四格视频，原片、相机投影叠加、固定正向三维、固定侧向三维。
- `source_vs_overlay.mp4`：只看原视频与网格投影，适合检查姿态和轮廓对应。
- `hoi_3d_views.mp4`：只看人手及支架的两个固定三维视角。
- `frame_000122.jpg`、`frame_000150.jpg`、`frame_000300.jpg`及`keyframes.jpg`：检查手掌朝向、开合阶段和末端抓持。

全部覆盖源帧80–324，245帧，原始30fps，没有减速。输入为只读冻结快照中的hands.npz、object_track.npz、source.mov和CAD。79文件已校验未改。此轮重新做三角面渲染，没有重新运行HaWoR或优化人手参数；没有机器人IK、MPC或接触动力学。

先检查：左手掌形/轮廓与深度、右拇指食指在托板两侧的位置、遮挡指位及手物接触。旧稠密表面采样穿透较低，不代表这些问题已准确恢复。钩角仍为名义零、底座静止仍是原重建假设。

复现：在/home/guagua/bench2dex2运行

```bash
.venv/bin/python scripts/render_hand_object_meshes.py --scene-config runs/hoi_reconstruction_review/scene.json --label 'Frozen human HOI | original 30fps | inferred hidden fingers'
.venv/bin/python scripts/export_hoi_review.py
```

输入hash与语义见review_manifest.json；三份视频都完整解码245帧，见validation.json。渲染进程退出码记录为143，已有视频及报告经过独立完整性检查，交付依据是解码及输入校验。原始受限人手模型和网格导出仅保留本地。
