# 用户固定的右侧版本与穿模检查

用户选定原 `old_vs_new.mp4` 右侧作为当前视觉基线。固定数据保存在 `snapshot/`，共79份文件，SHA256清单见 `snapshot/manifest.json`。默认版本索引为 `/home/guagua/adadex-hoi/ACTIVE_HOI_BASELINE.json`。

这版的手为WiLoR + Dyn-HaMR第一阶段 + 论文三步深度平移，物体保留旧铰接CAD与轨迹，尺度也借助旧CAD；它不是完整独立AdaDex复现。独立SAM3D/Fast-SAM3D及AdaDex RGB物体分支是历史对照，不替代用户此次选中的版本。

## 查看

- 原样单独视频：`snapshot/selected_right.mp4`，245帧、30fps、8.167秒。
- 穿模检查：`penetration_review/selected_penetration_review.mp4`，相同245帧、10fps、24.5秒，三分之一速度。
- 左上：选定结果的原视频投影；右上：固定三维正面；左下：固定侧面；右下：半透明透视放大，跟随当前最深穿入位置。
- 红色标记：手表面采样点处于闭合物体实体内部，深于1mm。橙色面片：三角形与物体相交／接触，单独出现橙色不等于深穿模。透视标记特意显示在表面之上，以便看到遮挡中的点。
- 左手最深：源帧136，检查视频约5.6秒；右手最深：源帧148，检查视频约6.8秒。静帧 `penetration_review/frame_000136.jpg`、`frame_000148.jpg`；放大图 `worst_left_closeup.png`、`worst_right_closeup.png`。

## 实测结果

直接检查冻结的245帧三维网格，未拟合或修正姿态。超过1mm的局部穿入出现在127/245帧，超过3mm出现在92/245帧（任一只手）。

| 检查 | 左手 | 右手 |
|---|---:|---:|
| 三角形与物体相交／接触帧 | 119 | 90 |
| 采样深度超过1mm的帧 | 106 | 64 |
| 采样深度超过3mm的帧 | 71 | 38 |
| 最大采样穿入深度 | 6.95mm | 7.26mm |
| 最大时的物体部件 | arm_0（连杆） | arm_5（连杆） |
| 单帧最大采样穿入面积占手表面 | 0.69% | 1.42% |

没有检测到左右手之间的三角形表面相交。左手有点低于原假设桌面最高约13.7mm，右手约3.0mm；桌面高度和标定未独立实测，不能将该数值直接称为真实桌面穿入量。

这些是**估计网格之间的几何冲突**，说明模型尚有局部穿模；不等于真实人手的测量误差或接触力。视觉基线可继续保留，不自动修正。

## 方法与边界

用python-fcl对全部35份原始视觉三角网格做BVH相交检测，包括开放的表面纹理；对其中34份闭合实体，以射线内外判定和精确最近三角形距离测深。`tray_5`为1111个开放纹理凸起，只参与三角形相交，不人为封口参与体积判断。没有使用碰撞包围盒／凸包替代视觉几何。

每手每帧采样9245点：778顶点、每条唯一边的中点、每个原始三角形细分后的4个子面重心。距离是各闭合部件内部距离的最大值，采样量是局部穿入的下界诊断；不是精确并集体积穿透深度，未计算手自碰撞、物体自碰撞或连续帧间碰撞。挂钩保持原轨迹的名义零角假设。

`penetration_review/report.json`保留逐帧记录，`geometry_diagnostics.npz`保留内部采样深度、相交面片和最深点。视频完整解码及快照未变验证见 `video_validation.json`。

## 重做检查

```bash
cd /home/guagua/adadex-hoi
source scripts/object_runtime.sh
.venv-object/bin/python scripts/audit_selected_hoi.py
.venv-object/bin/python scripts/render_selected_penetration.py
```

新加python-fcl0.7.0.11到独立物体环境，软件版本记录在 `penetration_review/environment.json`。原旧基线和本次选定快照分别保留。
