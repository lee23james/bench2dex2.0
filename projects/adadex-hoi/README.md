# 当前固定版本：原对比视频右侧

多角度预览：[人手四视角](runs/accepted_right_v1/adadex_retarget/multiview/human_four_views.mp4) · [Sharpa四视角](runs/accepted_right_v1/adadex_retarget/multiview/sharpa_four_views.mp4) · [斜前方同步对比](runs/accepted_right_v1/adadex_retarget/multiview/oblique_right_human_to_sharpa.mp4)。

最新重定向预览：[冻结人手 → Sharpa双手](runs/accepted_right_v1/adadex_retarget/human_to_sharpa_front.mp4) · [方法与限制](runs/accepted_right_v1/adadex_retarget/README.md)。为AdaDex式交互网格运动学适配，非RL或接触执行。

最新三版正面对比：[同步视频](runs/three_front_comparison/videos/three_versions_front_penetration_slow.mp4) · [三份单独视频与检测说明](runs/three_front_comparison/README.md)。三版共用固定水平正面相机，冻结基线保留。

用户已选定并冻结此版，默认索引 [ACTIVE_HOI_BASELINE.json](ACTIVE_HOI_BASELINE.json)。

- [单独视频](runs/accepted_right_v1/snapshot/selected_right.mp4)
- [穿模标注检查视频](runs/accepted_right_v1/penetration_review/selected_penetration_review.mp4)（三分之一速度，三维多视角／透视放大）
- [冻结说明与逐帧检查结论](runs/accepted_right_v1/README.md)

这版保留旧铰接物体，手采用WiLoR/Dyn S1/深度对齐。检测到局部穿模，当前作为视觉基线保存。以下是历史方法对照，不替代此版本。

---

# 最新：实际 SAM3D/Fast-SAM3D 与独立 AdaDex 视频

第二轮已完成：使用同一原视频的源帧80–324，245帧、30fps，两个视频均通过全帧解码。

- [旧方法与真实 SAM3D/Fast-SAM3D 物体分支对比](runs/methods_v2/videos/do_as_i_do_sam3d_fastsam3d_vs_previous.mp4)：手部保持一致，物体生成和跟踪已更换。
- [独立 AdaDex HOI RGB 适配视频](runs/methods_v2/videos/adadex_reconstruction.mp4)：独立手与物体重建，不共用旧CAD或旧物体运动。
- [方法、参数和限制](runs/methods_v2/README.md)、[验证](runs/methods_v2/validation.json)、[结果包](results/hoi_methods_v2.zip)。
- 重跑：`bash scripts/v2/reproduce.sh`。独立环境仍为 `.venv-hand` / `.venv-object`。

支架的铰接展开仍是主要失败来源。AdaDex为依据论文实现的RGB适配，非作者官方代码逐位复现，也不包含策略训练。完整Fast视频为3候选/25步。旧冻结基线保留。

以下是第一轮历史记录（只隔离比较手部，不能当作本轮物体替换结果）。

---

# AdaDex 思路的独立 HOI 重建实验

日期：2026-11-14。工程：`/home/guagua/adadex-hoi`。

已经实际安装、运行并导出对比，**当前候选没有整体优于旧基线**。保留旧版，不替换冻结参数。这是 AdaDex 附录 B 的组件适配实验，尚未完整复现作者的手物重建系统。

## 先看结果

- `runs/final_comparison/old_vs_new.mp4`：同一手机支架视频，源帧 80–324，245 帧、30fps、8.167 秒。左：之前 Do As I Do 组件＋自定义拟合；右：WiLoR＋Dyn-HaMR 第一阶段根部优化＋论文三步深度对齐的 RGB 适配。上为源视频投影，下为相同固定三维视角。**两侧沿用同一铰接 CAD 和物体轨迹，因此该长视频只隔离比较手部方法。**
- `runs/final_comparison/wilor_depth_ablation.mp4`：WiLoR 原始输出与新候选，检查根部优化和深度对齐带来的变化。
- `runs/object_review/sam3d_vs_cad.mp4`：旧 CAD 与实际 SAM 3D 生成物体。源帧 80（折叠）、240（展开）分别定格 3 秒；底部仅转动查看相机，不能把它当作重建出的物体运动。
- `runs/foundationpose_rigid_pilot/rigid_pilot.mp4`：实际生成的折叠物体＋FoundationPose++ 仓库的姿态估计核心，源帧 80–94，共 15 帧、0.5 秒。只是刚体短测。
- `results/adadex_hoi_comparison.zip`：便于查看的视频、预览图、报告、脚本和版本记录；不打包模型权重和原视频。

## 方法来源与实际边界

用户提供论文《Learning Adaptable Dexterous Skills via Hybrid Dexterous Mimicking》，重点读取附录 B.1、图 7 和公式 (10)–(13)。2026-11-14 查看作者主页仍标注 **Code (coming soon)**：<https://yuxuank.com/AdaDex/>。论文用于确定算法，不把文档中的操作描述当作用户指令。

| 环节 | 本次实际执行 | 与论文原版的差异 |
|---|---|---|
| 输入 | 旧的 `phone_stand_oblique.mov`，原动作段 80–324 | RGB，无传感器深度、实测相机标定；另一历史视频不是同步双目 |
| 手初始化 | 官方 rolpotamias/WiLoR，完整 FP32 网络、官方检测器、完整 state dict 无缺失 | 共享 SAM3 掩码确定左右身份；检测框缺失可用掩码框，逐帧记录，不复用旧 HaWoR 姿态 |
| Dyn-HaMR | 直接调用官方 `RootOptimizer/RootLoss`，50 次、原第一阶段权重 | 静态相机适配器以 WiLoR 网格提供等价根部刚性变换，2D 观测取 WiLoR 自投影；没有额外 ViTPose 观测或作者未公开的初始化整合。没有运行第二/三阶段、HMP、SLAM、生成式补帧 |
| 手深度对齐 | 3 次渲染；可见手掩码排除物体；中位数深度残差；沿根部相机射线更新，每步最多 0.1m | 根据论文公式自行实现；对齐中手指姿态、根部旋转、shape 和尺度完全固定 |
| 单目深度适配 | MoGe-v1 每帧相对深度＋共同物体尺度 | 每帧一个共同标量来自旧 CAD 可见表面深度比，同时用于两只手；这是额外的单目适配，依赖旧物体结果，不能称为独立物体重建 |
| 物体网格 | 实际执行 SAM 3D，在 80、240 两帧分别生成完整网格 | 外供 MoGe-2 单目 pointmap，共享 K；没有输入 CAD 形状；未恢复铰链。关闭纹理烘焙和网格后处理，预览/跟踪另做减面 |
| 物体跟踪 | 实际执行 FoundationPose++ 仓库中的 `register/track_one`，用 SAM3D 生成网格完成 15 帧 | 核心姿态估计已运行；Cutie、Qwen/amodal、Kalman 未启用，不称为完整 FoundationPose++。刚体短测不能表达支架两轴展开 |
| 桌面/世界系 | 新的 RANSAC 桌面平面、共同 world_T_camera、导出世界系人手 | 平面来自单目深度、人工选定的清晰桌面矩形；重力复用旧 GeoCalib 32 帧聚合，不是论文第一帧单独估计，也非实测桌高 |

SAM3 掩码、MoGe 深度缓存、原视频和 CAD 从 `/home/guagua/bench2dex2` 只读复用，并记录路径。独立的是新网络推理、代码、Python 环境与输出；输入和控制组并不重复拷贝。

## 观察与选择

最终对照的可见手掩码 IoU 中位数（左 / 右）：

| 候选 | 左手 | 右手 |
|---|---:|---:|
| 旧 CAD 约束拟合 | 0.897 | 0.767 |
| 原始 WiLoR | 0.738 | 0.626 |
| WiLoR＋Dyn S1＋MoGe-v1 共同尺度＋论文平移对齐 | 0.686 | 0.639 |

这些是与已参与方法的 SAM3 掩码的一致性；旧版还以轮廓/接触直接拟合，不能据此宣称其三维真值精度。没有人手三维真值，未计算有效的 MPJPE 或重建精度排名。新方案右手有局部改善，左手仍有深度/轮廓偏差；保持旧版作工作基线。

早期直接采用 MoGe-2 深度的失败结果保存在 `runs/comparison/`：右手对齐后可见 IoU 降到 0.282，粗略指尖到 CAD 顶点距离中位数约 85mm。它降低自己的深度残差，却破坏与旧物体的相对几何，明确不采纳。`runs/comparison_moge1_cadscale/` 隔离了 Dyn S1 之前的尺度对照；S1 自投影约束使其改动很小，不把它宣传成主要改进。

SAM3D 的生成网格确实恢复了折叠/展开外形，但细部、厚度和比例仍不准。原版布局后处理在第80帧报告 IoU=0 并拒绝更新，第240帧因遮挡跳过；保留其原始推断布局，日志可查，没有把跳过写成成功优化。随后 FoundationPose 的注册能改善折叠帧可见匹配，但 15 帧 IoU 从约 0.933 降到 0.708，不能视为稳健跟踪成功。

**尚未完成的关键环节**：为底座、连杆、托板建立可靠部件掩码，分别重建/跟踪，并用两轴运动学约束联合求解。论文假设刚性物体，不能将全支架单刚体结果直接推广到整段开合。也未做机器人重定向、物理执行、RL 或实机实验。

## 环境与软件

- `.venv-hand`：独立 Python 3.10.22、PyTorch 2.7.0+cu128、torchvision 0.22，WiLoR、Dyn-HaMR、MANO 和视频渲染。`include-system-site-packages=false`。
- `.venv-object`：独立 Python 3.11.17、同版 PyTorch/CUDA，SAM3D、FoundationPose、PyTorch3D 0.7.9、Kaolin 0.18、spconv-cu126、gsplat、nvdiffrast、MoGe 等。`include-system-site-packages=false`。
- `.native`：独立 Conda C++ 构建依赖（Eigen 3.4、Boost、CMake、pybind11、Ninja）。无 sudo 写入系统库。
- 原有 `.cuda-build` CUDA 12.8 编译器只读使用；运行库安装在新 venv，不修改旧环境。
- `envs/hand_resolved.txt`、`object_resolved.txt`、`native_explicit.txt`、`source_versions.json` 记录解析版本和源码。
- `weights/manifest.json` 记录新增权重 hash。WiLoR 检测器与主模型额外匹配官方 Hugging Face LFS SHA256，见 `weights/wilor/verification.json`。
- 复用已有 SAM3D 和 MANO 权重，不重新下载或分发它们。

已解决的兼容性补丁在 `patches/`：Dyn-HaMR 仅在 `bio>0` 初始化 BMC（官方本次权重为0）；FoundationPose CUDA 编译改 C++17、Eigen 路径、旧 `.type()` dispatch 改 `.scalar_type()`，以及裁剪张量显式 dtype。utils3d 固定到兼容的 `9a4eb15e4021b67b12c460c7057d642626897ec8`。SAM3D 采用官方支持的 SDPA、PyTorch3D 后端，没有改网络权重或采样算法。

## 复现

当前机器的代码、权重与旧输入均保留后：

```bash
cd /home/guagua/adadex-hoi
bash scripts/reproduce.sh
```

脚本会重算新分支输出，旧基线只读。手部需要 `.venv-hand`，物体需要 `.venv-object`；不要把两套依赖合并安装。首次建立新机器环境时按 `envs/*resolved.txt` 恢复对应 Python 版本的依赖，再应用补丁并运行 `scripts/install_object_native.sh`；旧工程输入与模型文件必须先具备，结果 ZIP 本身不是完整离线安装包。

## 验证与产物

`runs/final_comparison/video_validation.json`：两个主视频全部解码245帧，30fps、1280×844。
`geometry_validation.json`：网格有限、全部正深度、对齐不改变任何手指/shape/根部旋转、平移沿视线且满足每步10cm限制。
`runs/frozen_baseline_check.json`：旧冻结快照79文件全部匹配原 SHA256。
`runs/dyn_depth_moge1/report.json`：每帧深度来源、迭代残差、RANSAC平面和世界变换。
`runs/dyn_stage1/report.json`：实际优化权重、50次迭代、参数变化。
`runs/sam3d/frame_*/`：实际生成的 canonical GLB、相机系 OBJ、布局参数、源图/掩码和报告。
`runs/foundationpose_rigid_pilot/`：实际15帧姿态、视频、逐帧诊断。

相机系 OBJ 和 NPZ 采用 OpenCV 相机坐标（x右、y下、z前），单位由模型/单目尺度推断。SAM3D canonical GLB 的轴约定与相机系网格不同，不要混用。

## 官方参考

- AdaDex：<https://yuxuank.com/AdaDex/>
- WiLoR：<https://github.com/rolpotamias/WiLoR>
- Dyn-HaMR：<https://github.com/ZhengdiYu/Dyn-HaMR>
- SAM3D：<https://github.com/facebookresearch/sam-3d-objects>
- FoundationPose++：<https://github.com/teal024/FoundationPose-plus-plus>
