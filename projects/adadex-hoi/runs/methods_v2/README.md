# SAM3D/Fast-SAM3D 替换对照与独立 AdaDex 重建

日期：2026-11-14。工程根目录：`/home/guagua/adadex-hoi`。本报告对应第二轮，区别于第一轮共用旧 CAD 运动的手部对比。

## 两份用户请求的交付视频

1. `videos/do_as_i_do_sam3d_fastsam3d_vs_previous.mp4`：左侧旧 CAD＋两轴拟合，右侧**实际 SAM3D 生成＋Fast-SAM3D 姿态推理＋官方手锚尺度对齐**。双方保持同一旧手部结果，只替换物体分支。源帧80–324，共245帧、30fps、8.167秒。上排原视频投影，下排同一固定三维视角。
2. `videos/adadex_reconstruction.mp4`：**单独的 AdaDex HOI 重建路线**，包含原视频、新重建投影和两个固定三维视角。新手和新物体均来自各自方法，没有沿用旧 CAD 几何、旧两轴角或旧物体运动。

两个视频均已通过全部245帧解码，时间戳严格递增；旋转、手部固定参数、世界变换与79份旧快照hash检查均通过。验证结果见 `validation.json`。结果包为 `/home/guagua/adadex-hoi/results/hoi_methods_v2.zip`。

## 本轮结果

全片实际运行并导出完成。与SAM3可见物体掩码的IoU中位数：旧CAD分支 0.724，SAM3D/Fast-SAM3D 0.566，独立AdaDex RGB适配 0.230。它们仅是图像观测一致性，不是独立三维精度。两条新物体分支都未在整段展开动作中超过旧铰接拟合，因此保留旧冻结工作基线；新输出作为真实方法比较。

Fast-SAM3D实测244次预测平均 10.59 秒/帧；首帧SAM3D初始化另计。245帧官方尺度锚定全部执行，0帧跳过。详细逐帧记录保留在原始结果中。

## 本次实际运行了什么

### Do As I Do：替换物体分支

- 原视频及已实际计算的 SAM3 可见掩码保留作为共同输入。
- 用官方 SAM3D 生成源帧80的支架网格，使用实际 MoGe-v1 pointmap。生成得到382900面、191436顶点，未输入旧 CAD 形状。
- 用固定版本 `malik-group/Fast-SAM3D`（`823d4784dbf73a9a58ca8b2384dee1eaf8fc1c6b`）的 `track_object.py` 真实推理源帧81–324；参考帧80为真实 SAM3D 初始布局。
- 实际执行官方逐对、逐帧重新采点的 BootsTAPIR 速度估计；动作段244对全部有有效估计。没有把旧 CAD 关节角用作速度或位姿先验。
- 完整动作段采用**3个姿态候选、25步扩散、聚类选择、SS缓存、torch.compile、链式 diffusion pose、姿态后处理、固定初始尺度，关闭 shape ICP**。这不是官方驱动25候选的完全相同配置。另有源帧80–82的25候选试跑供核查，不把它冒充全片配置。
- SS体素化和1000次 decoder inversion 使用完整生成网格。为了控制渲染成本，评分和后处理使用6万面减面副本；这是明确的几何近似。参考帧与完整网格轮廓IoU为0.990305。
- 直接执行官方相机坐标转换及 `optimize_translation_scale.py`，以保留不变的旧左手为尺度锚。只借用了**手部**参考，没有使用旧物体轨迹或两轴机构来补全新运动。

这是一条“替换生成和跟踪组件”的实验，不把旧手部自定义拟合改称官方原生输出，也不称整个 Do As I Do 系统已逐项原样复现。

### AdaDex：独立的重建路线

- 官方 WiLoR 推理的独立输出，经实际 Dyn-HaMR `RootOptimizer/RootLoss` 第一阶段优化。静态相机适配器使用 WiLoR 自身投影的二维点，未运行额外 ViTPose 或作者未公开的集成。
- 按论文附录B的3次渲染—中位数深度残差—沿根部射线更新，单步上限10cm。此过程中指关节姿态、根部旋转、shape及尺度不变。
- 本轮采用 MoGe-2 单目深度，**没有第一轮的 CAD 尺度校准**。
- 物体来自实际生成的首帧 SAM3D 网格，深度与手分支采用同一单目几何来源。
- 完成245帧实际 FoundationPose++ 核心姿态推理：首次10轮注册，后续5轮精修；启用其原始 `KalmanFilter6D`，用 SAM3 视频掩码给出二维框观测。Cutie 被已有 SAM3 观测替代；没有运行 Qwen 或额外 amodal 模型。
- 在动作段第一帧80实际运行 GeoCalib；以该帧清晰桌面矩形的单目深度做 RANSAC 平面，并将同一个 `world_T_camera` 同时应用于新手和新物体。导出 `adadex/scene_world.npz`，而非只变换其中一方。

这是**依据论文重建步骤实现的 RGB 适配版**，不等于作者官方代码复现。查看作者主页时其代码仍为 “Code (coming soon)”。旧视频没有真实RGB-D及实测内参；另一历史视频不是同步双目。此处只复现手物重建步骤，没有把它称作整篇AdaDex的RL策略训练或机器人执行。

## 为什么保留展开时的失败

手机支架有两轴铰接运动，而这次直接运行的两条物体方法都把整个支架视为一个固定形状刚体。生成网格后只能改变整体位置和朝向，不能自动打开网格中的铰链。视频会显示这一限制，包括展开、遮挡、松手后的漂移；没有用旧 CAD 轨迹、逐帧换模型或人工动画掩盖失败。

恢复两轴运动需要另外建立底座／连杆／托板的部件掩码、分别重建和跟踪，再做运动学联合约束。这属于下一种铰接适配方法，不能暗中混进本次原设定对照。

## 相机和实现兼容性

- Fast-SAM3D提供pointmap的路径存在相机API兼容问题：对已转换的点再次估计内参，结合当前MoGe的focal/shift返回约定，会得到近零、负焦距并使轮廓评分恒为0。适配器显式使用实际MoGe推理时保存的正焦距内参，点云及网络条件不变。
- Fast-SAM3D布局保存对初帧 `[1,3,3]` 内参增加 `.squeeze()`，不修改网络输出。
- 轮廓评分由朴素光栅化改为分桶光栅化；参考帧二值轮廓逐像素相同。容量设为512000面／桶，容纳完整生成网格，不使用溢出截断作为加速。
- 新物体和旧物体的投影各使用其实际估计相机内参；手部投影保持原来的相机。三维查看视角固定。不能声称两条物体分支已经使用独立实测的同一标定。
- 坐标转换已验证：直接PyTorch3D变换与官方camera-frame转换的顶点最大差小于 `2e-8`。
- 每个真实Fast预测单独保存，并以参考网格、初始布局、速度观测、源码和CLI配置的hash绑定缓存。输入改变时拒绝静默复用。
- 用PyAV读取原视频以兼容本机ffmpeg9移除`-vsync`后的mediapy读取问题；BootsTAPIR模型及其逐对估计算法未替换。

## 验证与可解释范围

`validation.json`记录完整帧数、时间戳、输出hash、旋转正交性、手部固定参数、世界变换一致性，以及旧冻结快照79文件校验。

逐帧SAM3掩码IoU仅表示图像观测一致性。这些掩码参与了推理或后处理，不能当作独立三维精度，也没有人手／物体真值可计算有效的MPJPE排名。算法低IoU、漂移和铰接失败都保留在最终视频。

## 复现和环境

在现有原视频、模型与独立环境保留后：

```bash
cd /home/guagua/adadex-hoi
bash scripts/v2/reproduce.sh
```

主环境仍为 `.venv-hand`（WiLoR、Dyn S1、人手）与 `.venv-object`（SAM3D、Fast-SAM3D、FoundationPose、渲染）。物体环境新增gradio5.49及BootsTAPIR所需的chex0.1.90、JAX0.4.35、einshape、dm-tree；NumPy固定为1.26.4，避免依赖解析破坏原GPU/渲染环境。源码补丁和最终依赖清单保存在本轮 `environment/`，不改变旧冻结结果。

复现驱动包含重新执行WiLoR、Dyn S1及两条SAM3D物体初始化；实际交付使用已完成的真实推理缓存，并记录来源hash。完整模型、受限MANO文件和原视频不放进结果ZIP。

## 官方来源

- AdaDex论文和项目：<https://yuxuank.com/AdaDex/>
- Do As I Do重建：<https://github.com/malik-group/do-as-i-do/tree/main/reconstruction>
- Fast-SAM3D fork：<https://github.com/malik-group/Fast-SAM3D>
- SAM3D：<https://github.com/facebookresearch/sam-3d-objects>
- WiLoR：<https://github.com/rolpotamias/WiLoR>
- Dyn-HaMR：<https://github.com/ZhengdiYu/Dyn-HaMR>
- FoundationPose++：<https://github.com/teal024/FoundationPose-plus-plus>
