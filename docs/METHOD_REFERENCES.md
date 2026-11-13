# 手物轨迹与物理重定向：方法参考和接入边界

核对日期：**2026-11-12，Asia/Shanghai**。本文件区分上游公开能力、本项目建议和本机运行证据。论文或仓库有代码不等于本机已经复现。实际 checkout、submodule、权重与环境缺项由 `runs/upstream_status.json` 记录。

本地依据：`BENCH2DEX2_RESEARCH_DIRECTION.md`、`BENCH2DEX2_ARCHITECTURE.md` 和 `/home/guagua/Documents/ChatGPT/bench2dex2.0/PIPELINE_IMPLEMENTATION_PLAN.md`。这些历史文档中的方案是研究计划；其中旧环境和资产缺失结论不能代替当前检查。现有目标是复用已建支架、视频感知组件与 Bench2Dex 机器人接口，先完成一条可审查的手物参考，再验证机器人接触执行。

## 1. 三个方法分别提供什么

| 方法 | 一手资料 | 可复用部分 | 需要本项目补的部分 |
| --- | --- | --- | --- |
| SPIDER: Scalable Physics-Informed Dexterous Retargeting | [论文 v3](https://arxiv.org/html/2511.09484v3)、[代码](https://github.com/facebookresearch/spider) | 将运动学示范作为任务和动作引导，通过采样 MPC 搜索物理可行轨迹；可输出 RL 参考 | 支架任务、完整双 UR5＋Schunk、接触阶段、成功判据和部署适配 |
| ManipTrans: Efficient Dexterous Bimanual Manipulation Transfer via Residual Learning | [论文](https://arxiv.org/abs/2503.21860)、[项目](https://maniptrans.github.io/)、[代码](https://github.com/ManipTrans/ManipTrans) | 手运动 imitator 与交互 residual 两阶段设计 | 视频三维前端、新对象/手型数据适配，以及新物理后端移植 |
| Do As I Do: Dexterous Manipulation Data from Everyday Human Videos | [论文](https://arxiv.org/html/2606.19333v1)、[代码](https://github.com/malik-group/do-as-i-do) | 视频分割、时序手恢复、物体跟踪、尺度和重力对齐、IK＋物理优化 | 对已知可动支架的部件/关节拟合和双 UR5＋Schunk 适配 |

SPIDER 对应的是 **arXiv:2511.09484**，不是一个原始 RGB 到物体模型的通用前端。其主方法无需为每条轨迹训练 policy；优化轨迹与闭环 RL policy 是不同产物。[SPIDER 论文](https://arxiv.org/abs/2511.09484)

## 2. SPIDER 的两个后端必须分清

### 2.1 原生 MuJoCo Warp 路线

官方流程是数据处理 → 凸分解 → 可选接触检测 → 场景生成 → IK → 采样物理优化。当前 `arcticv2` 数据处理仅保留对象刚性底部；即使输入来自 ARCTIC，也不能把这条流程当作完整铰接体操作的现成支持。[官方 README](https://github.com/facebookresearch/spider#workflow)

官方代码展示 Schunk 手，但这不说明它已覆盖本项目的完整双臂模型、安装变换或四被动轴支架。替换机器手时仍要核对关节名、腕部坐标、接触体和碰撞模型。

### 2.2 DexMachina＋Genesis 路线

**SPIDER 整体并非只支持刚体。** 论文 v3 附录 B.3 在 DexMachina/Genesis 环境评估双手操作铰接体；SPIDER 复用环境奖励，关闭对象虚拟关节课程，令对象关节保持被动，再用采样 MPC 优化双手腕和手指动作。这是支架物理修复阶段更接近的参考。[论文 B.3](https://arxiv.org/html/2511.09484v3)、[接入文档](https://github.com/facebookresearch/spider/blob/main/docs/workflows/workflow-dexmachina.md)

这套后端示例也不直接证明本地 Isaac Lab/PhysX、Newton 或本款支架可运行。若沿用本地仿真器，应借鉴其优化接口和目标，另外适配环境状态复制、reset、动作及接触读取。

## 3. Do As I Do 的安装与权重

官方完整 reconstruction 路线要求 NVIDIA GPU 显存 **至少 32 GB**；使用 `sam3`、`sam3d`、`hawor`、`tapnet` 四个环境。SAM3、SAM3D 需要 Hugging Face gated 权重访问，HaWoR 需要许可获取的 MANO 左右手模型。[重建要求](https://github.com/malik-group/do-as-i-do/blob/main/reconstruction/README.md)、[环境说明](https://github.com/malik-group/do-as-i-do/blob/main/reconstruction/env/README.md)

主要本地文件包括：

- SAM3D checkpoint 及两套 module 的配置和文件链接；官方下载脚本说明共享大权重约 12 GB，这不是所有依赖的总大小。
- HaWoR 的 `hawor.ckpt`、`infiller.pt`、`model_config.yaml`、`detector.pt`，以及 `MANO_RIGHT.pkl`、`MANO_LEFT.pkl`。
- BootsTAPIR checkpoint；MoGe、GeoCalib 和 SAM3 还涉及运行时模型加载/下载。
- DROID-SLAM 和 Metric3D 用于运动相机分支。官方 pipeline 对 HaWoR 传入 `--static_camera`；这可跳过该分支的运行，但其 Python 顶层导入及编译依赖仍需检查。

下载脚本部分命令失败后会继续，因此末尾显示 `Done` 不能证明模型齐全。必须检查文件可读、非空、不是 Git LFS 指针或错误 HTML；再做真正的 import/inference 验证。[官方权重脚本](https://github.com/malik-group/do-as-i-do/blob/main/reconstruction/setup/02_fetch_weights.sh)、[HaWoR 入口](https://github.com/malik-group/HaWoR/blob/main/demo.py)

已知资产方案可以先用 HaWoR 双手恢复并另写支架关节拟合，省去新 mesh 生成；应称为“复用 Do As I Do 组件”，不能称为完整官方 pipeline 已复现。单独存在 `weights/hand_landmarker.task` 也不能满足官方 HaWoR/MANO/SAM3D 前提。

只读核查命令（除了 JSON 报告，不修改上游或环境）：

```bash
python scripts/check_upstream.py
```

默认写 `runs/upstream_status.json`，存在明确缺项时退出码为 2。可用 `--output` 留存不同检查报告，或用可重复的 `--env-root` 增加环境搜索目录。检查器不读取令牌、凭据或模型 pickle，不联网、不安装、不导入上游代码；`present_unvalidated` 只代表文件通过最低静态检查。环境目录或解释器存在也不等于 CUDA 扩展、包或推理成功。

## 4. 第一条手物参考的建议实现

1. 从一条完整视频保留真实帧时间戳、分辨率、旋转和 hash；多次操作的视频分别处理。没有同步证据时，不把侧面与斜前方视频当同一次动作双目。
2. 复用支架已知五刚体、轴心、轴向、110 mm 主轴间距和限位；拟合底座位姿与两主轴角度，由运动链得到各部件位姿。钩轴在视频中是否变化另行记录。
3. 双手恢复保留 2D 观测、手部局部形状、相机坐标三维、有效位和置信度。统一相机、桌面、双手及支架尺度后，才能写世界坐标字段。
4. 以接触阶段表达“支撑底座、抬臂、换抓托板、调整、撤手”；视觉接触仅是估计，不是测得的力。
5. 输出同步对照动画、角度曲线、重投影误差和低置信区间。参考可靠后再接 IK、物理优化或 residual RL。

这些是本项目拟定方案。Do As I Do 论文明确采用刚体假设，不能将整个展开支架作为单个刚体跟踪；单目还存在手物距离与接触歧义。[论文限制](https://arxiv.org/html/2606.19333v1)

### 坐标和尺度的两处具体陷阱

**HaWoR fork 的字段不全处在同一坐标系。** `demo.py` 导出 `left/right_vertices` 和 `left/right_joints` 前用 `R_w2c`、`t_w2c` 转到相机坐标；`*_trans`、`*_rot` 则保存原预测变量。适配器必须按固定 commit 检查转换，不能把这些字段混拼。相机三维还需要明确的 `T_world_camera` 才能进入桌面/机器人世界系。[源码](https://github.com/malik-group/HaWoR/blob/main/demo.py)

**MediaPipe world landmarks 以每只手的几何中心为原点。** 即使单位为米，也不包含两手与物体共享的全局平移。归一化 landmarks 的 z 又以手腕为原点；两类输出都不能直接当机器人世界轨迹。若用它做轻量起点，需要相机投影拟合和尺度/深度约束，并如实标为估计。[Google 官方坐标定义](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker?tab=Python)

推荐分别命名 `hand_local`、`hand_camera`、`hand_world`，另存标定、单位、时间戳、估计来源、缺失与人工修正标志。手掌中心的局部运动不能代替手腕的空间移动。

## 5. 机器人与最终示范的边界

ManipTrans 新数据接口要求对象轨迹、腕位置/旋转、MANO joints 和对象 URDF 等字段；官方代码按 60 FPS 设计，需显式重采样并保留源时间。新手型还要配置 keypoint mapping、接触 body 和腕部相对变换。其官方环境是旧 IsaacGym 路线，不能把安装方式直接当成本项目 Isaac Lab/Newton 兼容方案。[数据和手型扩展](https://github.com/ManipTrans/ManipTrans#-extending-to-new-hand-object-datasets-)

机器人参考应优先保留手相对目标部件的关系、接触顺序和物体关节目标；允许 Schunk 根据形态改变抓点与时序。完整双臂还需可达性、关节速度和碰撞约束。Do As I Do 自身也把完整双 UR3e 的 IK/部署列为独立阶段。[官方部署](https://github.com/malik-group/do-as-i-do/blob/main/deployment/README.md)

仿真只向机器人发控制命令，让支架保持被动并由接触驱动。参考、优化目标和执行实际轨迹分别存储；逐帧写物体状态只可用于参考回放。若训练中使用虚拟吸附或辅助力，最终动作重执行验证须去掉辅助。稳定撤手、底座滑移、目标角度保持和扰动下成功应由独立判据检查。

“三维参考完成”“仿真动作重执行通过”“闭环 teacher 完成”和“实机验证通过”是四个不同进度。数据引擎只将满足相应验证条件的轨迹标成成功示范。
