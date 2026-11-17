2026-11-13 左手掌面方向修正：发现后处理优化会扭转原网络稳定朝向，新增根部旋转信任范围和实际掩码拟合。[本次结果及官方流程差异](runs/palm_orientation_repair/README.md)。**本项目复用 Do As I Do 组件，尚未完整复现官方流程；SAM3 权重已于2026-11-13通过ModelScope的facebook/sam3仓库补齐并校验；当前已渲染结果仍使用SAM2，尚未切换推理。**

# Bench2Dex2：已知支架资产的视频手物参考原型

2026-11-12 更新：已跑通 **HaWoR 官方权重与权重内自带的 MANO 模型参数**，生成原视频 150–450 的 301 帧双手表面，并与已有支架真实 STL 网格组合。新增 SAM2.1 分割、MoGe-2 深度（各200帧）、共享相机拟合、手部姿态/时间/接触/碰撞约束优化。全部在本机运行，没有调用外部推理 API。

当前已能查看有完整手掌、手指和支架几何的模型效果。**这是有剩余误差的单目估计，不是完整 Do As I Do 复现，也未通过真实接触或物理执行验收。**

## 直接查看

- `runs/reconstruction_components/mano_final/hand_object_meshes.mp4`：最新301帧原视频、网格投影、两个三维视角。
- `runs/reconstruction_components/mano_final/viewer.html`：离线交互网格，旋转、缩放、切换关键时刻。
- `runs/reconstruction_components/mano_final/frame_000330.glb`：可导入建模软件的手物场景。
- `runs/reconstruction_components/mano_final_data/hand_meshes_camera.npz`：连续网格与MANO姿态参数。
- `docs/MESH_RECONSTRUCTION.md`：组件来源、实测结果、限制与复现命令。
- `docs/HAWOR_ENVIRONMENT.md`：官方权重、MANO buffers、隔离环境和许可来源。

## 早期骨架原型（保留用于对照）

- `runs/20261112_phone_stand_v1/comparison.mp4`：原视频/二维拟合与三维参考同步对照。
- `runs/20261112_phone_stand_v1/viewer.html`：离线浏览器打开，拖动旋转、滚轮缩放、时间轴播放。线框是现有资产各部件包围盒，非物理仿真。
- `runs/20261112_phone_stand_v1/hoi_reference.npz`：逐帧参考包。
- 同目录 `hoi_reference.json`、`object_track.json`：来源哈希、指标、坐标约定及限制。
- `docs/QUALITY_REVIEW.md`：独立质量审查与拒绝进入 retargeting 的原因。
- `docs/METHOD_REFERENCES.md`：Do As I Do、ManipTrans、SPIDER 的适用部分及官方来源。

## 早期骨架原型的方法

1. 将两个历史视频复制到 `data/raw/`，记录 SHA256；它们不被视为同步双目。当前只运行侧面视频。
2. MediaPipe Tasks 输出双手二维与手中心局部三维关键点，保留原始 PTS；没有运行 HaWoR。15 帧重复左右分类在装配阶段全部排除，缺检保持 NaN。
3. 支架使用已有 v5 资产：22 个原图人工关键帧、局部 LK 双向检查、透视相机与两主轴运动学拟合。591 帧中278帧双轴受图像点支持，313帧含插值/姿态先验。两托钩角未知，保存 NaN。
4. 手局部三维通过 SQPnP/LM 对齐到估计相机，再转换到支架坐标系。手尺度来自模型先验，焦距假设为1200px；底座固定与静态相机均属假设，不能测量底座滑移。
5. 导出与渲染，并以独立二维点和三维手物深度检查质量。拟合误差小并不能证明接触成立。

操作区间4.5–14.3秒的双手PnP有效率约87.5%，这里“有效”仅代表通过投影拟合/身份冲突检查。右手调托板段仍有明显深度间隔，因此 `accepted_for_retargeting=false`、`robot_executable=false`、`physics_validated=false`。

## 与开源方法的关系

`third_party/do-as-i-do` 保存官方源码，固定 commit `824591b808c342b20079c3b4198a8c2bdf88c74e`；已初始化其固定版本 HaWoR 和 TAPIR 子模块。HaWoR 核心网络已实际推理；SAM2.1 替代其 SAM3 前端，MoGe-2 使用官方公开模型。完整官方管线的 SLAM、TAPIR、infiller 等未运行。旧 `runs/upstream_status.json` 是下载前快照，最新手模型状态见 `runs/hawor_components_status.json` 和 `docs/HAWOR_ENVIRONMENT.md`。

本轮借鉴其多视觉线索联合重建结构，并增加已有铰接资产约束。ManipTrans 和 SPIDER 仅用于设计后续接口/方法选择，没有运行其RL或MPC。SPIDER 的铰接体实验属于 DexMachina/Genesis 接入路线，不应与其原生 MJWarp 的刚体处理混淆。

## 环境和复现

本次使用项目独立 `.venv`，继承本机原 `bench2dex` Python 3.11 科学计算包并局部安装固定依赖，没有修改原环境。新机器可用独立 Python 3.11 venv 安装 `requirements-hoi.txt`；这一全新环境安装未单独复测。

模型路径为 `weights/hand_landmarker.task`，官方来源和 SHA256 保存在 `outputs/phone_stand_side/hands.json`。原视频路径和哈希见 `data/raw/manifest.json`，资产副本见 `assets/phone_stand_v5/`。

在 `/home/guagua/bench2dex2` 下执行，输出必须选择空目录：

```bash
.venv/bin/python scripts/run_phone_stand.py --output runs/new_trial
```

复用已跑的双手检测（会检查源视频哈希）：

```bash
.venv/bin/python scripts/run_phone_stand.py \
  --output runs/new_trial \
  --reuse-hands outputs/phone_stand_side/hands.npz
```

检查上游依赖（退出码2表示缺项）：

```bash
.venv/bin/python scripts/check_upstream.py
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v
```

## 本地时序身份与接触尺度诊断

重跑候选手检测并关联身份：

```bash
PYTHONPATH=src .venv/bin/python -m bench2dex2.retrack_hands \
  --video data/raw/phone_stand_side.qt \
  --model weights/hand_landmarker.task \
  --output outputs/phone_stand_side/hands_temporal.npz
```

新参考和候选手尺度诊断已保存在 `runs/20261112_temporal_identity/`。诊断阶段来自人工假设，结果不能当作真实接触测量或正式重建。详见 [建模进展](/home/guagua/bench2dex2/docs/MODELING_PROGRESS.md)。

## 接入官方 HaWoR

自行取得许可要求的 MANO 权重并完成官方环境后，运行固定版本的 HaWoR 生成 `all_hand_meshes.npz`。本项目提供适配器，读取其相机系 `left_joints/right_joints` 和有效标记；不混用不同坐标系的 `*_trans/rot`。

```bash
.venv/bin/python src/bench2dex2/import_hawor.py \
  --source /path/to/all_hand_meshes.npz \
  --timestamps outputs/phone_stand_side/hands.npz \
  --output runs/hawor_hands.npz
.venv/bin/python src/bench2dex2/assemble.py \
  --hands runs/hawor_hands.npz \
  --object runs/20261112_phone_stand_v1/object_track.npz \
  --output runs/hawor_reference.npz \
  --video data/raw/phone_stand_side.qt \
  --asset assets/phone_stand_v5/design.json
```

适配器要求帧数与时间轴精确对应，不能静默裁剪。此接口已用合成数据检查；本机没有真实 HaWoR 结果，未声称已完成其推理。替换手模型仍需相机、尺度、遮挡身份与接触质量验收。

## 数据约定

| 字段 | 约定 |
|---|---|
| `timestamp_s` | 原视频呈现时间，秒 |
| `hand_keypoints_world_m` | `[T,2,21,3]`，slot依次left/right；未知为NaN |
| `hand_valid` | 通过当前后端的数值/投影筛选，不代表真实接触或精度 |
| `hand_identity_ambiguous` | 重复分类的身份歧义帧，双槽排除 |
| `wrist_pose_world` | xyz + xyzw；自定义掌坐标框架，需映射机器人腕部 |
| `object_joint_q_rad` | 下轴、上轴、左钩、右钩；弧度，钩未知为NaN |
| `base_pose_world` | xyz + xyzw；当前固定identity是假设 |
| `object_valid/object_inferred` | 图像支持与插值/先验区间，详见对象文件的逐关节mask |
| `camera_T_world` | **世界到相机**：`p_camera = R @ p_world + t`；OpenCV相机轴 |
| `phase_id` | 人工近似阶段，不是接触力观测 |

后续首要工作是标定相机/尺度并改善遮挡手恢复，加入有来源的接触约束；通过对照验收后，再接双UR5＋Schunk重定向及物理优化。最终机器人数据需通过只控制机器人、物体保持被动的动作重执行验证。
