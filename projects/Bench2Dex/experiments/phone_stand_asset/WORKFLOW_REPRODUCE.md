# Bench2Dex 2.0 手机支架 workflow 与复现记录

核对日期：2026-11-11。本文依据本地代码、日志及本轮已核对的官方 Do As I Do 文档整理。新增本文时没有重新运行动力学实验。

## 1. 目标与当前进度

目标：人手视频 → 三维手物交互参考 → 机器人重定向 → 仿真 RL 策略 → 批量生成成功机器人示范 → 下游策略训练与评测。遥操是另一种可选的数据来源，不是视频路线的必经步骤。

| 环节 | 当前状态 | 证据或缺口 |
|---|---|---|
| 实物照片、尺寸、演示视频 | 已有 | 六张结构照片已归档；本轮确认两条历史附件视频仍存在，用户所拍六条尚未全部建立统一清单 |
| 可动支架资产 | 已有 v5 | 五刚体、四个被动转轴；USD、MJCF、建模脚本及参数来源已保存 |
| 单物体物理诊断 | 已运行 | 折叠重置、逐轴外力矩、最终姿态撤力；折叠静置仍有持续漂移 |
| 双 UR5＋Schunk 抓取诊断 | 已运行一次，未成功完成任务 | 只实现接近、合拢、保持；右手与托板接触为零 |
| 视频完整三维手物重建 | 未接入 | 目前仅做了撤手后一秒的二维侧面角度分析，没有三维人手序列 |
| 视频驱动的机器人 retarget | 未接入 | 当前机器人目标来自手写脚本，不来自视频 |
| RL 训练、批量生成数据、下游 policy | 未完成 | 当前没有该任务的训练结果或成功演示数据集 |

当前资产是根据照片、视频关键帧和尺寸，由 GPT 辅助分析、编写参数化建模代码，再经本地几何与物理检查迭代得到的。它不是运行 Do As I Do 自动重建得到的结果，也没有运行完整官方 Artisan pipeline。

## 2. 已经执行的资产生产过程

1. 收集实物展开、折叠、正背面及轴心近照；从操作视频选取参考帧。
2. 用实测值约束尺度，把外形拆成可编辑部件，定义关节连接、坐标和限位。
3. 以 `design.json` 保存参数，`shape_geometry.py` 构造几何，`mechanism.py` 定义部件关系和关节变换，`build_asset.py` 导出 USD、MJCF、网格和预览用资产。
4. 生成不同姿态，核对轴向、折叠层间关系、碰撞与抓取通道；用 MuJoCo 和 Isaac/PhysX 做诊断。
5. 根据照片和用户反馈修正尺寸、折叠零位、托钩方向和可动结构，保存旧版本与审核记录。

主要修订事实：两主轴中心距由最初错误的 190 mm 改成 **110 mm**；托板厚度暂估 **2 mm**；用户确认托钩能活动后，v5 将两个托钩各自建成被动关节。钩是否独立、最大行程、质量、摩擦仍有估计成分。

当前参数摘要：

| 参数 | 数值与来源 |
|---|---|
| 底座外形 | 110 × 70 × 10 mm，用户近似测量 |
| 托板长宽 | 100 × 70 mm，用户近似测量 |
| 托板厚度 | 2 mm，建模估计 |
| 主轴中心距 | 110 mm，用户纠正后的值；伸缩长度固定 |
| 下轴中心离桌面 | 20 mm，用户近似测量 |
| 刚体 | base、arm、tray、hook_left、hook_right |
| 关节顺序 | lower_hinge、upper_hinge、hook_left_hinge、hook_right_hinge |
| 初态 | 四轴零位、底座自由、主轴及钩轴被动 |
| 质量与摩擦 | 详见 PARAMETERS.md 和 design.json，尚未完成实物标定 |

历史 GPT 审核输入与回复保存在 `reviews/hook_direction_20261111/`，更早的生成记录在 `revisions/`。v5 修改记录明确本轮外部模型调用次数为零，沿用已有审核后本地改模。不能把每次修订都描述为重新调用 Astra。接口返回的模型名称由中转供应商提供，不能独立验证其后端身份。

## 3. 已有代码和数据的位置

实验根目录：`/home/guagua/Bench2Dex/experiments/phone_stand_asset`

| 文件或目录 | 用途 |
|---|---|
| reference/source_photos/ | 六张原始照片、文件校验值与视角说明 |
| measurements/ | 本款尺寸来源及其他款测量模板 |
| modeling_prompt_v5.txt、request_v5.txt | 建模约束与用户确认 |
| design.json、PARAMETERS.md | 设计参数及轴心、质量、摩擦说明 |
| generated/phone_stand.usda | 独立支架 USD |
| generated/phone_stand_tabletop.usda | 支架、桌面、重力与相机场景 |
| generated/phone_stand.xml | MuJoCo 模型 |
| generated/*report.json | 几何、折叠、物理与 Isaac 检查结果 |
| modification_record.json、generated/build_record.json | 修改用时、生成记录与文件哈希 |
| pretest/ | 物理诊断、机器人诊断、视频与逐步日志 |

原始侧面视频：
`/home/guagua/.codex/attachments/17438419-fa62-4234-8adc-cd4d751af43e/飞书20261110-170527.qt`

原始斜前方视频：
`/home/guagua/.codex/attachments/609e9041-beb5-41f3-b53d-fb738b81ca4d/file_v3_0017a_80bdebb8-d6d1-43cb-9989-d35337366fdg.mov`

两段对应不同次操作时，不能用作同一次动作的同步双目观测。正式处理应复制到持久的数据目录，保存原始文件、SHA256、帧时间戳、分辨率和旋转信息，并给每条视频独立编号。

## 4. 现有环境与复现命令

历史物理记录使用 Isaac Sim 5.1 / PhysX，仿真步长 1/120 秒；历史文档标注 Isaac Lab 2.3.2。GUI 使用独立 Isaac Sim 6.0.0-rc.59，5.1 GUI 在当时本机驱动环境中崩溃。Isaac Lab 3 / Newton 尚未验证。

本轮只读核对发现：`bench2dex` 环境的 `isaaclab` 包 metadata 返回 0.54.2，但模块路径仍指向 `IsaacLab-v2.3.2/source/isaaclab`。应在重跑前记录该源码仓库 commit 和依赖，并核对版本；不能仅凭目录名断言环境与旧实验完全一致。历史 MuJoCo 3.3.7 临时环境路径已不存在，当前 `mjlab` 环境为 MuJoCo 3.16.0。环境清单见 `workflow_environment_snapshot.json`。

下面是已有脚本入口，不是本轮重新执行的结果。构建与实验脚本会写回 generated/ 或 pretest/；复现实验先复制整个实验目录到新的运行目录或做独立归档，避免覆盖历史证据。机器人脚本必须从 Bench2Dex 根目录启动，官方机器人目录也需保留。

打开已生成场景（先做这一步）：

```bash
/home/guagua/Documents/isaacsim/python.sh /home/guagua/Bench2Dex/experiments/phone_stand_asset/view_tabletop.py
```

构建与结构检查：

```bash
cd /home/guagua/Bench2Dex
/home/guagua/miniforge3/envs/bench2dex/bin/python experiments/phone_stand_asset/build_asset.py
/home/guagua/miniforge3/envs/bench2dex/bin/python experiments/phone_stand_asset/check_geometry.py
/home/guagua/miniforge3/envs/bench2dex/bin/python experiments/phone_stand_asset/check_isaac.py --headless
```

物体诊断与机器人首次抓取诊断：

```bash
cd /home/guagua/Bench2Dex
/home/guagua/miniforge3/envs/bench2dex/bin/python experiments/phone_stand_asset/pretest/run_isaac.py
/home/guagua/miniforge3/envs/bench2dex/bin/python experiments/phone_stand_asset/pretest/robot_attempt.py
```

`run_isaac.py` 读取现有 `pretest/real_release.json` 初始化撤力测试。`real_release.py VIDEO_PATH` 使用手动选定的边和 14.60–15.60 秒窗口，只适用于原侧面视频；换视频必须重新标注，不能当成通用三维重建工具。

官方机器人五个 USD 位于 `/home/guagua/dex2bench_dataset/Robots_p/ur5+schunk_hand/usd`。历史来源与校验说明见 pretest/README.md。

## 5. 现有预实验得到什么

- 全折叠静置 2 秒，下轴约 1.07°、上轴约 0.64°。未出现剧烈弹开，但角度持续增长，静止稳定性仍待修正。旧检查中的“漂移小于 5°”只代表通过当时阈值。
- 下轴诊断采用临时固定底座并约束另一主轴的副本，施力后下轴约 60.01°；上轴诊断最终约 35.50°，用于确认转向，不代表达到完整任务目标。
- 自由底座最终姿态撤力 1 秒，下轴变化约 −0.37°、上轴约 +0.0013°。实拍角度来自二维投影，亚度数差异只能定性比较。
- 机器人脚本只实现 4 秒接近、3 秒合拢和 1 秒保持。左手接触底座、右手接触臂，右手与托板接触为零；底座最大滑移约 7.4 mm。抬臂、换抓、调托板和撤手均未实现或执行。脚本旧 docstring 的“guarded lift”不代表已有抬起代码。
- `robot_joint_replay.mp4` 回放实际机器人关节日志，但支架是最后一帧静态参照；不能作为完整动态展开证据。物体诊断 MP4 则是把 Isaac 记录的状态用 MuJoCo 网格重新渲染。

## 6. 拟接入的“视频 → 三维手物交互”流程

本节是待实现方案。Do As I Do 官方重建输出是随时间变化的手与物体估计，不能自动证明真实接触或准确力学参数。

官方 reconstruction 路线：

1. ffmpeg 解码视频，保留帧顺序和时间信息。
2. SAM3 分割手和物体；选择参考帧、物体名称和 anchor hand。
3. SAM3D 从参考图像生成物体 mesh；MoGe 提供深度/pointmap，HaWoR 恢复时序三维手模型；GeoCalib 估计重力方向。
4. TAPIR 跟踪图像点运动，guided diffusion 估计物体逐帧 6D 位姿。
5. 做相机坐标转换、平移与尺度对齐，用投影叠加和 Viser 检查三维结果。

官方输出包括 `all_hand_meshes.npz`、物体 `.obj`、相机内参、pointmap、gravity.json、优化后的 layout JSON 和投影帧。当前项目还没有这些由用户视频产生的重建结果。

官方安装要求包括 ≥32 GB 显存、SAM3/SAM3D 权重访问和 MANO 模型。之前本机查询报告约 48 GB 显存，满足文档门槛，但依赖和权重仍需配置。正式复现须固定官方仓库及 submodule commit、权重版本、环境和完整命令。

手机支架需要增加的处理：

1. 复用现有五刚体资产作为几何先验，按部件建立图像中的对应关系。替换官方自动 mesh 并非现成的一键开关，需要适配数据和坐标接口。
2. 拟合底座 6D 位姿、两主轴角度；通过已知轴心、轴向、110 mm 轴距和限位约束各部件的位置。不能把展开中的整个支架作为单一刚体跟踪。
3. 若视频里托钩也转动，还要恢复两个钩轴；若没有转动，记录其固定参考状态与任务范围，不自动展开。
4. 保持左右手身份，恢复手腕、手指的三维参考；将手、物体、相机和桌面统一到米、秒、明确的轴方向。侧面二维角度只有在相机姿态条件合适时才可作为初值，不能直接当三维真值。
5. 标注接近、抓两部分、抬臂结束、换抓、调托板结束、撤手等时刻。遮挡帧保留置信度和人工修正标志；接触标签是估计，不是测得的接触力。
6. 联合检查手与部件的相对距离、关节连续性、投影轮廓和关键点。不能只看一张三维截图是否像。

第一阶段验收：一条完整视频与三维手物动画同步播放，左手稳底座、右手抬臂并换抓托板的顺序可辨认，物体关节不会错轴或明显跳变。人工修正范围和耗时必须保存。

建议新增参考包字段（这是数据约定草案，尚未实现文件）：

| 字段 | 内容 |
|---|---|
| timestamp_s | 原视频对应时间，保留实际帧时间 |
| left/right_hand | 手腕位姿、手模型参数或明确顺序的三维关键点、有效性/置信度 |
| base_pose | 底座相对统一世界系的位置和姿态 |
| object_joint_q | 四轴按命名保存；角度零位、正方向、单位明确 |
| camera | 内参、相机到世界变换、画面旋转和尺度校正 |
| phase/contact_labels | 阶段、手接触哪个部件、人工/自动来源 |
| provenance | 原视频哈希、资产哈希、模型和代码版本、手工修正记录 |

参考包建议另存机器人映射后的 reference 与物理执行得到的 actual，不能混在同一字段里。

## 7. 三维参考 → retarget → RL → 数据

先将人手关键点映射到 Schunk，求手臂 IK；加入手型尺寸、关节限位、自碰撞与环境碰撞检查。人手接触位置要允许根据机器手形态调整。现有 Bench2Dex 的重定向/IK 模块可作为起点，但当前预实验脚本尚未接入视频轨迹。

Do As I Do 官方 retargeting 使用 MuJoCo Warp 采样 MPC，其流程为数据清理与重力对齐、凸分解、生成 MJCF、IK、物理优化；输出 `trajectory_kinematic.npz` 和 `trajectory_mjwp.npz`。这一步输出轨迹，不等同于训练出了闭环 policy。官方机器人配置、刚体物体假设与当前 Schunk/铰链 USD 均需适配。

按学长目前的目标，建议先做“重建参考 → retarget → 参考引导 RL”；官方采样优化可选作参考修正或对照，不强制与 RL 串联复现全部后端。

RL 阶段的拟定输入：机器人关节状态、当前可用的参考目标、支架状态及接触观测。输出：机器人关节目标或参考目标的小幅修正。目标兼顾物体两轴展开、稳定接触、底座滑移、动作平滑和合理的参考跟踪。正式执行只控制机器人，物体保持被动，通过接触运动；不能逐帧写入支架目标角度来宣称操作成功。

先固定一个场景训练，成功后再在合理范围内变化初始位置和初角。记录所有尝试及失败，只把通过独立任务判据的 rollout 纳入成功示范。最终角度范围必须先与实物动作和模型零位对应，不能直接把旧测试预设当作任务真值。

若进一步训练视觉 policy：用成功 rollout 中的观测与机器人动作做模仿学习。参考跟踪 RL 策略与下游视觉 policy 是两个可能不同的模型，实验中分别命名。实机或在线遥操所用 policy 需要使用部署时可获得的观测。

## 8. 记录、评测与 scale

沿用 pretest/recording_requirements.json。每步记录双臂双手目标与实际关节状态、支架关节角、底座位姿、左右手与各部件接触、时间戳和阶段。每轮保存视频、配置、资产和代码版本、随机种子、初态、成功区间、数据来源及人工介入。

关键指标：第二阶段下轴相对换抓起点的最大角度偏移、底座最大水平位移、撤手后 1 秒角度变化和最终稳定性。未执行的阶段用 null 与原因表示。

扩展实验先比较一条参考在多组初始条件下的成功数量、成功率、计算时间、人工修正时间和轨迹差异。后续增加新视频、新支架款式。保留未用于调参的初态/视频/资产做评价；渲染很多相似帧不能替代多样的成功交互数据。遥操作为独立来源，记录接管时刻，区分全自动与辅助成功。

## 9. 目前下一步

先复现官方自带示例，确认重建/可视化环境；然后选一条现有手机支架视频，完成双手恢复与关节约束的部件跟踪，交付原视频与三维参考动画对照。与此同时解决已有资产折叠初态持续漂移。只有参考与资产分别可信后，才进入视频 retarget 和 RL 成功率实验。

## 官方资料

- [Do As I Do 仓库](https://github.com/malik-group/do-as-i-do)
- [重建安装、阶段与输出](https://github.com/malik-group/do-as-i-do/blob/main/reconstruction/README.md)
- [重定向与采样物理优化](https://github.com/malik-group/do-as-i-do/blob/main/retargeting/README.md)
- [论文及刚体假设限制](https://arxiv.org/html/2606.19333v1)
- [ManipTrans：参考模仿与残差交互学习](https://maniptrans.github.io/)

上述在线页面核对日期为 2026-11-11，main 分支可能变化。安装时另存具体 commit；本文不声称这些上游程序已在本机复现。
