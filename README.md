# Bench2Dex2：手机支架手物重建与仿真任务参考

实际实现目录：`/home/guagua/bench2dex2`。当前已完成单目视频手物重建、两轴支架轨迹/接触优化、版本冻结、接触候选标注及MuJoCo4.0.1回放。官方刚体示例已通过 MuJoCo 4 重定向兼容检查。最新 Wuji 实验已在 Isaac Lab 和 Newton 中完成双手参考重定向、接触引导的右手残差 PPO 训练和固定底座仿真评估。

## 先读这里

- [GitHub阶段性结果与发布范围](results/README.md)：精选视频、检查图、报告与公开文件清单；受限模型输入保留在本地。
- [研究总架构与路线图](docs/RESEARCH_ROADMAP.md)：人手视频→仿真任务→S0辅助遥操或规划/RL生成数据→policy→evaluation。
- [其他模型接手入口](HANDOFF.md)：阅读顺序、当前状态、不可混淆的边界与下一项任务；配套[机器可读状态](docs/handoff_state.json)。
- [当前框架与完整代码地图](docs/CURRENT_FRAMEWORK.md)：每层负责什么、数据怎样流动、当前与历史脚本如何区分。
- [工作记录与分阶段复现](docs/REPRODUCE_CURRENT_PIPELINE.md)：已经做过的工作、命令、依赖、缓存、环境、指标与限制。
- [MuJoCo4重定向兼容配置](docs/MUJOCO4_RETARGETING_COMPATIBILITY.md)：固定Warp版本的数据接口适配、IK/GPU/MPC短程测试及3.4对照。
- [已冻结任务包说明](runs/phone_stand_task_v1/README.md)：轨迹验收、接触候选、回放及任务目标。

## 当前可查看的结果

- [Wuji 手机支架残差 PPO 实验](runs/phone_stand_ego/take_02/newton_wuji_kinematic_v1/results/thumb_execution_v1/README.md)含训练与复跑说明、两组配对指标、最终策略回放和接触修正前后对照。
- [最新手物三维对照视频](runs/articulated_temporal_reprocess/final/render/hand_object_meshes.mp4)
- [MuJoCo与原视频对照回放](runs/phone_stand_task_v1/simulation_replay.mp4)
- [接触关键帧复核图](runs/phone_stand_task_v1/contact_review_sheet.jpg)
- [任务包入口](runs/phone_stand_task_v1/task_package.json)
- 完整冻结快照和任务包zip保留在本地，公开范围见[结果索引](results/README.md)。

流程为：视频与已有CAD → SAM3/BootsTAPIR/完整HaWoR链 → 分部件两轴与手部时序/接触/碰撞拟合 → 几何检查 → 冻结快照 → 接触候选与仿真参考。

当前轨迹验收为**有条件通过**。隐藏手指、接触力、质量/摩擦及相机/桌面仍有估计成分；仿真使用虚拟关节伺服器，视频中的手骨架不施力。不能将当前包称作物理真值或可直接执行的机器人示范。

## 结构入口

`src/bench2dex2`是基础视觉组件与早期原型；`scripts`保存当前分阶段流程；`configs`和`assets`保存人工输入及支架机构；`third_party`和`weights`保存外部代码/模型；`runs`保存实验和冻结产物。结构树、脚本职责与数据字段见代码地图。

当前实验带有手机支架特定路径、人工种子和旧缓存依赖，尚未整理为通用一键多任务框架。完整重跑与冻结包回放是两种不同复现范围，具体命令见复现文档。

旧README已保存于[历史记录](docs/history/README_before_framework_documentation.md)。其他旧进展文档描述对应历史运行，不应覆盖本页和当前冻结清单中的状态。
