# 接手入口：Bench2Dex2手机支架与规模化数据路线

## 先确认目录

实际实现仓库：`/home/guagua/bench2dex2`。桌面目录`/home/guagua/Documents/ChatGPT/bench2dex2.0`是另一个目录。命令使用明确工作目录，不要从空的规划目录推断文件不存在。

GitHub发布的是精选结果与代码，受限模型/参数和完整冻结快照保留本地。接手公开副本时先读[发布范围](results/README.md)，不能把文档中的本地产物路径当作已随Git下载的输入。

## 按顺序读取

1. [研究总架构](docs/RESEARCH_ROADMAP.md)：学长主线、两条数据生成分支、我们的局部方法及里程碑。
2. [当前机器可读状态](docs/handoff_state.json)：已完成/待做、产物、基线和下一项任务。
3. [代码地图](docs/CURRENT_FRAMEWORK.md)与[复现指南](docs/REPRODUCE_CURRENT_PIPELINE.md)。
4. [下一步接入细节](docs/NEXT_INTEGRATION_PLAN.md)与[MuJoCo4适配记录](docs/MUJOCO4_RETARGETING_COMPATIBILITY.md)。
5. [冻结任务包说明](runs/phone_stand_task_v1/README.md)和[数据入口](runs/phone_stand_task_v1/task_package.json)。

## 用户目标

主线：**人手视频 → 仿真资产 → RL S0帮助遥操，或RL/task motion planner生成数据 → policy → evaluation**。

小方向：先用一个两轴手机支架完成机器人接触驱动与可重复数据生成，再扩展到更多片段/任务。用户希望沿用Do As I Do，并接受针对铰接物体和MuJoCo4的必要适配。当前机器人手尚未由用户正式指定，官方Sharpa可作为开发参考。

## 当前真实进度

视觉手物参考已由用户接受并冻结；任务轨迹有条件通过，接触标签主要是候选。MuJoCo视频中的手骨架不碰撞不施力；物体动态探针由关节伺服驱动。它们不是机器人执行示范。

MuJoCo4兼容实验已完成：原固定Warp核心算法保持，Python数据转换适配后，刚体示例IK、GPU前向/回读及12步MPC通过；3.4对照也通过。没有完成手机支架铰接状态维度、机器人双手和奖励的适配。

SAM3D/Fast-SAM3D主权重已下载，不等于已执行；辅助模型/环境还需核查。GeoCalib当前未接。S0、RL、policy训练和实机评估均未做。

## 下一轮建议执行的顺序

1. **重力/桌面诊断**：在独立环境安装并运行官方GeoCalib脚本，保存约32帧估计和与现有相机方向的差异；先做候选报告，不覆盖冻结坐标。桌面高度另查。
2. **机器人参考接口**：读取冻结TaskPackage，加入共享的一个两轴支架和双手模型；修改自由刚体对象维度假设，先做短片段IK对照。确认手腕/指尖/关节/时间的坐标与语义。
3. **右手接触驱动子任务**：固定底座、启用手碰撞和有限力控制、取消支架代驱动。记录实际接触与关节变化，再扩到自由底座的双手任务。
4. **独立支路**：SAM3D分部件形状、Fast-SAM3D分部件跟踪短测；与已有CAD/TAPIR基线比较后决定是否纳入。

详细输入、改动与验收见NEXT_INTEGRATION_PLAN.md。未取得数据前不要将以上任务状态改成passed。

## 保持这些约定

- 冻结基线在`runs/phone_stand_task_v1/snapshot/`，manifest记录79文件；手网格hash见handoff_state.json。新实验写新目录。
- 视频全410帧，交付动作段源帧80–324，共245帧，30fps；两历史视频不是同步双目。用源帧ID/时间戳对齐。
- 单位m/rad，`camera_T_world`由world映射到camera。两轴顺序下/上；两个钩角未知为NaN，当前回放固定名义0。
- world z方向/桌面高度、质量/摩擦等存在估计成分；既有固定底座不构成真实稳定性的测量。
- 当前手部表示有固定shape及canonical-right/镜像左手适配，独立MANO原输出另存；不要静默混用两种参数/顶点表示。
- 区分观测、插值/先验、拟合、仿真实际接触和真值。模型补全、低穿透、平滑、solver成功都不能替代任务成功。
- 若目标是接触驱动，初始化后不可逐帧覆写物体qpos，也不能用隐藏的物体伺服/外力达成目标；记录所有weld和辅助力。
- MuJoCo4路线优先，保留3.4 fallback；不要无说明升级固定Warp或把其旧GPU内核称为MuJoCo4全部新功能。
- 使用现有环境前读取各pyvenv.cfg和环境清单；早期run_phone_stand.py/旧README描述的不是当前完整主线。
- 每个实验记录配置、版本、seed、指标和失败；结束时更新handoff_state.json并链接报告。实验模板在docs/EXPERIMENT_RUN_TEMPLATE.json。

## 可直接给其他模型的接手提示

> 工作目录为 /home/guagua/bench2dex2。请先读 HANDOFF.md、docs/handoff_state.json、docs/RESEARCH_ROADMAP.md，再读对应代码与报告。我们的总目标是人手视频到仿真任务，再通过S0辅助遥操或规划/RL生成机器人数据，训练policy并evaluation。当前冻结了手机支架视觉参考，完成MuJoCo4刚体兼容短测，但手机支架机器人接触驱动和训练尚未做。请保留冻结快照，按下一项任务建立独立实验，实际运行、检查结果后更新状态；不要把计划、下载或一次回放当作已完成物理示范。
