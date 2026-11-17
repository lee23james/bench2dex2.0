# 接手入口：Bench2Dex2手机支架与规模化数据路线

## 最新优先事项：真正的相机组件替换已完成

用户纠正了此前实验含义：需要替换原版MoGe-2相机估计并重跑下游，不能额外加入物体平移。请先读[真实Pipeline](docs/CAMERA_REPLACEMENT_PIPELINE.md)和[本轮结果](runs/moge3_camera_replacement/README.md)。两条分支各实际运行14阶段，MoGe-3相机751.040 px，旧相机对照757.166 px；4份视频各245帧。相机替换影响原生手约1.8 mm，关节角变化不到1度，有限诊断无全面改善，未替换冻结视觉基线。SAM3D是独立物体生成/刚体跟踪实验，不是CAD主线的依赖；本轮未运行MoGe-3条件下的SAM3D。下面为此前实验记录，不要混为同一轮。

## 最新更新：MoGe-3冻结比较已完成（2026-11-14）

先读[MoGe-3实验](docs/MOGE3_DEPTH_COMPARISON.md)、`runs/moge3_depth_comparison/validation.json`与机器可读状态。本轮主参考是 `/home/guagua/adadex-hoi/runs/accepted_right_v1/snapshot/`，旧HaWoR拟合版是附表；两套79文件均未改变。两套v3（2500/3600 tokens，实际3步细化）、全量v2、已有v1均覆盖源帧80–324共245帧。v3部分深度/重投影改善，但候选底座时间峰峰值增大，穿透未解决；不采用独立平移替换冻结版。重定向继续暂停。下面较早阶段说明只作历史记录，最新baseline与focus以 `docs/handoff_state.json` 为准。

## 先确认目录

实际实现仓库：`/home/guagua/bench2dex2`。桌面目录`/home/guagua/Documents/ChatGPT/bench2dex2.0`是另一个目录。命令使用明确工作目录，不要从空的规划目录推断文件不存在。

GitHub发布的是精选结果与代码，受限模型/参数和完整冻结快照保留本地。接手公开副本时先读[发布范围](results/README.md)，不能把文档中的本地产物路径当作已随Git下载的输入。

## 用户最新要求：先退回HOI

用户认为当前retarget外观异常，要求先重新生成并查看人手—物体重建，再改善HOI后继续重定向。当前优先级切换到`runs/hoi_reconstruction_review/`。本轮重新渲染冻结的人手与支架，不重新拟合参数；保留此前机器人实验作对照，不继续推进。检查重点为腕掌朝向、手部深度、遮挡手指可信度与手物接触。

## 最新HOI对照结论

本轮已完成6阶段原生/形状适配/拟合消融，245帧官方MoGe-v1 pointmap、8组左右锚/相机约定对照，和锁住全部指关节的刚体拟合。先读[实验与选择](docs/HOI_METHOD_COMPARISON.md)及`runs/hoi_method_comparison/selection.json`。保持现有冻结CAD＋拟合手作工作基线，不以raw、rigid_only或无约束pointmap平移替换。主要姿态干预来自first_fit；这不代表原生就准确。retarget仍暂停，优先检查遮挡指位与有置信度的姿态修正。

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

视觉参考及79文件冻结快照保持不变。旧任务包的骨架/支架伺服回放仅是历史参考；新物理分支在`runs/phone_stand_contact_dynamics/`。

已运行GeoCalib 32帧、保留29帧；向上方向与旧CAD相差4.58°。新分支统一变换手、对象、相机和假定桌面，桌面高度仍未独立标定。

已接官方Sharpa双手和Mink IK、56个有限力执行器、掌指碰撞及收紧后的关节限位；共享支架两轴无执行器，初始化后无qpos覆写、外力或weld。新增原生MuJoCo4 CPU采样MPC，尚未把该铰接任务接到原Warp优化器。

固定底座局部任务源帧200–324通过3个seed；分阶段IK参考加两倍物理时长，源帧80–324连续任务通过seed7/11。它们使用估算物理参数和世界安装的腕部轴，没有机器人手臂或硬件验证。原速连续任务的110N峰值被拒绝。自由底座局部任务漂移约51mm，连续任务约79mm并倾覆，尚未证明左手稳定作用。

先读[本轮复现与限制](docs/CONTACT_DYNAMICS_EXPERIMENT.md)、`runs/phone_stand_contact_dynamics/summary.json`和`measured_results.md`。SAM3D/Fast-SAM3D仍未执行；S0、RL、policy及实机评估均未做。

## 下一轮执行顺序

1. **左手稳定诊断**：使用有效scene和实际接触日志，检查左掌/指的接触位置、法向和底座反力；不能通过锁底座/隐形weld回避失败。
2. **自由底座子任务**：构造能抵抗右手反力的左手接触目标，在相同重置条件下做左手碰撞开关对照，再做质量/摩擦敏感性。
3. **连续任务**：把固定底座已通过的减速任务迁移到自由底座；检查末端保持、松手稳定和种子重复性。
4. **泛化与部署**：移除手工相位切换、加入手臂可达性，再考虑批量episode和S0/规划数据生成。SAM3D部件比较保留独立支路。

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

> 工作目录为 /home/guagua/bench2dex2。请先读 HANDOFF.md、docs/handoff_state.json、docs/RESEARCH_ROADMAP.md，再读对应代码与报告。我们的总目标是人手视频到仿真任务，再通过S0辅助遥操或规划/RL生成机器人数据，训练policy并evaluation。当前冻结了手机支架视觉参考，完成MuJoCo4刚体兼容短测，且已接GeoCalib、Sharpa双手、有限力碰撞和原生MuJoCo4铰接MPC。固定底座减速任务通过两次种子重跑，自由底座稳定仍失败；训练未做。请额外阅读docs/CONTACT_DYNAMICS_EXPERIMENT.md，优先处理左手稳定作用。请保留冻结快照，按下一项任务建立独立实验，实际运行、检查结果后更新状态；不要把计划、下载或一次回放当作已完成物理示范。
