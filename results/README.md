# 阶段性结果与最新文档

最新架构与交接：[研究路线图](../docs/RESEARCH_ROADMAP.md) · [模型接手入口](../HANDOFF.md) · [代码地图](../docs/CURRENT_FRAMEWORK.md) · [复现指南](../docs/REPRODUCE_CURRENT_PIPELINE.md) · [后续接入方案](../docs/NEXT_INTEGRATION_PLAN.md) · [MuJoCo4兼容记录](../docs/MUJOCO4_RETARGETING_COMPATIBILITY.md)。

## 视频

- [SAM3手物分割](../runs/official_components_reprocess/sam3/segmentation_comparison.mp4)
- [BootsTAPIR点跟踪](../runs/official_components_reprocess/bootstapir/point_tracks.mp4)
- [最新手物三维对照](../runs/articulated_temporal_reprocess/final/render/hand_object_meshes.mp4)
- [部件轨迹拟合对照](../runs/articulated_temporal_reprocess/part_tracks_comparison.mp4)
- [MuJoCo与原视频对照](../runs/phone_stand_task_v1/simulation_replay.mp4)

GitHub页面不一定直接播放视频；可打开链接下载或克隆仓库后播放。

## 图与报告

![轨迹与连续性](../runs/articulated_temporal_reprocess/comparison_metrics.png)

![MuJoCo回放](../runs/phone_stand_task_v1/replay_preview.jpg)

- [视觉重建报告](../runs/articulated_temporal_reprocess/README.md)与[最终指标](../runs/articulated_temporal_reprocess/final/summary.json)
- [任务验收说明](../runs/phone_stand_task_v1/README.md)、[轨迹验收](../runs/phone_stand_task_v1/trajectory_audit.json)、[接触候选](../runs/phone_stand_task_v1/contact_annotations.json)
- [MuJoCo4短程兼容结果](../runs/retarget_mujoco4_compat/summary.json)
- [公开文件清单与校验值](published_artifacts.json)

## 发布范围与复现边界

这是文档、代码、CAD以及精选研究展示/指标的发布。权重、独立MANO文件、可恢复MANO网格/参数的NPZ和GLB/HTML、完整冻结快照与zip不随仓库发布。报告中的这些本地路径描述本机已有产物；公开GitHub副本不能据此直接恢复全部私有/受限输入。

HaWoR上游为CC BY-NC-ND，本机修改补丁也保留在本地。其他可发布兼容补丁的上游许可收录于docs/third_party_licenses；第三方完整源码按各自官方来源取得，未打包进仓库。README中的既有本机复现说明保留其缓存/人工输入依赖。

MANO/SMPL+H was used for character animation courtesy of the Max Planck Institute for Intelligent Systems. 模型来源与许可：[MANO](https://mano.is.tue.mpg.de/)。视觉结果用于本项目研究展示，模型估计和接触候选不是真值。

当前没有手机支架机器人执行数据、RL策略或policy评估结果。MuJoCo回放手骨架不施力；MuJoCo4 MPC兼容结果来自官方刚体示例短测。
