# 无CAD与实时跟踪调研

本轮完成官方来源核查与工程计划，没有安装或跑新跟踪器。

- [完整实施方案](../../docs/NO_CAD_REALTIME_TRACKING_PLAN.md)
- [机器可读计划](../../configs/no_cad_tracking_plan.json)
- [源码版本及README hash](sources/manifest.json)

推荐离线生成分部件网格和关节结构，在线M3T跟踪；Fast-SAM3D保留为离线对照。实时目标与已有速度证据分开，原冻结结果保持不变。
