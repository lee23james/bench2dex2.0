# 接触驱动实验结果

最新解释和完整命令见 ../../docs/CONTACT_DYNAMICS_EXPERIMENT.md。

- 固定底座完整动作：v2_fixed_hybrid_slow/comparison.mp4（物理执行两倍时长，seed7）和同目录report.json。
- 重复验证：v2_fixed_hybrid_slow_s11/report.json。
- 固定底座局部：v2_fixed_upper_s7、s11、s19（从源帧200重置开始）。
- 自由底座失败：v2_free_hybrid_slow/comparison.mp4；没有通过稳定性验收。
- 测量总表：measured_results.md；图表：full_task_comparison.png和upper_stage_comparison.png。
- 真实接触来源对照：causal_control_ablation.json，相同ctrl在接触关闭后不再带动支架。
- 冻结快照79文件未改，源码与参考hash见summary.json，视频检查见validation.json。

这些是估算物理参数下的机器人手仿真；浮动腕部没有手臂可达性约束，不是实机执行认证。比较分支与失败结果保留用于复现；原始人手参数及模型受许可约束，保留本地。
