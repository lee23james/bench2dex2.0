# 最新第二轮：真实物体生成与全段跟踪

2026-11-14已完成两份245帧、30fps视频，并完整解码验证：

- 旧CAD物体分支 vs 实际SAM3D/Fast-SAM3D：`/home/guagua/adadex-hoi/runs/methods_v2/videos/do_as_i_do_sam3d_fastsam3d_vs_previous.mp4`。
- 独立AdaDex HOI RGB适配：`/home/guagua/adadex-hoi/runs/methods_v2/videos/adadex_reconstruction.mp4`。使用独立WiLoR/Dyn手、论文3步深度平移、SAM3D物体和245帧FoundationPose++核心/Kalman；无旧CAD或旧物体运动。
- 本轮报告：`/home/guagua/adadex-hoi/runs/methods_v2/README.md`；验证 `validation.json`；包 `/home/guagua/adadex-hoi/results/hoi_methods_v2.zip`。
- 复现入口：`bash scripts/run_phone_stand_sam3d_fastsam3d.sh`。

Fast全片为3候选/25步，有独立25候选短测，非完全相同官方参数。AdaDex是论文指导的单目RGB适配，作者代码未公开，非整篇策略训练复现。两种直接整物体刚体方案均无法恢复两轴展开；失败原样保留。没有选择新方法替换旧冻结工作基线，79份旧快照hash一致。

以下为第一轮历史记录。

---

# 独立 AdaDex HOI 组件对照

2026-11-14 新实验位于 `/home/guagua/adadex-hoi`，入口与复现说明见该目录 `README.md`。旧冻结快照79文件hash全部校验未变；没有替换当前工作基线。

主视频：`/home/guagua/adadex-hoi/runs/final_comparison/old_vs_new.mp4`，同源帧80–324，245帧、30fps。新分支实际执行官方WiLoR、Dyn-HaMR第一阶段根部优化、论文三步深度平移对齐（MoGe-v1＋共同CAD尺度的RGB适配）。长视频保持原物体轨迹，只比较手部；没有整体优于旧拟合。

物体另外实际运行SAM3D生成折叠/展开两帧网格，并用FoundationPose++仓库的核心姿态估计完成15帧刚体短测。生成形状有误差，短跟踪随遮挡退化；未完成支架两轴的独立部件跟踪。完整论文原版仍未复现，RL/retarget未推进。

查看 `/home/guagua/adadex-hoi/README.md` 获取差异、失败候选、软件版本、验证和待完成环节。新环境 `.venv-hand`、`.venv-object`、`.native` 与旧环境隔离；新脚本只读复用旧视频、掩码、深度、CAD和模型。
