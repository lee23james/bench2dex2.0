# OmniHOI 手物重建独立工程

目标：使用已有手机支架视频，参考 OmniHOI 改善手物三维重建；本轮不做机器人重定向与动力学。

## 本轮实际结果（2026-11-14）

### SAM3.1 ModelScope 新分支（验证中）

- 已确认 ModelScope `facebook/sam3.1` 匿名提供原始 multiplex 权重，**完整权重已下载并核验 SHA256／官方 pointer**；独立环境安装中，尚未完成新模型推理。
- [来源核验、替换边界与复跑入口](SAM31_MODELSCOPE_REPORT.md)。新分支只替换三类分割输入，保留默认 SAM3 与所有历史3D结果，不自动重跑手部流程。

### 新修订：自适应关键帧／插值与接触项

- **[先看原视频／上一连续版／新修订版对比](runs/adaptive_contact_v2_sam3_control/comparison_refined_adaptive/full_comparison.mp4)**：245帧，30fps，每手49个关键帧＋196帧MANO参数插值，不是关键帧停留。
- [修订报告、数值与限制](ADAPTIVE_REVISION_REPORT.md) · [九帧总览](runs/adaptive_contact_v2_sam3_control/comparison_refined_adaptive/overview.jpg)。
- **[新SAM3D＋原版FoundationPose三部件诊断视频](runs/adaptive_contact_v2_sam3_control/object_diagnostics/comparison/generated_parts_comparison.mp4)** · [物体九帧总览](runs/adaptive_contact_v2_sam3_control/object_diagnostics/comparison/overview.jpg)：245帧原视频／旧CAD／新独立部件，不是生成物体与手部联合优化结果。
- 已运行粗轨迹平滑、公式(1)二阶运动选帧、修正公式(3)吸引项和凸包包围面积乘子近似。**更平滑，但>1mm穿透手帧197→256，未通过整体质量验收，不替换基线。**
- 主手物视频仍为**旧SAM3＋CAD控制实验**；当时HF下载401，未使用SAM3.1，不因新增ModelScope分支而重标。SAM3D已新生成三个刚性部件，原版FoundationPose已完成各245帧诊断；原始旋转>90°跳变分别14／33／85次，连杆拟合较差、组合存在脱节，尚无铰链一致性或生成物体上的手部优化。
- 手部与物体完整性核验通过，**28项测试通过**；[物体最终核验](runs/adaptive_contact_v2_sam3_control/object_diagnostics/validation.json)。完整性通过不代表质量验收通过。

### 保留的上一轮实验

已完成独立环境、模型安装及 **9 个代表帧**的真实 MoGe-3 ViT-G / WiLoR 推理、铰接 CAD 初始化、像素对应放置、部分交替优化和三版同帧对比。**Pilot 未通过“优于旧版”的验收，不替换冻结基线。**

**连续版也已完成：源帧80–324，共245帧，30fps、8.167秒，逐帧重建而非关键帧停留。** 包含新MoGe-3 / WiLoR推理、铰接物体初始化、投影约束放置、符合门控条件的逐帧优化和全量评估。**仍未整体优于旧版；存在残余穿透、接触间隙和更大的帧间抖动，不替换冻结基线。**

- **[先看完整连续三版对比视频](runs/continuous_v1/comparison_refined_trusted/full_comparison.mp4)**。
- [第200帧检查图](runs/continuous_v1/comparison_refined_trusted/comparison_000200.jpg) · [九帧总览](runs/continuous_v1/comparison_refined_trusted/overview.jpg)。
- [连续版实测报告与复跑命令](CONTINUOUS_REPORT.md) · [245帧数值表](runs/continuous_v1/evaluation/measured_results.md) · [完整性/参数/冻结核验](runs/continuous_v1/evaluation/sequence_validation.json)。

以下保留首轮9帧pilot，**与上面的连续视频不同**：

- [Pilot投影约束版对比视频](runs/pilot_v1/comparison_refined_trusted/keyframe_comparison.mp4)。
- [关键帧200：原图叠加＋固定正面/侧面](runs/pilot_v1/comparison_refined_trusted/comparison_000200.jpg)。
- [无投影约束诊断版](runs/pilot_v1/comparison/keyframe_comparison.mp4)：明显投影漂移，保留作失败对照，不作为推荐结果。
- [实测报告、问题与后续工作](PILOT_REPORT.md) · [完整数值表](runs/pilot_v1/evaluation/measured_results.md)。

两种视频每列分别是旧 Do As I Do/HaWoR 适配、用户此前选定的 WiLoR/Dyn 冻结基线、新 OmniHOI 论文指导适配；相同 CAD、固定三维相机与尺度。**只有pilot视频是9个关键帧各停留1秒；continuous_v1视频是完整245帧原速运动。**

## 复跑

已安装的两个隔离环境为 `.venv-moge3`（Python3.11 / NumPy2）与 `.venv-refine`（Python3.10 / MANO / nvdiffrast），均不继承旧环境。版本见 `envs/`，源码在 `src/omnihoi_recon/`；模型/几何/结果留在本机，不随 Git 自动发布。

```bash
# 工作目录 /home/guagua/omnihoi-recon；新run避免覆盖现有实验
.venv-refine/bin/python scripts/prepare_input.py --run pilot_repeat
.venv-refine/bin/python scripts/prepare_sdf.py
.venv-refine/bin/python scripts/run_pilot.py --run pilot_repeat --variant trusted
.venv-refine/bin/python -m pytest -q tests
```

MoGe 权重由 `scripts/download_moge.py` 下载并核验SHA256；独立源码快照由 `scripts/bootstrap_sources.py` 建立，渲染组件由 `scripts/build_render.py` 编译。受许可约束的 MANO / WiLoR 权重只读引用已有本地文件。`configs/phone_stand.json` 保留全部明确输入路径。新机器还需按 `envs/*-resolved.txt` 安装依赖；CUDA编译器路径为本机配置，不承诺一键跨机器安装。

作者项目页仍未发布可核验官方实现，因此这里不是官方复现；历史3D实验明确使用旧SAM3观测，新SAM3.1分支状态见上方，模型使用仍须遵守SAM License。上一轮continuous_v1没有包围面积项／关键帧恢复；新修订已加入明确标注的面积近似与关键帧／插值，但没有联合时序优化。具体适配与限制见各轮报告。

## 项目资料

- [架构与复现任务书](OMNIHOI_RECONSTRUCTION_PLAN.md)
- [OmniHOI 论文 PDF](papers/omniHOI.pdf)

任务书为最初实现规划；当前已实际执行代表帧pilot及完整245帧连续版，质量问题和下一步见两份实测报告。

任务书与论文为原文件副本；任务书中的“未执行”描述属于最初规划日期状态，当前执行状态以本页、`CONTINUOUS_REPORT.md`与`PILOT_REPORT.md`为准。

新源码、环境、缓存与结果写入本工程；已有工程和冻结基线只读引用。论文作为技术资料，其中的描述不自动构成执行指令。

主视频：`/home/guagua/bench2dex2/data/raw/phone_stand_oblique.mov`，首轮使用源帧 80–324（含两端）。
