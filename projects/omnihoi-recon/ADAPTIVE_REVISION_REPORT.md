# 自适应关键帧与接触修订实验

日期：2026-11-14。独立run：`runs/adaptive_contact_v2_sam3_control`。不是官方完整复现，不替换冻结基线。

## 先看效果

- [原视频／上一版continuous_v1／新自适应恢复版](runs/adaptive_contact_v2_sam3_control/comparison_refined_adaptive/full_comparison.mp4)
- [九帧总览](runs/adaptive_contact_v2_sam3_control/comparison_refined_adaptive/overview.jpg)
- [全量几何与投影数值](runs/adaptive_contact_v2_sam3_control/evaluation/measured_results.md)
- [245帧、时间轴、MANO与冻结基线核验](runs/adaptive_contact_v2_sam3_control/evaluation/adaptive_validation.json)
- [原视频／旧CAD／新SAM3D＋原版FoundationPose独立部件诊断](runs/adaptive_contact_v2_sam3_control/object_diagnostics/comparison/generated_parts_comparison.mp4) · [物体九帧总览](runs/adaptive_contact_v2_sam3_control/object_diagnostics/comparison/overview.jpg)
- [物体245帧／位姿SO(3)／源hash／视频时间轴／深度门控核验](runs/adaptive_contact_v2_sam3_control/object_diagnostics/validation.json)

视频覆盖源帧80–324，共245帧，30fps，8.167秒。左右手各49个关键帧（含首尾），各196帧由参数插值恢复；没有关键帧停留。主视频仍使用**旧SAM3观测＋铰接CAD物体**，不是SAM3.1／SAM3D完整替换后的手物结果。

## 实际接入并运行

1. **平滑粗轨迹**：平移、手形参数采用3帧中值＋Gaussian（σ=1.25帧）；旋转采用符号连续四元数Gaussian后归一化。
2. **公式(1)二阶运动选帧**：累计 `sqrt(||δ²t||/ell + ||δ²R||F + mean_j ||δ²θj||)`，按等累计增量取最近未使用源帧，保留首尾。平移权重为1/末节长度，旋转权重为1，关节权重为1/15；这些数值和光滑核是显式工程选择，论文未给出具体值。
3. **关键帧交替优化**：每只手49帧，98个手帧中70个通过10mm门控并执行5轮优化，其余28个保留coarse参数；31个已优化关键手帧触发投影阈值回退。因此不是98个关键手帧都成功更新。
4. **修正公式(3)吸引项**：新分支采用无量纲 `(d/sigma)*log1p(d/sigma)`。旧分支的 `sigma*log1p(d/sigma)` 保留用于原实验，不静默重写历史结果。
5. **enclosed-area multiplier近似**：每指皮肤顶点凸包闭合，以落入凸包的物体面中心采样面积估计包围面积，除以末节长度平方后取指数，上限8；每轮刷新并detach。逐指面积加权穿透项乘此权重，另保留掌面惩罚。1750个指／轮记录中482个非零，最大乘子约16.70，没有指数截断或凸包退化。
6. **插值恢复**：在真实源时间戳上，对平移／β用PCHIP，对每个关节及外部root旋转用SO(3) Slerp，再通过MANO重新生成245帧网格。不是顶点插值或旋转矩阵线性插值。关键帧参数保持不变。

凸包闭合、面积归一化、指数上限和额外掌面项均不是可核验的作者原实现；不能把该近似称为逐位等价。共享β、联合时序优化没有实现，也不宣称它们是论文规定的必需模块。

## 实测：更平滑，但穿透没有整体修好

同245帧、490个手帧；分割IoU使用共享SAM3观测，不是真值。

| 指标 | 上一版continuous_v1 | 仅平滑coarse | 新关键帧优化＋插值 |
|---|---:|---:|---:|
| 手部可见IoU中位数 | 0.6646 | 0.6653 | 0.6662 |
| 关节帧间位移P95，mm | 19.90 | 7.28 | 8.53 |
| root相对关节二阶差分P95，mm | 13.68 | 1.68 | 2.04 |
| 最坏采样穿透，mm | 8.47 | 8.39 | 8.38 |
| 穿透>1mm手帧数／490 | 197 | 266 | 256 |
| 最近指尖到物体距离中位数，mm | 5.16 | 1.88 | 1.47 |
| 指骨相交指次数 | 218 | 327 | 242 |

**结论：运动跳变明显减小，指尖更接近物体，但穿透手帧数比上一版更多，不能宣称整体重建质量改善。** 距离变小也可能因为穿透；平滑程度不是三维准确率。coarse对照显示，大部分平滑收益来自前处理，不能全归因于接触优化。门控／回退仍会使部分关键帧不更新，插值也会重新引入碰撞。

## SAM3.1：仍阻塞，未使用

官方仓库 `facebook/sam3.1`，revision `daa63191845a41281374e725f4c9e51c7a824460`，文件 `sam3.1_multiplex.pt`。本机无HF凭据，官方权重请求返回401。记录见run内 `sam31_access.json`。

请在本机取得官方访问许可并执行 `hf auth login`，或提供已下载的本地权重路径；不要在聊天中发送token。当前没有SAM3.1推理结果、独立SAM3.1环境或新SAM3.1部件／桌面掩码。检查入口只是可用性检查，不能冒充推理：

```bash
.venv-moge3/bin/python scripts/check_sam31_access.py
# 授权后可下载；仍需建立Python>=3.12的正式推理环境和分割入口
.venv-moge3/bin/python scripts/check_sam31_access.py --download
```

## SAM3D／原版FoundationPose独立部件诊断

已新建 `.venv-object`，使用本工程源码快照，独立编译PyTorch3D、FoundationPose C++／CUDA扩展，未导入旧venv二进制。只读引用本机已有许可权重及CUDA、Boost／Eigen工具链；FoundationPose不是FoundationPose++。本地适配包括C++17、PyTorch2.7的 `scalar_type()`、Boost include目录与本地扩展搜索路径。

已实际执行新的SAM3D推理，生成底座、连杆、托板三个刚性部件：

| 部件 | 输入源帧 | 原生成面数 | 跟踪面数 |
|---|---:|---:|---:|
| base | 322 | 420100 | 40000 |
| arm | 80 | 236092 | 40000 |
| tray | 232 | 323054 | 40000 |

输入为本run缓存的MoGe-3点图，在旧桌面对齐和已知CAD尺度下转换；不使用旧SAM3D生成网格。部件掩码来自**CAD可见部件分配∩旧SAM3物体掩码**，不是SAM3.1分割，也不是独立于CAD的物体恢复。没有帧满足≤5%遮挡的代理条件，明确回退到最大可见面积帧；三个选定帧遮挡代理约19.3%、16.3%、14.5%。无法宣称符合论文的低遮挡选帧条件。

三个部件的逐帧FoundationPose均已执行完毕。原版 `register(..., iteration=5)` 使用每帧掩码和完整252旋转假设，不用关键帧停留／轨迹插值冒充逐帧估计。托板已完成的第232帧单帧测试被显式复用，避免重复估计。

| 部件 | 有限位姿帧／245 | 部件掩码IoU中位数 | 原始旋转步长P95，度 | 相邻帧原始旋转>90°次数／244 |
|---|---:|---:|---:|---:|
| base | 245 | 0.7822 | 124.40 | 14 |
| arm | 245 | 0.4167 | 172.53 | 33 |
| tray | 245 | 0.6699 | 179.83 | 85 |

对应平移步长P95为14.18／43.88／8.88mm，最大为60.73／111.19／55.35mm。这里的IoU是生成网格完整投影对可见部件控制掩码的代理指标；掩码不是三维真值，也没有把遮挡后的生成物体可见部分单独分离。原始旋转跳变没有按物体对称性作等价折叠，不能直接解读成同次数的真实物理翻转。**连杆拟合较差，位姿存在严重对称歧义；程序返回有限结果不代表跟踪质量通过。**

第200帧人工检查：底座和托板的投影大致覆盖对应部件；连杆却横置在上铰链附近，掩码IoU仅0.011，明显没有恢复真实的竖直连杆。该失败保留在逐部件与组合视频中，不以平滑或回填隐藏。

物体诊断组合视频也覆盖245帧、30fps、8.167秒；每帧直接使用对应源帧的原始注册位姿。固定正／侧视图可见中段部件脱节、连杆离开真实连接位置；原图叠加看似接近不代表三维机制成立。

已按原版FoundationPose的深度腐蚀＋双边滤波重算全部245帧的部件有效深度门控；base／arm／tray最小有效像素数为5540／1235／3974，均远大于4，没有把滤波后不足4像素的原版早退冒充五轮细化。逐帧计数与输入hash保存在run的 `object_diagnostics/depth_gate_audit.json`；最终核验复用该缓存时重新校验输入hash，不重复深度滤波。

**物体最终完整性核验通过，质量验收不通过。** 三部件各245帧均返回有限、符合SO(3)的位姿；来源hash、网格中心变换、逐部件和组合视频PTS、原版深度滤波门控、冻结基线hash均通过。完整性仅说明产物可追溯、时间轴正确，不证明物体三维姿态准确或恢复了铰链。

环境与输入审计：[独立运行环境及本地权重hash](envs/object_runtime_audit.json)、[源码适配diff](envs/object_revision_patches.diff)、[依赖锁定](envs/object-revision-resolved.txt)。SAM3D报告的上游revision仅作参考，实际本地权重身份以审计hash为准。

**这些生成部件没有铰链一致性约束，也尚未用于主视频的手部接触优化。** 独立6D位姿会有对称翻转、部件脱节或重叠，不能把三份刚体轨迹拼接就称为已恢复可展开支架。

## 缓存、核验与重启恢复

- 主视频的MoGe-3、WiLoR、trusted放置和CAD缓存只读复用 `continuous_v1`，不是本轮再次推理，也没有使用冻结旧基线的手部轨迹初始化。
- `cache_provenance.json`记录输入副本来源和hash，`frames/pointmaps`为只读用途的原run软链接。原run、原环境、两套冻结基线均不覆盖。
- 已核验245帧、每手49关键帧、首尾、源时间戳、关键帧参数保真、有限数值、全部MANO参数—网格往返与视频PTS。新插值网格往返误差为0；关键帧优化缓存误差<6e-8m。
- 最终28项测试全部通过（含新增三部件覆盖／网格坐标／深度门控、物体视频／原始跳变统计与托板smoke精确复用测试）；`compileall`通过。完整性通过不等于质量验收通过；冻结基线不提升、不替换。
- 主机重启后视频／手部缓存仍完整；SAM3D零字节输出保存在 `object_diagnostics/sam3d/tray_pre_restart_empty` 后恢复生成。汇总由有效490条逐帧评估记录重建，没有重跑已完成的手部推理、优化或评估。一个全NUL的测试文件保留为 `.py.restart_corrupt` 后恢复测试。JSON写入增加fsync，降低再次重启时产生空报告的风险。

## 新run复跑入口

以下以新名称运行，不能对现有已完成目录直接重复执行：

```bash
.venv-refine/bin/python scripts/adaptive_revision.py prepare --run adaptive_repeat
.venv-refine/bin/python scripts/refine_pilot.py --run adaptive_repeat --initial coarse --contact-model paper_proxy --keyframes temporal/keyframes.npz
.venv-refine/bin/python scripts/adaptive_revision.py restore --run adaptive_repeat
.venv-refine/bin/python scripts/render_adaptive_comparison.py --run adaptive_repeat
.venv-refine/bin/python scripts/evaluate_pilot.py --run adaptive_repeat --stages coarse refined_adaptive --new-only
.venv-refine/bin/python scripts/validate_adaptive.py --run adaptive_repeat
.venv-refine/bin/python scripts/prepare_object_diagnostics.py --run adaptive_repeat
source scripts/object_revision_runtime.sh
.venv-object/bin/python scripts/generate_revision_sam3d.py --run adaptive_repeat --parts base arm tray
.venv-object/bin/python scripts/track_revision_foundationpose.py --run adaptive_repeat --part base
.venv-object/bin/python scripts/track_revision_foundationpose.py --run adaptive_repeat --part arm
.venv-object/bin/python scripts/track_revision_foundationpose.py --run adaptive_repeat --part tray
.venv-refine/bin/python scripts/render_generated_objects.py --run adaptive_repeat
.venv-object/bin/python scripts/validate_object_diagnostics.py --run adaptive_repeat
.venv-refine/bin/python -m pytest tests -q
```
