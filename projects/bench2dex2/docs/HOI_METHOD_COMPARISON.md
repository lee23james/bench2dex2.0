# 原生HaWoR、现有拟合与官方MoGe手锚对齐对照

日期：2026-11-14。实际目录：`/home/guagua/bench2dex2`。

## 选择结果

**继续保留现有CAD轨迹＋拟合人手作为工作基线。** 本轮不替换79文件冻结快照，不恢复retarget。原生输出、锁指关节版和官方深度对齐候选都已实际生成并比较，它们没有提供足够稳定的整体改进。

这是对当前候选的工程选择，不表示遮挡手指已经恢复准确。SAM3和CAD约束已参与拟合，相关残差属于拟合诊断；没有人手三维真值。当前左手形态仍需要结合原视频检查。

## 先看视频

全部245帧，源帧80–324，原始30fps，没有机器人或减速：

- [原生与当前拟合直接对照](../runs/hoi_method_comparison/native_vs_current.mp4)：左列原生，右列现有拟合；上方源视频叠加，下方同一固定三维视角。
- [六阶段投影对照](../runs/hoi_method_comparison/stages_overlay.mp4)与[六阶段三维对照](../runs/hoi_method_comparison/stages_3d.mp4)：依次为native、native_median、adapter、first_fit、contact_shift、current。
- [官方深度对齐接入对照](../runs/hoi_method_comparison/alignment_overlay.mp4)与[对应三维](../runs/hoi_method_comparison/alignment_3d.mp4)：原生/当前CAD基线，加上以左右手为锚的共享相机候选。
- [原生、当前、锁住手指的三组对照](../runs/hoi_method_comparison/rigid_comparison.mp4)：三列依次native、current、rigid_only。

数值、输入hash与选择记录位于`runs/hoi_method_comparison/`，核心入口为`selection.json`、`stage_decomposition.json`、`alignment_report.json`、`object_observation_comparison.json`和`validation.json`。

## 实验一：左手变化从哪一步出现

比较了六个实际保存的阶段：

|阶段|内容|
|---|---|
|native|HaWoR detector/网络/SLAM/infiller后的独立左右MANO相机系输出|
|native_median|保持同一姿态，用独立MANO改为每手中位数shape，并对齐原腕位置；本轮重新运行|
|adapter|已有canonical-right／镜像左手的固定shape适配包|
|first_fit|第一次自定义重投影、轮廓、接触、碰撞和时序拟合|
|contact_shift|根据部件联合拟合提议，仅调整手的平移|
|current|当前冻结的最终拟合版本|

本轮从保存的infiller参数重新调用独立MANO，原生左右手回算与存档顶点最大坐标差均为0。没有重新跑HaWoR网络本身。

独立MANO中位shape与canonical适配包的最大顶点差：左约0.0024mm、右约0.0001mm，接近数值误差。因此，**左右手表示转换不是当前主要形态变化来源**；raw到adapter主要是固定shape带来的变化。

左手相对native的变化：

|阶段|顶点位移中位数mm|腕旋转变化中位数|手指关节旋转变化中位数|
|---|---:|---:|---:|
|native_median / adapter|约0.97|0°|0°|
|first_fit|约46.10|约19.83°|约18.13°|
|contact_shift|约45.36|约19.83°|约18.13°|
|current|约47.50|约19.91°|约20.98°|

第一次拟合的左腕旋转95分位到达20°限制；剔除整体平移和最佳刚性旋转后，仍有约10.1mm的顶点差异中位数。接触平移阶段没有改变手指姿态。**大部分姿态干预发生在first_fit，而非最后渲染或retarget。** 但“改动大”不等同于“错误大”，原生深度和姿态也有不确定性。

## 实验二：官方MoGe pointmap／手锚深度对齐

### 实际运行与官方代码边界

新下载并校验`Ruicheng/moge-vitl`的MoGe **v1**，不是沿用MoGe-2。模型revision为`ad326bfb61facd6c52b5a825bc1e34d7c97d9672`，SHA256为`da96b09a0485a3c45a5aa455e67743c8b4efc4dd8437c1f2aa93c2b4303d957f`。

245帧全部调用原版`get_pointmap_dir.run_pointmap`和原版SAM3D MoGe depth wrapper，`force_projection=False`、默认2500 tokens。模型、源码和相机记录见`pointmap_provenance.json`。这没有执行SAM3D生成或Fast-SAM3D跟踪，已有两轴CAD仍保留。

深度对齐直接调用官方`optimize_translation_scale.py`中的第一交点射线采样和标量最小二乘函数。其逻辑是：

1. 在手的可见掩码像素发射射线，取MANO正面首次交点。
2. 用这些像素对应的pointmap深度估计尺度`k`。
3. 根据pointmap中的手到物体相对向量，构造物体目标位置。
4. 沿现有物体平移方向求一个标量修正；不改变人手关节。

HaWoR是算法采用的尺度锚，不是真值。一个锚点可以把物体拉近该手，但不能同时修正两只手互相矛盾的深度。

必要适配：每帧先按现有两个关节角展开CAD，再进行对齐。已知CAD尺寸保持米制，因此采用官方支持的无`--ref-frame`重缩放模式，不改变网格尺度。两轴角度、手网格、相机姿态均不变，仅生成物体基座平移候选。没有把支架整件当作固定形状刚体。

源帧80–324必须显式映射到245帧数组索引0–244。原版main按源帧直接索引手数组，本轮独立核对为其准备了源帧槽位完整的输入；批量适配按frame_indices映射，避免直接传245帧数组造成错帧。

在源帧200将该帧CAD关节姿态烘焙为输入mesh，直接执行**未修改的官方main**，原生/当前手及左右锚点四组与适配计算对照，平移尺度误差均不超过`2.22e-16`；见`official_cli_equivalence.json`。

### 相机差异与八组候选

MoGe-v1全片焦距中位约814.21px，5–95分位789.37–873.37px；现有HaWoR/CAD固定焦距为757.17px。为避免静默混用，分别保存：

- `strict`：直接采用上游无ref模式的逐帧pointmap内参约定。
- `shared`：明确适配为现有HaWoR/CAD内参来构造/投影射线，pointmap预测不变；避免把已有手网格用另一套相机重新投影。

每种相机模式分别测试native/current手网格、left/right锚点，共8组245帧。当前没有以新的MoGe-v1焦距重跑整条HaWoR，这属于现有冻结参考上的组件对照，不能推断完整官方流程一定较差。

### 为什么没有直接采纳

在交互段源帧95–309，使用shared模式：

|对象候选|可见TAPIR点误差中位/P95 px|基座平移改变量中位mm|基座高度中位mm|
|---|---:|---:|---:|
|原CAD轨迹|4.27 / 18.19|0|0|
|原生左手锚|36.14 / 86.17|71.66|-25.10|
|原生右手锚|11.71 / 48.29|13.40|-1.09|
|当前左手锚|7.21 / 22.46|6.32|2.03|
|当前右手锚|5.20 / 25.83|5.76|0.66|

strict版本也没有整体优于原CAD。个别人工保留点误差有所改善，另一些变差；只有少量人工保留点，不能据此认证整体准确。

对齐虽然降低了它自己的pointmap目标残差，却会使基座偏离桌面或漂移。原生左锚在交互段让基座下降约25mm，不能作为真实的支架动作接受。全片释放阶段还有更大异常，原始结果均保留，没有静默平滑或删除。

可能原因包括可见物体区域随开合/遮挡而变化、白色薄部件深度不稳、锚手本身的深度误差及相机内参差异。这些是待进一步区分的解释，不作为已证实的单一根因。

## 补充对照：只调整整手刚体，不改手指

在现有拟合器增加默认关闭的`--lock-finger-pose`。开启后只优化根部旋转和平移，所有15个手指关节与输入完全相同。使用相同CAD、接触相位、可见掩码、时序项和700次迭代。实际导出检查左右手的指节旋转矩阵最大元素差均为0。

|指标|原生|当前拟合|锁指关节版|
|---|---:|---:|---:|
|左手可见掩码IoU中位|0.852|0.890|0.810|
|右手可见掩码IoU中位|0.634|0.682|0.683|
|左手接触候选距离中位mm|13.20|2.25|3.54|
|右手接触候选距离中位mm|20.89|3.97|13.62|
|左/右采样SDF最大穿透mm|4.65 / 7.03|0 / 0.36|0 / 1.51|
|左手低于假定桌面最大mm|39.70|2.55|3.58|

这些指标说明完全锁住手指会损害当前几何匹配，不能直接替换。下一轮应保留原生指姿作为先验，按可见性与置信度限制修改幅度，而不是全锁或允许遮挡指节自由扭动。

## 指标解释与验收边界

- IoU比较的是预测可见手区域与已有SAM3掩码。SAM3已参与拟合，属于优化残差，不是独立精度验证。
- 接触距离采用既有相位：左手最近五指尖、右手拇指/食指均值到对应CAD三角面的距离。它不是接触真值或接触力。
- 本轮穿透使用手顶点和面中心查询已有部件SDF。此前稠密精确三角面检查还包含边中点，数值不应混为同一个指标；有限采样不能认证无穿模。
- 桌面高度、CAD尺寸与相机仍有假设；固定基座约束受到源视频支持，但没有独立相机/桌面实测。
- 选择继续当前工作基线不等于批准进入机器人训练；本轮仍停留在HOI复核。

## 代码、环境与复现

|入口|作用|
|---|---|
|`scripts/hoi_native_shape_ablation.py`|独立MANO回算原生输出，隔离固定shape变化|
|`scripts/hoi_official_pointmaps.py`|原版MoGe-v1 pointmap推理及权重校验|
|`scripts/compare_hoi_methods.py`|阶段分解、八组手锚对齐、同相机视频与几何检查|
|`scripts/validate_official_hoi_alignment.py`|与原版官方main逐值核对|
|`scripts/refine_hawor_mesh.py --lock-finger-pose`|新增刚体对齐消融，默认流程保持原行为|
|`scripts/summarize_hoi_methods.py`|源图像观测检查、图表、选择与完整解码验证|

已有MANO、HaWoR缓存、SAM3掩码、CAD和新下载的MoGe-v1后：

```bash
cd /home/guagua/bench2dex2
bash scripts/run_hoi_method_comparison.sh
```

MoGe使用视觉`.venv`，独立MANO回算使用`.venv-hawor`。射线加速新增`embreex==4.4.0.post1`，版本记录在`envs/current/hoi_comparison.json`。限制BLAS/编码线程并预加载掩码，避免逐帧解压整段掩码造成不必要开销。

深度候选中的基座平移明确标记为推断值；父轨迹旧的重投影诊断字段被移除，新的残差只从本轮观测对照报告读取。

22项现有测试及2项subtests通过；5项接触环境测试在视觉环境中合并为1个跳过项，本轮没有运行机器人试验。8份对照视频均完整解码245帧，79文件冻结清单全部校验未变。MoGe权重、MANO参数、完整网格及pointmap保留本地，未在本轮上传外部服务。
