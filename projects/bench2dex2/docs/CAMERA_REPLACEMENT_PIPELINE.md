# 真正替换相机估计：MoGe-2 → MoGe-3

实验目录：`runs/moge3_camera_replacement/`。代码根目录 `/home/guagua/bench2dex2`。用户要求的是替换现有组件并重跑它的下游；不是额外增加物体平移。

## 先区分三个概念

- **SAM3**：视频二维分割，输出手/支架mask；不生成三维模型。
- **SAM3D Objects**：由参考图、mask及其深度条件生成三维物体网格/布局。
- **MoGe**：预测单目pointmap和相机内参；不是人手网格生成器，也不自动恢复支架关节。

“原生HaWoR/MANO版”指其中的人手来自HaWoR detector/网络/SLAM/infiller后的独立MANO输出，未做后续手部接触拟合。视频中的支架仍来自已有可动CAD与另外的两轴轨迹，不是HaWoR生成，也不是SAM3D生成。

## 当前CAD主线

```mermaid
flowchart TD
    V[同一视频：410帧；展示动作段80–324共245帧]
    V --> C[相机估计：原138帧采样与中位聚合<br/>MoGe-2替换为MoGe-3]
    V --> D[二维观测：detector框、SAM3 mask、BootsTAPIR轨迹]
    C --> K[统一固定K：fx=fy；OpenCV中心479.5/269.5]
    K --> H[重跑HaWoR运动估计、DROID/Metric3D、infiller、MANO]
    D --> H
    K --> O[重新标定CAD到相机的变换；拟合两轴轨迹]
    D --> O
    A[既有v5 CAD：形状、尺寸、轴心及限位] --> O
    H --> F[时序、轮廓、接触候选与碰撞拟合]
    O --> F
    F --> O2[重新关联TAPIR部件并联合两轴/接触优化]
    O2 --> F2[更新SDF变换和接触目标；最终手部拟合]
    F --> F2
    H --> R[原生手对比视频]
    O2 --> R
    F2 --> RF[拟合结果与几何质量检查]
```

原版MoGe-2在源帧0、3、6…408、409上共138帧推理，2500 tokens、fp16；取焦距中位数并保留小数3位，选定757.166 px。它是估计值，未经真实相机标定。新MoGe-3使用完全相同的RGB与138帧、相同token数/精度和聚合方式，运行原生3步稀疏细化，得到**751.040 px**。主点仍采用OpenCV像素中心479.5/269.5。两边都用固定焦距，未改成逐帧跳变的相机。

新的焦距必须进入HaWoR实际推理、SLAM/Metric3D、导出投影，以及CAD相机标定和后续拟合。只改渲染器焦距或文件名、沿用旧3D手与CAD投影是不完整的替换。

本实验保留两条相同脚本/seed/拟合参数的分支：`moge3/` 与 `moge2_control/`。后者复用旧MoGe-2相机估计，但同样重新运行三维下游，用来区分相机更换与新脚本/重跑的差异。原历史视频另外保留，不能把新控制实验称为逐字节恢复历史缓存。

初步TAPIR步骤以新相机下的新适配手为输入，再做第一次手拟合、最终TAPIR拟合和最终接触拟合。这是明确的一致重跑配方；历史主线经历过多轮增量优化，未假装重现每个历史中间迭代。原生视频始终使用新的upstream_meshes_camera.npz，不把拟合后的手冒充原生输出。

## 哪些重新运行，哪些复用

| 内容 | 本轮处理 | 原因 |
|---|---|---|
| MoGe-3相机 | 实际重跑原138帧 | 用户指定替换点 |
| detector二维框及身份 | 复用同一已检查的RGB观测 | 不依赖相机K，保持输入一致 |
| SAM3二维mask | 复用实际分割输出 | 图像及分割提示未变，不依赖K |
| BootsTAPIR二维点轨迹 | 复用实际跟踪输出 | 图像未变；三维部件对应会重算 |
| HaWoR运动估计、DROID/Metric3D、infiller、独立MANO导出 | 新目录重新运行 | 使用新焦距，不能借用旧三维结果 |
| CAD几何、尺寸、关节结构 | 复用 | 不因相机估计更换而重新造物体 |
| CAD相机外参、LK两轴拟合、TAPIR三维关联与两轴优化 | 重新运行 | 都依赖K和三维投影 |
| SDF部件局部体积网格 | 校验几何hash后复用 | CAD形状不变 |
| SDF逐帧变换、接触采样、两次手部拟合 | 重新生成/运行 | 依赖新相机与新轨迹 |
| SAM3D/Fast-SAM3D | 不属于本CAD主线 | 独立刚体实验，不能混用其旧布局 |
| retarget、仿真控制、RL | 未推进 | 当前仍在验证HOI |

复用二维观测并不等于复用旧的相机相关三维结果。每阶段的运行命令、用时及输出hash记录于两条分支各自的stages.json；完整结束后写execution.json。中断或失败不会写成已完成。

## 官方Do As I Do与SAM3D支线

本地官方 `third_party/do-as-i-do/reconstruction/README.md` 与 `run_pipeline.sh` 对应：

1. 视频解码，SAM3生成手/物mask。
2. SAM3D生成参考物体mesh/布局；MoGe预测相机及pointmap；HaWoR恢复人手；GeoCalib估计重力。
3. TAPIR估计运动观测；Fast-SAM3D跟踪整个刚体的6DoF。
4. 转换到统一相机坐标，再做手锚平移/尺度对齐与可视化。

手机支架是两轴铰接物体，因此当前主线用**已有分部件CAD＋关节轨迹**承担物体这一路，保留其他可用组件。它不是官方单刚体流水线的原样复现。官方脚本的HaWoR示例启用static_camera；本地旧CAD链实际使用masked DROID/Metric3D与infiller，本轮继续沿用旧链配置以控制变量。

此前另有真实SAM3D静态生成（帧80与240）以及245帧SAM3D/Fast-SAM3D物体替换实验，见 `/home/guagua/adadex-hoi/runs/methods_v2/README.md`。它们确实执行过，但未接入你选定的CAD版。不能用“没有重跑SAM3D”解释CAD主线的深度平移失败。

如果未来替换的是**SAM3D路线内部使用的MoGe条件或相机**，必须重新生成所有受该条件影响的布局/尺度/物体跟踪/最终对齐，必要时重建条件改变的mesh；不得把旧SAM3D布局配上新K直接渲染冒充完整重跑。本轮没有运行这条新MoGe-3/SAM3D组合。

## 上一轮做错的实验

`runs/native_hawor_moge2_vs_moge3/` 保持了旧K、原生手和关节角，却额外对整个支架做逐帧手锚pointmap平移。该步骤把支架移偏约44–48 mm，重投影误差变大。它已经标为 `alignment_regression_diagnostic_only`。

这一失败不等于“更换相机估计后重跑”的结果；本轮脚本没有调用 `optimize_translation_scale` 或该实验的物体候选。相关名称与状态已纠正。

## 复现入口

```bash
cd /home/guagua/bench2dex2
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 .venv-moge3/bin/python scripts/estimate_moge3_replacement_camera.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 .venv/bin/python scripts/run_camera_replacement.py
```

需要已有许可模型、原视频、二维观测与CAD/SDF。原版及已冻结快照保持不变，新运行全部写独立目录。MoGe-3权重、Triton兼容配置见 `docs/MOGE3_DEPTH_COMPARISON.md`。
