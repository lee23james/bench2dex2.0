# 当前框架与代码地图

最新实际组件与数据流见[CAMERA_REPLACEMENT_PIPELINE.md](CAMERA_REPLACEMENT_PIPELINE.md)。已完成真正MoGe-2→3相机替换及双分支下游重跑；SAM3D与CAD线分开，旧额外pointmap平移是失败诊断。较早HOI组件对照见[HOI_METHOD_COMPARISON.md](HOI_METHOD_COMPARISON.md)；retarget仍暂停。

当前实现根目录是 `/home/guagua/bench2dex2`。桌面工作目录 `/home/guagua/Documents/ChatGPT/bench2dex2.0` 是另一目录；本文描述前者的实际代码与产物。

当前框架把手机支架视频变成带置信度、接触候选与仿真回放的任务参考。已完成的是**视觉重建和任务参考准备**，以及官方刚体示例的MuJoCo4重定向兼容短测。新增GeoCalib与Sharpa双手接触动力学分支，固定底座减速任务通过当前验收；自由底座稳定、RL、policy和实机尚未通过。最新改动见[接触实验](CONTACT_DYNAMICS_EXPERIMENT.md)。

## 数据如何流动

```mermaid
flowchart TD
 V[单目视频] --> S[SAM3 可见区域与实例跟踪]
 V --> H[HaWoR detector与时序网络]
 H --> C[masked DROID与Metric3D相机链路]
 C --> I[infiller补整手漏检时段]
 I --> M[独立MANO输出与固定手形适配]
 V --> T[BootsTAPIR二维点轨迹与可见性]
 A[已有支架CAD及人工特征/LK初始轨迹] --> P[部件对应与两轴轨迹优化]
 T --> P
 M --> F[手姿态 接触 碰撞 时序联合拟合]
 S --> F
 P --> F
 F --> P
 F --> Q[图像对齐 连贯性 稠密碰撞检查]
 Q --> Z[冻结快照与校验清单]
 Z --> K[轨迹验收 接触候选 任务包]
 K --> R[MuJoCo回放与虚拟关节伺服动态探针]
 K --> G[GeoCalib统一坐标检查]
 G --> B[Sharpa双手IK与有限力接触MPC]
 B --> D[固定底座已通过 自由底座稳定待修正]
```

SAM3输出可见掩码，不能直接确定隐藏指节。BootsTAPIR输出二维观测，部件三维点来自与CAD的对应。HaWoR/infiller输出模型估计，不能将填补后的手当作观测真值。接触标签也主要来自拟合几何和预设相位。

## 当前目录结构

```text
bench2dex2/
├── README.md                         当前入口
├── docs/
│   ├── CURRENT_FRAMEWORK.md           本文：结构与职责
│   ├── REPRODUCE_CURRENT_PIPELINE.md   复现、依赖、结果与限制
│   ├── repro_inputs/                  当前运行所用scene配置副本
│   ├── runtime_patches/               HaWoR/DROID/lietorch兼容补丁
│   └── history/                       旧README，保留历史上下文
├── scripts/                           当前实验与任务打包入口
├── src/bench2dex2/                     基础组件及早期原型
├── configs/                           视角专属人工特征、相机与接触先验
├── assets/phone_stand_v5/
│   ├── design.json                    尺寸、轴、质量/摩擦假设
│   ├── mechanism.py                   分部件正向运动学
│   ├── PARAMETERS.md                  参数来源与估算说明
│   └── generated/                     MJCF、STL等资产
├── third_party/do-as-i-do/             固定版本官方流程及子模块
├── weights/                           官方/镜像权重与下载校验记录
├── data/raw/                          原始视频
├── outputs/                           手检测、身份及二维点缓存
├── runs/                              实验、报告、视频、冻结任务包
├── envs/                              环境说明与当前版本清单
├── tests/                             几何、场景配置、碰撞与可见性检查
├── .venv/                             常规视觉、拟合及pyrender环境
├── .venv-hawor/                       完整HaWoR独立环境
├── .venv-sim/                         MuJoCo 4.0.1独立回放环境
└── .cuda-build/                       CUDA12.8编译工具链
```

## 最常用入口

|代码|负责什么|主要输出|
|---|---|---|
|`reprocess_phone_stand_sam3.py`|单帧提示、双手/支架实例传播；重叠掩码保留并另存拟合版本|`runs/official_components_reprocess/sam3/`|
|`track_phone_stand_bootstapir.py`|48个全片点轨迹、可见性；保持源帧编号|同目录`bootstapir/`|
|`run_hawor_chain.py`|detect、inference、slam、infiller、export五个上游阶段|`runs/articulated_temporal_reprocess/hawor/`|
|`fit_articulated_tapir.py`|锚帧CAD射线对应，联合两轴/微小手平移/弱接触；时间与角度约束|`object_final/object_track.npz`、部件轨迹与报告|
|`prepare_mesh_contact_targets.py`|按配置相位从真实CAD三角面采样接触目标|`contact_targets.npz`|
|`prepare_asset_sdf.py`|构建部件局部有符号距离场与相机变换|`asset_sdf/`|
|`refresh_articulated_constraints.py`|CAD不变时复用局部SDF，更新新关节轨迹的逐帧变换|新运行目录的`asset_sdf/`|
|`initialize_contact_shift.py`|把联合拟合的手平移提议用于下一轮初始化|`contact_initialized.npz`|
|`refine_hawor_mesh.py`|重投影、可见掩码、MANO先验、接触、碰撞、桌面、全部关节连续性优化|`final/refined/hand_meshes_camera.npz`|
|`mesh_scene_config.py`|解析scene、接触相位、帧选择、输入hash和可见性筛选|被拟合/渲染/检查共同使用|
|`hand_collision.py`|网格表面采样、SDF查询及碰撞惩罚|被优化器和测试复用|
|`audit_finger_temporal.py`|逐指节旋转变化和角加速度；不把平滑当作准确性|`finger_audit.json`|
|`check_dense_hand_object_alignment.py`|手顶点、边中点、面中心到闭合部件的穿透与接触距离检查|`dense_audit.json`|
|`render_hand_object_meshes.py`|原图、投影叠加、固定三维视角及GLB/HTML查看器|`final/render/`|
|`run_articulated_hawor_reprocess.sh`|串联当前完整HaWoR、部件拟合、手部拟合与检查|当前重建主驱动；依赖已有输入/scene|
|`audit_phone_stand_gravity.py`|官方GeoCalib聚合、重力差异与完整坐标变换|`runs/gravity_audit/`|
|`phone_stand_contact.py`|共享支架、双手IK、有限力碰撞、原生MuJoCo4 MPC与视频|`runs/phone_stand_contact_dynamics/`|
|`summarize_contact_dynamics.py`|实测汇总、图表、源码hash与冻结文件校验|同目录`summary.json`、`measured_results.md`|
|`build_phone_stand_task.py`|freeze、analyze、replay三个阶段；保留原始冻结结果|`runs/phone_stand_task_v1/`|

上表代码均位于`scripts/`。脚本目前针对手机支架实验，存在固定路径、锚帧200、源帧80–324、特定接触相位等假设；尚未整理成通用多任务SDK。

## src层与历史代码

`hand_tracking.py / hand_identity.py / retrack_hands.py`负责MediaPipe关键点和时序身份；这些二维点仍参与当前拟合。`articulated_feature_fit.py`负责斜前方视角的人工特征、局部LK与初始两轴拟合。`depth_inference.py / depth_diagnostics.py`提供MoGe-2深度/内参与诊断。

`object_tracking.py`是侧面视角的早期物体轨迹实现；`assemble.py / preview.py / import_hawor.py`是早期参考包组装、查看与导入接口。`run_phone_stand.py`仍运行早期侧面原型，不能当作当前完整流程入口。`infer_hawor_mesh.py`曾是核心网络适配推理入口，目前其checkpoint安全加载、canonical MANO表示和投影函数仍被使用；当前初始化姿态来自新运行的完整HaWoR链。

`reset_left_root.py / reset_left_pose.py / audit_palm_orientation.py / check_left_silhouette.py`主要服务早期左手翻转诊断，部分有固定旧输出路径。`run_segmentation.py / export_meeting_segmentation.py`服务SAM2及组会展示，旧SAM2关键帧也用于SAM3锚帧提示。不要将这些历史脚本单独运行得到的结果当作最新冻结版。

## 数据接口

|数据|关键字段与约定|
|---|---|
|手网格NPZ|`frame_indices`、`timestamp_s`、`vertices_camera_m[N,2,778,3]`、`joints_camera_m[N,2,21,3]`、每手旋转/shape/平移、`camera_K`；手顺序left/right|
|支架NPZ|全410帧，`object_joint_q_rad[410,4]`顺序下轴、上轴、左右钩；钩角未知为NaN；`camera_T_world`把世界点变到相机系|
|TAPIR NPZ|点ID、二维轨迹、置信度、可见性与源帧编号；未修改为拟合后的观测|
|部件点NPZ|14点的部件名、局部坐标、模型三维位置/投影、原始二维观测和可见性|
|scene JSON|视频、二维tracker、对象轨迹、手初始化、资产、接触相位和输出路径；默认相对仓库根目录|
|任务包JSON|相对路径引用快照、参考动作、接触候选、视觉复核及仿真模型；单位m/rad/source seconds|

上下游必须按源帧ID和时间戳对齐；不能仅按数组长度裁剪。新的轨迹诊断应读新报告，旧object NPZ中的部分feature诊断字段仍是初始轨迹证据。

## 与官方Do As I Do的边界

已实际使用SAM3、BootsTAPIR、HaWoR detector/网络/infiller、DROID/Metric3D与独立MANO。相机内参继续采用MoGe-2估计，支架使用已有分部件CAD。SAM3D/Fast-SAM3D权重虽已下载，本任务没有执行其单刚体生成/跟踪。GeoCalib已在独立环境接入新接触分支。

旧任务包的几何回放与虚拟伺服探针不施力；新增接触分支已使用Sharpa碰撞与有限力控制，且删除支架代驱动。官方后续`retargeting/`采用mink IK与MuJoCo Warp采样式MPC，仓库固定MuJoCo3.4.0/特定Warp版本。独立`.venv-retarget-mj4`通过数据接口兼容层完成了示例IK、稠密/稀疏GPU及12步MPC测试；新铰接任务使用原生CPU rollout适配，未沿用该固定Warp优化器；固定底座通过，自由底座失败。详见[MuJoCo4兼容记录](MUJOCO4_RETARGETING_COMPATIBILITY.md)。
