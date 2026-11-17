# 新增接触驱动分支

GeoCalib、Sharpa双手IK和原生MuJoCo4铰接MPC的最新命令与实测见[CONTACT_DYNAMICS_EXPERIMENT.md](CONTACT_DYNAMICS_EXPERIMENT.md)。固定底座连续减速任务通过，自由底座稳定未通过。下文描述此前视觉冻结版及其伺服回放，历史的“未调用/未完成”限定于该版本。

# 手机支架当前流程：工作记录与复现

本文件对应已冻结的`phone_stand_reconstruction_v1`与任务包`runs/phone_stand_task_v1`。结构解释见[CURRENT_FRAMEWORK.md](CURRENT_FRAMEWORK.md)。所有命令在`/home/guagua/bench2dex2`下运行。

## 已完成工作与版本演进

1. 整理已有v5支架资产、侧面视频与斜前方视频。两段视频是不同演示，未当作同步双目。
2. 建立MediaPipe二维点、左右手身份、人工物体特征/LK及已知机构拟合的初始参考；加入MoGe-2相机/深度诊断。
3. 接入HaWoR核心网络，早期使用checkpoint内MANO缓冲适配；加入手表面、接触及SDF碰撞优化。SAM2制作过组会展示视频。
4. 修复渲染器逐帧自动居中造成的假抖动；进一步确认优化器会破坏稳定的左腕朝向，加入原始朝向信任范围和掩码拟合。
5. 补齐SAM3、SAM3D/Fast-SAM3D共享权重、独立MANO左右模型、BootsTAPIR、DROID及Metric3D权重。下载与安全元数据读取不等于运行推理；SAM3D两条路径当前未运行。
6. 真正运行SAM3与BootsTAPIR。第一轮物体提示点集中在底座，纠正为分散到整个支架可见部分；保留失败对照。TAPIR输出48点，其中16个支架点里14个建立CAD对应：底座7、连杆2、托板5。
7. 新建CUDA12.8编译工具链，构建DROID/lietorch/PyTorch3D，修复上游目录变量、dtype、末帧切片与Torch分派兼容问题。运行完整410帧HaWoR链路，使用detector新裁剪框、独立MANO、masked DROID/Metric3D及infiller。
8. 发现后处理放大了指节抖动，加入全部腕/指节旋转的时序代价、可见掩码观测筛选，并统一候选选择和优化目标。交替拟合手网格、两轴角度及弱接触。
9. 用户接受视觉效果后，冻结79文件快照并验证hash。生成轨迹验收、15段逐指接触候选、12帧粗粒度视觉复核、任务包、MuJoCo4.0.1几何回放和虚拟伺服动态探针。

外部API曾尝试用于辅助分析，返回502；当前关键产物来自本机实际推理/优化。复现命令不需要API密钥或用户账号。历史聊天中的凭据不应写入配置。

## 三种复现范围

### A. 查看/回放冻结结果——最小依赖路径

下载或复制`runs/phone_stand_task_v1/phone_stand_task_v1.zip`并解压后，`task_package.json`是数据入口，`simulation/replay.xml`通过相对路径引用快照网格。直接查看`simulation_replay.mp4`、`contact_review_sheet.jpg`和报告即可。

在原项目目录校验、重新分析、重新回放：

```bash
cd /home/guagua/bench2dex2
.venv/bin/python scripts/build_phone_stand_task.py freeze
OPENBLAS_NUM_THREADS=4 .venv/bin/python scripts/build_phone_stand_task.py analyze
MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OPENBLAS_NUM_THREADS=4 \
  .venv-sim/bin/python scripts/build_phone_stand_task.py replay
```

已存在的冻结快照只校验、不覆盖；analyze/replay会重写快照之外的派生报告和回放。后两步不会自动重建人工视觉复核、任务包汇总说明与分享zip；这些报告整理产物保留在当前任务包中。

独立新回放环境的安装配方如下；已有环境实际运行通过，该配方在另一台干净机器上未重新测试：

```bash
uv venv --python 3.11 .venv-sim
uv pip install --python .venv-sim/bin/python \
  mujoco==4.0.1 PyOpenGL==3.1.10 numpy==2.4.6 \
  av==18.1.0 opencv-python-headless==5.0.0.93 trimesh==5.2.1 scipy==1.17.1
```

MuJoCo渲染需要可工作的EGL/显卡驱动。仿真环境独立，避免其OpenGL/NumPy依赖影响原来的pyrender环境。

### B. 当前机器上重跑视觉推理与拟合

以下依赖现有权重、人工输入与旧基线文件，不是只给新视频就能运行的通用脚本。重跑将更新实验目录；冻结快照不会被覆盖。

```bash
cd /home/guagua/bench2dex2
.venv/bin/python scripts/reprocess_phone_stand_sam3.py
.venv/bin/python scripts/track_phone_stand_bootstapir.py

# 驱动依赖的scene配置在文档目录也保存了一份。
mkdir -p runs/articulated_temporal_reprocess
cp docs/repro_inputs/newhand_scene.json runs/articulated_temporal_reprocess/
cp docs/repro_inputs/final_scene.json runs/articulated_temporal_reprocess/
bash scripts/run_articulated_hawor_reprocess.sh
```

驱动按detect→inference→slam→infiller→export执行HaWoR，再进行新手拟合、部件轨迹/接触拟合、接触平移初始化、重新生成约束、最终手拟合、渲染与稠密检查。上游会复用已有`model_tracks.npy`或`frame_chunks_all.npy`；普通重跑可能命中缓存。若要求重新计算这些阶段，应先归档当前运行目录并在副本中清理相应缓存；不要删除冻结快照。

阶段入口示例：

```bash
.venv-hawor/bin/python scripts/run_hawor_chain.py detect
.venv-hawor/bin/python scripts/run_hawor_chain.py inference
LD_LIBRARY_PATH="$PWD/.cuda-build/lib:${LD_LIBRARY_PATH:-}" \
  .venv-hawor/bin/python scripts/run_hawor_chain.py slam
.venv-hawor/bin/python scripts/run_hawor_chain.py infiller
.venv-hawor/bin/python scripts/run_hawor_chain.py export
```

主要运行依赖：

|输入|用途|
|---|---|
|`data/raw/phone_stand_oblique.mov`|410帧、960×540、30fps，当前主视频|
|`assets/phone_stand_v5/`|几何、两主轴及两个未知钩轴、质量/摩擦估计|
|`configs/phone_stand_oblique_annotations.json`|视角专属人工特征、初始机构拟合及检查点|
|`outputs/phone_stand_oblique/hands_temporal.npz`|二维点及身份，用于后续拟合|
|`runs/oblique_reconstruction/object/object_track.npz`|人工特征/LK初始两轴轨迹；TAPIR优化的先验|
|`runs/oblique_reconstruction/hawor_raw/hand_meshes_camera.npz`|旧文件提供帧/面拓扑/相机约定；完整链路的新姿态并非复用其旧姿态|
|`runs/group_meeting_20261112/oblique/masks.npz`|SAM3源帧200提示点的旧SAM2种子|
|`runs/api_collision_repair/asset_sdf/`|同一CAD的0.75mm局部SDF缓存|
|`runs/articulated_temporal_reprocess/object/object_track.npz`|新手初次拟合的对象参考；最终轨迹随后交替优化生成|

初始斜前方轨迹由`src/bench2dex2/articulated_feature_fit.py`产生，MediaPipe及MoGe相关入口见框架地图。旧掩码包含人工检查步骤，仍是复现输入的一部分。当前文档没有把这些人工步骤包装成自动重建。

### C. 新机器重建完整环境

本机完整流程已运行；从空目录到最终结果的跨机一键安装尚未验证。`envs/current/*.json`记录实际包版本，属于环境清单，继承环境中可能有无关软件，不能直接当作可移植安装锁文件。

|环境|已运行版本/职责|
|---|---|
|`.venv`|Python3.11.18、NumPy1.26.0、Torch2.7.0+cu128、AV18.1.0、trimesh4.5.1、pyrender0.1.45；视觉/拟合/审计|
|`.venv-hawor`|Python3.10、Torch2.7.0+cu128；完整HaWoR和已构建CUDA扩展；实际清单见envs/current|
|`.venv-sim`|Python3.11.18、MuJoCo4.0.1、PyOpenGL3.1.10、NumPy2.4.6；回放与动态探针|
|`.cuda-build`|CUDA12.8.93工具链；本机系统CUDA13.2未直接用于Torch2.7/cu128扩展构建|

先取得官方固定版本子模块及权重。遵守MANO/SAM相关许可要求，MANO文件需要用户自行取得授权。下载校验记录在`weights/manual_downloads/`及`weights/remaining_hoi/download_verification.json`。

HaWoR补丁见`docs/runtime_patches/`。DROID目标架构由`TORCH_CUDA_ARCH_LIST=8.9`选择4090，lietorch使用`scalar_type()`兼容Torch2.7。构建需包含`.cuda-build/targets/x86_64-linux/include`及该环境下`nvidia/*/include`，并设置CUDA_HOME、MAX_JOBS。PyTorch3D实际源码commit为`8698dfb41d95aae8bba89445bb34cedc7c2538f6`；模块版本见运行provenance.json。不要在已应用补丁的子模块上再次盲目apply同一补丁。

## 权重与实际调用

SAM3、BootsTAPIR、HaWoR、detector、infiller、DROID、Metric3D、独立MANO已实际调用。MoGe-2内参估计沿用已生成结果。SAM3D/Fast-SAM3D已下载共享权重，但本次铰接任务继续使用已有CAD，未执行对象生成/刚体跟踪；其DINOv2/MoGe辅助权重与完整推理环境不能据此认定已齐备。GeoCalib未调用。

## 当前结果与验收

动作段为源帧80–324，共245帧。最终手指逐帧转角95分位左/右为2.82°/3.54°，超过15°的逐指节时间步均为0；上一版分别有582/200次。有限表面采样的支架穿透最大值为左0、右0.493mm；左手仍可低于假定桌面2.55mm。平滑与低采样穿透不能证明隐藏姿态准确或无任何三角面相交。

两轴轨迹在0–100°模型限位内。检查帧170有一个特征误差15.6px；315–324帧手已离开时关节参考仍变化约-2.87°/+3.16°，可能含漂移。因此任务目标采用298–309稳定区间中位数约75.49°/60.28°，验收为有条件通过。

接触候选15段，结合12个关键帧做过手—部件关系的粗复核。逐指接触、隐藏接触与力仍未确认。完整HaWoR的infiller主要补整手漏检区间；不能将其理解成每根遮挡手指都有真实恢复结果。

MuJoCo4.0.1运行245帧几何回放及动态积分。固定底座、锁定未知钩角，用虚拟关节伺服器时，下/上轴RMSE约1.47°/0.70°，最大误差4.45°/2.07°。视频中手骨架不参与碰撞/施力；没有完成机器人或接触驱动可行性验证。

完整HaWoR导出的独立MANO网格另行保留。优化适配包用每手中位数shape固定手形，并使用canonical-right/镜像左手表示；与逐帧shape输出的最大顶点差为左8.3mm、右18.1mm，属于表示/形状变化，不能称作真值误差。旧bbox等辅助字段不能代表新detector记录，新记录见hawor/tracks_0_410/。

## 产物与验证入口

- 最新重建：`runs/articulated_temporal_reprocess/final/render/hand_object_meshes.mp4`
- 新姿态：`runs/articulated_temporal_reprocess/final/refined/hand_meshes_camera.npz`
- 对象轨迹：`runs/articulated_temporal_reprocess/object_final/`
- 冻结任务包：`runs/phone_stand_task_v1/task_package.json`
- 快照校验：`runs/phone_stand_task_v1/snapshot/manifest.json`
- 仿真与验收：同目录`simulation_replay.mp4`、`trajectory_audit.json`、`simulation/dynamic_probe.json`、`validation.json`
- 分享包：`runs/phone_stand_task_v1/phone_stand_task_v1.zip`

既有验证：22项测试、2项subtests通过；最终重建及MuJoCo视频均完整解码245帧；79个快照文件逐个校验，未出现额外文件；仿真与CAD部件变换误差约6.1e-16。

```bash
.venv/bin/python -m pytest tests -q
```

下一阶段是目标机器人手的IK重定向，再做接触驱动优化。官方重定向依赖MuJoCo3.4.0与特定MuJoCo Warp commit，适合独立环境复现；当前MuJoCo4.0.1探针不等同于官方MPC已经跑通。当前没有机器人示范、RL训练集、policy或硬件评估结果。
