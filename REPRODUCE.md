# 复现总指南

目标是保存实验做法并在新主机继续研究。无需复制旧机模型；先恢复源码与必要输入，按需要建立对应环境和取得模型，再选一条 pipeline 执行。

## 1. 固定源码和环境

先按根 README 导出到主目录。推荐保留 `/home/guagua/bench2dex2`、`/home/guagua/adadex-hoi`、`/home/guagua/omnihoi-recon` 和 `~/supermimic_ws/{mjlab_research,supermimic}` 布局，避免原实验的绝对路径失效。

为选中的工程恢复第三方源码，例如：

```bash
cd ~/research-reproduce
python3 restore_dependencies.py --project bench2dex2 --target "$HOME"
# 按需另选 --project omnihoi-recon 或 --project adadex-hoi。
```

脚本只克隆记录的 commit 并应用实际源码补丁，不下载模型、不安装环境。已存在的依赖目录会拒绝覆盖；网络/权限或补丁失败时先检查报错，不要在半恢复目录重复盲目执行。

环境来源：`metadata/environments.json` 包含15个实际环境的 `pyvenv.cfg` 和 freeze；各工程的 `envs/`、requirements 和 lock 文件保留。先确认 Python/CUDA/PyTorch 与当前GPU匹配，再编译 DROID、lietorch、nvdiffrast 等扩展。freeze 是旧机清单，包含本地 editable 路径，不能原样当作跨机器一键安装锁文件。

主要隔离：Bench2Dex2视觉为 `.venv`，HaWoR为 `.venv-hawor`，MuJoCo4接触为 `.venv-retarget-mj4`；OmniHOI为 `.venv-moge3` / `.venv-refine` / `.venv-object` / `.venv-sam31`；AdaDex为 `.venv-hand` / `.venv-object`；SuperMimic使用自己的 Python3.13/uv 环境。NumPy1/2、不同Torch/CUDA扩展不能混到一个环境里。

## 2. 模型与数据：需要时重新获取

以下只列实际依赖及已有获取记录，不在本分支分发权重：

| 组件 | 获取与版本记录 | 安装目标/用途 |
|---|---|---|
| HaWoR、detector、infiller、DROID、Metric3D | [HaWoR环境记录](projects/bench2dex2/docs/HAWOR_ENVIRONMENT.md)、`projects/bench2dex2/weights/`中的下载验证JSON、`metadata/dependencies.json` | `run_hawor_chain.py`及固定上游HaWoR的权重路径；后续完整链路状态以当前复现说明为准 |
| MANO | [MANO官方来源](https://mano.is.tue.mpg.de/)、各工程配置中的 `mano_path` | 需自行取得相应模型；仅凭已有网格不能重新运行完整参数拟合 |
| SAM3、BootsTAPIR、SAM3D | 固定 Do As I Do 子模块、`projects/bench2dex2/weights/manual_downloads/`下载记录 | 分割/二维跟踪/独立物体生成；CAD主线不依赖SAM3D生成 |
| MoGe-1/2/3 | `projects/bench2dex2/docs/MOGE3_DEPTH_COMPARISON.md`、`projects/omnihoi-recon/scripts/download_moge.py` | 按对应配置选择模型和revision，勿将MoGe-3不同规模混用 |
| WiLoR、Dyn、FoundationPose | `projects/adadex-hoi/weights/`验证记录、`envs/source_versions.json`、`patches/` | `scripts/reproduce.sh` 和 `scripts/v2/reproduce.sh` 的相应阶段 |
| SAM3.1 | `projects/omnihoi-recon/scripts/download_sam31_modelscope.py`、`SAM31_MODELSCOPE_REPORT.md` | 保留诊断分支；现有掩码失败，不作为推荐重建基线 |
| GeoCalib | `CONTACT_DYNAMICS_EXPERIMENT.md` 和固定源码 | 官方加载器按需下载，输出重力聚合与坐标变换 |
| LAFAN1动作 | SuperMimic的README、`experiments/.../motion_manifest.csv`、固定mjlab/SuperMimic源码 | 按清单取得并转换40段动作，放入 `~/supermimic_ws/motions/lafan1/supermimic/`；本分支不附整套动作数据 |

原手机支架RGB视频和人工标注已保留。小型观测、初始化参考、CAD/SDF和冻结结果清单见 `metadata/reproduction_inputs.json`。全量pointmap、模型权重和每轮缓存不需要从旧机搬运。

## 3. Bench2Dex2视觉主线

顺序：RGB/人工输入 → SAM3与BootsTAPIR二维观测 → HaWoR detector/inference/SLAM/infiller/MANO → CAD两轴轨迹 → 时序/轮廓/接触/SDF拟合 → 渲染与数值审计。详细步骤见 [REPRODUCE_CURRENT_PIPELINE.md](projects/bench2dex2/docs/REPRODUCE_CURRENT_PIPELINE.md)。

准备好模型与环境后，按原复现入口执行：

```bash
cd /home/guagua/bench2dex2
.venv/bin/python scripts/reprocess_phone_stand_sam3.py
.venv/bin/python scripts/track_phone_stand_bootstapir.py
mkdir -p runs/articulated_temporal_reprocess
cp docs/repro_inputs/newhand_scene.json runs/articulated_temporal_reprocess/
cp docs/repro_inputs/final_scene.json runs/articulated_temporal_reprocess/
bash scripts/run_articulated_hawor_reprocess.sh
```

这是“准备好依赖和既有人工输入后”的重跑入口，不是任意新视频的通用自动恢复器。第一次跨机先逐阶段执行 `run_hawor_chain.py detect/inference/slam/infiller/export` 检查，再跑整条 shell。保留冻结快照，避免用新的失败输出覆盖参照；实验配置会将派生结果写在快照之外。

## 4. MoGe对照与真正相机替换

两者是不同实验。深度对照保持人手/CAD不动；真正相机替换必须重跑依赖新K的三维下游，不能只平移物体或改渲染焦距。

```bash
cd /home/guagua/bench2dex2
# 深度对照，详见 MOGE3_DEPTH_COMPARISON.md。
bash scripts/run_moge3_depth_comparison.sh
# 真正相机替换，先完成第3节的二维观测和HaWoR准备。
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 .venv-moge3/bin/python scripts/estimate_moge3_replacement_camera.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 .venv/bin/python scripts/run_camera_replacement.py
```

相机替换代码会读取原MoGe-2 `runs/oblique_reconstruction/depth/manifest.json` 生成控制组相机参数；`camera_estimates.npz`不需要从旧机找同名文件。两组各重跑14阶段，实测焦距757.166/751.040px，原冻结视觉基线未被替换。新机器数值可能受GPU/软件变化影响，需重新比较，不能只检查视频能否解码。

## 5. 接触动力学与IK

先读 [CONTACT_DYNAMICS_EXPERIMENT.md](projects/bench2dex2/docs/CONTACT_DYNAMICS_EXPERIMENT.md)。输入为已有冻结手物轨迹、CAD、接触候选及GeoCalib变换；这条分支可以先复用小型冻结结果，不必先跑全部视觉模型。

```bash
cd /home/guagua/bench2dex2
.venv-geocalib/bin/python scripts/audit_phone_stand_gravity.py
.venv-retarget-mj4/bin/python scripts/phone_stand_contact.py ik
.venv-retarget-mj4/bin/python scripts/phone_stand_contact.py ik --ik-mode balanced
.venv-retarget-mj4/bin/python scripts/phone_stand_contact.py ik --ik-mode native_comparison
.venv-retarget-mj4/bin/python scripts/phone_stand_contact.py hybrid
.venv-retarget-mj4/bin/python -m unittest discover -s tests -p test_contact_dynamics.py -v
```

物理执行的完整 `simulate`/`render` 参数、seed、对照和验收阈值在该实验说明中。固定底座减速连续任务通过；自由底座稳定失败；没有RL、S0或实机结果。最新官方IK两分支入口为 `scripts/retarget_frozen/run.py` 和 `render.py`，需要先重建MoGe-3/资产消融对应输入，不在空目录直接运行。

## 6. OmniHOI与AdaDex

OmniHOI的准备与9帧pilot入口：

```bash
cd /home/guagua/omnihoi-recon
.venv-refine/bin/python scripts/prepare_input.py --run pilot_repeat
.venv-refine/bin/python scripts/prepare_sdf.py
.venv-refine/bin/python scripts/run_pilot.py --run pilot_repeat --variant trusted
```

连续245帧及自适应选帧/接触修订命令分别见 `CONTINUOUS_REPORT.md`、`ADAPTIVE_REVISION_REPORT.md`。配置会读取Bench2Dex2观测和AdaDex冻结参考，需先按路径恢复这些小型输入。现有候选未整体优于冻结基线；SAM3.1的4项失败包括空掩码和缺失分支配置。

AdaDex：准备WiLoR/Dyn/物体环境及模型后，`bash scripts/reproduce.sh`运行第一轮对照；`bash scripts/v2/reproduce.sh`运行物体替换/独立AdaDex实验。详细来源、单目适配与冻结选择见其README。官方作者系统与这里的论文组件适配应分开描述。

## 7. SuperMimic

保留相邻工程布局。根据 `metadata/environments.json` 重建环境，并注意本机runner新增了 `swanlab` 依赖；它原先不是pyproject声明的一部分，重建时需要显式安装。CUDA13.0相关修改与完整uv.lock均已保留，按新GPU核对兼容性。

在动作数据准备好后，训练入口为：

```bash
cd ~/supermimic_ws/supermimic
WANDB_MODE=offline SUPERMIMIC_UPLOAD_WANDB_ARTIFACTS=0 \
  uv run src/supermimic/scripts/train.py SuperMimic-GenCoord-G1 \
  --motion_file "$HOME/supermimic_ws/motions/lafan1/supermimic/*.npz" \
  --num_envs 1024 --runner.run_name reproduce-lafan1 \
  --runner.max_iterations 320000 --runner.save_interval 4000 \
  --runner.wm.batch_size 512 --runner.policy.batch_size 1024
```

此命令根据保存的任务配置和当前入口字段整理，尚未在新主机启动；执行前用同一入口 `--help` 核对CLI。完整训练参数见保存的 `run_config.txt`，world model/policy各自默认值和学习率见源码配置。小测试先降低环境数/迭代数；完整重现实验再恢复记录的参数。

评估代码在 `~/supermimic_ws/experiments/evaluate_full_lafan1_v3.py`。它硬编码旧训练日期目录：先将 `CHECKPOINT_DIR` 改为本次训练目录，将 `OUTPUT_DIR` 改为新目录，再用SuperMimic环境运行。历史checkpoint不随本分支携带，需要重新训练；原runner仅保存actor/critic/world model，没有optimizer/RNG精确续训状态。当前 `latest-evaluation/` 已补齐81检查点×40动作的完整结果，统计与下一步泛化实验见 [进度报告](PROGRESS_AND_NEXT_STEPS.md#26-supermimic完整评估已结束接下来需要测试泛化)。

## 8. Bench2Dex、API/VLM、资产和其他实验

Bench2Dex的仿真、遥操、replay和policy命令见工程README；API/VLM接口、服务端与API key配置见 `policy/API_VLM/README.md`。密钥不随仓库保存。手机支架构建/几何与Isaac检查见 `experiments/phone_stand_asset/WORKFLOW_REPRODUCE.md`。

微波炉预实验的 `pilot.py`、`run_scene.py`、测试和文件审计位于 `projects/Documents/ChatGPT/bench2dex2.0/`；world model小实验位于 `projects/wm-learning/`。ManipTrans安装脚本与约束位于 `projects/maniptrans-setup/`，原上游commit记录在 `metadata/repositories.json`。

先跑选中pipeline的最小输入/短测，核对帧ID、坐标约定、指标和失败条件，再扩展实验。完整跨机重跑结果应新建实验目录并更新状态，不把历史的通过记录当成新主机已验证。
