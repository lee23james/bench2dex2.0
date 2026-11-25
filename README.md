# 实验代码与复现入口

这个私有分支保存换机后继续实验所需的源码、实验说明、配置、复现 pipeline、环境版本、第三方补丁与少量必要输入。**不需要携带旧机的70.9GB离线包；不包含预训练权重、历史训练检查点或密集缓存。**模型需要时再按来源获取。

分支：`codex/reproduce-20261117`。旧的 `codex/migration-20261117` 是另一个完整现场归档，保留作可选参考，本分支不依赖它。

**[当前实验进度与后续实验建议](PROGRESS_AND_NEXT_STEPS.md)**：含已有结果、失败与限制、建议实验顺序，以及SuperMimic完整81检查点评估。

## 新机器从这里开始

```bash
git clone --depth 1 --single-branch --branch codex/reproduce-20261117 \
  git@github.com:lee23james/bench2dex2.0.git ~/research-reproduce
cd ~/research-reproduce
python3 restore_sources.py --verify-only
# 新机器已有同名工程时会拒绝覆盖。
python3 restore_sources.py --target "$HOME"
```

也可以直接浏览 `projects/` 下的源码和说明。导出脚本只复制文件，不会安装依赖、运行训练或下载模型；原各仓库的历史不随本轻量分支导出。原项目已有大量 `/home/guagua/...` 绝对路径，保留相同目录布局最省事；改用户名时按配置逐项调整路径。

**[复现总指南：阶段顺序、命令、输入、模型来源和已知限制](REPRODUCE.md)**。

## 项目索引

| 实验 | 说明入口 | 主要 pipeline |
|---|---|---|
| Bench2Dex2 手机支架主线 | [交接状态](projects/bench2dex2/HANDOFF.md)、[框架地图](projects/bench2dex2/docs/CURRENT_FRAMEWORK.md)、[主流程复现](projects/bench2dex2/docs/REPRODUCE_CURRENT_PIPELINE.md) | SAM3 → BootsTAPIR → HaWoR/MANO → 两轴CAD/接触拟合 → 质量检查 |
| Wuji 双手展开与残差 PPO | [环境与复跑命令](projects/bench2dex2/runs/phone_stand_ego/take_02/newton_wuji_kinematic_v1/results/thumb_execution_v1/README.md)、[训练与配对评估](projects/bench2dex2/runs/phone_stand_ego/take_02/newton_wuji_kinematic_v1/results/thumb_execution_v1/训练说明.md) | TopoRetarget + WiLoR 冻结参考 → Newton MJWarp 接触引导 → 右手残差修正 → 双轴展开与撤手 |
| MoGe 相机替换/深度对照 | [真正相机替换](projects/bench2dex2/docs/CAMERA_REPLACEMENT_PIPELINE.md)、[深度对照](projects/bench2dex2/docs/MOGE3_DEPTH_COMPARISON.md) | 相机估计替换后重跑相机相关下游；与单独深度平移实验分开 |
| 物理接触与官方 IK | [接触实验](projects/bench2dex2/docs/CONTACT_DYNAMICS_EXPERIMENT.md)、[最新IK报告](projects/bench2dex2/runs/frozen_moge3_astra_retarget/README.md) | GeoCalib → Sharpa/Mink IK → MuJoCo4 接触/MPC；官方IK另有独立入口 |
| OmniHOI | [工程说明](projects/omnihoi-recon/README.md)、[连续版](projects/omnihoi-recon/CONTINUOUS_REPORT.md)、[自适应修订](projects/omnihoi-recon/ADAPTIVE_REVISION_REPORT.md) | MoGe-3/WiLoR → 初始化 → 连续/关键帧重建与接触优化 |
| AdaDex/WiLoR/Dyn | [工程说明](projects/adadex-hoi/README.md) | WiLoR → Dyn S1 → 深度对齐；SAM3D/Fast-SAM3D 为物体支线 |
| Bench2Dex 与 API/VLM | [基础工程](projects/Bench2Dex/README.md)、[API策略](projects/Bench2Dex/policy/API_VLM/README.md)、[资产复现](projects/Bench2Dex/experiments/phone_stand_asset/WORKFLOW_REPRODUCE.md) | 仿真/遥操/策略评估、API观测、可动资产构建 |
| SuperMimic | [官方入口](projects/supermimic_ws/supermimic/README.md)、[本机训练配置](projects/supermimic_ws/experiments/lafan1-full-baseline-4090-run01-20261115-204004/run_config.txt)、[评估代码](projects/supermimic_ws/experiments/evaluate_full_lafan1_v3.py) | 动作数据 → world model/policy 联合训练 → 逐动作评估 |
| 微波炉预实验 | [实验说明](projects/Documents/ChatGPT/bench2dex2.0/experiments/microwave_open/README.md) | pilot / scene 脚本与测试 |
| World model 学习实验 | [自动微分](projects/wm-learning/01_autograd)、[world model](projects/wm-learning/02_world_model) | 小型可重复训练与梯度/数据分布对照 |

## 保存了什么

- 每项实验的实现、配置、主要报告、指标、失败结论和后续计划。
- 15套环境的实际版本：`metadata/environments.json`；项目自己的 `envs/`、requirements 与 lock 文件也保留。
- 31个第三方仓库的固定 commit 和本机源码补丁：`metadata/dependencies.json`、`metadata/dependency_patches/`。
- 原视频、人工标注、CAD几何、两套冻结视觉参考及旧 pipeline 明确依赖的少量观测/初始化输入。这些是实验输入或输出，不是预训练权重。清单见 `metadata/reproduction_inputs.json`。
- 历史报告保留原日期与原来的路径。以 `HANDOFF.md`、`docs/handoff_state.json` 和本总指南确定最新阶段，避免把旧阶段的“尚未执行”当成今天的状态。

本机既有验证为 Bench2Dex2 22项基础测试和5项接触测试通过，OmniHOI 32项通过/4项SAM3.1相关失败。新机器完整GPU流水线尚未重新验收；源码和说明的保存不等于跨机器一键复现成功。
