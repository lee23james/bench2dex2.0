# Do As I Do 重定向：MuJoCo4兼容配置

当前结论：**MuJoCo4.0.1实验配置可继续用于下一阶段开发**。官方刚体示例的模型加载、Mink IK、GPU前向仿真、状态回读及短程MPC均已运行；同配置MuJoCo3.4.0对照也通过。本轮没有生成手机支架机器人示范，完整任务时长与铰接物体重定向仍需验证。

## 保留与修改范围

|组件|当前配置|
|---|---|
|Do As I Do|沿用已有固定版本源码；没有改IK、MPC、奖励和采样算法|
|MuJoCo|新配置4.0.1；对照配置3.4.0|
|MuJoCo Warp|原固定commit `5d5a6450a7699e695f1767efd7715251713da2ac`，只修改Python数据转换文件|
|Warp语言运行时|1.10.1|
|Mink / CoACD|1.1.0 / 1.0.11，与官方环境记录一致|
|Torch|2.12.0，CUDA13.0，与官方环境中的Torch版本一致|

其他辅助包按工作流依赖解析，精确版本清单在`envs/current/retarget_mj4.json`；不声称每个辅助包都与官方环境快照完全一致。

原重建环境、MuJoCo回放环境和79文件冻结快照均保留。原始Do As I Do的pyproject仍固定3.4.0；4版本通过独立环境及启动脚本选择，避免直接安装原包时被依赖解析降级。

## 兼容层改动

副本在`third_party/mujoco_warp_compat`，补丁在`docs/runtime_patches/mujoco4_pinned_warp_io.patch`。仅改`mujoco_warp/_src/io.py`，未改GPU求解器/碰撞/积分内核：

1. MuJoCo4的`eq_data`多了第12个编译器/`mj_setConst`相对姿态标志。CPU模型保留完整数据，GPU转换只读取原有11个运行时参数。[官方变更记录](https://mujoco.readthedocs.io/en/latest/changelog.html)
2. 新版本移除旧祖先遍历格式`qM`，改存CSR格式`M`，`mj_fullM`调用签名也改变。兼容层显式转换两种布局，支持稠密/稀疏分支与回读；没有把两个字段直接改名。[官方质量矩阵迁移说明](https://mujoco.readthedocs.io/en/latest/changelog.html)
3. tendon Jacobian的稀疏索引迁到模型结构，回读形状也变化；据此转换。

旧版本仍按旧字段路径运行。这个方案让MuJoCo4前端与原固定Warp内核协作，不能视为Warp已经获得MuJoCo4的新物理功能。可变形、塑性、新actuator类型和speculative contact等未在本轮验证。

## 实测范围

测试入口为`scripts/probe_retarget_mujoco4.py`，报告在`runs/retarget_mujoco4_compat/`：

- `ik.json`：官方Sharpa场景中，Mink的2mm位移目标经25次求解收敛。
- `ik_pipeline.json`：直接调用官方`solve_ik.main`，处理示例3帧，产生有限的`trajectory_kinematic.npz`。
- `warp.json`：单摆、隐式relpose weld、官方Sharpa场景的稠密/强制稀疏GPU分支，4个并行世界；含CPU状态回读与质量矩阵往返检查。单摆20步最大CPU/GPU qpos分歧约4.2e-8；Sharpa5步约0.00222（混合关节坐标单位，不是任务准确度）。
- `mpc.json`：直接调用官方`optimize_physics.main`，128采样、每轮2次优化、0.1秒规划窗口、12个仿真步。前4步预热，之后8步普通流程，导出有限qpos/qvel/ctrl。短时序仅验证接口与数值流程，不验证任务成功。
- `trial/`与`ik_trial/`：独立复制示例输入及输出，未覆盖官方样例。

`runs/retarget_mujoco34_compat/mpc.json`保存3.4对照。其本机环境通过pth共享4配置的其他依赖，只用自己的3.4引擎和相同NumPy版本，便于版本对照；不能把该pth路径当作跨机安装方案。

首次使用16采样时，两版本均出现NaN。原因在原采样代码：top10%只有1个候选，`std()`默认样本标准差返回NaN。探针改为128采样后两边通过；未修改原采样算法。原默认的大采样数不触发这一小样本问题。失败报告保留在`mpc_no_warmup_failed.json`、`mpc_mj4_failed.json`等文件，不能据这些早期失败认定4不兼容。

## 复现

在`/home/guagua/bench2dex2`下，已有环境可运行：

```bash
.venv-retarget-mj4/bin/python scripts/probe_retarget_mujoco4.py ik
.venv-retarget-mj4/bin/python scripts/probe_retarget_mujoco4.py ik_pipeline
.venv-retarget-mj4/bin/python scripts/probe_retarget_mujoco4.py warp
.venv-retarget-mj4/bin/python scripts/probe_retarget_mujoco4.py mpc
.venv-retarget-mj34/bin/python scripts/probe_retarget_mujoco4.py mpc
```

独立4配置的安装方式（空环境安装未在第二台机器复测）：

```bash
uv venv --python 3.12 .venv-retarget-mj4
uv pip install --python .venv-retarget-mj4/bin/python -r envs/retarget_mj4_requirements.txt
git clone https://github.com/google-deepmind/mujoco_warp.git third_party/mujoco_warp_compat
git -C third_party/mujoco_warp_compat checkout 5d5a6450a7699e695f1767efd7715251713da2ac
git -C third_party/mujoco_warp_compat apply "$PWD/docs/runtime_patches/mujoco4_pinned_warp_io.patch"
uv pip install --python .venv-retarget-mj4/bin/python --no-deps -e third_party/mujoco_warp_compat
```

已有本地副本已应用补丁，不要重复apply。Torch下载曾使用镜像分段提速，最终wheel SHA256与官方PyPI元数据一致；无密钥或账号依赖。

实际重定向入口为：

```bash
bash scripts/retarget_mj4.sh --help
# 真正输入必须是官方重建布局，raw-dir建议传绝对路径。
bash scripts/retarget_mj4.sh --task NEW_TASK --raw-dir /absolute/reconstruction/output \
  --no-show-viewer --no-wait-on-finish
```

脚本自动切到官方retargeting目录，沿用其配置/输出路径约定；真实运行会写该目录的outputs，使用新任务名。3.4本机回退入口为`scripts/retarget_mj34.sh`，目前没有必要切换默认路线。

## 手机支架下一步

版本兼容只是前置条件。当前TaskPackage与官方单刚体输入布局并不相同；后续还要适配同一个共享支架的两个转轴、机器人双手IK、逐部件接触目标与奖励。官方`process_config`里对象自由度数量仍按单/双手自由刚体推导，不能直接把两轴数组塞进去。此问题在3.4和4下都存在，与引擎版本无关。

当前冻结模型继续作为参考；后续机器人轨迹会写入新目录，不会覆盖冻结手物重建。
