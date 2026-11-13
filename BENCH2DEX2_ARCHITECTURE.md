# Bench2Dex 2.0 architecture proposal

> 2026-11-06 调研补充：本文是早期迁移草案，其中 Isaac Lab 3.0 beta 版本组合、示例 API 以及 Newton 流体能力判断需要按固定正式版本重新验证。官方 3.0 发布材料现已包含 MPM 倒液体与耦合演示；这不等同于本项目已具备批量 RL 流体能力。研究定位、公开来源和验证计划见 [BENCH2DEX2_RESEARCH_DIRECTION.md](BENCH2DEX2_RESEARCH_DIRECTION.md)。

本文档把现有 Bench2Dex 代码整理成一个可落地的 2.0 迁移方案。目标是保留已有的场景 YAML、teleop、HDF5、replay、指标和 policy 代码，同时把 Isaac Lab 3.0、Newton、多物理资产、批量评测和真机部署放到同一个可版本化的协议下。

## 1. 目标和边界

Bench2Dex 2.0 定义为：

> 基于 Isaac Lab 3.0 + Newton 的可扩展多物理 dexterous manipulation benchmark，统一覆盖刚体、铰接体、柔性体和可替换的流体后端，并打通仿真数据、策略训练、评测和真机部署。

首发版本建议只承诺三个能力族：

| 能力族 | Newton 3.0 现状 | 2.0 首发任务 | 物理表示 |
| --- | --- | --- | --- |
| 柔性体 | 可用，VBD；表面和体网格均有配置 | 毛巾折叠或软线缆整理 | surface/volume deformable |
| 铰接体 | 可用，Newton 刚体 + articulation | 抽屉开关或盒盖开合 | articulation |
| 流体 | 当前本地 Isaac Lab 3.0 beta 没有成熟的 Newton SPH/MPM 任务 | 定量倒液体 | particle_proxy 或 external_fluid |

现有 `scenes/67_faucet_cup_water_fill.yaml` 可以作为任务逻辑和阶段评测的参考，但目前它只是水龙头和杯子的铰接/刚体场景，不能作为 Newton 原生流体基准。

流体任务的状态必须显式带上 `physics_status: proxy` 或 `physics_status: external`。在原生流体后端完成前，论文和 leaderboard 不应把 proxy 结果标成 Newton fluid 结果。

## 2. 现有代码中可以直接复用的部分

当前代码的主链路已经完整，适合做增量迁移：

```text
main.py
  -> build/scene_builder.py
  -> build/spawners.py
  -> collector/DataCollector
  -> collector/EpisodeBuffer
  -> collector/HDF5EpisodeWriter
  -> replay / labels / benchmark / policy export
```

建议保留这些接口和已有数据阅读器，新增 v2 目录和兼容层，不要一次性重写 `main.py`：

| 当前模块 | 2.0 处理方式 |
| --- | --- |
| `main.py` | 只保留生命周期和 CLI；把 SimulationCfg、场景、采集、policy rollout 拆出去 |
| `build/scene_builder.py` | 保留布局、generalization、robot spawn；改用 capability registry |
| `build/spawners.py` | 增加 backend adapter，Newton deformable 不再调用旧 PhysX 字段 |
| `collector/state_reader.py` | 保留 pose/joint reader，增加节点、粒子、接触统一 reader |
| `collector/episode_buffer.py` | 保留单环境 teleop 缓冲；批量 rollout 使用 streaming writer |
| `collector/hdf5_writer.py` | 保持旧 group 兼容，增加 v2 state/capability groups |
| `collector/task_manifest.py` | 从 README 推断改为显式 task manifest，README 只做展示 |
| `benchmark/metrics.py` | 复用成功率、阶段、速度、稳定性；新增 deformable/fluid metrics |
| `tools/export/convert_bench2dex_to_lerobot_v3.py` | 作为 v2 canonical-to-LeRobot exporter 保留 |
| `tools/rpc/*` | 保留 RPC 传输，外面加统一 `PolicyAdapter` 和 safety layer |

## 3. 推荐目录

```text
Bench2Dex/
  bench2dex2/
    backends/
      base.py                 # backend protocol
      isaaclab_23.py          # 旧版兼容，过渡期使用
      isaaclab_30_newton.py   # Isaac Lab 3.0 + Newton
      factory.py
    assets/
      registry.py             # asset id、版本、hash、capabilities
      validators.py            # USD/mesh/articulation/deformable 检查
      importers/
    tasks/
      manifest.py             # 显式任务协议
      evaluators.py
    data/
      schema.py               # bench2dex2 schema version
      stream_writer.py        # 批量环境分片写入
      adapters.py             # HDF5 / LeRobot / parquet
    policies/
      contract.py             # observation/action contract
      adapters.py
    deployment/
      observation_adapter.py
      action_adapter.py
      safety.py
      robot_driver.py
  scenes_v2/
    soft/towel_fold.yaml
    articulation/drawer_open.yaml
    fluid/pour_transfer.yaml
  configs/v2/
    backend_newton.yaml
    collect.yaml
    deploy.yaml
  docs/
```

第一阶段也可以先不移动现有目录，只新增 `bench2dex2/`、`scenes_v2/` 和 `configs/v2/`。这样 v1 数据和脚本仍能运行，迁移风险最低。

## 4. Newton 后端适配

### 4.1 SimulationCfg

当前 `/home/guagua/Bench2Dex/main.py` 在 529 行附近硬编码了 `sim_utils.PhysxCfg(...)`。2.0 应改为：

```python
# bench2dex2/backends/isaaclab_30_newton.py
import isaaclab.sim as sim_utils

from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
from isaaclab_contrib.deformable.newton_manager_cfg import (
    CoupledMJWarpVBDSolverCfg,
    VBDSolverCfg,
)


def make_physics_cfg():
    return NewtonCfg(
        solver_cfg=CoupledMJWarpVBDSolverCfg(
            rigid_solver_cfg=MJWarpSolverCfg(
                njmax=40,
                nconmax=20,
                integrator="implicitfast",
                ccd_iterations=100,
            ),
            soft_solver_cfg=VBDSolverCfg(
                iterations=10,
                integrate_with_external_rigid_solver=True,
                particle_enable_self_contact=False,
            ),
            coupling_mode="two_way",
        ),
        num_substeps=4,
        use_cuda_graph=True,
    )


def make_simulation_cfg(*, dt: float, device: str):
    return sim_utils.SimulationCfg(
        dt=dt,
        device=device,
        physics=make_physics_cfg(),
    )
```

实际参数需要在 smoke test 中按 GPU 和资产规模校准。柔性体的 `num_substeps`、VBD iterations、particle radius 和接触参数必须作为 benchmark metadata 写入 episode，不能只存在 Python 默认值里。

### 4.2 deformable spawner

现有 `build/spawners.py` 的 `body == "deformable"` 分支使用的是旧的通用 `DeformableBodyPropertiesCfg`。Newton 3.0 应使用 backend-specific schema/material：

```python
from isaaclab_newton.sim.schemas import NewtonDeformableBodyPropertiesCfg
from isaaclab_newton.sim.spawners.materials import (
    NewtonDeformableBodyMaterialCfg,
    NewtonSurfaceDeformableBodyMaterialCfg,
)

if representation == "surface":
    props = NewtonDeformableBodyPropertiesCfg()
    material = NewtonSurfaceDeformableBodyMaterialCfg(
        density=density,
        tri_ke=tri_ke,
        tri_ka=tri_ka,
        edge_ke=edge_ke,
    )
else:
    props = NewtonDeformableBodyPropertiesCfg()
    material = NewtonDeformableBodyMaterialCfg(
        density=density,
        particle_radius=particle_radius,
        k_mu=k_mu,
        k_lambda=k_lambda,
    )
```

不要在 Newton material 上继续传 `youngs_modulus`、`poissons_ratio` 或旧 PhysX 的 `deformable_enabled` 字段。体材料需要由 Young's modulus 和 Poisson ratio 转换成 Lamé 参数：

```text
k_mu     = E / (2 * (1 + nu))
k_lambda = E * nu / ((1 + nu) * (1 - 2 * nu))
```

### 4.3 backend protocol

场景构建器不应该判断 `if body_type == "deformable"` 后直接导入某个后端，而应该调用：

```python
backend = backend_factory.create(name=task.physics.backend)
spawn_cfg = backend.make_asset_spawn_cfg(asset_spec)
entity = backend.wrap_entity(prim_path, spawn_cfg, initial_state)
```

后端 protocol 至少提供：

```text
make_simulation_cfg(dt, device)
make_asset_spawn_cfg(asset_spec)
wrap_entity(...)
read_state(entity, capability)
reset_entity(entity)
step_diagnostics()
```

这样旧 PhysX 只作为兼容后端，Newton 才是 v2 默认后端。

## 5. 场景和能力协议

`body_type` 过于粗糙，建议保留它用于兼容，同时新增：

```yaml
physics:
  backend: newton
  solver: mjwarp_vbd
  dt: 0.01
  substeps: 4

assets:
  towel:
    path: ${ASSET_ROOT}/soft/towel.usd
    body_type: deformable
    capability: deformable_surface
    backend: newton
    deformable:
      representation: surface
      material:
        density: 250.0
        tri_ke: 12000.0
        tri_ka: 12000.0
        edge_ke: 4.0
        particle_radius: 0.008
```

推荐的 capability 枚举：

```text
rigid
articulation
deformable_surface
deformable_volume
particle_proxy
external_fluid
```

每个 asset 还需要声明数据能力：

```yaml
observables:
  - pose
  - velocity
  - nodal_state
  - contacts
```

场景 manifest 必须显式声明 task family、阶段、成功评测器、随机化轴和 sim-to-real 标记。不要再只根据 README 表格反推这些字段。

## 6. 三个首发任务

现有仓库里可以直接复用的起点是：铰接任务使用 `scenes/51_toilet_lid_cleaner_pour.yaml` 的关节和阶段 evaluator（如果希望更像工业门体，也可以换成 `scenes/44_microwave_bowl_loading.yaml`）；流体任务使用 `scenes/67_faucet_cup_water_fill.yaml` 的水龙头、杯子和多阶段任务逻辑，但把“水”替换成显式的 `fluid_proxy` 能力。柔性任务需要从 Isaac Lab 3.0 的 `scripts/demos/deformables.py` 或 `lift_franka_soft` 配置导入表面网格/体网格资产，当前仓库没有现成的布料 USD。

### A. 柔性：towel fold

建议使用表面网格毛巾，动作是双手抓取两个角，折叠到目标区域并保持一段时间。它能覆盖：

- Newton surface VBD；
- 双手协同和抓取稳定性；
- 节点级状态和视觉遮挡；
- 形变误差、折痕/目标区域、最终覆盖率等新的 evaluator。

首版不要同时加入太多布料材质。先固定一个可收敛材料，再做 density、tri_ke、摩擦和初始褶皱的分层随机化。

### B. 铰接：drawer open

建议使用带单个滑动关节的抽屉，任务是抓住把手拉到目标行程后释放。它比复杂水龙头更适合验证 Newton articulation：

- 关节位置、速度、驱动力；
- 接触和阻力；
- 目标行程和安全限位；
- 从 sim policy 到真实滑轨的动作映射。

现有 `51_toilet_lid_cleaner_pour` 和 `67_faucet_cup_water_fill` 的阶段 evaluator 可以作为多阶段铰接任务的代码参考。

### C. 流体：pour transfer

任务定义为把容器 A 中的液体倒入容器 B，按目标质量/体积或液面高度判定成功。建议分两个等级：

1. `fluid_proxy`：用显式粒子或可控体积 proxy 验证任务、数据和 policy pipeline；
2. `external_fluid`：通过 solver adapter 接入真正的 SPH/MPM，并把粒子状态、体积守恒和 solver 版本写进 metadata。

如果外部 solver 还没有稳定的双向刚体耦合，先只允许单向读回粒子状态，不要把它包装成高保真的 Newton 流体结果。

## 7. v2 数据协议

现有 HDF5 的 `/meta`、`/time`、`/episode`、`/action`、`/cameras`、`/robot`、`/objects`、`/labels`、`/metrics` 应继续保留，保证旧 exporter 和 viewer 可读。新增 v2 数据建议如下：

```text
/meta/schema_version = "bench2dex2.0"
/meta/isaaclab_version
/meta/physics_backend
/meta/physics_solver
/meta/physics_config_json
/meta/task_manifest_hash
/meta/asset_manifest_hash
/meta/episode_seed
/meta/env_id
/meta/shard_id

/state/robot/qpos                 [T, D]
/state/robot/qvel                 [T, D]
/state/objects/<id>/pose_world    [T, 7]
/state/objects/<id>/joint_pos     [T, J]
/state/deformables/<id>/node_pos_world  [T, N, 3]
/state/deformables/<id>/node_vel_world  [T, N, 3]
/state/particles/<id>/pos_world        [T, N, 3]
/state/particles/<id>/vel_world        [T, N, 3]
/state/contacts/pairs              [T, K, 2]
/state/contacts/force_world        [T, K, 3]

/obs/<modality>/...
/action/commanded                  [T, A]
/events/stage_id                   [T]
/events/grasp_state                [T]
/labels/deformable/<id>/coverage   [T]
/labels/fluid/<id>/volume         [T]
```

节点或粒子数量变化时不要用静默 padding。写入：

```text
/state/deformables/<id>/layout/offsets
/state/deformables/<id>/layout/counts
```

固定拓扑的柔性体可以使用 `[T, N, 3]`，可变粒子数量的流体使用扁平数组加 offsets。所有数组都要记录坐标系、单位、时间戳和有效位。

单环境 teleop 继续使用 `EpisodeBuffer`；批量 policy rollout 直接写 chunked HDF5 或 shard 文件，避免把 `num_envs * T * N * 3` 全部堆在 Python 内存里。

## 8. scalable benchmark

当前场景使用 `/World/Objects` 单环境路径，适合 teleop，不适合大规模评测。2.0 应把场景实例化改成：

```text
/World/envs/env_000/...
/World/envs/env_001/...
...
```

扩展 CLI：

```text
--physics-backend newton
--num-envs 32
--num-episodes 1000
--shard-id 0
--num-shards 8
--seed 10000
```

每个环境有独立 seed：

```text
episode_seed = hash(base_seed, task_id, shard_id, env_id, episode_id)
```

每个 shard 生成一个 manifest，至少记录：任务版本、代码 commit、Isaac Lab/Newton 版本、GPU、环境数、episode seed、FPS、steps/s、失败原因。leaderboard 同时报告成功率和吞吐量，避免只优化单环境成功率。

## 9. 数据处理 pipeline

```text
asset registry
  -> asset validation (USD、拓扑、关节、单位、碰撞)
  -> scene validation (manifest、成功条件、backend capability)
  -> teleop/scripted collection
  -> raw v2 HDF5
  -> replay/render/tactile
  -> event and success labels
  -> quality audit and split
  -> LeRobot / policy-specific export
  -> training
  -> batched sim evaluation
  -> real robot deployment
```

建议把每个阶段都做成可重跑的 artifact，并通过 `episode_id + content hash` 去重。原始 episode 不覆盖，replay、label、export 都写到新 artifact 中。

## 10. policy-to-real contract

不要让每个 policy 自己拼接 sim 和真机的字段。统一 contract：

```python
class PolicyAdapter(Protocol):
    def reset(self, task_spec: dict) -> None: ...
    def observe(self, observation: dict, timestamp_ns: int) -> None: ...
    def act(self) -> dict: ...


class ActionAdapter(Protocol):
    def denormalize(self, action: dict) -> dict: ...
    def clip_and_check(self, action: dict, robot_state: dict) -> dict: ...
```

真机路径固定为：

```text
camera/tactile/robot driver
  -> ObservationAdapter
  -> policy RPC or in-process policy
  -> ActionAdapter
  -> timestamp and watchdog check
  -> SafetySupervisor
  -> robot driver
```

必须记录：观测时间戳、推理延迟、动作发送时间、动作限幅、急停/watchdog、相机和机器人标定版本。仿真和真机只允许在 driver、标定和安全层有差异，policy 输入输出 schema 保持一致。

## 11. 迁移顺序和验收门槛

### Phase 0：环境和 smoke test

- 固定 Isaac Lab 3.0 beta commit、Isaac Sim 6.0、Python 3.12、Newton commit。
- Newton 刚体、articulation、surface deformable、volume deformable 各跑一个最小场景。
- 记录每个 smoke test 的启动命令、solver config、GPU 和 steps/s。
- 流体只做 feasibility spike，输出 `proxy` 或 `unsupported`，不进入正式 leaderboard。

### Phase 1：2.0 核心协议

- 添加 `bench2dex2/backends` 和 `capability registry`。
- 把 `main.py` 的 SimulationCfg 提取到 backend factory。
- 为 `spawners.py` 加 Newton surface/volume material。
- 增加显式 task manifest 和 v2 schema metadata。
- 保持旧 HDF5 读取和 LeRobot exporter 可用。

### Phase 2：三个首发任务

- towel fold：节点状态、覆盖率、折叠角/形变指标。
- drawer open：关节行程、阻力、碰撞和安全指标。
- pour transfer：proxy 任务、体积/质量/液面指标和 solver status。
- 每个任务至少提供 scripted baseline、teleop demo、replay round trip 和 evaluator 单元测试。

### Phase 3：policy 和真机小规模 pilot

- 用同一 observation/action contract 接入 ACT 或 Diffusion Policy。
- 先在单环境收敛，再用 8/32 env 做 batch eval。
- 选 drawer open 做最早的真机 pilot；它最容易定义安全边界。
- 真机 pilot 成功后再做 towel，最后再做流体。

### Phase 4：公开 benchmark

- 发布任务 manifest、asset manifest、schema、split、seed policy、基线和 throughput 结果。
- leaderboard 记录 physics status、backend、solver config 和 code/asset hash。

## 12. 关键判断

最重要的技术决策是把 Newton 适配和任务逻辑解耦，把 fluid 当作可替换能力而不是硬编码在 `body_type` 中。这样可以立即利用 Isaac Lab 3.0 的 Newton deformable 和 articulation 能力，同时不会因为流体后端尚未成熟而冻结整个 2.0 架构。

实现顺序应是：先 Newton deformable smoke test，再抽屉任务，再毛巾任务，最后做流体 feasibility spike 和真机。这个顺序可以尽早验证后端、数据协议、策略接口和安全层，而不把风险集中在流体求解器上。
