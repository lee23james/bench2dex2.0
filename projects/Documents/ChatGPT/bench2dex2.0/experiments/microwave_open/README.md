# 开门预实验：先完成场景运行检查

这是实施的第一步：复用 Bench2Dex 的微波炉资产与 UR5 + Schunk 机器人，只保留左手开门。
先用已有 PhysX 环境检查场景；尚未迁移 Newton、接视频或训练 S0。
不修改 `/home/guagua/Bench2Dex` 中的原任务和代码。

## 现在能做什么

- 从原场景提取独立 YAML，只留下微波炉、桌子和机器人；固定机身、关闭随机化。
- 初始门角度设为 0。判据继承 v1：绝对角度大于 0.15 rad 并持续 0.5 s，属于连通性预实验阈值。
- 显式选择论文里的 UR5 + Schunk（原 main.py 的默认机器人是 Wuji）。
- 运行时默认机器人保持 home，做两次初始化/reset，每次运行 120 步，检查门关节可读。
- 有真实左侧关节目标后，支持仅向左臂/左手发送目标；右侧保持 home。
- 动作执行只在每次初始化时重置门；之后不写门的角度，由物理接触决定运动。

**默认运行不会自动开门。它验证的是场景、reset 和记录，不等于完成开门基线。**
当前没有输入视频或参考动作，也不生成虚假的成功录像。

## 最短运行方法

在当前项目目录中：

```bash
conda activate bench2dex
python experiments/microwave_open/pilot.py check
python experiments/microwave_open/pilot.py run --gui
```

若资产在其他位置（目录下应有 Objects 和 Robots_p）：

```bash
python experiments/microwave_open/pilot.py run --assets /实际路径/dex2bench_dataset --gui
```

可用 `--output /绝对路径/新的运行目录` 分开保存每次实验，避免覆盖之前记录。

输出默认在 `experiments/microwave_open/outputs/`：

- `task.yaml`：生成的独立任务配置。
- `preflight.json`：环境、资产根文件和显卡检查；阻塞时退出码为 2，不启动 Isaac。
- 仿真实际启动后才会产生 `trace.csv`（每步门角度/速度/跟踪误差）、`initial_*.npz`、`episode_*.npz` 和 `simulation_result.json`。
- `episode_*.npz` 分别保存执行前关节位置、发出的关节目标和执行后位置，避免把实际状态当动作标签。
- 本版尚无相机录像、触觉采集或可靠滑脱检测；GUI 可查看场景，后续接入原采集器。

## 所需资产

检查器默认找 `/home/guagua/dex2bench_dataset`，至少需要：

```text
Objects/104_microwave/01_microwave/02/usd_decomposition_linux/mobility.usd
Robots_p/ur5+schunk_hand/usd/Multi_UR5_schunk_hand_with_flange.usd
```

还需要这些 USD 引用的子文件、网格与材质，因此下载资产时须保留原目录结构。
官方资源入口来自原仓库 README：
[Bench2Dex Assets](https://huggingface.co/datasets/Bench2Dex/Assets)。

## 接入动作（第二步准备接口，尚无动作文件）

`--targets /path/left_targets.npz` 接受：

- `joint_names`：字符串数组，只允许存在的 `L_arm_*` 或 `left_hand_*` 关节，不允许重复。
- `targets`：`[T, J_left]` 绝对关节位置目标，弧度。
- `dt`：源参考每帧时间间隔，秒。

目标需在真实关节限位内，第一帧需接近 home（最大差不超过 0.2 rad）；不满足则拒绝，不能直接跳到把手。
按仿真时间最近邻采样，短参考末尾保持最后目标；运行时长由 `--steps` 控制。
录制数据的关节名字、控制频率、物体初态与该简化场景必须匹配；原任务完整示范不能不加核对就当作本子任务的参考。

## 当前阻塞与下一步

本轮在沙箱外复核后，RTX 4090、NVIDIA 驱动和 PyTorch CUDA 均正常；沙箱内无法访问 GPU，不能据此判断系统驱动损坏。实际仿真也需要可访问 GPU 的运行环境。
当前剩余阻塞是资产目录不存在，需要下载资产或提供已有资产路径。最新检查结论保存在 `outputs/preflight.json`。
随后完成默认 smoke/reset，检查 home 稳定性和碰撞；再接真实遥操/录制动作，验证机器人靠接触开门。
视频输入和 RL S0 在上述基线通过后继续实现。

离线验收（不需要 GPU，但需要原仓库和 bench2dex 环境）：

```bash
python -m unittest discover -s tests -v
```
