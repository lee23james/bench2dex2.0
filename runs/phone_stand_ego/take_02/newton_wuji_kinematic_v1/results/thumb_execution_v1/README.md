# Wuji 拇指执行穿透修正

固定底座，两个被动铰链。修前和修后都用 `thumb_repair_v1/reference.npz`，并从折叠初态执行到参考第 360 帧。比较使用种子 83 和 97，各 48 个配对初态。种子 61 用于初筛。并排视频用两版各自的物理时间对齐，上方逐帧显示 Newton 测得的碰撞深度。

托板碰撞体采用 9 ms 接触时间常数和更高的接触阻抗。默认原生参数为 20 ms。该配置将托板碰撞优先级设为 1，同时改变了接触摩擦的混合结果。`preserve` 初筛保留原有摩擦混合规则，也能减少拇指深穿透。两种配置的托板网格、铰链和质量参数相同。

从上版两个 checkpoint 各续训 17 次 PPO 更新。执行拇指–托板穿透项为每步最深观测深度在 0.5 mm 以上的超出量平方，权重为 0.007，超出量封顶 4 mm。食指上缘、拇指下缘的对夹奖励继续使用。展开末段，从参考第 264 帧开始，若两轴均进入各自目标 ±4°，右腕沿实时托板局部 +Y 方向，在 9 个控制步内增加最多 24 mm 的撤手偏移，之后并回参考。铰链状态由 Newton 连续求解。

## 环境与输入

已保存训练实现、冻结参考、支架 USD、配对评估及两段回放。当前仿真策略的 actor 和 critic 使用同一份含仿真真值的 86 维观测。拇指穿透深度用于奖励与日志。详细方法和结果见 [训练说明](训练说明.md)。

- 实验环境为 Isaac Lab 3.0.0（本机源码提交 `e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4`）、Newton 1.6.1、MuJoCo Warp 3.12.0、Warp 1.19.0、Python 3.11、PyTorch 2.7.0、RSL-RL 3.1.2、TensorDict 0.11.0 和 NumPy 1.26.0。`policy_v0.sh` 从项目根的 `envs/isaac-lab-3.0/IsaacLab/source` 加载 Isaac Lab 源码，并调用同一环境目录下的 `.port-smoke/bin/python`。
- 在 `take_02/newton_two_finger_v1/results/wuji_corrected_replay/` 补齐原实验的 `left_newton.usda` 和 `right_newton.usda`，同目录已含 `stand_newton.usda`。源资产哈希见 [运动学回放验证](../topo_wilor/verification.json)。渲染时需让手部 USD 可解析引用的纹理路径。
- 续训需从原实验备份取得 `thumb_repair_v1/grasp_gentle/policy.pt` 和 `thumb_repair_v1/finish_gentle/policy.pt`。本复现分支沿用仓库的 checkpoint 存放规则。使用同一套输入时，也可用脚本的 `zero` 模式检查开环参考与仿真场景。

## 续训与评估

在 `newton_wuji_kinematic_v1` 内执行。把 `out` 设为新的输出目录。

```bash
ref=results/thumb_repair_v1/reference.npz
old=results/thumb_repair_v1
out=results/thumb_execution_rerun
common=(--full-motion --pace-grasp --hold-brace --wrist --thumb-reference "$ref" --measure-penetration --penetration-tolerance-mm 0.5)
training=(--stiff-stand --thumb-penetration-weight 0.007 --learning-rate 0.000012 --iterations 17 --num-envs 42 --seed 47 --full-starts 37 37 105 130 155 205 230)
./policy_v0.sh train "${common[@]}" "${training[@]}" --edge-weight 2 --checkpoint "$old/grasp_gentle/policy.pt" --output "$out/grasp_train"
./policy_v0.sh train "${common[@]}" "${training[@]}" --checkpoint "$old/finish_gentle/policy.pt" --output "$out/finish_train"
for seed in 83 97; do
    ./policy_v0.sh eval "${common[@]}" --checkpoint "$old/grasp_gentle/policy.pt" --finish-checkpoint "$old/finish_gentle/policy.pt" --seed "$seed" --num-envs 48 --output "$out/before$seed"
    ./policy_v0.sh eval "${common[@]}" --stiff-stand --goal-release-mm 24 --checkpoint "$out/grasp_train/policy.pt" --finish-checkpoint "$out/finish_train/policy.pt" --seed "$seed" --num-envs 48 --output "$out/after$seed"
done
../../../../envs/isaac-lab-3.0/.port-smoke/bin/python results/thumb_execution_v1/compare.py metrics "$out/comparison.json" "$out/before83" "$out/after83" "$out/before97" "$out/after97"
```

`comparison.json` 包含原始版、只改接触参数、只增加接触与撤手控制、续训后完整方案，以及初筛中部分配置的结果。浅对夹要求同一时刻食指和拇指分别压在各自的指定边缘，两指各自与托板最深碰撞不超过给定阈值，左手在按底板，下轴超过 2°，连续满足三个 30 Hz 控制采样。接触深度是 MJWarp 每个 120 Hz 物理步观测到的负距离的绝对值，以每个控制步内四次物理采样的最大值记录。
