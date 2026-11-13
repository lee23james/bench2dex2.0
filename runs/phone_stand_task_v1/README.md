# 手机支架 v1：冻结、轨迹验收、接触标注、仿真回放

已冻结用户接受的手物建模版本。snapshot/包含79个只读文件及SHA256清单，独立复制了手网格、支架轨迹、CAD、源视频、分割和部件点对应；后续分析与仿真文件位于快照外。validation.json确认所有快照校验通过，手网格与冻结前完全一致。

## 查看与数据入口

- simulation_replay.mp4：左为原始视频及候选接触阶段，右为MuJoCo关节回放。手以不参与碰撞的参考骨架显示。
- replay_preview.jpg：回放示例；contact_review_sheet.jpg：12个源视频关键帧。
- task_audit.png：两轴参考角度、接触候选时间段及动态跟踪误差。
- task_package.json：任务数据入口，使用相对路径。
- reference_motion.npz：245帧，源帧80–324，角度/速度/加速度均注明单位。
- contact_annotations.json / contact_events.csv：15段逐指候选接触事件，以及手—部件阶段。
- visual_contact_review.json：关键帧的粗粒度视觉复核。

## 轨迹验收：有条件通过

两主轴参考在模型0–100°限位内，时间戳递增，姿态有限，关节逐帧最大变化约3.70°/1.97°。MuJoCo部件变换与冻结CAD正向运动学的最大绝对差约6.1e-16，坐标和轴方向一致。底座不漂移来自固定底座假设，不能当作独立测量结果。

独立人工检查帧170有一个特征误差15.6px，其余约2.4–10.8px；这保留了尺寸、相机、遮挡与轮廓对应的不确定性。托板TAPIR拟合残差及先前手模型局部误差也仍在，不作精确真值认证。

视觉复核显示源帧315、324双手已退出接触，而参考两轴在315–324间仍变化约-2.87°/+3.16°，可能包含跟踪漂移。任务目标因此取稳定区间298–309的中位数约75.49°/60.28°，不采用末帧直接定目标。冻结数据未被改写。

两个托钩状态仍未知，仿真派生模型固定为名义0弧度；原始四关节CAD保存在snapshot中。任务成功阈值暂设两轴各5°并保持0.5秒，属于建议的评估配置，未由真实硬件校准。

## 接触阶段与复核

逐指候选依据指尖到部件三角表面的距离、在部件坐标系中的相对速度，以及预测掩码的可见性。进入距离6mm、退出10mm，持续至少5帧；速度超过50mm/s标记滑动/操作候选。输出保留原始距离和可见性，未将隐藏手指变成已确认接触。

粗粒度复核：80帧右手尚未接触；94–125帧右手接触折叠上部组件，精确区分连杆/托板有歧义；145–298帧右手抓托板、左手扶底座；309帧开始释放/撤离，315和324帧为离开状态。逐指事件仍为automatic_candidate_requires_visual_review，尤其不能把80帧几何接近直接算作已确认接触。接触拟合使用过几何先验，因此这些距离不是独立接触证据；未标全手掌或前臂接触。

## 实际仿真检查

使用独立.venv-sim环境的MuJoCo 4.0.1，避免更改手模型渲染环境的OpenGL依赖。

1. 几何回放：逐帧设置参考角度并mj_forward，检查两轴/部件位置映射。视频来自此模式。
2. 动态探针：固定底座、锁定未知托钩，用虚拟关节位置伺服器跟踪参考；下/上轴力矩上限1.5/0.6Nm，kp=40、kv=1.2。实际mj_step运行，角度RMSE约1.47°/0.70°，最大误差4.45°/2.07°。碰撞代理间最大重叠约0.133mm。

动态探针有真实仿真积分，但驱动力来自虚拟关节伺服器。人手骨架不施力，不证明人手接触或机器人手能产生所需运动，也未验证自由底座稳定性。质量、摩擦和惯量仍是资产估计值。snapshot/geometry_audit.json保留上一阶段手—物与桌面的几何限制，包括左手约2.55mm低于假定桌面。

## 复现

在项目根目录执行（冻结已存在时只校验，不覆盖）：

```bash
.venv/bin/python scripts/build_phone_stand_task.py freeze
OPENBLAS_NUM_THREADS=4 .venv/bin/python scripts/build_phone_stand_task.py analyze
MUJOCO_GL=egl PYOPENGL_PLATFORM=egl .venv-sim/bin/python scripts/build_phone_stand_task.py replay
```

simulation/replay.xml通过相对路径引用snapshot内网格，可随任务包移动。轨迹验收、标注和仿真原始指标见trajectory_audit.json、contact_samples.npz、simulation/dynamic_probe.json。下一步可围绕确认后的接触阶段进行机器人重定向与接触驱动优化。
