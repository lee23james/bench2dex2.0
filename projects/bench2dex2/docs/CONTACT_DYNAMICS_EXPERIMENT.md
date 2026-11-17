# GeoCalib、机器人双手与真实接触驱动实验

实际目录：`/home/guagua/bench2dex2`。本轮没有修改冻结视觉快照，也没有重新拟合MANO。代码与结果是新的物理实验分支。

## 这一轮实际接通了什么

```mermaid
flowchart LR
 F[冻结人手与两轴轨迹] --> G[GeoCalib重力检查及统一坐标变换]
 G --> I[官方Sharpa双手与Mink IK]
 C[接触候选与分部件CAD] --> I
 I --> R[有限力机器人位置控制]
 R --> P[原生MuJoCo4接触动力学]
 P --> M[共享两轴物体的采样MPC]
 M --> R
 P --> A[力/关节限位/穿透/底座漂移验收]
```

GeoCalib使用官方Do As I Do的`predict_video_gravity`函数，运行32张完整背景帧。机器人沿用官方Sharpa左右手的几何、运动链、质量与惯量，使用Mink生成参考。MPC是本项目新增的**原生MuJoCo CPU rollout铰接适配器**：沿用采样控制思路，但没有调用原官方固定Warp刚体优化器。原来的MuJoCo4/Warp兼容配置保留。

## 重力和坐标

GeoCalib保留29/32帧，相机系向上向量为`[0.02601,-0.97269,-0.23063]`；与既有CAD世界向上相差4.58°，逐帧角度散布中位0.88°、95分位2.03°。`vec3d`在这里是**向上**，实际加速度指向反方向。

`runs/gravity_audit/report.json`保存`sim_T_frozen_world`。手关节、支架初始基座、桌面法向和相机外参都采用同一个变换；相机往返误差约`1.94e-16 m`。原相机内参不变。桌面在新重力坐标中保留约4.58°倾斜，不能只把桌面强行放平。GeoCalib置信度不是准确率，也不测量桌面高度；这里仍使用原CAD的`z=0`平面假设。

可查看：`runs/gravity_audit/gravity_comparison.jpg`、`gravity.json`、`report.json`与`provenance.json`。GeoCalib官方仓库与权重来自[官方项目](https://github.com/cvg/GeoCalib)，代码commit和权重hash记录在provenance中。

## 机器人参考与控制的边界

- 双手共56个控制关节，每手包括6个世界安装的腕部移动/转动轴和22个手指关节。**没有机器人手臂、工作空间或实机控制器验证**。
- 输入为冻结腕/MCP/指尖、接触候选和已有两轴CAD。候选指尖投影到所属CAD三角面后外移8mm，为机器人指腹预留空间；这属于机器人接触参考调整，不修改原始人手。
- 指尖优先与平衡腕姿两种IK会出现不同局部解。平衡版将腕位置/方向权重提高，指尖误差中位左6.97mm、右2.48mm，腕位置误差95分位左36.10mm、右33.55mm。它仍不满足“所有参考帧零穿透”；实际接触执行由物理解算与验收约束。
- 连续任务试验在源帧180–200之间平滑切换两个已记录的IK候选，并限制控制变化率。初始候选来自已安装Mink1.1原生避碰约定的比较分支，不称为无碰撞IK。`native_reference_regeneration.json`验证新入口重新生成的控制、qpos与指尖目标和存档完全一致。
- 比较分支保留用于复现，不代表默认推荐。默认`collision`及`balanced`分支使用位移尺度避碰修正，并有一个球体朝平面移动的独立回归测试，避免把`delta-q`约束误当速度约束。没有改动Mink安装包。

控制器只驱动机器人。腕平移上限60N、腕旋转5Nm、手指0.65Nm；位置增益分别2000、40、2.5，阻尼分别90、5、0.10。它们都是开发假设，不是硬件额定值。机器人关节配置有限位，`solreflimit=.004 1`、margin `.003 rad`；记录物理积分后的越界，而不仅检查参考关节。

## 支架如何由接触推动

`fixed.xml`只有一个固定底座的两轴支架，`free.xml`给同一个底座加一个自由关节。支架两轴没有actuator。钩子保留名义零角锁定假设。右手子任务中左手碰撞关闭，并在视频明确标注；自由双手任务中恢复左手碰撞。

初始化后，不再写入支架或机器人的qpos；只修改机器人actuator的`ctrl`，每步调用`mj_step`。运行时检查支架两轴`qfrc_actuator==0`、`qfrc_applied==0`、`xfrc_applied==0`。没有mocap、weld、隐形支架支撑或物体辅助力。固定底座是显式子任务条件，不能用来证明左手稳定有效。

位置执行器具有有限输出力，并不是刚性追随mocap。可选的机器人重力前馈也仅作为受限执行器目标偏置；本轮展示的通过结果没有开启该选项。

## MPC与验收

MPC用原生MuJoCo4.0.1的多线程`rollout`预测，优化两手腕6轴和手指闭合方向的两段平滑偏置。目标含两轴跟踪、接触锚点保持、机器人参考偏差、底座相对初始位置/姿态、控制连续性、指尖桌面/手间接近及高接触力惩罚。关节与力控制范围在模型中启用；碰撞成本是软惩罚，不能保证严格零穿透。

典型实验为48样本、3轮CEM、12个源帧预测窗、8个CPU工作线程。候选中始终包含名义参考；标准差使用`ddof=0`并设下限。它支持**一个共享自由底座加两轴**，不再假设左右各有一个7维自由刚体对象。初始状态、随机种子和所有执行ctrl都保存。

预先采用的开发验收条件：目标两轴误差各5°以内保持至少0.5秒，底座平移小于5mm、转动小于5°，代理穿透不超过3mm，单接触峰值不超过60N，机器人关节越界不超过0.05rad，执行器不超过力限。60N等阈值尚未通过硬件/材料标定，不能视为实机安全认证。

## 实测结论

完整数值见[`runs/phone_stand_contact_dynamics/measured_results.md`](../runs/phone_stand_contact_dynamics/measured_results.md)与各实验的`report.json`。

1. **固定底座、源帧200–324局部任务**：从视频已经展开的参考姿态重置开始。收紧关节限位后，seed 7/11/19三次均满足开发验收。seed7 RMSE为2.13°/3.29°，保持1.03秒、峰值40.50N、最大穿透0.96mm、最大关节越界0.00460rad。不使用MPC时上轴基本停在初始15°，关闭手物碰撞时两轴保持约84.56°/14.87°。
2. **固定底座、源帧80–324连续任务**：默认单一IK参考仍会失去起抓。阶段混合参考在原速下已能达到目标，但110N接触峰值被验收拒绝。两倍物理时长的试验`v2_fixed_hybrid_slow`从折叠状态连续到达74.65°/59.47°，目标保持4.47秒；RMSE3.93°/6.89°、峰值36.19N、最大穿透1.91mm、最大关节越界0.00914rad，满足当前固定底座验收。seed11复跑同样通过：保持4.33秒、峰值50.60N、穿透1.19mm。它是任务专属、减速执行的参考，不是通用抓取规划器。
3. **自由底座双手任务**：已取消固定底座约束并实际运行。局部双手实验底座最大漂移约51mm；提高底座权重和添加4mm机器人腕部下压偏置仍未通过5mm阈值。右手独立对照同样失败。连续减速双手试验漂移79mm且倾覆，也被拒绝。两轴更接近目标不等于左手稳定已经成功。

成功控制序列还做了严格回放对照：只回放机器人`ctrl`且保留接触，所有qpos与原MPC运行完全一致（最大差0）；回放相同ctrl但关闭手物碰撞，两轴终态约0°/0.025°。记录见`causal_control_ablation.json`，可用`--control-replay`复现，过程中不回放qpos。

不把失败运行删掉，也不把局部重置成功或目标误差小当作完整物理演示。真实质量、关节阻力与摩擦仍是估算。当前没有RL、S0、policy训练或硬件执行数据。

## 文件和复现

新代码：

| 文件 | 职责 |
|---|---|
| `scripts/audit_phone_stand_gravity.py` | 运行官方GeoCalib聚合、比较重力、输出完整坐标变换 |
| `scripts/phone_stand_contact.py` | 组装共享支架与双手、IK、候选混合、有限力接触仿真、采样MPC、视频 |
| `configs/phone_stand_contact.json` | 控制增益、力限、接触与MPC假设、验收阈值 |
| `scripts/summarize_contact_dynamics.py` | 校验79文件冻结清单、汇总实测结果、比较图、源码hash |
| `tests/test_contact_dynamics.py` | 被动对象、无碰撞独立性、重力往返、IK避碰尺度等5项测试 |

GeoCalib在单独环境运行，复用已有Torch，避免重新下载整套CUDA依赖：

```bash
cd /home/guagua/bench2dex2
git clone https://github.com/cvg/GeoCalib.git third_party/GeoCalib
git -C third_party/GeoCalib checkout 1dedb29f94fc11b896c5f572005978aeebccd67f
uv venv --python .venv/bin/python --system-site-packages .venv-geocalib
uv pip install --python .venv-geocalib/bin/python --no-deps -e third_party/GeoCalib kornia==0.9.0 kornia-rs==0.2.0
PYTHONPATH=.venv/lib/python3.11/site-packages .venv-geocalib/bin/python scripts/audit_phone_stand_gravity.py
```

该入口读取`runs/gravity_audit/frames/`；目录缺失时自动从冻结源视频0–409均匀提取32帧完整图像，未裁掉背景。GeoCalib权重由官方代码自动下载。精确包清单见`envs/current/geocalib.json`与`envs/current/contact_simulation.json`。

```bash
cd /home/guagua/bench2dex2
.venv-retarget-mj4/bin/python scripts/phone_stand_contact.py ik
.venv-retarget-mj4/bin/python scripts/phone_stand_contact.py ik --ik-mode balanced
.venv-retarget-mj4/bin/python scripts/phone_stand_contact.py ik --ik-mode native_comparison
.venv-retarget-mj4/bin/python scripts/phone_stand_contact.py hybrid

# 固定底座局部任务；seed替换为11/19可做重复验证。
.venv-retarget-mj4/bin/python scripts/phone_stand_contact.py simulate --name check_upper --right-only --mpc --start 120 --frames 125 --samples 48 --iterations 3 --horizon 12 --ik-reference runs/phone_stand_contact_dynamics/ik_balanced_reference.npz

# 连续任务；time-scale=2代表物理执行时长翻倍，不修改冻结几何。
.venv-retarget-mj4/bin/python scripts/phone_stand_contact.py simulate --name check_full --right-only --mpc --mpc-start 120 --samples 48 --iterations 3 --horizon 12 --time-scale 2 --ik-reference runs/phone_stand_contact_dynamics/ik_hybrid_reference.npz
.venv-retarget-mj4/bin/python scripts/phone_stand_contact.py render --name check_full

# 验证接触来源：同一命令增加--no-hand-contact。验证自由底座：改为--free并去掉--right-only。
.venv-retarget-mj4/bin/python -m unittest discover -s tests -p test_contact_dynamics.py -v
.venv/bin/python scripts/summarize_contact_dynamics.py
```

`--start`是245帧参考的数组索引，120对应源帧200。新实验使用不同`--name`，避免覆盖已验证运行。渲染时允许读取qpos做可视化；这与物理执行循环中禁止状态覆写是两个不同阶段。每个运行保存有效`scene.xml`、模型与参考hash、`trajectory.npz`、`records.json`、接触对和MPC代价；报告明确初始状态及是否减速。原始受限人手参数仍仅保存在本地。

## 下一项实验

优先修正左手对底座的稳定接触：检查接触法向与位置，构建压住/夹住底座的机器人掌指目标，验证能否抵抗右手打开铰链产生的反力。先在相同自由底座初始化中做左手开关对照及质量/摩擦敏感性，再接入连续减速任务。不能通过重新锁定底座、增加隐形weld或降低成功标准代替这一验证。随后再扩展手臂可达性和多任务抓持相位规划。
