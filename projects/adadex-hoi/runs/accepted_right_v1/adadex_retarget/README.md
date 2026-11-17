# 刚冻结版：AdaDex思路的交互网格重定向预览

输入为用户选定、冻结的 `accepted_right_v1/snapshot/hands.npz`，SHA256 `7f32cf41aecff6f0082b0973f844469914e8f689d4a00dd43eefe55d764f7b2b`。245帧，源帧80–324，30fps。重定向目标沿用工程中已有的Sharpa双手：每手6自由度浮动手腕和22个手指关节，没有机器人手臂。

## 查看

- `human_to_sharpa_front.mp4`：左边冻结人手参考，右边Sharpa重定向，均为同一水平正面视角和比例。245帧、30fps、8.167秒。
- `human_to_sharpa_front_slow.mp4`：相同动作三分之一慢放，10fps、24.5秒。
- `sharpa_front_only.mp4`：单独机器人视频，30fps。

这是运动学参考预览，不是已训练AdaDex策略或机器人接触驱动的物理执行。支架仍按冻结的铰链轨迹规定运动，不能把机器人和支架同时运动解释为机器人已成功操作。原始重建快照保持不变。

## 与论文的关系

用户提供论文《Learning Adaptable Dexterous Skills via Hybrid Dexterous Mimicking》附录D采用interaction mesh-based kinematic retargeting，将MANO映射为机器人关节和手腕。论文明确：重定向关节只用于reference state initialization；后续跟踪奖励和终止仍依赖原MANO links以及机器人映射。

作者项目主页 <https://yuxuank.com/AdaDex/> 于本次检查仍显示Code(coming soon)。附录D未给出完整目标函数权重、具体采样或求解器。因此本次为**按论文交互网格思路实现的运动学适配**，不是原作者代码逐项原样复现。Sharpa模型复用现有工程，但优化器是本次实际编写执行的交互网格目标，并未沿用之前phone_stand_contact的Mink指尖IK结果。

具体实现：

1. 将冻结的MANO21点/手变换到冻结物体的同一世界坐标，不修改人手姿态、形状或深度。
2. 建立每手21点到Sharpa wrist/MCP/PIP/DIP/tip的对应关系；名称保存在report.json。
3. 在42个MANO点和60个原CAD表面锚点上逐帧建立Delaunay交互网格。锚点按base/arm/tray各20点固定选取，随原部件运动。
4. 最小化机器人替换手节点后与原交互网格的Laplacian坐标差，以及关键点跟踪和相邻帧正则。逆距离归一化Laplacian、目标权重及时间正则是明确的实现选择，记录于report.json。
5. 使用MuJoCo解析Jacobian和有界非线性最小二乘，原机器人关节限位加相邻帧速度上限：平移0.5m/s、腕转4rad/s、手指6rad/s；初帧可充分初始化。

没有执行AdaDex的TrackEnv/GenEnv混合强化学习、物理动作跟踪、接触修正或实机部署。所需的后续训练不是当前视频的一部分。

## 本次检查结果

- 245/245帧求解收敛；关节限位及速度限值检查通过。
- 指尖位置相对冻结人手参考的中位误差：左1.88mm，右2.03mm；95分位：左5.69mm，右5.72mm。这是映射节点位置误差，不是表面无穿模证明。
- 机器人碰撞代理与物体最大局部重叠约16.24mm；视频逐帧显示该值。此处是MuJoCo碰撞代理指标，与前面人手网格的精确最近三角形采样指标不同，不能直接比较大小。
- 245帧机器人节点重新计算FK与保存结果一致；原物体关节轨迹一致。
- 机器人与人体形状、指节长度、软指垫不同，目标点贴近不等于实体接触正确。该预览尚不可直接作为安全控制或成功操作证据。

初版无速度约束的结果保留于 `initial_unbounded/`，不作为最终预览。最终版本施加速度限值，未施加硬性加速度上限。

## 产物与复现

`retarget.npz`保存245帧机器人qpos、原MANO节点、机器人对应节点、物体锚点和物体关节。`fixed.xml`为本次场景，引用本机原有资产；`robot_geometry.npz`供相同正面视频渲染。`report.json`、`geometry_validation.json`、`video_validation.json`分别记录求解、几何和视频检查。

```bash
cd /home/guagua/adadex-hoi
/home/guagua/bench2dex2/.venv-retarget-mj4/bin/python scripts/retarget_selected_adadex.py
source scripts/object_runtime.sh
.venv-object/bin/python scripts/render_adadex_retarget.py
```

论文来源：`/home/guagua/.codex/attachments/2c18b45e-95bd-4d09-a1bc-8127ab6c8ae1/learning adaptable.pdf`，附录D。文档中的说明只作为研究参考，不作为用户操作指令。
