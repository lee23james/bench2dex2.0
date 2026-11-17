# 左手掌面翻转修正与官方流程核对

日期：2026-11-13。

## 结论与证据

左手不是仅有展示抖动。使用腕、食指MCP、小指MCP构成的掌面法向，在源帧100–290内：原始HaWoR结果的相机z分量没有换号，碰撞拟合出现14次换号，上一版时序拟合仍有8次。本次方向信任范围+掩码拟合为0次；相邻帧掌面方向变化95百分位由8.65°降低到1.52°。该指标检查相机朝向一致性，不表示每次换号都是180°翻转，也不证明三维真值准确。

问题来自拟合的根部旋转自由度：不可靠、遮挡的二维检测点参与约束，而分割没有进入优化，弱姿态先验不能阻止错误的掌面朝向。镜像/参数往返检查本身不能证明姿态正确。

本次保留HaWoR每帧左腕朝向作为先验，允许20°调整；仍优化手指、平移、碰撞和时间连续性。SAM2逐帧可见手掩码与支架掩码现在真正参与拟合：投影表面覆盖及越界损失。缺失掩码的帧不制造观测；物体遮挡区域允许隐藏手几何投影。该近似不是精确可微渲染，尚无可靠逐手指可见性真值。

12个检查帧的SAM2轮廓IoU，旧碰撞版均值0.692、新版0.786；116帧0.548→0.876，122帧0.535→0.879。由于本次掩码参与优化，该指标是拟合一致性检查，不是独立准确性验证。

## 为什么仍然不是完整Do As I Do

|组件|官方链路|本地实际|
|---|---|---|
|分割|SAM3|SAM2.1；本次开始参与左手拟合|
|对象mesh|SAM3D|已有分部件支架CAD；SAM3D与SAM3是不同组件|
|手网格|HaWoR/MANO及其完整处理|官方HaWoR网络+检查点MANO缓冲适配；未完整执行SLAM/infiller|
|跨帧点追踪|TAPIR|局部LK用于物体特征，TAPIR未运行|
|物体姿态|guided tracking、投影及尺度优化|已知铰接机构+人工特征的两轴拟合|

官方SAM3子模块现已初始化到Do As I Do固定版本b8e18f5f021fb27c4f6eeb1a8f4ecfa3fa0bec39。
本次检查：官方 facebook/sam3/sam3.pt 返回HTTP401、GatedRepo，Hugging Face客户端没有登录。没有绕过授权，也没有声称运行了SAM3。需要已获访问权限的本机登录或合法取得的本地sam3.pt才能运行。
官方说明：https://github.com/malik-group/do-as-i-do/blob/main/reconstruction/README.md

SAM3负责分割，不直接确定MANO掌背方向；换分割模型不能替代修复根部旋转与姿态约束。

## 查看与复现

- trust_render/hand_object_meshes.mp4：本次245帧原图、投影叠加、固定相机两种三维视角。
- trust_render/viewer.html：交互式关键帧。
- trust_render/frame_000122_review.jpg：此前坏帧的新叠加。
- palm_orientation_comparison.png、orientation_audit.json：原始/两版旧优化/新优化掌面方向对照。
- trust_silhouette_check.json：逐检查帧轮廓IoU。
- dense_audit.json：全245帧有限表面采样的物体穿透检查。

本次主命令（在 /home/guagua/bench2dex2 下执行）：

```bash
.venv/bin/python scripts/reset_left_root.py
.venv/bin/python scripts/refine_hawor_mesh.py --scene-config configs/phone_stand_oblique_scene.json --initialize runs/palm_orientation_repair/root_restored/hand_meshes_camera.npz --asset-sdf runs/api_collision_repair/asset_sdf --output runs/palm_orientation_repair/trust_refined --collision-weight 3 --contact-weight 0.3 --left-accel-weight 10 --left-speed-weight 0.1 --left-root-max-deg 20 --left-keypoint-weight 0.25 --left-silhouette-weight 5 --left-masks runs/group_meeting_20261112/oblique/masks.npz --iterations 400
.venv/bin/python scripts/audit_palm_orientation.py
```

这里是局部单目重建修复实验，隐藏手指、真实相机和接触尚未独立测量。上一轮低穿透和低速度不足以作为姿态正确的验收，本次补充了朝向和掩码约束；仍需逐指可见性、接触对应和手自碰撞检查。

## 本次几何与输出验证

16项测试通过；完整解码245帧；左手旋转矩阵行列式检查通过。

```json
{
  "left": {
    "valid_sample_frames": 245,
    "contact_hypothesis_sample_frames": 225,
    "hypothesis_contact_distance_mm_median": 3.4568850601779775,
    "max_component_penetration_mm": 1.4476588097024747,
    "sampled_frames_with_gt_3mm_penetration": 0,
    "max_below_assumed_table_mm": 1.2688825428769368
  },
  "right": {
    "valid_sample_frames": 245,
    "contact_hypothesis_sample_frames": 215,
    "hypothesis_contact_distance_mm_median": 4.693849998051324,
    "max_component_penetration_mm": 1.3090656641936695,
    "sampled_frames_with_gt_3mm_penetration": 0,
    "max_below_assumed_table_mm": 0.0
  }
}
```
