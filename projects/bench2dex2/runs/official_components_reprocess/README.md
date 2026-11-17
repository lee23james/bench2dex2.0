# 手机支架：接入 Do As I Do 官方组件的重处理

输入为 `data/raw/phone_stand_oblique.mov` 的源帧 80–324，共245帧、30fps。
此目录保留原始估计、SAM3第一轮结果和碰撞修正结果，旧交付未覆盖。

## 实际改动

1. 使用官方固定版本 SAM3 和已校验的本地 sam3.pt，执行双手及支架视频分割。源帧200的旧SAM2掩码仅用于生成正负提示点，并非逐帧复制。左右手由固定实例ID延续，不能把实例ID当作独立测得的解剖身份。
2. 单点簇只选中了底座，结果保存在 sam3_base_only；修正为覆盖整个支架的分散提示点。sam3 为修正后的245帧结果。raw_masks保留重叠预测，拟合掩码将重叠像素排除。
3. 使用官方固定版本 BootsTAPIR、v2权重，256x256全片推理，输出48个点的原图坐标与可见性分数。点来自双手和支架；未把多个关节部件当作一个刚体拟合。
4. SAM3左手轮廓进入现有MANO修正器，同时保留左腕20度朝向信任范围、接触假设、时序和稠密表面SDF碰撞。第一轮 fitted 结果有一帧左手穿透3.46mm，因此补充更强碰撞权重15、1mm间隙、300轮优化，输出 refined_collision。
5. 修正官方 run_sam3_video.py 未传递 --checkpoint 参数的问题；本地适配器保留源帧ID和30fps，避免时间错位。

## 查看

- sam3/segmentation_comparison.mp4：原图与SAM3分割。
- bootstapir/point_tracks.mp4：双手和支架的可见点轨迹。
- render_collision/hand_object_meshes.mp4：最终碰撞修正候选的四格三维对照。
- render_collision/viewer.html：交互式关键帧模型。
- orientation_audit.json、dense_audit_collision.json：朝向与几何检查。
- video_validation.json：视频完整解码记录。

## 与完整官方流程的差别

最终245帧稠密有限表面采样结果（dense_audit_collision.json）：

|指标|上一版|SAM3 + 碰撞修正候选|
|---|---:|---:|
|左手最大部件穿透/mm|1.448|1.495|
|右手最大部件穿透/mm|1.309|0.477|
|任一手超过3mm的帧数|0|0|
|左手假设接触距离中位数/mm|3.457|3.366|
|右手假设接触距离中位数/mm|4.694|5.504|
|左掌方向变化95分位/度|1.522|1.507|

方向指标使用源帧100–290，掌面法向z换号均为0。三个交付视频均完整解码245帧。新候选右手穿透减小，但接触间隙变大；左手穿透基本相当。这是约束权衡，尚不能认定总体姿态更准确。

手网格仍初始化自此前适配的HaWoR推理，未重新运行完整HaWoR detector/infiller/SLAM链。MoGe-2相机估计、已有两轴CAD与关节轨迹继续使用；SAM3D/Fast-SAM3D对象生成与官方单刚体guided tracking未执行。本任务已有可动部件CAD，逐帧生成整个支架的单一刚体mesh无法表达两轴关节运动。

BootsTAPIR已经实际推理，但轨迹尚未进入关节轨迹或手指位置优化。当前轮廓拟合仅作用于左手，右手仍主要由二维关键点和碰撞等项约束。下一步是给轨迹建立明确的CAD部件/手表面对应，再联合优化根位姿、两个关节角和接触；分割、图像点轨迹均不能直接提供被遮挡手指的三维真值。

输出仍有手指与原图的局部姿态偏差。有限表面采样的低穿透不等于无穿模或物理有效；尚无手自碰撞、双手碰撞、接触力验证。不能仅凭SAM3名称或较平滑的掌面判断准确。

复现：在仓库根目录执行 `bash scripts/reprocess_phone_stand_official_components.sh`。
