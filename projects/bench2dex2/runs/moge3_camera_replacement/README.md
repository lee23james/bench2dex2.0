# 真正替换MoGe相机估计：已完成重跑

2026-11-14，原MoGe-2的138帧采样及固定K中位聚合方法保持不变，替换为MoGe-3（2500 tokens、原生3步细化）。751.040 px取代757.166 px。没有新增pointmap物体平移。

两条分支各完成14个相机相关阶段，包括HaWoR运动估计、masked DROID/Metric3D、infiller、独立MANO导出、CAD相机重标定/LK、两轮TAPIR拟合、接触目标/SDF变换以及两次手部拟合。二维框、SAM3 mask、BootsTAPIR二维轨迹及CAD几何复用。

原生人手展示使用新HaWoR/MANO的原生输出，不把拟合手冒充原生。支架使用各相机下新拟合的两轴轨迹。相机对照均重新运行同一配方；历史多轮增量缓存另作原版参考。

## 视频（每份245帧、30fps）

- [MoGe-3相机：新原生手物视频](videos/moge3_native.mp4)
- [旧MoGe-2相机：同配方重跑控制](videos/moge2_control_native.mp4)
- [两种相机重跑对照](videos/camera_moge2_vs_moge3.mp4)：左MoGe-2，右MoGe-3；上叠加，下同一固定三维视角。
- [用户原版与真正MoGe-3替换对照](videos/original_vs_camera_moge3.mp4)：左原版，右新MoGe-3。

三维视图先把各自相机结果变换回共同CAD世界坐标，再使用原版参考相机固定查看；源视频叠加各用其正确K和CAD到相机变换。没有用换查看视角伪造改善。

## 完整245帧诊断

| 指标 | 历史原版 | 旧K同配方控制 | 新MoGe-3 K |
|---|---:|---:|---:|
| 固定焦距 px | 757.166 | 757.166 | 751.040 |
| 独立人工特征中位/P95 px | 3.18/14.63 | 3.35/14.14 | 3.27/14.76 |
| left 原生手关键点分歧中位/P95 px | 48.48/135.61 | 48.48/135.61 | 48.41/135.53 |
| left 指尖候选接触距离中位/P95 mm | 13.37/20.84 | 13.37/20.84 | 13.58/21.51 |
| left 最大采样穿透 mm | 4.65 | 4.65 | 4.65 |
| right 原生手关键点分歧中位/P95 px | 34.88/81.78 | 34.88/81.78 | 34.87/81.73 |
| right 指尖候选接触距离中位/P95 mm | 21.37/51.53 | 21.45/51.51 | 21.35/51.39 |
| right 最大采样穿透 mm | 7.03 | 7.03 | 7.07 |

独立人工特征只有源帧170的5点，不能概括整段三维准确率；二维手关键点来自另一个估计器，也不是真值。接触为左手五指尖到base的最小距离、右手拇/食指尖到tray距离均值；SDF穿透采样顶点与面中心。原生手本身未经碰撞优化，不应期待所有穿透消失。

底座在两个新分支中都由固定底座CAD标定模型约束；位置跨度为零是该模型假设，不是独立证据。两轴变化与手顶点/指旋转变化、逐帧指标以及SLAM估计记录见validation.json。

## 解释与边界

- 这是相机估计组件的真正替换，并重跑了相机相关的三维步骤；不是之前失败的额外物体平移实验。
- 新焦距约减少0.81%，单靠这一点不会大幅改变遮挡手指形状。是否改善需要查看原图对应、有限人工特征和接触/穿透诊断，不能仅以版本号判断。
- 同配方控制与历史CAD结果可能因重建初始化/早期手部拟合历史不同而有差异。实际配方与seed对两个相机分支一致，原版始终保留。
- SAM3D/Fast-SAM3D不属于此CAD主线。本轮没有声称重跑MoGe-3条件下的SAM3D生成与刚体跟踪。
- 没有替换冻结视觉基线，也没有执行retarget、仿真控制或RL。

## Pipeline与复现

详细组件关系、官方单刚体线与当前CAD适配的区别见[Pipeline说明](../../docs/CAMERA_REPLACEMENT_PIPELINE.md)。

```bash
cd /home/guagua/bench2dex2
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 .venv-moge3/bin/python scripts/estimate_moge3_replacement_camera.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 .venv/bin/python scripts/run_camera_replacement.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 .venv/bin/python scripts/render_camera_replacement.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 .venv/bin/python -m pytest tests -q > runs/moge3_camera_replacement/logs/pytest.log
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 .venv/bin/python scripts/summarize_camera_replacement.py
```

需要已下载的许可模型和本地输入。新目录保存完整步骤命令/耗时/hash，续跑校验相机和输出，不覆盖旧冻结快照。原始模型不随文档分发。

MANO/SMPL+H was used for character animation courtesy of the Max Planck Institute for Intelligent Systems.
