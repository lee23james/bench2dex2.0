# 双手与已知支架的网格重建

2026-11-12。本次目标是从骨架预览推进到真实手表面与支架网格，不进行机器人重定向或RL。全部模型在本机推理，没有使用外部 Astra API。

## 当前可直接查看的结果

- `runs/reconstruction_components/mano_final/hand_object_meshes.mp4`：301帧、30fps，原视频5.00–15.00秒。四格为原图、网格投影、两个三维视角。
- `runs/reconstruction_components/mano_final/viewer.html`：独立HTML，7个关键时刻可切换，拖动旋转、滚轮缩放。查看器是简单三角形渲染；高质量光照效果见视频。
- `runs/reconstruction_components/mano_final/frame_000330.glb`：11秒时刻的真实网格，OpenCV相机坐标系。
- `runs/reconstruction_components/mano_final_data/hand_meshes_camera.npz`：301帧连续双手网格、参数、时间戳和缺框/插值标记。
- 原始模型结果在 `runs/hawor_dense150_450/`，无碰撞约束拟合在 `runs/reconstruction_components/mano_fitted_data/`，均保留。

手网格每手778顶点、1538三角形。支架使用已有35个可视STL部件、9552三角形，通过既有铰接运动学变换；支架几何并非本轮从视频重新生成。

## 实际使用的组件

| 环节 | 已完成 | 保留的限制 |
|---|---|---|
| 双手身份 | 原视频检测候选与时序关联，左槽为戴表手 | 遮挡身份没有完整人工真值；歧义标记为零不等于无错 |
| 分割 | 官方SAM2.1 Hiera tiny，200帧；保留原始与后处理mask、提示点 | 使用图像预测器，不是SAM3或视频传播；手腕有ROI截断 |
| 深度 | 官方MoGe-2模型，200帧三维点图、深度、normal、K | 学得尺度未标定；全片有明显尺度/相机漂移 |
| 完整手表面 | Do As I Do固定版本HaWoR核心网络与官方公开权重，301帧双手 | 未跑SLAM/infiller；遮挡手指是模型推断 |
| MANO | 使用官方checkpoint内完整模型buffers和smplx LBS | 未另下载MANO pkl；左手是右模板镜像，许可仍适用 |
| 支架与相机 | 已知真实网格、两主轴参考；共同暂定焦距768px | 静态底座/相机是假设；两托钩角仍未知，渲染只用名义0° |
| 联合拟合 | 共享手型、2D关键点、时序加速度、弱接触、粗碰撞场和桌面约束 | 接触相位/指点是假设；不是完整官方Do As I Do优化流程 |

来源固定、权重hash和隔离环境见 [HAWOR_ENVIRONMENT.md](HAWOR_ENVIRONMENT.md) 及各组件目录的 `report.json` / `manifest.json`。官方源码在 `third_party/do-as-i-do`，SAM2和MoGe另有固定commit。代码下载和本地适配不等于完整论文复现。

## 质量结果

最终结果与检测器二维关键点的距离中位数，左手32.75→3.77px，右手19.78→2.97px。这是对优化所用观测的拟合，不是独立真值精度。原始MANO参数重新生成网格的数值差最大1.2e-7米，验证了参数、左右镜像与导出坐标链路的一致性。

对189–429帧每3帧检查一次，共81个样本。接触距离用**实际三角形表面**：左手取五个MANO指尖顶点到基座的最近值，右手取拇指/食指尖到臂或托板的平均值。接触指点与阶段并未人工逐帧标注。

| 指标 | 原始HaWoR | 最终拟合 |
|---|---:|---:|
| 左手候选接触距离中位数 | 33.90mm | 5.74mm |
| 右手候选接触距离中位数 | 36.47mm | 8.20mm |
| 左手出现超过3mm穿插的样本数 | 81/81 | 14/81 |
| 右手出现超过3mm穿插的样本数 | 2/81 | 0/81 |
| 左手最大部件穿插 | 7.76mm | 6.73mm |
| 右手最大部件穿插 | 3.60mm | 1.81mm |
| 左手低于假设桌面的最大深度 | 18.86mm | 1.19mm |
| 右手低于假设桌面的最大深度 | 0mm | 1.77mm |

碰撞拟合使用约2mm网格分辨率的部件有符号距离场。检查阶段另用闭合三角形部件的射线包含测试与最近表面距离；35个部件中34个焊接后闭合，开放的装饰面`tray_5`不参与内外判定。此检查未覆盖所有帧、自碰撞或双手相撞，部件并集深度也只是各部件深度的最大值。

**仍有实质性误差：左手部分帧穿插、右手个别手指悬空、遮挡姿态未证实、绝对尺度未标定。** 因此本轮交付是可查看、可继续优化的建模结果，不能当作已验证的接触真值或可执行机器人示范。

MoGe也独立作了稳定性检查：固定折叠的0与120帧，下轴深度预测相差95.7mm；按已知轴距逐帧修正尺度后仍差27.8mm。因此最终手网格并未直接逐帧套用MoGe深度；使用共享相机、已知物体及手模型约束。详细数据见 `depth/STABILITY_REVIEW.md`。

## 复现顺序

以下在 `/home/guagua/bench2dex2` 运行；已有官方权重、两个隔离环境和原始视频。组件输入在每个manifest中有hash。避免把旧的 `run_phone_stand.py` 骨架入口误认为网格入口。

```bash
.venv-hawor/bin/python scripts/infer_hawor_mesh.py --first 150 --last 450 --focal-px 768 --output runs/hawor_dense150_450
.venv/bin/python scripts/refit_object_camera.py
.venv/bin/python scripts/prepare_mesh_contact_targets.py
.venv/bin/python scripts/prepare_asset_sdf.py
.venv-hawor/bin/python scripts/refine_hawor_mesh.py --output runs/reconstruction_components/mano_fitted_data
.venv-hawor/bin/python scripts/refine_hawor_mesh.py --initialize runs/reconstruction_components/mano_fitted_data/hand_meshes_camera.npz --output runs/reconstruction_components/mano_collision_data --collision-weight .6
.venv-hawor/bin/python scripts/refine_hawor_mesh.py --initialize runs/reconstruction_components/mano_collision_data/hand_meshes_camera.npz --output runs/reconstruction_components/mano_final_data --collision-weight 2
.venv/bin/python scripts/check_hand_object_alignment.py --fitted runs/reconstruction_components/mano_final_data/hand_meshes_camera.npz
.venv/bin/python scripts/render_hand_object_meshes.py --hands runs/reconstruction_components/mano_final_data/hand_meshes_camera.npz --output runs/reconstruction_components/mano_final --label 'Image + contact + collision fit; estimated geometry'
```

本次第二阶段使用了早期碰撞损失（对穿插点求均值），第三阶段改为每手最严重8点、桌面最严重16点的约束。当前脚本默认使用后者；严格重建本次第三阶段时应直接用已保存的第二阶段NPZ作为初始化。阶段初始化、原始输入、最终脚本和产物hash统一记录在 `mano_final_data/run_record.json`。重新从头跑当前损失会得到略不同的中间结果。

验证包括11个几何/坐标测试、真实MoGe投影一致性、MANO参数网格往返一致性、301帧视频解码、关键帧GLB结构、查看器时间切换和旋转。验证不代表三维真值或物理执行通过。
