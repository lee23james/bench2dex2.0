# MoGe-3：冻结人手与两轴CAD的245帧受控实验

2026-11-14，实际执行完成。实现根目录 `/home/guagua/bench2dex2`。

## 结果与选择

官方MoGe-3已实际运行两套245帧：2500 tokens公平预算、3600 tokens默认预算，均包含3次原生稀疏3D细化。MoGe-2也重新逐帧运行245帧；MoGe-v1复用已经实际推理的同批245帧pointmap。没有只换版本名，也没有退化成v3粗层输出。

**MoGe-3改善了对冻结几何的部分深度与重投影兼容性，但不能直接替换当前手物对齐。** 以下为最新用户选定的人手参考、左手锚、完整源帧80–324（245帧），除峰峰值/步长外为中位数：

| 指标 | MoGe-2 2500 | MoGe-3 2500 | MoGe-3 3600 |
|---|---:|---:|---:|
| 手物相对深度绝对残差 mm | 24.35 | 21.44 | 21.28 |
| 底座相对原轨迹偏移 mm | 20.67 | 18.43 | 18.77 |
| 底座时间峰峰值 mm | 41.41 | 67.44 | 70.24 |
| 相邻帧底座位移P95 mm/帧 | 5.83 | 7.46 | 5.40 |
| 物体特征重投影 px | 12.43 | 10.98 | 10.92 |
| 左/右候选接触距离 mm | 4.33/17.80 | 4.88/17.87 | 4.83/17.72 |
| 左/右最大采样穿透 mm | 8.10/6.90 | 8.09/7.01 | 8.11/7.02 |

冻结原轨迹的重投影中位数4.57 px、底座漂移0、左/右接触距离10.72/18.82 mm、左/右最大采样穿透6.61/6.60 mm。因此物体平移候选虽然缩短左指尖距离，仍可能加深穿透。相对深度更接近参考也没有自动消除底座随帧变化的问题。完整片段两端变化比交互核心段明显。

交互段95–309单独统计：v2→v3默认深度残差24.95→21.91 mm，底座偏移20.94→18.35 mm，重投影12.72→10.75 px，时间峰峰值19.43→28.87 mm。不要把215帧区间指标与245帧指标混用。右手锚、旧拟合人手参考、v1以及P95见[完整实测表](../runs/moge3_depth_comparison/measured_results.md)和[CSV](../runs/moge3_depth_comparison/metrics.csv)。

本轮决定：保留冻结参考；MoGe-3保留作后续带置信度的深度观测，不直接采用逐帧独立平移。后续若获授权优化，应先区分左右手锚和接触阶段，对低置信度/遮挡帧降权，联合桌面、固定底座、重投影、碰撞与时序约束。此处尚未执行这些优化，也未推进retarget。

## 冻结范围与比较方法

主参考是另一个实验目录中最新选定的 `selected_right`：

`/home/guagua/adadex-hoi/runs/accepted_right_v1/snapshot/hands.npz`

它来自WiLoR/Dyn-HaMR stage1及既有MoGe-v1手部深度平移，手SHA256为 `7f32cf41aecff6f0082b0973f844469914e8f689d4a00dd43eefe55d764f7b2b`。旧HaWoR/MANO拟合版SHA256为 `8e4b898970b4fc40daf1db322d7a787bcd0de9510d36304b6669583508647f4b`，另外保留作附表。两套各79文件manifest在评估前后和最终验收均校验一致。两套CAD、物体原轨迹、相机相同。

始终固定人手顶点/关节、CAD形状/尺度、两轴角度、底座朝向、相机外参与投影内参。原相机焦距757.166 px。各MoGe预测内参只记录，不替换原内参。没有重新拟合人手，没有更改原始物体轨迹。

为了回答“若加入该深度会怎样改变手物对齐”，仅在独立 `candidates/` 生成整个物体沿原相机平移方向的单标量平移建议。CAD角度、形状和尺度不变，建议未写回任何冻结文件。**严格保持手物位置全部不动时，接触距离和重投影当然完全不变；这些模型相关指标仅针对独立候选。** 对照视频左上始终是原冻结参考。

复用Do As I Do官方 `compute_optimal_scale` 及射线前表面锚方法：手锚尺度 `k=hand_real_z/hand_pointmap_z`，物体目标 `hand_real + k*(object_pointmap-hand_pointmap)`，最小二乘求整体物体平移倍率。主比较使用四模型共有有效像素、每手/物最多2000条射线、相同源帧seed和相同原投影相机。245帧所有候选均有效，物体共有有效像素比例均为1。

深度残差另外使用同一批物体前表面命中像素，比较 `k*(pointmap_object_z-pointmap_hand_z)` 与冻结几何的手物前表面Z差，避免把几何表面和深度mask中心混为一个指标。它评价**与参考的兼容性**；没有RGB-D真值。主参考已经用过v1深度，v1取得约4.13 mm残差具有参考偏向，不能推导v1普遍比v3准确。

接触距离：左手五指尖到base的最小距离，右手拇/食指尖到tray距离均值。它不是逐阶段人工接触真值。穿透使用既有CAD SDF，采样手顶点与面中心；不是精确连续网格碰撞证明。重投影使用可见TAPIR点，这些点参与过原CAD拟合，不能当成独立真值。

## 查看产物

- [深度六宫格视频](../runs/moge3_depth_comparison/videos/depth_comparison.mp4)：RGB、冻结几何参考、v1、v2、v3公平预算、v3默认预算。统一左手锚标尺，色域固定−120到+120 mm，无逐帧拉伸色域。
- [左手锚原视角叠加](../runs/moge3_depth_comparison/videos/left_overlay.mp4)、[右手锚叠加](../runs/moge3_depth_comparison/videos/right_overlay.mp4)：冻结参考/v1/v2/v3默认，画面文字标出候选位移和距离。
- [左手锚固定正面三维](../runs/moge3_depth_comparison/videos/left_front.mp4)、[右手锚固定正面三维](../runs/moge3_depth_comparison/videos/right_front.mp4)：world +X朝−X，+Z向上，固定正交相机；灰线是原假定桌面。
- [左锚逐帧指标图](../runs/moge3_depth_comparison/metrics_left.png)、[右锚逐帧图](../runs/moge3_depth_comparison/metrics_right.png)。
- `evaluation.json`保存每帧原始测量；`summary.json`含完整/交互区间和时间漂移；`validation.json`含全部5视频解码验收、权重及冻结文件hash。

全部5视频实际解码245帧，30fps，8.17秒；没有插帧或丢帧。

## 环境与来源

推理环境 `.venv-moge3`，原视觉/HaWoR/仿真环境不变。复用原Torch2.7.0+cu128，在独立环境覆盖NumPy2.2.6、Triton3.5.1、FlexGEMM1.0.0。GPU为NVIDIA RTX4090（系统报告49140 MiB）。

| 来源 | 固定版本 |
|---|---|
| [官方MoGe](https://github.com/microsoft/MoGe) | `74fbce054ebed49800de42d0ad0e83495065719a` |
| [官方FlexGEMM](https://github.com/JeffreyXiang/FlexGEMM) | `b2fadb29d41846c7981ade6801ffc689fae119cf`，与MoGe依赖固定值相同 |
| utils3d-moge | `62f09d58509485564e24d5d9f6aac9ee9ebc0c37` |
| Do As I Do | `824591b808c342b20079c3b4198a8c2bdf88c74e`，实际辅助脚本hash另存evaluation.json |
| [MoGe-3权重](https://huggingface.co/Ruicheng/moge-3-vitl) | revision `184008f877d7ad1ad4c2cd2182a9bd1f63d0e5be` |

v3权重位于 `weights/moge-3-vitl/model.pt`，SHA256 `9b41b7b9f65ad80aab7ad686f5e9cc0d1fd33f1964022618dfbcd52fc1fb7925`，与官方LFS元数据核对一致。v2权重SHA256 `280741fd09bc3f403ccff9967784c2a391b52d2c0742ae3efdb21d9f90cc1a01`。推理manifest记录每张RGB的hash、权重、token数、精度、内参、用时与显存。原生v3细化权重加载缺失会直接报错。

遇到过真实兼容错误：Triton3.3编译FlexGEMM哈希核时 `dtype has no attribute itemsize`。仅在新环境升级Triton3.5.1后，源帧200实际3步细化成功，之后两套完整245帧均通过。没有改官方数学实现。Torch2.7包原本固定Triton3.3，因此此处验证范围是直接eager推理与原生稀疏核，不是torch.compile或训练。v2全量先在3.3运行，另以3.5.1复测帧200，坐标最大差异0。细节见 `compatibility.json` 和 `v2_compatcheck/equivalence.json`。

## 复现

前提：本地许可允许的手模型/冻结快照、245张RGB、SAM3 mask、CAD SDF、TAPIR特征、v1缓存及各模型权重存在。这是从已有资产开始的受控实验，Git代码副本不包含全部许可资产。先读 `configs/moge3_depth_comparison.json` 核对两个参考路径。推理只依赖帧序列，不把其中旧hands hash误当成本轮主参考；主参考定义由评估config决定。

新建隔离环境（已有环境无需重复创建）：

```bash
cd /home/guagua/bench2dex2
uv venv --python .venv/bin/python --system-site-packages .venv-moge3
uv pip install --python .venv-moge3/bin/python --no-deps -e third_party/FlexGEMM numpy==2.2.6 easydict triton==3.5.1
.venv-moge3/bin/python - <<'PY'
from pathlib import Path
import sysconfig
root = Path.cwd()
paths = [root/'.venv/lib/python3.11/site-packages', root/'third_party/MoGe', root/'third_party/utils3d-moge']
(Path(sysconfig.get_paths()['purelib'])/'benchvision.pth').write_text(''.join(str(p)+'\n' for p in paths))
PY
```

一键重跑（推理支持按相同identity续跑；评估/渲染重新生成实验输出）：

```bash
bash scripts/run_moge3_depth_comparison.sh
```

脚本顺序：`infer_moge3_comparison.py`三套模型→`evaluate_moge3_depths.py`→`render_moge3_depths.py`→`summarize_moge3_depths.py`。若v1缓存缺失，用现有 `scripts/hoi_official_pointmaps.py`恢复；不要把仅抽帧的旧MoGe-2缓存用于本实验。细化初始层另存 `v3_step0/pointmaps`，仅诊断，不混入主表。

验收包括：每模型245份540×960×3 float32点图，三套新推理RGB hash一致、v3实际3步配置与完整推理记录、权重校验、16份候选的角度/相机/底座朝向不变、两套79文件manifest不变、5视频实际逐帧解码。原视觉环境pytest：22通过、1跳过、2个subtests通过，见本实验pytest.log；跳过的是当前环境未安装物理组件的contact测试，未在此轮重复物理实验。unittest另有17项（1跳过）记录于tests.log。
