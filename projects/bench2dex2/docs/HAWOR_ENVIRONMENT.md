# 本地 HaWoR 手表面推理记录

日期：2026-11-12，Asia/Shanghai。本轮完成官方公开权重、隔离依赖和实际手表面推理；没有调用推理 API、运行 SLAM 或重新训练网络。输出是视觉模型估计的手表面，包含模型补全的遮挡几何，不是扫描真值。

## 1. 已下载资产与来源校验

公开链接来自 [malik-group/HaWoR README](https://github.com/malik-group/HaWoR/blob/main/README.md)。`scripts/setup_hawor_components.py` 先取得文件大小，再从 Hugging Face 官方 raw Git LFS 指针读取 SHA256，下载后逐一比对；不能把重定向后的 HEAD ETag 当作文件 SHA。

| 文件 | 大小（字节） | SHA256 |
| --- | ---: | --- |
| `weights/hawor/hawor.ckpt` | 3,267,481,572 | `4d1cc43853c190d6f2c10d9b6295c73109f0faf9ef41ac817a2b31d94b4823f2` |
| `weights/hawor/infiller.pt` | 418,603,497 | `30715e7e72e91d4e164bb762c7ea613dcff5448dbda5fabf40b4054e408cc5c2` |
| `weights/hawor/detector.pt` | 53,582,271 | `5ef3df44e42d2db52d4ffe91f83a22ce9925e2acc9abebf453f2c5d22e380033` |
| `weights/hawor/model_config.yaml` | 2,743 | `edfe12dc14ce371d698da722b59acfed5b4a38a7f8f5116cbc1fce459a07dd2d` |

合计 3,739,670,083 字节。官方预期路径已链接到上述文件，原有路径不会被覆盖。来源、下载过程与实际校验结果见 `runs/hawor_components_status.json`。

## 2. MANO 文件与 checkpoint 自带模型

本地按精确 MANO 左右手文件名搜索没有找到可用文件；搜索范围和不可读路径已写入下载报告。没有读账户、令牌、密钥或 cookie，没有寻找镜像。MANO [官方 Download](https://mano.is.tue.mpg.de/download.php) 会跳转登录页；新用户须 [注册](https://mano.is.tue.mpg.de/register.php) 并接受其许可、隐私条款。

**本轮推理没有另取 MANO pkl。** 官方 HaWoR checkpoint 本身包含完整的 13 项 `mano.*` tensor，包括模板 `[778,3]`、面 `[1538,3]`、shape basis `[778,3,10]`、pose basis `[135,2334]`、关节回归 `[16,778]`、蒙皮权重 `[778,16]`、父子关系与 21 关键点映射。已用 `torch.load(weights_only=True, mmap=True)` 读取；无关的 OmegaConf 元数据以不执行业务逻辑的占位类型加载。详情在 `runs/hawor_checkpoint_structure.json`。

`scripts/infer_hawor_mesh.py` 直接使用这些已校验的 tensor，通过已安装 `smplx.lbs` 实现官方 `MANOLayer/query` 的接口；没有合成或导出 MANO 模型文件。官方 HaWoR backbone、两个时序模块和 hand head 保持原实现，加载 checkpoint 后没有 missing/unexpected state keys。构造阶段打印的 “init backbone from sratch” 在完整权重加载前出现，不能把它当作最终模型随机初始化的证据。

该 checkpoint 只提供右手模型。左手通过对右手输出显式 X 镜像、翻转三角形绕序得到；左右身份来自已经视觉核对的 tracker。它不是单独的 `MANO_LEFT.pkl` 模型，参数字段仍标成 canonical right representation。

技术上 checkpoint 已足够生成本轮手网格；公开下载不替代上游许可。模型和相关组件仍分别遵循 [HaWoR 模型许可](https://github.com/malik-group/HaWoR/blob/main/license.txt) 与 [MANO 许可](https://mano.is.tue.mpg.de/license.html)。本文件不声称获得额外分发或商业使用权。

## 3. 隔离环境

环境位于 `.venv-hawor`，使用 UV 管理的 Python 3.10.22、PyTorch 2.7.0+cu128、torchvision 0.22.0+cu128。没有升级或修改原有 Conda 环境，也没有把整个根项目装进 Python 3.10；它是独立的官方手网络适配运行环境。

```bash
uv venv --python 3.10 .venv-hawor
uv pip install --python .venv-hawor/bin/python torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv-hawor/bin/python -r envs/hawor_inference_requirements.txt
```

PyTorch 2.x/CUDA 12.8 是本机适配组合，区别于 HaWoR 最初测试的 1.13/CUDA 11.7。官方 Do As I Do 安装脚本也单独讨论了现代 PyTorch 路线。具体可重现版本见 `envs/hawor_inference_resolved.txt`；CUDA、GPU、导入和环境记录在 `runs/hawor_environment_status.json`。本机 GPU 总显存约 48 GiB，已验证这条最小手网络 CUDA 推理。

为了不为静态镜头任务运行整套 SLAM，该适配器不导入官方 `demo.py`，直接调用 `lib.models.hawor.HAWOR`。未安装 DROID-SLAM、Metric3D 或 PyTorch3D，也未执行 infiller。已下载 infiller/detector 供后续使用，但本次手框来自 tracker，不是 detector。

## 4. 实际输出和复现

初次试跑：原视频 330..345，共 16 帧，左右手各 16/16 输出有限且正深度。文件为 `runs/hawor_pilot16/hand_meshes_camera.npz`。当时使用片段 MoGe 估计的中位焦距约 754.605 px，保留在其 `camera_K`，没有追改成新焦距。

正式连续小段：150..450，共 **301 帧**，左右手各 301/301 输出有限且正深度，实际用时约 **22.45 秒**。输出为 `runs/hawor_dense150_450/hand_meshes_camera.npz`，配置、来源与局限在同目录 `manifest.json`，数据检查在 `data_validation.json`。

```bash
.venv-hawor/bin/python scripts/infer_hawor_mesh.py --first 150 --last 450 --focal-px 768 --output runs/hawor_dense150_450
```

这里固定 `fx=fy=768, cx=479.5, cy=269.5`，与当前物体拟合共同使用暂定相机。768 来自 MoGe 估计的总体选择，不是实测相机标定。没有通过逐帧 FOV 变化解释手的深度变化。

核心 NPZ 字段：

| 字段 | 形状/定义 |
| --- | --- |
| `frame_indices`, `timestamp_s`, `source_pts` | `[N]`，原视频序号与解码 PTS |
| `vertices_camera_m` | `[N,2,778,3]`，相机 XYZ，左右顺序为 left/right |
| `joints_camera_m` | `[N,2,21,3]`，相机 XYZ，官方 OpenPose 关节顺序 |
| `faces_left`, `faces_right` | `[1538,3]`，左右面绕序明确 |
| `valid` | `[N,2]`，有限、全表面正深度；不是准确性评分 |
| `camera_K` | `[N,3,3]`，实际使用的 K；本段全部固定 |
| `bbox_xyxy_px`, `bbox_observed`, `bbox_interpolated` | 框与观测/插值来源；局部三维关键点没有作为相机平移输入 |
| `hand_identity_ambiguous` | `[N]`，保留源 tracker 的身份歧义标记 |
| `left/right_vertices_image_xy_px`, `left/right_joints_image_xy_px` | 表面/关节通过实际 K 的投影 |
| `left/right_rotmat_canonical_right`, `left/right_betas`, `left/right_translation_camera_m` | 预测参数；左手的镜像约定另行记录 |

三维单位来自学得的相机/手模型，尚未证明绝对尺度和手物接触准确。独立 16 帧窗口也可能出现接缝。本轮没有物体接触优化、世界系/机器人变换或物理可执行验证；后续应看同步投影、表面与物体的相对距离，再处理尺度和接触修正。
