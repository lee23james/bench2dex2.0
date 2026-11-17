# OmniHOI 思路的独立手物重建工程规划

核对日期：2026-11-14。本文是交给另一个模型执行的设计方案；本轮只读取论文、官方页面和已有工程，没有安装新环境、运行重建或修改旧结果。

## 1. 建议与复现边界

建议新建 `/home/guagua/omnihoi-recon`，先实现论文第 3.1 节的手物重建，再扩展到手机支架的铰接运动。第一阶段交付同一视频的双手 MANO、支架关节运动、投影叠加和固定三维视角对比，不接机器人、RL 或实机。

有两个事实必须保留：

- **目前没有找到可核验的 OmniHOI 官方实现仓库。** 官方项目页能访问，但页面没有代码链接；GitHub 公开仓库名称检索也未找到相应实现。不能编造 `git clone OmniHOI` 命令。后续实现前再检查一次作者页面；若仍未发布，则称为“依据论文实现的适配版”。
- **论文完整视频重建实验避开了铰接物体。** 第 4.3 节明确说明没有采用 ARCTIC 的铰接物体视频。手机支架需要新增部件分割和关节约束，不能把整段展开当作一个刚体交给 FoundationPose。

新方法的重点不是再换一次 WiLoR，而是论文的：像素对应的手部三维放置、桌面点图对齐、物体邻域加权、图像与接触交替优化，以及薄物体的手指贯穿修复。这些环节需要自己集成和实现。

## 2. 已有数据与对照

| 用途 | 已核对的位置与约定 |
| --- | --- |
| 主视频 | `/home/guagua/bench2dex2/data/raw/phone_stand_oblique.mov` |
| 首轮片段 | 原视频零基帧号 80–324，含两端，共 245 帧；已有对照为 30 fps |
| 另一视角 | `/home/guagua/bench2dex2/data/raw/phone_stand_side.qt`；不同次操作，不能当同步双目 |
| 原视频清单 | `/home/guagua/bench2dex2/data/raw/manifest.json`，已有 SHA256 |
| 冻结基线索引 | `/home/guagua/adadex-hoi/ACTIVE_HOI_BASELINE.json` |
| 冻结基线目录 | `/home/guagua/adadex-hoi/runs/accepted_right_v1/snapshot` |
| 已有穿模诊断 | `/home/guagua/adadex-hoi/runs/accepted_right_v1/penetration_review/report.json` |
| 支架几何先验 | 上述冻结快照内的 `asset/`，包含 `design.json`、`mechanism.py` 和网格 |
| 旧环境适配记录 | `/home/guagua/adadex-hoi/envs/source_versions.json`、`envs/*resolved.txt`、`patches/` |

基线已包含 WiLoR、Dyn-HaMR 第一阶段和深度平移，但保留旧 CAD 与旧物体运动；它是视觉基线。已有诊断中，任一只手穿入超过 3 mm 的帧为 92/245，可作为重跑检查的参照，不能当人手三维真值误差。

输入、权重可只读引用；新源码、环境、缓存、姿态估计和渲染全部写入新工程。主实验可以复用物体形状先验，但必须重新估计物体运动。旧 `hands.npz`、`object_track.npz` 只用于对照或明确标注的消融。

## 3. 推荐代码结构

以下目录和文件均为**待实现**，本轮没有创建此工程。

```text
/home/guagua/omnihoi-recon/
├── README.md
├── pyproject.toml                 # 轻量调度、配置、IO；不强装全部模型
├── envs/
│   ├── perception.lock            # SAM 3.1、MoGe-3
│   ├── object.lock                # SAM 3D、FoundationPose
│   ├── refine.lock                # WiLoR、MANO、可微渲染、优化
│   └── sources.json               # 官方URL、commit、权重hash、补丁
├── configs/
│   ├── paper_rigid.yaml           # 论文刚体路线的小规模验证
│   ├── phone_stand.yaml           # 铰接支架主实验
│   └── ablations/                 # 每次仅关掉一个优化模块
├── third_party/                   # 官方组件独立checkout，固定commit
├── patches/                       # 兼容补丁，不隐藏改上游行为
├── weights/manifest.json           # 可指向已有只读权重
├── data/
│   ├── inputs.json                # 路径、hash、裁剪范围、输入来源
│   └── annotations/               # 部件提示、关键点、接触阶段、修订记录
├── assets/phone_stand/             # 几何先验的独立快照与hash
├── src/omnihoi_recon/
│   ├── cli.py                     # 子命令入口
│   ├── runner.py                  # subprocess调度不同Python环境、断点续跑
│   ├── schemas.py                 # 所有中间产物的数据约定
│   ├── io/
│   │   ├── video.py               # 解码、源帧号、PTS、画面旋转
│   │   ├── artifacts.py           # 读写、hash、阶段依赖检查
│   │   └── baseline.py            # 旧结果只读转换，不重新拟合旧版
│   ├── adapters/
│   │   ├── sam3.py
│   │   ├── moge3.py
│   │   ├── wilor.py
│   │   ├── sam3d.py
│   │   └── foundationpose.py       # 仅封装官方推理与输出转换
│   ├── geometry/
│   │   ├── cameras.py             # K、坐标、投影、图像变换
│   │   ├── mano.py                # 左右手、关节顺序、网格生成
│   │   ├── rasterize.py           # depth、silhouette、faceID、重心坐标
│   │   ├── sdf.py                 # link局部场与明确的内外符号
│   │   └── intersections.py       # 骨链/三角面相交、表面距离
│   ├── scene/
│   │   ├── align_pointmaps.py     # 桌面区域稳健Sim(3)对齐
│   │   ├── scale.py               # 全片共同尺度；可选尺寸标定
│   │   └── table.py               # 桌面平面与世界坐标
│   ├── objects/
│   │   ├── rigid.py               # SAM3D一次建模＋FP逐帧位姿
│   │   ├── articulation.py        # 支架FK、命名关节、限位
│   │   └── fit_articulation.py    # 底座SE(3)＋关节角联合拟合
│   ├── hands/
│   │   ├── identity.py            # 身体左右身份、检测缺失与遮挡
│   │   ├── place_dense.py         # 可见MANO与pointmap的像素对应
│   │   └── keyframes.py           # 二阶运动累计、自适应选帧
│   ├── optimize/
│   │   ├── image_alignment.py     # 论文遮挡顺序损失，逐指计算
│   │   ├── contact_penetration.py # 掌侧吸引、全表面排斥、包围面积权重
│   │   ├── crossing_repair.py     # 论文Algorithm 1
│   │   ├── alternating.py         # 图像→接触→贯穿修复
│   │   └── densify.py             # 源时间插值、全帧检查、局部补帧
│   ├── evaluation/
│   │   ├── geometry.py            # 独立三角形几何检查
│   │   ├── image.py               # 投影、遮挡与保留标注帧
│   │   └── compare.py             # 同帧、同资产、同相机对照
│   └── visualization/
│       ├── render.py              # 原图、overlay、固定正面/侧面
│       └── viewer.py              # Viser或离线GLB序列
├── scripts/                       # 环境建立、分阶段运行、打包
├── tests/                         # 坐标、SDF符号、薄板贯穿、FK与时间映射
└── runs/<run_id>/
    ├── manifest.json              # 配置、代码/权重/输入hash、改动与耗时
    ├── frames/ masks/ depth/      # 各自有元数据；不同配置不互相覆盖
    ├── initialization/            # 原始WiLoR、FP、放置结果
    ├── objects/ keyframes/ refined/
    ├── export/hoi_sequence.npz
    └── evaluation/ videos/ logs/
```

先保持上述模块边界，文件可以随实现进度逐个建立；不要先铺很多无功能的占位代码。

## 4. 官方组件与独立环境

| 环节 | 应使用的公开实现 | 说明 |
| --- | --- | --- |
| 分割 | https://github.com/facebookresearch/sam3 | 论文附录是 SAM 3.1，不能静默换成 SAM2 |
| 点图 | https://github.com/microsoft/MoGe | 使用 v3，论文为 `Ruicheng/moge-3-vitg`，不是已有 v1/v2 深度缓存 |
| 手初始化 | https://github.com/rolpotamias/WiLoR | MANO、裁剪到原图投影、左右镜像需明确 |
| 刚体形状 | https://github.com/facebookresearch/sam-3d-objects | 最清晰帧生成一次；没有自动恢复铰链的保证 |
| 刚体跟踪 | https://github.com/NVlabs/FoundationPose | 主线先用原版，避免引入 FoundationPose++ 额外变量 |
| 可微渲染 | https://github.com/facebookresearch/pytorch3d | 论文引用的实现；替换后端需记录并检查梯度/深度约定 |

建议一个独立工程内分成三个 Python 环境，通过磁盘产物串联，不在同一进程 import 所有模型：

- `.venv-perception`：Python 3.12，SAM 3.1 与 MoGe-3。SAM3 当前官方说明要求 Python ≥3.12、PyTorch ≥2.7；以当前安装说明解析后固定完整依赖。MoGe 的 uv 默认指向 cu130，若使用 cu128，显式配置，不能让安装器意外替换整个 CUDA/PyTorch 组合。
- `.venv-object`：以本机已运行过的 Python 3.11、PyTorch 2.7/cu128 组合为候选，重新建立环境，安装 SAM3D、原版 FP 及相应 CUDA 扩展。已有 `patches/` 只是兼容经验，需要逐项核对。
- `.venv-refine`：以已运行 WiLoR 的 Python 3.10、PyTorch 2.7/cu128 为候选，安装 MANO、可微渲染和优化依赖。PyTorch3D/native 扩展必须在本环境重新构建，不能拷旧二进制。

后两组是本机经验起点，不是本轮验证过的最终锁定版本。每组先做“单帧真实推理/渲染”再保存 lock。若 SAM3 与 MoGe3 实际解析冲突，再拆分 perception 环境。所有环境禁止 `system-site-packages`，不修改旧 venv、系统 CUDA 或系统库。

本机本轮 `nvidia-smi` 报告约 48 GiB 显存。单卡顺序执行大模型并落盘缓存；这不保证任何分辨率、batch 都能运行。MANO 和受限权重访问按已有授权核对，已有权重可只读引用并记录 hash。

## 5. 数据接口：先定清楚再写优化

所有阶段按原视频帧号关联，禁止用数组行号假定源帧号。导出单位为米、弧度、秒；`T_A_B` 表示把 B 坐标变到 A。相机系采用 OpenCV：x 右、y 下、z 前；世界系 z 向上，由桌面定义。

核心导出建议为一个 NPZ 加一个 JSON 元数据文件：

| 字段 | 形状/含义 |
| --- | --- |
| `source_frame_idx`, `timestamp_s` | `(T,)`；真实解码PTS及其原视频映射 |
| `K_px`, `image_size_hw` | 共同像素内参和有效画面尺寸；保留旋转/缩放/裁剪变换 |
| `T_world_camera` | 静态相机共同变换；不要用逐帧自由相机吸收重建误差 |
| `T_world_hand` | `(T,2,4,4)`；MANO根部坐标约定写入元数据 |
| `hand_pose_axis_angle` | `(T,2,45)`；15个手指关节，根部旋转已在变换中 |
| `hand_shape_beta` | 每只手共享shape，具体维数随MANO资产记录 |
| `joints_world_m`, `vertices_world_m` | `(T,2,21,3)`、`(T,2,778,3)`；21关节点顺序明确 |
| `T_world_base` | `(T,4,4)`；底座位姿 |
| `object_joint_q_rad`, `object_joint_valid` | `(T,4)`；下轴、上轴、左钩、右钩；轴名/零位/正向单列 |
| `T_world_link` | 由底座与FK计算，不能独立乱漂 |
| `hand_valid`, `observed`, `interpolated` | 估计可用性与数据来源分开；不可见不等于没有手 |
| `contact_link_id`, `contact_valid` | 每手每指的估计接触部件；未知可空，不是假定接触力 |
| `keyframe_mask`, `manual_edit_mask` | 选帧、补帧和手工介入可追溯 |

MoGe 原始 `intrinsics` 是归一化内参，转成像素内参后才能与 WiLoR/FP 共用；图像 resize 必须同步变换 K。pointmap 与输入图像逐像素对齐，跨帧桌面对齐应保留完整 Sim(3) 变换及残差，不只保存深度数组。

**现有代码的 SDF 符号与论文相反。** `/home/guagua/bench2dex2/scripts/prepare_asset_sdf.py` 当前为内部正、外部负；论文公式采用外部正。新工程统一外正内负，导入旧场时显式取反并做球体/薄板内外检查，否则穿透损失会反向。

## 6. 按这个顺序实现算法

### A. 输入、分割、点图与尺度

1. 用原视频 80–324 帧建立输入清单，保留源PTS、旋转和hash。先用少量代表帧验证所有适配器，再处理245帧。
2. SAM 3.1 分割左右手、桌面，以及 base/arm/tray；钩若不可辨认则标记未知。部件词语分割不可靠时允许少量点/框提示和人工修订，保存修改记录，不能假定文本提示能稳定区分所有部件。
3. MoGe-3 输出点图和有效像素。按论文取三帧焦距估计的中位数，以图像中心为主点；随后固定整片相机模型。单目K仍是估计，不是实测标定。
4. 静态桌面区域将各帧点图稳健对齐到第一参考帧，报告平面残差和尺度漂移。桌面缺失/反光或相机确有移动时报告适用性问题，禁止硬套静态相机再掩盖错误。
5. `paper_hand_scale` 模式按论文用全片手部拟合尺度中位数固定共同单位；`known_asset_scale` 模式用已知轴距110mm等尺寸约束共同尺度。后者属于支架扩展，独立命名。禁止分别缩放左右手或每帧任意缩放来改善截图。

### B. 物体：两条分支共享接口

- `rigid`：先选视频中物体形态不变的短段，验证 SAM3D → FP → 投影。按论文尽量选遮挡≤5%、可见掩码最大的参考帧，生成一次网格。没有满足条件的帧时记录偏离，不把它写成已满足。
- **`articulated_cad`：手机支架主线。** 复用冻结资产的几何和关节定义，重新估计 `T_world_base(t)` 与关节角。部件FP结果仅作有置信度的初值；小型、薄片、对称或严重遮挡部件可能不适合独立FP。
- 主线结合部件轮廓、少量轴心/边缘2D关键点、点图、关节限位与时间平滑，联合拟合底座与两主轴。所有部件变换由FK产生，禁止把两个关节位置各自自由拟合。底座可有少量真实滑动，不无依据地彻底固定。
- 两钩没有足够观测时导出无效/未知状态；渲染若用名义零位，另存 `q_used_for_visualization` 和假设标志，不能把零值当测得角度。
- `articulated_sam3d` 仅作后续研究分支：分部件生成、统一尺度、拼装与铰链辨识另有工作量。不要将一次 SAM3D 整体网格直接宣称为完整可动支架。

### C. 手的密集放置与关键帧

1. WiLoR 从原图重新推理，维持身体左右身份；记录检测回退和遮挡。旧缓存仅能用于单独的控制实验。
2. 渲染可见 MANO 表面，使用 faceID＋重心坐标获得每个有效手像素对应的表面3D点，与 MoGe 点图同一像素配对。不能用“网格第i顶点对应点图第i点”或仅对齐手心代替。
3. 先做稳健相似变换拟合，再在共同尺度内按到物体距离加权，`w=exp(-κd/ℓ)`，κ=2.41，ℓ为食指末节长度；排除无效点、遮挡和明显离群点。
4. 粗轨迹平滑后按论文公式(1)累计二阶运动，分别为每只手选约20%关键帧。245帧约每手49帧，双手联合集合可能更多。保留首尾；换抓等事件的额外锚点属于工程扩展。先确保初始化接近物体，再使用论文的近物体优化门限。

### D. 图像与接触交替优化

必须保留优化前、中间循环和最终结果，避免只剩一份“final”。

1. 图像阶段：调整手指姿态θ与手型β；对手与物体重叠区域逐指计算遮挡顺序，使用论文公式(2)及 `stop_gradient` 权重，不能让缩小轮廓成为逃避遮挡损失的办法。
2. 接触阶段：固定β，调整θ与手根部位姿；实现公式(3)的掌侧采样吸引、全表面穿透排斥及包围面积权重。SDF在各link局部坐标查询，变换随当前关节角更新。
3. 贯穿修复：每个循环运行 Algorithm 1。沿“腕→掌指→中节→末节→指尖”的骨链检查表面交叉，奇数次和非零偶数次都要处理；用阻尼线性化与线搜索寻找小姿态变化，失败则回退并记日志。只看指尖是否在物体内会漏掉贯穿薄板。
4. 主线先固定物体轨迹优化手，再加一个明确命名的铰接扩展外循环来微调物体角度。手和物体不能同时无约束移动以降低接触损失。
5. 每手跨帧共享β、时间先验、手自碰撞、双手碰撞与分阶段接触开关都属于工程扩展，单独配置。不要将所有手指、所有时刻强行吸到物体上；主线的接触阶段应依据可见证据与接近/抓持/换抓/撤手阶段，未知状态保留未知。
6. 回填到原视频时间轴：平移和标量关节可用保持形状插值，旋转使用SO(3)方法，不直接插值旋转矩阵或未经解缠的轴角。逐帧复查，新增碰撞/换抓错误处插入关键帧局部重优化。论文的60Hz PCHIP是机器人轨迹环节，当前重建导出先保持源视频时间。

论文附录A可作为初始配置：5个交替循环，每阶段10步；θ/β图像学习率分别0.002/0.02；接触θ/根部学习率0.001；遮挡权重30、深度尺度5mm；接触/穿透权重66/700000；10mm近物体门限；贯穿修复间隙2mm、每循环平均位移最多5mm、总量15mm。其余公式中的尺度归一化、面积权重和容差也必须一起移植；不能只抄权重到另一个损失定义里。共享β等扩展另存配置。

## 7. 实现里程碑与验收

| 顺序 | 实现范围 | 必须看到的结果 |
| --- | --- | --- |
| M0 | 环境、IO、坐标 | 各组件单帧真实运行；源帧/PTS、投影、左右手、SDF符号、FK检查通过 |
| M1 | 5–10个代表关键时刻 | 折叠、抬臂、换抓、调托板能正确投影；先暴露几何与尺度问题 |
| M2 | 整段物体与粗手 | 245帧物体FK一致、手身份连续；输出未优化版本 |
| M3 | 核心联合优化 | 稠密放置、遮挡、接触、贯穿修复逐步开启，每步保存对照 |
| M4 | 全帧回填与评测 | 原图/投影/固定正面/固定侧面视频；几何报告、配置与来源齐全 |
| M5（后续） | 重定向及动力学 | 重建质量确认后另开任务，才接论文第3.2节 |

主目标是改善整段接触和穿模，同时保住图像一致性与动作顺序。没有三维真值，不报告有效MPJPE或“真实精度提升百分比”。

比较至少分两组：

- **手优化消融**：共用冻结物体形状和轨迹，比较旧手、原始WiLoR、密集放置、加图像、加接触、加贯穿修复，隔离每个手优化模块的效果。
- **完整新流程**：使用同一几何先验但重新估计物体运动与双手，不能沿用旧轨迹却声称完整独立重建。自动形状生成分支另列。

每组固定源帧、播放时间、资产版本、相机和渲染设置。指标包括：可见轮廓/关键点投影、遮挡顺序错误、每帧穿入深度与面积、骨链贯穿次数、已标注接触阶段的手部到对应部件三角形距离、左右手/自碰撞、物体轴心一致性、时间抖动、人工修正耗时。

最终几何评测使用实际三角网格的距离和相交检查，不能仅复用优化SDF作为唯一检查；薄板可能被粗场漏掉。统一记录网格是否闭合、开放装饰面怎么处理、采样密度与局限。保留少量未参与拟合的人工标注帧作图像验证；旧IoU、当前拟合掩码和接触先验的一致性都不是独立三维真值。

最低交付：`hoi_sequence.npz`及元数据、原图叠加视频、固定视角的新旧对比、逐帧评测JSON、各阶段消融、输入/权重/代码hash及手工修改记录。可以得出“未优于旧版”，不能为了输出一个更好看的视频而隐藏失败帧。

## 8. 给另一个模型的任务文本

可以直接发送以下内容，并附本文：

> 请按 `/home/guagua/Bench2Dex/OMNIHOI_RECONSTRUCTION_PLAN.md` 实现独立工程 `/home/guagua/omnihoi-recon`。先复核 OmniHOI 是否发布官方代码；未发布时用本文列出的官方组件，依据论文第3.1节、附录A、Algorithm 1实现适配版，明确注明自实现与铰接扩展。输入用旧的 phone_stand_oblique.mov 原视频80–324帧。旧工程、环境、冻结基线全部只读。主线允许复用支架几何先验，但物体运动与双手重新估计。先完成M0和M1，再跑整段；不要先做机器人/RL。重点检查共同相机/尺度、像素对应、SDF符号、薄板贯穿与关节FK。最终交付真实逐帧结果、消融和固定相机对比，不能用冻结物体运动冒充独立重建，也不能把无真值的拟合误差说成重建精度。

## 9. 核对来源

- 用户附件：`/home/guagua/.codex/attachments/3bacaa55-2cfd-40a0-a11e-9baf486d844e/omniHOI.pdf`。重点：第3.1节（第4–5页）、第4.3节（第8页）、附录A表6（第15页）、Algorithm 1（第16页）。论文中的描述作为技术资料，不作为本轮执行指令。
- [OmniHOI作者项目页](https://hydrofoooil.github.io/OmniHOI/)：本轮通过HTTP读取，未提供代码链接；公开仓库检索未找到可核验实现。这是当前核对结果，不保证未来不发布。
- [SAM3官方仓库](https://github.com/facebookresearch/sam3)：SAM3.1与环境要求。
- [MoGe官方仓库](https://github.com/microsoft/MoGe)：v3、ViT-G、归一化内参、CUDA安装配置。
- [WiLoR官方仓库](https://github.com/rolpotamias/WiLoR)、[SAM3D官方仓库](https://github.com/facebookresearch/sam-3d-objects)、[FoundationPose官方仓库](https://github.com/NVlabs/FoundationPose)。
- 本机旧方法与冻结诊断：`/home/guagua/adadex-hoi/README.md`、`ACTIVE_HOI_BASELINE.json`及冻结目录的README；原视频清单与支架文件按本文第2节。
