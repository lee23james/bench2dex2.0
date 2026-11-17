# 开门预实验文件核查

核查日期：2026-11-10。仅核查文件与已有安装；未完成场景加载。

## 项目位置

| 位置 | 核查结果 |
| --- | --- |
| `/home/guagua/Bench2Dex` | v1 源码在；VS Code 本地 workspace.json 也指向这里 |
| `/home/guagua/bench2dex2` | 目前有架构与研究方向两份 Markdown 文档和 Git 元数据，没有仿真实验代码/模型 |
| `/home/guagua/Documents/ChatGPT/bench2dex2.0` | 当前聊天工作区；新开门预实验代码在此 |
| `/home/bench2dex`、`/home/bench2dex2` | 本机没有这两个精确路径 |

v1 源码目录约 33 MB。仓库中 `assets/` 是项目图片等资源，不能替代 README 要求单独下载的 `dex2bench_dataset`。
另有约 11 GB 的 `/home/guagua/bench2dex-offline`，其内容是 IsaacLab 源码和 Python 安装包，不是任务资产。

## 第一阶段：加载场景缺少的文件

本机搜索（包括沙箱外的定向复核）未找到以下资产。预实验默认查找根目录 `/home/guagua/dex2bench_dataset`，该目录也不存在。

相对于资产根目录的路径：

```text
Objects/104_microwave/01_microwave/02/usd_decomposition_linux/mobility.usd
Robots_p/ur5+schunk_hand/usd/Multi_UR5_schunk_hand_with_flange.usd
```

同时必须有上述 USD 引用的子 USD、网格与材质。由于入口文件未找到，尚不能解析并枚举所有内部依赖，不能保证单独下载两个 USD 就够用。应保留相应资产文件夹的完整结构。

路径依据：v1 `scenes/44_microwave_bowl_loading.yaml` 与 `robots/multi_ur5_schunk_hand_with_flange.py`。
桌子由代码生成；本子任务已移除碗、面包和牛奶盒，不要求下载这些资产。

## 第二阶段：接视频/遥操需要的额外文件

按当前 retargeting/IK 配置，需要 URDF 根目录中的：

```text
ur5+schunk_hand/urdf/Left_Hand.urdf
ur5+schunk_hand/urdf/Right_Hand.urdf
ur5+RH56DFX/urdf/Multi_UR5_RH56DFX_with_flange.urdf
```

前两项来自 `teleop/hand_cfgs/schunk_svh.yml`；第三项是当前通用 `teleop/arm_configs/ur5.yml` 配置使用的手臂 IK 模型路径，不应误认成 Schunk 仿真资产选错。实际接入时仍需核对腕坐标和关节映射。
URDF 引用的模型文件也应保留。代码支持通过 `URDF_ZOO_DIR` 指定根目录。

本轮检查没有找到 URDF-Zoo 根目录；三个项目目录内也没有找到 HDF5 示范、NPZ 动作参考或 MP4 输入视频。
这些不阻碍第一阶段加载检查，但没有输入动作不能声称完成了开门或视频接入。

## 无需重新安装的部分与边界

已有 `bench2dex` 环境中的 IsaacLab、Isaac Sim 5.1、PyTorch CUDA 12.8 组合可继续作为 v1 起点。
此前沙箱外检查 NVIDIA 驱动、RTX 4090 与 PyTorch CUDA 正常；沙箱内 GPU 不可见不代表系统驱动损坏。
有软件环境并不意味着任务资产已经存在；运行仿真后仍需核查 USD 依赖、接口兼容性和接触行为。

结论：当前第一阶段的明确阻塞是微波炉与机器人资产。无需重装整个 v1；补齐/定位模型后，先用已准备的独立入口验证加载、reset 和门关节读取。
