# Bench2Dex：Kimi 3.1 / Astra × 有触觉 / 无触觉

当前实现是一个通过 Chat Completions 多模态 API 返回原生关节动作的基线。
首先接通 Kimi 3.1 + tactile；其余三组共享相同代码、提示与控制参数。
没有真实 API 调用或 GPU 场景成绩，不能将离线测试结果当作测评结果。

## 填 API 接口

在仓库根目录执行：

```bash
conda activate bench2dex
cd /home/guagua/Bench2Dex
cp -n policy/API_VLM/.env.example policy/API_VLM/.env
```

编辑 `policy/API_VLM/.env` 中三项：

```bash
KIMI_API_KEY='你的 API 密钥'
KIMI_BASE_URL='你的服务商提供的 API 地址，包含 /v1'
KIMI_MODEL='服务商实际支持图像输入的 Kimi 3.1 模型 ID'
```

代码在 base URL 后追加 `/chat/completions`，使用 Bearer 鉴权和
`messages[].content` 中的 `text` / `image_url`（JPEG data URL）。
模型应支持多张图像和 JSON 文本响应。模型名称没有硬编码或默认降级；
你说的“Kimi 3.1”须填写服务商提供的准确 ID。
`.env` 已被 git 忽略，请勿把密钥放进 YAML、提示或结果文件。

```bash
set -a
source policy/API_VLM/.env
set +a
```

如果服务商要求特定参数（例如思考模式、temperature、max_tokens），修改
YAML 的 `api_parameters`。默认只传 `max_tokens: 2048`；这些参数及实际模型
ID 会进入运行记录。当前没有 Responses API 或供应商专用工具调用实现。

## 先检查计划，再运行一集

```bash
python -m policy.API_VLM.launch \
  --config policy/API_VLM/configs/kimi31_tactile.yaml \
  --task 06_fruit_bowl_loading --dry-run
```

dry-run 不启动 GPU、不调用 API、不生成测评分数。真实运行还需要：

* `/home/guagua/dex2bench_dataset/` 中的机器人与场景资产，含对应手的
  `Robots/.../tactile_sensor/` 传感器点和法线 NPY 文件。
* 在主机终端运行（该终端已经验证 GPU 可用），并能访问 API 服务。
* 根据实验方案选择任务—机器人配对。示例显式使用本仓库默认机器人
  `multi_ur5_wuji_with_flange`；它不代表论文对所有任务的机器人配对。

资产就绪、API 配置填好后运行（会产生 API 费用）：

```bash
python -m policy.API_VLM.launch \
  --config policy/API_VLM/configs/kimi31_tactile.yaml \
  --task 06_fruit_bowl_loading --episodes 1 --seed 100000000
```

可用 `--robot-key KEY` 覆盖机器人，`--output outputs/api_vlm/my_run` 指定
一个尚不存在的结果目录。默认输出目录带唯一时间戳。启动器启动本地模型
服务、等待就绪、运行原生 `run_policy.py`，退出时关闭模型服务。
终端没有逐步输出时，可查看结果目录的 `simulation.log` 和 `server.log`。

通过单集验证后，批量运行同一组（默认每任务一集，正式实验请提高集数）：

```bash
python -m policy.API_VLM.suite \
  --config policy/API_VLM/configs/kimi31_tactile.yaml \
  --tasks 06 07 --episodes 1 --dry-run
# 替换 --tasks 为 all 选择 scenes/task.md 的 26 个发布任务，去掉 --dry-run 才执行。
```

批量运行沿用该 YAML 中的机器人；需要不同机器人时为对应任务分别使用
不同配置。任务顺序执行，第一处运行错误会停止，不会掩盖失败。
`suite_summary.json` 只在所有选定任务完成预期集数后给出任务平均成功率。

## 四组配置

| 组 | 配置 | 接口环境变量 |
| --- | --- | --- |
| Kimi 3.1 + tactile | `configs/kimi31_tactile.yaml` | `KIMI_*` |
| Kimi 3.1 RGB only | `configs/kimi31_rgb.yaml` | `KIMI_*` |
| Astra + tactile（预留） | `configs/astra_tactile.yaml` | `ASTRA_*` |
| Astra RGB only（预留） | `configs/astra_rgb.yaml` | `ASTRA_*` |

`ASTRA_API_KEY`、`ASTRA_BASE_URL`、`ASTRA_MODEL` 与 Kimi 使用同样的接口约定。
Astra 接口须兼容上述协议；尚未验证供应商或真实模型响应。四组串行运行，
不要同时占用默认端口 9010。比较时使用相同任务、机器人、seed、集数、
泛化配置、动作预算、图像大小及提示。远程 API 的采样可复现性由服务商决定，
本地 seed 不保证模型响应完全一致。

## 观测、动作与预算

模型看到四路 RGB、相机标定（注明原始/缩放像素尺寸）、当前主动关节顺序、
位置和运行时 soft joint limits。位置和动作单位为弧度。
有触觉时额外看到每个 TacMap site 的真实法线距离图与距离统计，
黑色为 0m、白色为配置的 0.015m；它不是接触力。
无触觉组不创建 TacMap，不向 API 序列化触觉图或统计。
有触觉组缺少传感器数据时中止，不会静默退化为无触觉。

模型返回 `{"actions": [[...], ...], "note": "简短动作描述"}`。
每一行是完整的主动关节绝对位置，在 20Hz 控制频率下执行一次；模拟器
物理为 60Hz，mimic 关节由原生 runner 展开。每次最多 8 行，每关节每行
相对上一个位置变化最多 0.15rad。格式错误、非有限值、越限或过大动作
会终止该集并记录错误；不裁剪、不改写动作、不伪造成功结果。
这是一种直接关节控制接口，没有任务专用 grasp/IK/轨迹检索技能。

默认沿用仓库 `script/eval_budget.sh` 的预算规则：
`physics_steps = ceil(expert_time_step * 1.5 / 3) * 3`。
例如任务 06 是 640 个 policy steps / 1920 个 physics steps。
`budget_multiplier` 在此基础上统一扩展，或显式设置 `episode_steps`。
不能将这里的 1× 直接称为参考论文的“官方 1×”。API 查询上限默认 1000，
与物理步数是两个预算。推理期间模拟器同步暂停；API 延迟另行记录。

模型的完成声明不触发成功；只有原生 success conditions 和稳定成功判定
决定成绩。请求只允许 RGB、机器人自身状态和触觉观测，过滤目标物体真实
位姿、评分结果与成功判据。原生错误或缺少预期集数时启动器返回失败。

## 参考方法与 skills

参考文章：https://www.sensenova.ai/has-gpt-6-astra-achieved-embodied-intelligence

公开 Bench2Dex 适配说明：
https://github.com/OpenSenseNova/SenseNova-RoboRSI/blob/main/benchmarks/bench2dex/README.md

该说明明确区分通用示例与历史论文策略，历史 benchmark-specific ICL 包
不随通用 preset 提供。本实现借鉴冻结知识、闭环反馈、原生评分及预算
记录的原则，**不声称复现该论文的策略或分数**。
`skills/control.md` 是当前人工编写、无示范轨迹的通用控制指导，启动时复制
到结果目录并冻结、记录 SHA256。可将同一套审核过的训练集知识写入新的
指导文件，修改 `skill_path`，但应单独命名为 ICL 实验，禁止从测试集构建。
当前基线没有访问示范数据、额外学习或自动修改 skill。

## 结果与验证

* `native_results/per_episode.jsonl`、`per_task.json`、`summary.json`：原生评分。
* `api_traces/queries.jsonl`：动作响应、token usage、API 延迟、图像哈希和错误。
* `api_traces/*.jpg`：实际发送的压缩 RGB / TacMap 图。
* `protocol.json`：任务、预算、模型、种子、机器人、skill 和代码哈希。
* `policy.yaml`、`skill.md`、`source_snapshot/`：本次实验的配置和源文件。

```bash
python -m pytest -q policy/API_VLM/tests/test_api_policy.py
```

离线测试使用合成观测和模拟 API，包括触觉消融、信息过滤、原生关节顺序、
非法动作拒绝、episode reset、HTTP 协议和配置预算一致性。它们不验证
真实 GPU 渲染、TacMap 资产、模型具身能力或端到端成功率。
