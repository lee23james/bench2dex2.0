# 本机实验迁移备份 · 2026-11-17

这是 `lee23james/bench2dex2.0` 私有仓库的 `codex/migration-20261117` 分支。保存当前工作现场，不代表所有实验通过验收。公开上游 Bench2Dex、IsaacLab、SuperMimic 等仓库未被改写。

## 新主机恢复

安装 Git、Python 3.10+，配置新主机自己的 GitHub SSH key，然后：

```bash
git clone --single-branch --branch codex/migration-20261117 \
  git@github.com:lee23james/bench2dex2.0.git ~/migration-20261117
cd ~/migration-20261117
python3 restore.py --verify-only
# 建议新主机仍使用 guagua 用户，项目放在 /home/guagua。
# 已有同名工程目录时脚本会拒绝覆盖。
python3 restore.py --target "$HOME"
```

恢复脚本逐项检查 SHA256，拼接并验证分卷，再恢复代码、精选数据和原有 Git 历史/暂存改动。不会运行训练、下载权重或修改原始实验文件。没有历史提交的三个项目会初始化为独立 Git 仓库，文件保留为未提交状态。若仅分析冻结结果，上述 GitHub 包已经包含两套完整冻结快照及原始视频。

需要重新执行模型推理时，先恢复下面的离线包。没有离线包时，可以加 `--with-dependencies` 克隆记录的上游/第三方源码并应用补丁，但**这不会下载权重、建立 Python 环境或补齐全部历史缓存**。该参数应在首次恢复时使用，不能用于覆盖已经恢复的目录。依赖版本见 `metadata/dependencies.json`，15 套环境的 Python 信息与实际安装版本见 `metadata/environments.json`；不要将这些环境合并安装。

实验配置大量使用绝对路径 `/home/guagua/...`。更换用户名/目录时，须按配置和 `pyvenv.cfg` 记录适配路径、Python、CUDA 编译器与可编辑安装位置。恢复脚本不会改写冻结文件，以保持原始哈希。

## 已保存的工程

| 目录 | 内容与定位 |
| --- | --- |
| `projects/Bench2Dex` | 上游基础工程、本机依赖修正、API/VLM 策略实验、手机支架资产各修订及说明 |
| `projects/bench2dex2` | 当前 HOI/CAD 主工程、MoGe 对照、接触动力学、官方 IK、完整交接文档与后续计划 |
| `projects/omnihoi-recon` | 独立 OmniHOI 适配、连续重建/自适应接触/SAM3.1 实验，保留失败状态 |
| `projects/adadex-hoi` | WiLoR/Dyn/AdaDex 实验及已选定视觉基线的入口 |
| `projects/Documents/ChatGPT/bench2dex2.0` | 早期规划、微波炉预实验和手机支架实验说明书 |
| `projects/supermimic_ws` | mjlab/SuperMimic 源码、本机 CUDA/SwanLab/检查点归档改动、评估脚本与数值结果 |
| `projects/wm-learning` | 自动微分和小型 world model 学习实验 |
| `projects/maniptrans-setup` | ManipTrans 安装脚本、约束与安装前后依赖记录 |

源码文件可直接在 GitHub 浏览。原始视频、资产、两套冻结基线、关键新结果、精选视频与训练模型存放在 `artifacts/` 的 40 MiB 分卷中，由恢复脚本还原到原目录。没有把它们伪装成源码或模型训练成功。

完整文件清单：`metadata/files.json`。原始分支、commit、工作区状态、暂存补丁、Git bundles：`metadata/repositories.json` 和相邻目录。31 个第三方仓库的准确提交与实际源码补丁：`metadata/dependencies.json`、`metadata/dependency_patches/`。

## 离线完整包：换机前必须另行拷走

原主机目录：`/home/guagua/migration-20261117/offline/`。

这里有五个 `.tar.zst` 包，包含原始工程、Git 元数据、受限/已下载模型、完整实验结果、动作数据和全部 SuperMimic 检查点。它们**未上传 GitHub**。GitHub 中的精选包不包含完整预训练模型或所有中间产物。精确大小和校验值见 `metadata/offline_archives.json`；原机还有 `offline/SHA256SUMS`。

先将整个 `offline/` 拷到新主机/移动硬盘，再检查：

```bash
cd /path/to/offline
sha256sum -c SHA256SUMS
```

**推荐完整恢复路线：**在尚未通过 `restore.py` 恢复同名目录前，将五包解压到新主机的用户主目录。需要 `tar` 与 `zstd`。先确认该目录不存在同名工程，再执行：

```bash
# 在 offline/ 中执行；目标目录应为空，便于检查后再搬到主目录。
mkdir -p "$HOME/restored-research"
for archive in ./*.tar.zst; do
  tar --zstd -xf "$archive" -C "$HOME/restored-research"
done
```

五包恢复后保留原仓库的分支、暂存状态、源码依赖和全部结果；把各工程移动回配置所需目录。若之前已运行 GitHub 的恢复脚本，请另选空目录解压并比较，避免覆盖。不要直接在同一目录叠加两种恢复路线。

离线包排除了虚拟环境、CUDA/native 构建环境、解释器缓存、core dumps 和 `.env` 等凭据文件。需重新建立环境/编译扩展，并在新机器自行登录 GitHub/Hugging Face 等服务。归档中的少数绝对符号链接/原 venv 解释器路径仍可能指向旧机器；按原目录布局恢复后检查。MANO、SAM、HaWoR、WiLoR 等模型保留作本人迁移，不作为公开再分发材料。

## 验证与实验取舍

- 两套冻结快照各 **79 个文件**，原 manifest 的 SHA256 全部匹配；完整文件随精选包保存。
- Bench2Dex2 基础测试 **22 项通过**，另有 2 个 subtest；MuJoCo4 接触测试 **5 项通过**。
- OmniHOI 现有测试 **32 项通过、4 项失败**。失败集中于 SAM3.1：掩码为空、质量门控未通过、缺少 `configs/phone_stand_sam31.json`。这一分支保留作诊断，不并入工作基线。
- SuperMimic 保留最终 `iteration_00319999`（完成 320000 次迭代）以及已完成评估中按成功率、平均归一化回报选择的 `iteration_00048000`。评估表只覆盖已完成部分，不能把该检查点称为全部 81 份中的最佳。检查点是 actor/critic/world model；原 runner 没有保存 optimizer/RNG，因此不承诺逐位续训。
- 归档时 SuperMimic 评估仍在运行；GitHub 表格快照含 15 个已完成检查点、截至 `iteration_00056000`。本次未停止该进程，之后新写入的评估行不自动进入备份。换机前应在评估结束后补拷更新的结果目录。
- `latest-evaluation/` 如存在，保存上传结束前另外补取的一次较新评估快照，时间和覆盖范围以该目录的 `snapshot.json` 为准。原15检查点现场及其模型选择保持不变。旧主机评估结束后可运行 `python3 refresh_evaluation.py` 补取最终结果，检查后提交并推送迁移分支；脚本只复制报告，不会自行推送或停止实验。
- 其余历史检查点、失败视频、密集 depth/pointmap 缓存保留在离线包。GitHub 精选包保留紧凑报告，但不塞入所有可再生成缓存。
- 本次没有删除原机实验或改写任何公开上游。主线只增加迁移索引；实验完整现场在本分支。

查看 `metadata/validation.json`、`metadata/frozen_baseline_validation.json` 与 `metadata/training_selection.json` 获取具体检查和选择依据。
