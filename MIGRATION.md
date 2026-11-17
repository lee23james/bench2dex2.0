# 换机后继续实验：源码与复现指南

按当前需要，保存源码、实验说明、复现 pipeline、配置、环境版本、第三方补丁和必要的小型实验输入即可。**不需要拷走旧机70.9GB离线包。预训练模型需要时重新获取，训练检查点可以重新训练。**

## 推荐入口

[当前实验进度与后续实验建议](https://github.com/lee23james/bench2dex2.0/blob/codex/reproduce-20261117/PROGRESS_AND_NEXT_STEPS.md)

[轻量复现分支](https://github.com/lee23james/bench2dex2.0/tree/codex/reproduce-20261117)

[复现总指南：输入、阶段顺序、命令、环境与模型来源](https://github.com/lee23james/bench2dex2.0/blob/codex/reproduce-20261117/REPRODUCE.md)

```bash
git clone --depth 1 --single-branch --branch codex/reproduce-20261117 \
  git@github.com:lee23james/bench2dex2.0.git ~/research-reproduce
cd ~/research-reproduce
python3 restore_sources.py --verify-only
# 新机器没有同名项目目录时，导出源码与必要输入。
python3 restore_sources.py --target "$HOME"
```

覆盖Bench2Dex/2、OmniHOI、AdaDex、SuperMimic、微波炉预实验、world model学习和ManipTrans安装记录。各实验的状态、失败结论、pipeline脚本、配置、报告与15套环境清单都在分支内；31个第三方仓库的固定commit和源码补丁也已记录。

原视频、人工标注、CAD几何和少量冻结视觉参考一起保留，避免只留代码却丢失不可下载的人工输入。本分支不携带预训练权重、历史训练检查点、原Git bundles或密集缓存。新增导出脚本已在空目录实际恢复并逐文件校验；完整GPU pipeline仍需在新机器上安装环境/模型后验证。

项目中有大量`/home/guagua/...`绝对路径；沿用该目录布局最省事，否则按配置显式调整。环境、模型与账号凭据以后按所选pipeline配置，不是现在换机前必须搬走的文件。

## 历史归档（可选）

旧的`codex/migration-20261117`完整现场分支和原机`/home/guagua/migration-20261117/offline/`仍保留，但不再作为必需迁移步骤。本次没有删除它们，也没有删除原机项目。

SuperMimic的81检查点×40动作完整评估已补齐，最终检查点在当前40段训练动作上成功40/40；该结果不等于新动作泛化。详细进度、失败边界和下一步实验见上方进度报告，原始汇总和逐动作数据在轻量分支`latest-evaluation/`。
