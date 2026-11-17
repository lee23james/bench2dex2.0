# 换机迁移 · 2026-11-17

本机工程、未提交改动、精选实验数据及恢复脚本已保存在本仓库的私有迁移分支：

[打开迁移备份与完整恢复说明](https://github.com/lee23james/bench2dex2.0/tree/codex/migration-20261117)

覆盖 Bench2Dex、bench2dex2、OmniHOI、AdaDex、早期规划/微波炉实验、mjlab/SuperMimic、world model 学习代码和 ManipTrans 安装记录。包含原始视频、两套各79文件的冻结基线、关键结果、最终/精选训练检查点、原 Git 历史、依赖提交与本机补丁。实验快照没有作为已验收实现合入主线。

```bash
git clone --single-branch --branch codex/migration-20261117 \
  git@github.com:lee23james/bench2dex2.0.git ~/migration-20261117
cd ~/migration-20261117
python3 restore.py --verify-only
python3 restore.py --target "$HOME"
```

建议新主机保留 `/home/guagua` 目录布局；恢复脚本拒绝覆盖同名项目。Python虚拟环境、CUDA编译工具链和登录凭据需重新配置。

**换机前另行拷走原机 `/home/guagua/migration-20261117/offline/` 整个目录。**其中五个完整迁移包共约70.9GB，包含受限/已下载模型、完整实验结果、动作数据及全部历史训练检查点，已完成压缩完整性与SHA256校验；它们未上传GitHub。GitHub精选包不能替代完整模型备份。原机该目录内的`SHA256SUMS`用于拷贝后的校验。

本次基础与接触测试共27项通过；OmniHOI另有32项通过、4项SAM3.1相关失败，已明确保留为实验分支。迁移脚本已在全新目录实际恢复并逐文件校验1986个源码文件和1428个实验产物。

SuperMimic评估在归档时仍运行：GitHub表格快照截至已完成的15个检查点。迁移旧主机前，待评估结束后补拷`supermimic_ws/experiments/full_lafan1_evaluation_baseline01_corrected`的新结果。
