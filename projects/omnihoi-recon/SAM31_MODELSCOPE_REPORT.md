# SAM3.1 ModelScope 分割替换验证

## 当前状态

ModelScope 的 [`facebook/sam3.1`](https://www.modelscope.cn/models/facebook/sam3.1) 提供原始格式 `sam3.1_multiplex.pt`，匿名下载已完成并逐字节核验。**独立 Torch 环境仍在安装；尚未完成 SAM3.1 推理，不能称为已替换。**

- ModelScope 固定 revision：`616acbee0b9ed4177f1f389e3c13594a0a1f6398`。
- 权重大小：3,502,755,717 bytes；实测 SHA256：`0567debeec80ba4ac6369540c6c248025283cb3ff2b92827509e57e2b3541cb6`，与仓库声明一致。
- 用该 SHA256 和文件大小重建 LFS pointer，Git blob ID 与官方 HF revision `daa63191845a41281374e725f4c9e51c7a824460` 的公开 tree 一致：`88589b6b0bee708b57010d3ed6f413476e4be255`。
- 检查点结构：1623 个张量，键仅为 `tracker.model.*`（457）和 `detector.*`（1166），无优化器／训练状态；总张量约 3.26GiB（fp32 + complex64 RoPE）。
- 保留模型附带 SAM License；公开可下载不代表免除许可证义务。

## 替换方式与边界

使用新版官方源码 commit `eef6839bcfc3458dd52ea80535dc6bd62aea86b1` 的 `build_sam3_predictor(version="sam3.1")` multiplex 入口，不把新权重传给旧版 SAM3 builder。独立 `.venv-sam31` 使用 Python3.12、Torch2.10/CUDA12.8，关闭 compile、warm-up 和 FlashAttention3，走 PyTorch SDPA。最终完整模型额外做 key/shape 审计和 `strict=True` 权重加载。

输入仍为源帧80–324的245张相同 JPEG，单个源帧200的相同正负点提示；固定ID1/2/3对应 `left_hand/right_hand/stand`。提示最初来自已审核的 SAM2 mask，不是独立真值。旧 SAM3 预测只用于对比，不充当新模型输出。重叠像素按旧接口策略剔除。

计划输出：`runs/sam31_modelscope_v1/segmentation/` 下的三类 `masks.npz`、真实245帧对比视频和来源报告。成功且无空类别帧后才生成 `configs/phone_stand_sam31.json`，通过 `OMNIHOI_CONFIG` 显式选择。默认 `configs/phone_stand.json` 保持历史 SAM3。

**本轮仅验证分割输入替换，不重跑已经完成的 MoGe、WiLoR、接触优化或 FoundationPose。** 历史 `continuous_v1`、`adaptive_contact_v2_sam3_control` 的3D视频仍使用旧 SAM3；不会重标为 SAM3.1。新旧 mask IoU 仅代表一致程度，不能当准确率或3D改善证明。三类接口不包含独立刚性部件或桌面分割。

消费配置只在同时满足以下条件时生成：245/245 帧都有输出、三类均无空帧、没有手部 mask 超过画面35%或支架超过90%的异常大掩码。任一不满足都会在 `report.json` 记录并保留预测，不生成下游配置。

## 复跑入口

```bash
# /home/guagua/omnihoi-recon；下载完成后会核验哈希和官方 pointer 身份
.venv-refine/bin/python scripts/download_sam31_modelscope.py

# 独立环境依赖见 envs/sam31-requirements.txt；先安装固定 Torch CUDA 版本
uv pip install --python .venv-sam31/bin/python torch==2.10.0 torchvision==0.25.0 \
  --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv-sam31/bin/python -e third_party/sam3 -r envs/sam31-requirements.txt

# 不能覆盖已存在 segmentation 目录；重试需保留失败产物
.venv-sam31/bin/python scripts/infer_sam31.py
.venv-refine/bin/python scripts/validate_sam31.py
.venv-refine/bin/python -m pytest -q tests
```

后续**新建**3D实验时才使用 `OMNIHOI_CONFIG=configs/phone_stand_sam31.json`，不要对旧run切换配置后继续写入，以免混合观测来源。缓存复用的 adaptive control 脚本并不是 SAM3.1 重跑入口。
