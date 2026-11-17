# SAM3.1 ModelScope 分割替换 run

本目录只保存新的 SAM3.1 分割验证产物，不改写历史 3D run。

## 已确认输入

- 视频：`/home/guagua/bench2dex2/data/raw/phone_stand_oblique.mov`
- 源帧：80–324（含），245 帧，30fps。
- 图像：只读复用 `bench2dex2/runs/official_components_reprocess/sam3/frames/*.jpg` 的同一批 JPEG，逐张记录 SHA256。
- 提示：只读复用同一 `prompts.json`，锚点源帧 200，固定 obj_id 1／2／3 = `left_hand`／`right_hand`／`stand`。提示最初由已审核的 SAM2 mask 生成，不是独立真值。
- 旧 SAM3 mask 只用于新旧一致性对比与重叠策略对照，不作为 SAM3.1 输出。

## 权重与环境

- ModelScope `facebook/sam3.1` revision `616acbee0b9ed4177f1f389e3c13594a0a1f6398`。
- `sam3.1_multiplex.pt`：3,502,755,717 bytes，SHA256 `0567debeec80ba4ac6369540c6c248025283cb3ff2b92827509e57e2b3541cb6`。
- 该 SHA256／大小重建的 LFS pointer blob ID 与官方 HF revision `daa63191845a41281374e725f4c9e51c7a824460` 一致；完整文件仍按 SHA256 核验。
- 独立 `.venv-sam31`（Python 3.12、Torch 2.10 CUDA 12.8）。使用官方源码 commit `eef6839bcfc3458dd52ea80535dc6bd62aea86b1` 的 multiplex **predictor** 入口；旧 SAM3 builder 不能加载此权重。

## 产物

- `segmentation/masks.npz`、`raw_masks.npz`：245×3×540×960，布尔，旧消费者接口。
- `segmentation/model_load_audit.json`：最终模型缺失／形状／抽样数值核验，防止 `strict=False` 半加载。
- `segmentation/sam3_vs_sam31.mp4`：同帧旧 SAM3／新 SAM3.1 对比，30fps，245 帧。
- `segmentation/report.json`：来源 hash、逐类空帧、重叠剔除量、新旧 IoU（一致性，不是准确率）。
- 成功且三类均无空帧时：`configs/phone_stand_sam31.json`（默认配置不变）。
- `validation.json`：独立复核来源 hash、245帧、重叠策略、视频时基、默认配置未变和交付物 hash。`scripts/validate_sam31.py` 生成。

## 明确不做

- 不重跑 MoGe、WiLoR、接触优化、FoundationPose 或任何已冻结 3D 结果。
- 不把旧 3D 视频重标为 SAM3.1。
- 不声称新旧 IoU 或对比视频代表 3D 精度提升。
- 不拆分刚性部件或桌面；仍是三类分割接口。

## 操作记录（可复现问题）

- 首次下载与 Torch 安装在服务重启时中断；权重用 Range 断点续传，最终仍按完整 SHA256 核验通过。
- 首次 Torch 安装失败：uv 缓存中的 `nvidia-cufft-cu12==11.3.3.83` 的 `WHEEL` 文件为空（`Invalid Wheel-Version: None`）。用 `uv cache clean nvidia-cufft-cu12` 只清理该项后重装，未改动其他缓存或旧环境。
