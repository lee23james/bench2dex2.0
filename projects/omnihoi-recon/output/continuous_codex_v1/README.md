# 连续3D手物重建视频

主视频：`omnihoi_continuous_3d.mp4`，仅展示当前方法的正面与侧面3D视图。

原视频源帧80–324，245帧，30fps，8.1667秒；每个源帧均有WiLoR手部推理和当前投影约束放置/优化输出，没有关键帧停留或简单重复帧。大模型点图缓存来自相同输入和设置，首轮9帧缓存经原推理脚本校验后复用，其余逐帧计算。

当前仍为论文指导的适配版：物体使用已知铰接CAD，两主轴运动从稀疏2D标注拟合并插值；未知托钩显示名义零位。逐帧手部优化不等于跨帧时序联合优化，也未证明接触正确或无穿模。

数据：`/home/guagua/omnihoi-recon/runs/continuous_codex_v1`。四个分片独立优化后按源帧号合并。视频全帧解码、时间间隔和非重复手网格已检查，见 `validation.json`。

重新导出：从工程根目录运行 `.venv-refine/bin/python scripts/render_continuous.py --run continuous_codex_v1`。
