# 原生HaWoR/MANO + MoGe-2 / MoGe-3

**质量复核：这两支是深度对齐失败的诊断视频，不能作为改善后的重建。** 仅视频完整性通过；物体平移明显偏离原片。详见audit/README.md与validation.json的quality_review。原版支架轨迹仍保留。

用户指定的01_native_hawor_mano.mp4对应的原生手网格作为共同输入；不是当前拟合版或WiLoR版。源帧80–324，共245帧、30fps、约8.17秒。

- [MoGe-2单独视频](videos/native_hawor_moge2.mp4)
- [MoGe-3单独视频](videos/native_hawor_moge3.mp4)
- [两者对比](videos/moge2_vs_moge3.mp4)：左MoGe-2，右MoGe-3；上原片叠加，下固定三维。

单独视频左为原片叠加、右为固定三维，和用户指定视频相同布局及静态三维相机。颜色为左手青、右手蓝、CAD绿。

MoGe-2使用已完成的逐帧2500tokens pointmap；MoGe-3使用默认3600tokens及实际3步细化的逐帧pointmap，均来自同一245张RGB。复用真实推理缓存，不重新下载或重复推理。两支采用相同原生左手前表面锚、相同内参与官方Do As I Do平移尺度求解，只改变整个CAD的深度对齐平移。没有改变手指姿态、shape、整手旋转或原生人手位置；CAD尺寸、关节角及底座朝向保持一致。MoGe不是手网格生成器，两边手指形态相同是预期行为。

这是原生手网格配合两种深度的受控手物对齐比较，不是SAM3D物体生成、重新拟合手指或机器人重定向。仍可能有穿透与底座漂移，未替换冻结基线。精确输入hash、245帧观测和分支参数见input_provenance.json、experiment_config.json、evaluation.json及validation.json。

复现：在/home/guagua/bench2dex2运行 `.venv/bin/python scripts/native_hawor_moge_compare.py`；仅重渲染可添加 `--skip-evaluation`。复用的MoGe推理来源与环境见docs/MOGE3_DEPTH_COMPARISON.md。

MANO/SMPL+H was used for character animation courtesy of the Max Planck Institute for Intelligent Systems.
