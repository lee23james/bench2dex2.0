# HOI方法对照与选择

完整解释与复现见 ../../docs/HOI_METHOD_COMPARISON.md。

优先看：

1. native_vs_current.mp4：原生vs当前拟合，叠加与固定3D。
2. stages_overlay.mp4 / stages_3d.mp4：六个阶段定位形态变化。
3. alignment_overlay.mp4 / alignment_3d.mp4：MoGe-v1官方手锚对齐候选。
4. rigid_comparison.mp4：原生、当前、锁住手指仅调刚体三组对照。

全部245帧、30fps。选择记录selection.json：当前CAD约束拟合版仍作为工作基线，冻结未改；不能视作真值或恢复retarget的验收。

MoGe v1本轮真实推理245帧；独立MANO回算与原生存档顶点最大坐标差为0；原版官方main的四组一帧对照误差不超过2.22e-16。验证见validation.json。TAPIR误差和人工保留点见object_observation_comparison.json。

图表hand_metrics.png、pointmap_alignment.png；所有输入、形态变化和深度对齐数据均保留本地。MANO相关参数与网格不得据此自动公开上传。

独立分享版：individual_videos/01_native_hawor_mano.mp4、02_current_fitted.mp4、03_locked_fingers.mp4；每份左侧投影叠加、右侧固定三维。合集HOI_three_versions_for_review.zip仅含三份视频和中性说明，方便组会分享。
