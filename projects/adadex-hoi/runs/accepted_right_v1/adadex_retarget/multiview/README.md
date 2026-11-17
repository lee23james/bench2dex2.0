# 冻结人手与重定向：多角度预览

输入沿用已冻结的人手网格、原物体铰链轨迹以及既有Sharpa运动学重定向结果，只改变观察相机。

## 视频

- `oblique_left_human_to_sharpa.mp4`：左斜前方45°、俯视20°，左边人手、右边机器人。
- `oblique_right_human_to_sharpa.mp4`：右斜前方−45°、俯视20°，同样同步对比。
- `front_human_to_sharpa.mp4`：水平正面。
- `side_human_to_sharpa.mp4`：水平90°侧面。
- `human_four_views.mp4`：仅人手四视角，左上正面、右上左斜前方、左下右斜前方、右下侧面。
- `sharpa_four_views.mp4`：仅机器人相同四视角。
- `oblique_left_human_to_sharpa_slow.mp4`：左斜前方对比的三分之一慢放。

全部保留源帧80–324，共245帧。原速视频30fps、8.167秒；慢放10fps、24.5秒。四视角视频1280×1080，各角度对比1280×540。

相机均为同一尺度的正交投影，固定看向世界坐标(0.07,0,0.075)m，场宽54cm；角度相对此前水平正面定义。背景网格位于原假设桌面附近，仅作方向与尺度参考，不参与新的物理仿真。

保留原运动学预览性质：没有训练RL策略；物体按参考铰链轨迹回放，没有验证机器人通过接触完成开合；局部碰撞重叠仍保留。该限制与此前重定向说明一致。

`validation.json`记录输入hash、各相机矩阵以及全部视频的完整解码检查。

重渲染：

```bash
cd /home/guagua/adadex-hoi
source scripts/object_runtime.sh
.venv-object/bin/python scripts/render_selected_multiview.py
```
