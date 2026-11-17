# 冻结 MoGe-3 与 Astra + Blender 的 Do As I Do 重定向

两条视频分别为 moge3_human_to_sharpa.mp4 和 astra_human_to_sharpa.mp4。源帧 80–324，共 245 帧，30 fps。左侧冻结人手及支架，右侧 Sharpa 双手。统一固定观察中心、视距和 −32° 视角。

## 输入选择与冻结

MoGe-3 使用 runs/moge3_camera_replacement/moge3/hawor/upstream_meshes_camera.npz 原生手与同一分支 object_final/object_track.npz。它对应此前仅替换 MoGe-2 相机估计、重跑相机相关下游的视频版本，包含现有可动 CAD，焦距 751.040 px。原生手未叠加后续接触拟合。

A 使用 runs/asset_source_ablation/astra/ref_{base,arm,tray}.ply 和 trajectory.npz，配套此前视频的冻结原生 HaWoR/MANO 手。输入沿用各自相机坐标，整段期间坐标系一致。输入哈希写入 retarget_validation.json，运行和渲染后再次核对。两份输入的手仅有相机替换带来的小差异，机器人动作预期相近。

## 官方方法与关节物体适配

实际调用 third_party/do-as-i-do/retargeting/retargeting/pipeline/solve_ik.py 的 main，官方文件执行前后哈希相同。使用官方左右 Sharpa 模型、Mink/DAQP、腕部位姿和五指尖任务、默认代价、默认两阶段首帧初始化、PostureTask 与 ConfigurationLimit。ref_dt 按原片设为 1/30，sim_dt=0.005。end_idx 显式传 245，以保留最后一帧。

腕部方向由官方 process_dataset.compute_wrist_rotation 按 MCP 几何计算。转换器未运行其整段清洗与归一化，也未改写人手参考。适配器合并官方左右手 MJCF。官方 IK API 的两个 free-object 槽位传入底座与托板中心，用透明小球维持 API 数据结构；支架真实几何及全部部件变换在渲染中逐帧读取冻结重建。IK 阶段没有支架碰撞约束，物体运动沿用参考。

因此交付范围为官方运动学重定向回放。官方函数同时输出 trajectory_ikrollout.npz，该文件仅为函数附带的初步前向积分，未用作交付视频。物理 MPC、接触驱动两轴运动、机器人自碰撞及物体穿模验收仍需后续处理。

## 检查与复现

retarget_validation.json 保存官方代码哈希、输入哈希、关节限位检查、指尖及手掌误差。指尖误差很小，手掌参考误差约 21–34 mm，反映指尖高权重和机器人手形态差异。该误差不能说明接触动作已物理可执行。video_validation.json 检查完整帧数、单调时间戳、30 fps 和文件哈希。

在 /home/guagua/bench2dex2 下使用现有 .venv-retarget-mj4，MuJoCo 4.0.1。增加 pyrender/av 渲染依赖，保留原 PyOpenGL 3.1.10。分别执行以下命令。

```bash
PYTHONPATH=src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OPENBLAS_NUM_THREADS=1 .venv-retarget-mj4/bin/python scripts/retarget_frozen/run.py
PYTHONPATH=src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OPENBLAS_NUM_THREADS=1 .venv-retarget-mj4/bin/python scripts/retarget_frozen/render.py
```

run.py 重算 IK，render.py 读取原始 qpos 生成两个视频。官方代码与冻结资产均保留原文件。
