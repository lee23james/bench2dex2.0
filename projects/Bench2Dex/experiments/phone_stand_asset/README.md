# 手机支架 v5：可收起、展开的独立托钩

用户已确认托钩自身可转动。当前资产为 **五个刚体、四个被动转轴**：底座、连接臂、托板、两个托钩；两个主轴和两个钩轴。没有自动联动、mimic、逐帧修改碰撞体或额外电机。

两主轴中心距 110 mm，托板厚暂估 2 mm，默认连接臂水平 0°，托板朝下折回、两个钩收起，底座自由放在桌面。托钩各自从 0° 收起转到约 90° 向外展开，避免旧版将收纳姿态焊死导致展开方向错误。钩行程和独立性是当前模型假设，待实物进一步核对。

## 先打开这些文件

- generated/phone_stand_tabletop.usda：Isaac Sim 完整桌面场景，默认全收起。
- generated/phone_stand.usda：独立 USD，默认全收起，需要外部桌面。
- generated/phone_stand_folded.usda：全收起。
- generated/phone_stand_raised.usda：抬臂，托板和托钩仍折回。
- generated/phone_stand_tray_open.usda：托板打开，托钩仍收起。
- generated/phone_stand_open.usda：托板和两个托钩都展开，方向朝外。
- generated/pose_sheet.png：各姿态的真实仿真渲染。
- PARAMETERS.md：四个轴的坐标、方向、行程、质量和摩擦估计。

角度顺序变为 [lower_hinge, upper_hinge, hook_left_hinge, hook_right_hinge]。旧版两维物体状态需适配，机器人自身关节顺序不受此文件约定约束。

## 已做的检查

本机使用 MuJoCo 3.3.7 与 Isaac Sim 5.1 / Isaac Lab 2.3.2 / PhysX。四姿态分别静置 1.2 秒。MuJoCo 开启相邻刚体接触，无整对刚体排除，沿抬臂、开托板、单独开左钩、单独开右钩的路径采样 174 个姿态。四轴分别用正反力矩测试转向和数值止挡，另测一个钩运动时另一个没有自动跟随。

Isaac 直接从 USD 读取四轴静、动、粘性摩擦，检查五刚体、四轴和各部件坐标变换。主姿态底座自由；MuJoCo 单轴力矩诊断固定底座以隔离运动，该固定约束没有写入任务 USD。

报告在 generated/geometry_report.json、fold_fit_report.json、physics_report.json、isaac_report.json。原有 16 mm 指尖接近通道也重新检查。所有质量、摩擦、薄板厚度和最大转角均为估算；未测试完整机器人操作和手机载荷。Isaac Lab 3 / Newton 尚未验证。

## 重建与检查

```bash
cd /home/guagua/Bench2Dex
/home/guagua/miniforge3/envs/bench2dex/bin/python experiments/phone_stand_asset/build_asset.py
/home/guagua/miniforge3/envs/bench2dex/bin/python experiments/phone_stand_asset/check_geometry.py
/home/guagua/miniforge3/envs/bench2dex/bin/python experiments/phone_stand_asset/check_isaac.py --headless
```

MuJoCo 诊断需安装 mujoco、numpy、Pillow 且支持 EGL 的环境，依次运行 check_folded_pose.py、validate_asset.py、render_pose_sheet.py。修改 design.json 后必须重建与重测，旧报告不会自动更新。

建模脚本由 build_asset.py、shape_geometry.py、mechanism.py 组成。mechanism.py 明确给出父子树、轴心和角度。两钩都以托板为父刚体，没有把右钩串到左钩上。轴销/孔的可视细节与铰接碰撞间隙分开处理。

## 任务边界与记录

若原任务只要求两主轴打开，可用 tray_open 为终点并记录托钩状态；若要求手机支架完全可用，则需加入托钩展开操作。不能把关节自动随动当作人或机器人完成了这个步骤。

- design.json / parameter_sources：尺寸与估算来源。
- modeling_prompt_v5.txt / request_v5.txt：本轮要求和用户确认。
- modification_record.json / generated/build_record.json：修改用时、校验值和导出记录。
- measurements/：本款独立记录与其他款空白模板。
- reference/source_photos/：原始照片。
- reviews/hook_direction_20261111/：此前 Astra 方向审核和旧版静态对照，仅为历史参考。
- revisions/v1～v4：旧版模型和脚本。

本轮根据用户确认和已有 Astra 方向审核在本地重建，没有再次请求外部模型。旧版三刚体审核结论已被当前可动托钩结构取代；旧报告不能当作新版物理结果。
