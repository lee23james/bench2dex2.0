# 双轴手机支架 v3：110 mm 轴距与反向折叠

本轮已将两轴距从 190 mm 改为用户更正的 110 mm，重设托板反向折回到连接臂下方的机构。底座、连接臂、托板为三个有质量、惯量和分段碰撞体的刚体，上下由两个被动转轴连接。底座自由放在桌面，任务资产没有固定关节、drive 或逐步写入状态的控制器。

**真实完全折叠初态仍待两项尺寸确认。** 当前口述的托板厚 10 mm 和下轴高 20 mm，与照片几乎平放的叠放有冲突。保留尺寸的临时无穿透折叠仰角约为 20°。其零位、限位都明确标为估算，不能将此版本视为真实折叠止挡已标定。请核对托板平板厚度是否包含背面凸起，以及下轴高度是否量到轴心。详细定义见 PARAMETERS.md。

## 打开与运行

- generated/phone_stand_tabletop.usda：在 Isaac Sim 中打开，包含桌面、光照、相机和自由底座资产，可启动物理。
- generated/phone_stand.usda：独立资产入口，默认当前折叠零位，需要外部场景提供桌面。
- generated/phone_stand_folded.usda、phone_stand_raised.usda、phone_stand_open.usda：三个核对姿态。
- generated/preview_*：三姿态的斜视和侧视预览。
- generated/phone_stand.xml 和 meshes/：MuJoCo 诊断资产。
- generated/phone_stand_*.glb：静态外观，无仿真关节语义。

本机实测读取环境是 Isaac Sim 5.1、Isaac Lab 2.3.2、PhysX。被动静摩擦、动摩擦和粘性摩擦已写入原生 PhysxJointAxisAPI:angular，并在 Isaac 运行时读回核对。当前检查不再依赖 configure_isaac.py 额外设置摩擦。Isaac Lab 3 / Newton 仍需另测。

```bash
cd /home/guagua/Bench2Dex
/home/guagua/miniforge3/envs/bench2dex/bin/python experiments/phone_stand_asset/build_asset.py
/home/guagua/miniforge3/envs/bench2dex/bin/python experiments/phone_stand_asset/check_geometry.py
/home/guagua/miniforge3/envs/bench2dex/bin/python experiments/phone_stand_asset/check_isaac.py --headless
```

MuJoCo 诊断需另备安装 mujoco 3.3.7、numpy、Pillow 并支持 EGL 的 Python 环境，再运行 validate_asset.py。建模依赖 numpy、trimesh 和 pxr/OpenUSD，均已在本机 bench2dex 环境验证。fit_folded_pose.py 仅用于在尺寸冲突时估计无碰撞姿态；它会修改 design.json，不能替代实测止挡。

## 检查范围

三姿态分别静置 1.2 秒；目标两阶段路径采样 112 个姿态。MuJoCo 启用了相邻刚体接触，没有整对刚体排除；沿路径检查超过 0.1 mm 的穿透。两轴分别测试正向和反向有限力矩脉冲，另测模型止挡。主姿态与路径的底座自由；力矩和止挡诊断中单独固定底座以隔离整体运动，未把该固定约束导入任务 USD。

右手初抓与抬起后换抓使用 16 mm 球形指尖、70 mm 侧向接近通道进行局部空间检查。没有完整机器人、手掌或腕部仿真，不把探针通过计为操作成功。

报告：generated/geometry_report.json、physics_report.json、isaac_report.json、fold_fit_report.json。报告应与当前 design.json 配套；修改尺寸后必须重新生成并验证。

## 参数与每款测量

PARAMETERS.md 给出了坐标、轴心、正向、三姿态、限位和质量/摩擦的来源。除了用户提供的尺寸，其余细节、质量和摩擦都为估算。托钩按折叠照片固定收起，本轮任务只打开支架；不包含展开托钩和放入手机。

本款独立记录在 measurements/white_dual_hinge_stand_001.json。其他购买款没有提供独立尺寸，未复制本款参数。请使用 measurements/blank_asset_measurement.json 分别记录各款部件、轴心、止挡和质量；测量说明在该目录 README.md。

## 生产记录

- modeling_prompt_v3.txt：本轮完整建模要求与约束。
- build_asset.py、shape_geometry.py：可修改的建模脚本。
- modification_record.json：本轮起止时间、墙钟用时、修改范围和验收状态。
- generated/build_record.json：单次导出用时及设计/脚本校验值。
- reference/source_photos/：六张原始照片及 manifest。
- revisions/v1、revisions/v2：旧版代码、USD、模型调用和评审历史。

本轮基于此前 Astra 的外形参数在本地修改，没有再次调用外部模型，也未运行 Artisan 官方完整多代理流水线。旧版外形校正记录不能当作对 v3 的再次模型评审。
