# 双轴手机支架 v4：2 mm 估计托板、0° 初始折叠

当前两轴中心距 110 mm。按用户澄清，旧托板厚 10 mm 是估值，现根据照片薄边和叠放空间暂估为 **2 mm**。连接臂初始水平 0°，两个关节初始坐标均为 0°，托板朝下反向折回到连接臂下方。旧版临时 20° 折叠姿态已归档。

底座、连接臂、托板为三个有质量、惯量和碰撞体的刚体，通过两个被动转轴连接。底座自由放在桌面，无电机、drive 或桌面固定关节；伸缩固定 110 mm，小托钩固定在照片收起位置。

## 文件入口

- generated/phone_stand_tabletop.usda：Isaac Sim 桌面场景，含光照、相机和自由底座资产。打开后启动物理。
- generated/phone_stand.usda：独立资产入口，默认 0° 全折叠，需要外部场景提供桌面。
- generated/phone_stand_folded.usda、phone_stand_raised.usda、phone_stand_open.usda：三种核对姿态。
- generated/pose_sheet.png：三姿态侧视对照。
- generated/preview_*：各姿态的侧视与斜视。
- generated/phone_stand.xml 和 meshes/：MuJoCo 诊断资产，须一起保留。
- generated/phone_stand_*.glb：静态外观，不含仿真关节。
- PARAMETERS.md：两轴定义、正向、限位、尺寸来源和估算质量/摩擦。

## 验证与限制

本机在 MuJoCo 3.3.7 和 Isaac Sim 5.1 / Isaac Lab 2.3.2 / PhysX 中检查了三姿态。MuJoCo 开启相邻刚体接触，零度初态无检出的明显穿透；托板距底座及套筒口分别约 0.2 mm。两段操作路径采样 112 个姿态、两轴正反力矩和模型止挡也已检查。

Isaac 可直接读取 USD 的 PhysxJointAxisAPI:angular 摩擦；无需额外主动控制器或运行时覆盖摩擦。质量与摩擦都是估算，最大转动限位未实测；几何间隙不代表真实制造公差。尚未验证 Isaac Lab 3 / Newton 或完整机器人抓取执行。

16 mm 球形指尖的侧向初抓/换抓通道检查通过，位置保存在 physics_report.json 的 grasp_access 中。此检查不包含手掌、腕部、力闭合或接触稳定性。

报告位于 generated/geometry_report.json、fold_fit_report.json、physics_report.json、isaac_report.json。修改 design.json 后须重建并重新检查，不能继续引用旧报告。

## 修改与重新导出

尺寸统一在 design.json 的 dimensions_m 内，参数来源见 parameter_sources。托板厚 0.002 m 明确为估计值；不会再作为实测尺寸锁定。建模入口如下：

```bash
cd /home/guagua/Bench2Dex
/home/guagua/miniforge3/envs/bench2dex/bin/python experiments/phone_stand_asset/build_asset.py
/home/guagua/miniforge3/envs/bench2dex/bin/python experiments/phone_stand_asset/check_geometry.py
/home/guagua/miniforge3/envs/bench2dex/bin/python experiments/phone_stand_asset/check_isaac.py --headless
```

建模依赖 numpy、trimesh 和 pxr/OpenUSD。本机 bench2dex 环境已具备。MuJoCo 检查需在安装 mujoco 3.3.7、numpy、Pillow 且支持 EGL 的环境运行 check_folded_pose.py、validate_asset.py；之后用 render_pose_sheet.py 汇总真实渲染图。check_folded_pose.py 只检查零度姿态，不会修改初始角度。

## 来源与记录

- modeling_prompt_v4.txt、request_v4.txt：本轮建模要求与用户更正。
- build_asset.py、shape_geometry.py：可编辑的程序建模脚本。
- modification_record.json：起止时间、墙钟用时、校验值和验证结果。
- generated/build_record.json：单次导出耗时和输入校验值。
- reference/source_photos/：六张原图及 manifest。
- measurements/：本款独立来源记录与其他款的空白测量模板。
- revisions/v1、v2、v3：旧版资产、提示词和模型调用记录。

本轮沿用此前 Astra 的照片外形结果进行本地修正，没有再次调用外部模型，也未运行 Artisan 官方完整多代理流程。新估计厚度和配合件尺寸不代表实物已做精确测量。

## 托钩方向审核补充（2026-11-11）

Astra 已确认当前 v4 托钩固定收起，展开外观与实物照片不符。方向校正、对照图和独立展开参考 USD 在 reviews/hook_direction_20261111/。固定向外的钩会在零度折叠时与底座干涉，因此当前工作任务资产尚未被参考配置覆盖；原物理检查不能证明其展开外形已准确还原。需进一步处理托钩相对托板的收起/展开结构。
