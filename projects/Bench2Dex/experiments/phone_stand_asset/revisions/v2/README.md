# 双轴手机支架：六照片外形校正版 v2

目标操作是左手按住桌面上的底座，右手先抬臂、再换抓托板展开。当前交付为可加载的资产原型，机器人双手接触执行尚未验证。

## 这次改了什么

通过用户指定的 IntelAlloc 接口请求 gpt-6-astra，接口返回的模型名也为 gpt-6-astra。这次实际发送了 reference/source_photos 内六张原始 JPEG、旧版预览和尺寸。模型返回七项外形修改及几何参数，本地 build_asset.py 和 shape_geometry.py 将它们实现为网格、USD、GLB 和 MJCF。请求原文保存在 refinement_prompt.txt，响应和调用记录分别在 generated/astra_refinement_response.txt、refinement_record.json。中转实际调度的底层模型身份由供应商负责。

主要变化：连续的 T 形托板和窄颈、内嵌灰色菱形胶垫、圆角外套筒与浅色内杆、套筒口台阶、圆顶轮廓的下轴支座、独立 J 形托钩和螺钉细节。胶垫及纹路包含在托板厚度内。细节几何与简化接触碰撞体分开；托钩开口、托板肩部缺口没有用整个包围盒填满。

实现仍有简化：轴端盖采用圆柱盖，托钩接触体为分段代理，部分接缝与曲面过渡未精细还原。这是借鉴 Artisan 的参数设计、程序建模、物理检查思路；未运行 Artisan 官方完整多代理生成流程。官方仓库：https://github.com/physicalvision/Artisan 。

## 保留的实测尺寸与重要差异

| 项目 | 值 |
|---|---|
| 底座板长宽厚 | 110 × 70 × 10 mm |
| 托板及内嵌胶垫长宽厚 | 100 × 70 × 10 mm |
| 两轴中心距离 | 190 mm，用户确认的拍照长度 |
| 下轴离桌面高度 | 20 mm |

模型仍是三个动态刚体、两个平行 Y 轴被动转动关节。伸缩段固定为 190 mm，两个托钩固定，没有额外自由度。底座在任务版本中可以移动。

照片显示的支架比这组尺寸生成的模型紧凑。当前 folded 文件沿用旧版的 [0,0] 数学零位，托板顺着长臂继续伸出，不能作为实物完全收拢状态的准确重建。固定 190 mm 长度和旧版折叠叠放方向的差异都尚未解决。接入“完全收拢开始”的任务前，应核对实物折叠时两轴距离及托板相对连接臂的折叠方向；不能只凭当前检查通过就视为该任务已跑通。

## 文件入口

- generated/preview_open.png：新版展开预览。
- generated/preview_folded.png：当前数学零位预览，可见上述折叠差异。
- generated/phone_stand_open.usda：Isaac / USD 入口。
- generated/phone_stand_folded.usda：旧版折叠零位几何。
- generated/phone_stand.xml 和 meshes/：MuJoCo 资产，需一起保存。
- generated/phone_stand_open.glb：静态外观预览，不含仿真关节语义。
- generated/geometry_report.json：尺寸、三个刚体和两个关节检查。
- generated/physics_report.json、generated/isaac_report.json：本次物理检查。
- revisions/v1/：外形校正前的完整资产及旧版评审，旧评审不代表对本版进行了再次评审。

## 本次验证结果

MuJoCo 3.3.7：三个姿态分别推进 1.2 秒，最大关节漂移约 0.0129°。固定底座的诊断力矩脉冲能使下轴、上轴分别运动约 40.4°、62.8°。目标路径采样 87 个姿态，在默认相邻刚体接触排除条件下，没有检出超过 0.5 mm 的穿入。这不包含完整相邻表面自碰撞验证。

Isaac Sim 5.1 / Isaac Lab 2.3.2 / PhysX：三个姿态分别推进 1.2 秒，最大关节漂移约 0.622°，状态均为有限值。尚未验证 Isaac Lab 3.0、Newton 或机器人抓取操作。

质量和摩擦仍沿用估计值：底座 320 g、臂 80 g、托板 75 g；下轴摩擦 0.65 Nm、上轴 0.18 Nm、粘性阻尼 0.025 Nm·s。惯量和重心从简化组件计算，不是真实测量。短时间空载保持不代表带手机的承载能力。

## 加载与重新生成

Isaac Lab 中创建 Articulation 后，先 sim.reset()，再调用 configure_isaac.configure_passive_friction(stand, design)。USD 的旧式 jointFriction 系数与摩擦力矩含义不同，本次静置结果依赖此运行时设置。检查脚本已包含该步骤。

```bash
cd /home/guagua/Bench2Dex
/home/guagua/miniforge3/envs/bench2dex/bin/python experiments/phone_stand_asset/check_isaac.py --headless
```

修改 design.json 后导出：

```bash
/home/guagua/miniforge3/envs/bench2dex/bin/python experiments/phone_stand_asset/build_asset.py
```

MuJoCo 检查需在安装 mujoco、numpy、Pillow 且支持 EGL 的 Python 环境运行 validate_asset.py。重新导出后应重跑两种引擎检查，旧报告不会自动随模型改变。

如要重放本次六照片模型请求，在进程环境配置 OPENAI_API_KEY、OPENAI_BASE_URL=https://backend.intelalloc.com/v1 后运行 refine_astra.py（generate_astra.py 也指向此入口）。会覆盖设计和调用记录，随后需重新导出、检查。实验目录与打包文件中不包含密钥。

## 角度约定

poses_deg 的每个数组是 [连接臂仰角 alpha, 上轴开启量 q]。下轴关节位置为 −alpha，上轴为 +q。当前 folded=[0,0]、raised=[60,0]、open=[60,110]。q=110° 是从当前数学零位计算的关节转角，不能直接等同于口述的托板与臂之间约 50° 夹角。
