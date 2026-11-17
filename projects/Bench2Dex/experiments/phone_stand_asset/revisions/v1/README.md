# 双轴手机支架资产原型

本资产用于从完全折叠开始，左手按住底座、右手先抬起连接臂和托板，再换抓托板展开的预实验。底座可移动，连接臂和托板通过两个被动转动关节连接。

## 输入尺寸

| 项目 | 当前值 |
|---|---|
| 底座长宽厚 | 110 × 70 × 10 mm |
| 托板长宽厚 | 100 × 70 × 10 mm |
| 上下轴中心距离 | 190 mm，用户已确认 |
| 下轴离桌面高度 | 20 mm |

190 mm 的连接臂会明显伸出 110 mm 底座，当前原型保留这个尺寸。照片里的伸缩段固定在当前长度，两个小托钩固定在托物姿态。总共三个动态刚体、两个转动自由度。

## 生成过程

通过用户指定的 IntelAlloc 中转请求 gpt-6-astra，接口返回的模型名也是 gpt-6-astra。中转实际调度的底层模型身份由供应商负责。

模型输入包括 reference 目录内三张实物视频关键帧、用户尺寸，以及对聊天中六张结构照片的文字描述。聊天内的六张原始照片未出现在可读取的本地附件文件中，因此没有作为六个独立图像传给 API。

Astra 输出 design.json，本地 build_asset.py 将参数编译为 USD、GLB、MJCF 和网格。本版采用 Artisan 的设计、程序建模、物理验证思路。Artisan 官方仓库完整的多代理生成流程尚未执行。官方来源为 https://github.com/physicalvision/Artisan 。

## 先打开哪个文件

- generated/preview_open.png 查看展开外形。
- generated/preview_folded.png 查看当前 190 mm 长度下的折叠外形。
- generated/phone_stand_open.usda 用于 Isaac / USD 场景。
- generated/phone_stand_folded.usda 具有同样的机构和完全折叠初始几何姿态。
- generated/phone_stand.xml 用于 MuJoCo，依赖同目录的 meshes。
- generated/phone_stand_open.glb 用于静态外观预览。

USD 自带刚体、质量、惯量、复合凸碰撞体和两个关节。GLB 保存几何外观，没有机器人仿真关节语义。

## Isaac 中怎样使用

本机验证环境是 Isaac Sim 5.1.0、Isaac Lab 2.3.2 和 PhysX。迁移到 Isaac Lab 3.0 或 Newton 后需要重新验证物理参数。

在 Isaac Lab 创建 Articulation 后，调用 sim.reset()，再调用 configure_isaac.configure_passive_friction(stand, design)。该函数通过运行时接口设置估计的静摩擦、动摩擦和粘性摩擦，保持物体的关节被动运动。直接打开 USD 的旧式 jointFriction 系数与这些摩擦力矩含义不同，不能沿用本次静置结果。

可以直接运行已经使用这个加载方法的检查入口。

~~~bash
cd /home/guagua/Bench2Dex
/home/guagua/miniforge3/envs/bench2dex/bin/python experiments/phone_stand_asset/check_isaac.py --headless
~~~

完成报告写入 generated/isaac_report.json。入口测试三个初始姿态，各推进 1.2 秒。为避免本机 Kit 结束清理时等待，独立检查进程在写完报告后使用 SimulationApp 的即时退出选项。

## 改尺寸与重新生成

design.json 保存尺寸、几何、关节摩擦和质量估计。修改后运行以下命令重新导出。

~~~bash
/home/guagua/miniforge3/envs/bench2dex/bin/python experiments/phone_stand_asset/build_asset.py
~~~

重新请求 Astra 时，在本机进程环境配置 OPENAI_API_KEY 和 OPENAI_BASE_URL=https://backend.intelalloc.com/v1，再执行 generate_astra.py。脚本固定请求 gpt-6-astra，会覆盖设计参数，之后要重新导出并验证。实验文件中没有保存密钥。

## 关节角度约定

- lower_hinge 绕 +Y 转动，负角度将连接臂抬起。连接臂仰角 60° 对应关节位置 −60°。
- upper_hinge 从折叠零位按 +Y 方向展开，原型使用 110° 开启量。
- 这个 110° 是从折叠零位计算的关节转角。实物口述的约 50° 夹角需要在侧面照片上标明取角方向，再换算到该关节位置。
- poses_deg 中每个数组为连接臂仰角和上轴开启量，当前折叠为 [0, 0]、抬起为 [60, 0]、展开为 [60, 110]。

## 已完成的验证

MuJoCo 在三个姿态各推进 1.2 秒，检查被动保持、底座漂移与数值有效性。另外固定底座，用有限时长的力矩脉冲检验两个关节确实能转动。力矩脉冲用于机构诊断。沿两段目标路径采样 87 个姿态，在 MuJoCo 默认相邻刚体碰撞排除条件下，未检出超过 0.5 mm 的穿入。

Isaac 本机完成相同三姿态检查。具体读数保存在两份 JSON 报告中。它们记录的是资产的静置和力矩响应，机器人双手接触执行还需接入人形机器人后验证。

质量、重心、关节摩擦、桌面摩擦均为估计值。当前质量估计为底座 320 g、连接臂 80 g、托板 75 g，总计 475 g。外形使用圆角板、矩形套筒和简化托钩，硅胶纹理和细小结构尚未精细重建。下一步优先称总重、对齐折叠轮廓，并用相同长度的实物侧照核对两轴位置。

Astra 已复核预览和两份物理报告，将本版评为可继续开展空载预实验的原型。复核意见在 generated/astra_review.json。实物参数和机器人接触执行仍待校准与验证。

## 已归档的六张结构照片

用户重新提供的原始 JPEG 已保存在 reference/source_photos。包括上下轴近照、背面、正面、侧面和全折叠照片，各图用途、尺寸与校验值记录在该目录的 manifest.json 中。

当前 v1 资产保留原有生成记录。这六张照片现在可以作为后续模型调用的直接图像输入。
