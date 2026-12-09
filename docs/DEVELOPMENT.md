# NeuroFusion 开发总览与跨设备接续文档

> 更新日期：2026-12-09 | 当前分支：`debug_balloon`
> 本文档用于记录 NeuroFusion 当前阶段的**整体开发思路、已完成模块、关键工程取舍与踩坑复盘、实测验证基线以及下一步接续路线**，确保更换电脑或新开 Agent 会话时可以直接无缝衔接。

---

## 1. 项目终极目标与当前阶段定位

NeuroFusion 的最终目标是将两类能力统一到同一套 **11-DoF 异构双触觉机械臂系统**（7-DoF Franka Panda + 4-DoF ROBOTIS RH-P12-RN 夹爪 + 左侧 Speck2f 事件触觉 + 右侧 GelSight Mini 帧式触觉）中：

1. **大范围动态追踪（全局规划能力）**：在机械臂可达工作空间内存在持续运动的物体时，借助深度视觉与全臂规划，让末端始终保持“摸得到 / 随时可切入操作”的稳定相对位姿。
2. **高频精细触觉操作（局部闭环能力）**：在动态或准静态接触阶段，融合帧式触觉（GelSight Mini）与微秒级事件触觉（Speck DVS），完成类似 RDP 削黄瓜皮、抓取易碎品或在移动表面施力作业等精细操作任务。

**当前所处阶段**：已完成 **Isaac Sim 5.1 仿真底座 + 11-DoF 双触觉整机验证 + 有界移动小车 + 双 RealSense RGB-D AnyGrasp 动态跟踪与抓鱼闭环**（刚体指尖阶段验证完毕，跟踪精度达 `4.7–7.3 mm`）；下一阶段直接向该动态场景叠入 GPU FEM 双触觉凝胶闭环与精细操作策略。

---

## 2. 跨设备接续环境与外置资产清单

切换新机器开发时，按以下约定核对环境（**大体积 3D 资产与权重均不提交到 Git 仓库**）：

| 项目 | 本机约定 / 路径 | 说明 |
| --- | --- | --- |
| 代码仓库 | `neurofusion/`（分支 `debug_balloon`） | 所有源码、脚本、单测与文档均在仓库内 |
| 轻量 Python 环境 | `.venv/live` | 运行纯 Python/NumPy 单元测试，无需启动 Isaac Sim |
| 仿真 Python 环境 | `.venv/isaacsim-5.1`（Python 3.11） | Isaac Sim 5.1 + Isaac Lab 2.3（已含 `cv2`、`h5py`、`imageio`），通过 `scripts/isaacsim.sh` 启动 |
| 外置资产目录 | `../assets/`（可用 `NEUROFUSION_ASSETS` 覆盖） | 与仓库同级，遵循**非破坏性原则**（不改上游原资产） |
| 核心自建 USD 资产 | 1. `assets/robots/neurofusion/assemblies/franka_panda_rh_p12_rn_dual_tactile.usd`<br>2. `assets/objects/neurofusion/fish/spindle_fish.usd`<br>3. `assets/objects/vehicles/racecar/racecar.usda` | 1. 11-DoF 双触觉组装整机（张开净距 `78.7 mm`，Speck 在 `rh_p12_rn_l2`、GelSight Mini 在 `rh_p12_rn_r2`）<br>2. 扁纺锤形简化鱼（`76×26×28 mm`，`35 g` 动态刚体）<br>3. MIT RACECAR 视觉网格（仿真中默认 `0.30×` 缩放，顶宽 `60 mm`） |
| 参考论文 | `../项目规划/papers/AnyGrasp_2212.08333.pdf` | AnyGrasp 原论文（未开源权重，本仓库按论文完整模块化复现） |

> 换设备时，除 `git pull` 代码外，只需将同级 `assets/` 目录一并拷贝/同步，并配置好 `.venv/isaacsim-5.1` 与 `.venv/live`，即可复现全部仿真与测试。

---

## 3. 当前已实现模块索引

### 3.1 抓取感知与动态规划包（`src/neurofusion/grasp/`，纯 NumPy，与仿真引擎解耦）
- `types.py`：7-DoF `GraspPose`、`CameraObservation`、`GripperGeometry`、180° 平行夹爪对称偏航角误差 `symmetric_yaw_error`，以及可插拔 `GraspDetector` 协议（后续可直接接入学习版抓取网络）。
- `pointcloud.py`：RealSense 针孔 RGB-D 反投影、USD/ROS 光学系转换、多相机 `4 mm` 体素融合，以及纯深度自动地面高度估计 `estimate_ground_plane_z()`。
- `postprocess.py`：AnyGrasp Section IV.B/D 后处理——重心稳定度打分（COG）、三长方体简化夹爪碰撞检测、`Gripper-Centering` 对称居中对齐。
- `detector.py`：`AnalyticAnyGraspDetector`（颜色感知欧氏点云聚类 → 2D PCA 主轴 → 密集 7-DoF 抓取采样 → 柱状邻域几何+RGB 特征描述符）。
- `tracker.py`：`TemporalGraspTracker`（特征余弦相似度 + SE(3) 空间一致性关联、临界阻尼恒速 Alpha-Beta 滤波、60 Hz 帧间平滑外推 `predict_at` 与动量前瞻）。
- `dynamic_planner.py`：`DynamicGraspPlanner`（完整复现 AnyGrasp Algorithm 1，支持 `track` / `catch` 双模式、平滑防抖驻留计时器，以及**方案 A 腕部限位感知 `180°` 对称回绕状态机**）。

### 3.2 仿真控制与传感器工具包（`src/neurofusion/sim/`）
- `franka_ik.py`：面向 11-DoF 双触觉整机的 7-DoF 阻尼最小二乘雅可比微分 IK（将 `panda_link8` 雅可比自动平移至双凝胶中点 TCP，支持笛卡尔速度/角速度前馈，以及 7-DoF 零空间 `q7` 居中加权）。
- `event_camera.py`：`DVSEventSimulator`（对数亮度差分事件模拟器，输出与真机 Speck2f 一致的 `int64 [N, 4]` `[x, y, timestamp_us, polarity]`，已验证直通 `voxelize` 与 `GelNeuroPressureReadout`）。
- `roaming_vehicle.py`：`ArenaBounds` 与 `BoundedCarRoamer`（机械臂前方 `26×40 cm` 舒适可达区内的有界光滑随机跑动 + 平滑启停）。
- `multiview.py`：深度图 Jet 伪彩着色、四宫格/多宫格拼接、`MultiViewEpisodeRecorder`（HDF5 gzip，预留 `gelsight_rgb`/`speck_dvs` 触觉槽位）与 `export_h5_to_video`（多视角 MP4 导出）。

### 3.3 Isaac Sim 5.1 场景脚本与单元测试
- `scripts/isaacsim_dual_tactile.py`（`--dual-tactile-demo`）：11-DoF 双触觉整机夹持压痕 + Speck DVS & GelSight Mini 同步验证。
- `scripts/isaacsim_franka_car.py`（`--car-demo`）：11-DoF 双触觉整机 + 夹爪下方有界自由跑动小车基础场景。
- `scripts/isaacsim_anygrasp_fish.py`（`--anygrasp-demo`）：双 RealSense + AnyGrasp 动态跟踪与抓鱼主场景（支持 `--mode track|catch`、`--num-fish 1|2`、GUI 三视窗、可选 `--record-h5` / `--export-video`）。
- 单元测试（`13/13` 全部通过）：`tests/test_anygrasp_pipeline.py`、`tests/test_roaming_vehicle.py`、`tests/test_sim_event_camera.py`。

更细的机械尺寸、坐标系方向表与小车选型细节见 [双触觉与移动平台仿真设计说明](isaacsim-dual-tactile-mobile.md)。

---

## 4. 关键开发思路与工程踩坑复盘

以下是本轮迭代中定位并解决的核心问题，后续开发请保留这些约定以免返工：

1. **严格杜绝“真值作弊”**
   - 感知与规划链路（检测、跟踪、地面高度估计、3D 绿色对准标尺）**只读取双 RealSense 的真实 RGB 与 Depth**；USD 中鱼的真值坐标仅用于步后误差统计与验收判定。
   - 启动时通过 `estimate_ground_plane_z()` 从点云直接估计地面高度（实测误差 `1.0–1.1 mm`），不再硬编码托盘高度。

2. **全局深度相机视角选择（为什么最终选“前上方”而非“后上方”或“纯水平”）**
   - 后上方视角：机械臂与棕色 Speck PCB 板会在逼近时遮挡鱼体，导致点云掉帧。
   - 纯水平平视视角（`z = 5.2 cm`）：虽然无遮挡，但只能看到鱼的正面侧壁，单目融合时会引入 `10–13 mm` 的正面表面偏置（仅依赖腕部俯视相机接力才能消偏）。
   - **当前最佳配置（前上方 `+X → -X` 俯看，`eye=(cx+0.56, cy+0.04, 0.56)`）**：机械臂始终位于小车后方 `-X`，零遮挡且与腕部相机同为俯视，双相机直接融合即得无偏 3D 质心（中位 RGB-D 误差仅 `5.0–5.9 mm`）。

3. **3D 视觉标尺防自污染**
   - 场景中的绿色 3D 对准标尺最初放在鱼顶附近，落入了检测器高度带并挡住腕部深度图，导致检测点被自身拉偏；现改为悬于 `z_local = +44 mm`（高于 `target_z_max`）且位于鱼体两侧 `y = ±34 mm` 的**双绿色夹爪对准标尺**，既直观又不污染/遮挡深度点云。

4. **消除“反应慢半拍”与振荡的 4 项控制要点**
   - **20/30 Hz 观测与 60 Hz 控制的解耦**：绝不能在 60 Hz 循环中把同一帧缓存候选重复喂给 Alpha-Beta 滤波器（会引发 `beta/dt` 剧烈振荡）；仅在有新 RGB-D 帧（30 Hz）时调用 `tracker.update()`，中间物理步用 `tracker.predict_at()` 平滑外推。
   - **速度前馈 + 关节速度指令**：在 `FrankaDifferentialIK.compute_joint_velocity()` 中叠加目标笛卡尔速度/角速度前馈，并向 Isaac Sim `ArticulationAction` 同时传入 `joint_positions` 与阻尼加权的 `joint_velocities = 0.55 * dq`，彻底抵消 PhysX PD 驱动阻尼造成的拖滞。
   - **不双重叠加前瞻**：有了速度前馈后，`prediction_horizon_s` 保持在 `0.04 s`（补偿约 1 帧渲染延迟）即可，避免超前抓空。
   - **平滑起吊与全程闭合随动**：`CLOSE_GRIPPER` 期间按限制后的 RGB-D 估计速度随动 `0.36 s`，`LIFT` 改为 `0.30 m/s` 斜坡缓抬，防止高增益猛拉导致鱼体滑脱。

5. **解决“小车无限单向旋转 vs `panda_joint7` 限位卡死”（方案 A）**
   - Franka 第 7 关节机械行程为 `±2.85 rad（±163°）`，小车持续同向旋转时单纯走最短转角终会顶死限位。
   - 当前已实装 **方案 A**：利用平行夹爪的 `180°` 对称性，当 `q7` 预测越过 `±132°（2.30 rad）` 时触发 `[UNWIND]`，用 `72°` 方向引导角（避开 `SO(3)` 180° 奇异点）沿反方向甩过中位 `±14°（0.25 rad）`，再无缝切回最短转角落入对称分支；配合 7-DoF 零空间 `q7` 居中（权重 `2.2×`，目标 `0°`），可实现**无限圈数连续跟踪零卡死**。
   - *备忘*：若后续某项非对称精细触觉任务要求 Speck/GelSight 必须始终固定朝向物体同一侧（不可 180° 互换），可在该任务配置中切换为“悬停抬升 360° 回转重锁（方案 B）”。

6. **多色鱼分离与多视角录制接口**
   - `detector.py` 使用**颜色感知欧氏聚类**（`cluster_radius=15 mm, cluster_color_tol=0.30`），两只不同颜色的鱼紧挨在一起也不会合并。
   - GUI 默认同时弹出主视角、固定 RealSense、腕部 RealSense 三个实时视窗（可用 `--no-multi-viewport` 关闭以提高 GUI 帧率）；`--record-h5` 与 `--export-video` **默认关闭**，需要离线留档或出演示视频时再显式传参。

---

## 5. 当前实测验证基线与常用命令

### 5.1 最新验证结果（2026-12-09）
- **单元测试**：`13/13 PASS`（含 RGB-D 反投影与融合、碰撞与居中后处理、多色时序关联、Algorithm 1 状态机、180° 腕部防限位回绕、多视角拼接着色、微分 IK、小车有界漫游、DVS 事件相机）。
- **20 秒多圈持续跟踪（`--mode track`）**：多次自动完成 `[UNWIND]` 180° 腕部回绕，`q7` 全程保持在 `[-125°, +113°]` 零卡死；中位 RGB-D 误差 **`5.9 mm`**，中位 TCP 跟踪误差 **`7.3 mm`**（`ANYGRASP_FISH_PASS`）。
- **动态跟踪 + 抓捕投框（`--mode catch`）**：途中自动回绕腕部后一次下探即稳定夹起至 **`22.3 cm`** 并投入收集框；中位 RGB-D 误差 **`5.0 mm`**，中位 TCP 跟踪误差 **`4.7 mm`**，耗时 `6.6 s`（`ANYGRASP_FISH_PASS`）。
- **双色鱼场景（`--num-fish 2`）**与 **多视角 HDF5/MP4 录制导出**：均端到端验证通过。

### 5.2 快速启动命令（在仓库根目录 `neurofusion/` 下执行）
```bash
# 1. 运行全部纯 Python 单元测试（无需启动 Isaac Sim）
PYTHONPATH=src .venv/live/bin/python -m unittest tests/test_anygrasp_pipeline.py tests/test_roaming_vehicle.py tests/test_sim_event_camera.py -v

# 2. GUI 实时观看：纯持续多圈跟踪（观察跟手度与 180° 腕部自动回绕）
bash scripts/isaacsim.sh --anygrasp-demo --mode track

# 3. GUI 实时观看：完整动态跟踪 + 稳态 0.65s 后自动抓捕投框（高帧率可加 --no-multi-viewport）
bash scripts/isaacsim.sh --anygrasp-demo
bash scripts/isaacsim.sh --anygrasp-demo --num-fish 2

# 4. 无头验收并输出四视角汇总图
bash scripts/isaacsim.sh --anygrasp-demo --headless --mode track --seconds 20 --seed 42 --output-dir outputs/isaacsim/anygrasp-unwind-track
bash scripts/isaacsim.sh --anygrasp-demo --headless --mode catch --seconds 15 --seed 42 --output-dir outputs/isaacsim/anygrasp-unwind-catch

# 5. 按需录制多视角 HDF5 并渲染四宫格 MP4 视频（默认不开启）
bash scripts/isaacsim.sh --anygrasp-demo --headless --seconds 12 --record-h5 outputs/isaacsim/demo.h5 --export-video outputs/isaacsim/demo_multiview.mp4

# 6. 双触觉（Speck DVS + GelSight Mini）独立压痕与事件流验证
bash scripts/isaacsim.sh --dual-tactile-demo --headless --output-dir outputs/isaacsim/dual-tactile
```

---

## 6. 下一步开发路线（新设备接续起点）

1. **阶段一：将双侧 GPU FEM 软体触觉闭环合入动态抓捕场景**
   - 把 `scripts/isaacsim_dual_tactile.py` 中的双 FEM 凝胶锚点同步、GelSight Mini 内视 RGB/Depth 与 `DVSEventSimulator`（Speck 128×128 事件流）接入 `isaacsim_anygrasp_fish.py`。
   - 将 `gelsight_rgb` 与 `speck_dvs` 实时画面接入 `src/neurofusion/sim/multiview.py`，使 HDF5 与多宫格视频同时呈现“主画面 + 全局深度相机 + 腕部视角 + 双侧触觉视角”。
2. **阶段二：基于双触觉反馈的精细操作闭环**
   - 在动态抓取接触阶段引入触觉力/滑移判据（用 Speck 微秒级事件捕捉滑脱初兆、用 GelSight 深度图控制夹持压痕，避免压坏易碎物或起吊滑脱）。
   - 拓展具体精细操作任务（如动态载体上的易碎物体轻柔抓放、或持续动态跟随下的表面工具作业）。
3. **阶段三：接入学习型策略与 Sim-to-Real**
   - 利用 `GraspDetector` 协议替换为学习版点云抓取模型，或用多视角+双触觉 HDF5 数据集训练 `neurofusion` 视觉-触觉融合策略（如 SNN / Diffusion Policy），最终迁移至真实 Franka + RH-P12-RN + RealSense + Speck/GelSight 硬件平台。
