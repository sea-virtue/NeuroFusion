# NeuroFusion 开发总览与跨设备接续文档

> 更新日期：2026-12-11 | 当前分支：`debug_balloon`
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
---

## 7. 2026-12-11 开发进展：80 维统一多尺度事件编码器改造（切向 + 法向统一）

### 7.1 改造动机与结构瓶颈定位
此前 GelNeuro（Speck2f）侧存在两套割裂编码路径：
1. **切向主线**（`GelNeuroUnifiedSNN`，64 维）：4 层 Speck 形态 IAF 脉冲卷积 + 四尺度指数迹（50/150/500/1500 ms），在 11 月滑移/方向数据上留出 Macro F1 达 `0.8939 / 0.9193`；但微调法向按压/松开仅 `0.6950`（拇指）/ `0.5998`（气球），且覆盖了切向分类头。
2. **法向支线**（`GelNeuroPressureReadout`）：外挂多窗 ON/OFF 极性计数，拇指同批 F1 `0.9163`，但跨对象（拇指→气球）仅 `0.5248`，且未合入策略高维编码。

根因在于：4 层 IAF 阈值截断在软体稀疏事件下易丢失微弱法向信号，且混合 ON/OFF 稀释了全局极性占比；同时高事件率（硬拇指）与低事件率（软气球）之间存在显著事件率域差。

### 7.2 编码器架构升级与接口变更
- **`src/neurofusion/models/gelneuro_unified_snn.py`**：
  - 保留 4 层 Speck2f 脉冲卷积与 64 维四尺度 SNN 迹完全不变（Speck2f 9 核预算、8-bit 量化与原滑移权重特征均 **`0.00e+00` 无损保留**）。
  - 新增严格因果的 `polarity_trace_readout()`（同源四尺度 `50/150/500/1500 ms`），在每个尺度提取 4 维物理/尺度不变特征（全局 ON/OFF 极性平衡、中心-外环极性对比、空间集中度、对数活动度），共 **+16 维**，拼接为 **80 维连续高维编码**（`include_polarity_traces=True`）。
  - 切向头（`head`，8 维）与法向头（`pressure_head`，3 维）解耦为独立辅助监督头，新增 `predict_all()` 接口，并支持从旧 64 维检查点无损升级加载。
- **`src/neurofusion/models/snn_adapter.py` / `policy.py` / `candidates.py`**：
  - `SNNPacketEncoder` 自动暴露 `output_dim`（64 或 80），并剥离全部辅助分类头（`nn.Identity()`），确保下游 `ContactFusion` / 注意力层直接读取 80 维连续编码而非分类 logits。
  - `NeuroFusionPolicy` 解除 `event_dim == 64` 硬编码，`CandidateConfig` 新增 `event_include_polarity_traces` 可选字段。
- **导出权重**：`outputs/gelneuro-unified-80d-20261211/all-data.pt`（原生 `1 ms` 步长，冻结滑移 SNN 骨干 + Binomial Event Dropout 增强训练法向辅助头）。

### 7.3 实测验证结果（2026-12-11）
- **切向无损验证**：升级后前 64 维特征与原滑移/方向 logits 最大误差 **`0.00e+00`**。
- **法向同批 CV 与跨对象零样本迁移（Macro F1）**：
  - 12/02 拇指 3 折 CV：`0.6950`（原 SNN 微调）→ **`0.9018`**（80 维 + Event Dropout）；
  - 11/20 气球 3 折 CV：`0.5998`（原 SNN 微调）→ **`0.7101`**（80 维）；
  - **拇指 → 气球零样本迁移**：`0.5101`（原 SNN）/ `0.5248`（独立极性读出）→ **`0.6067`**（活跃窗 press F1 `0.7615`）；
  - **气球 → 拇指零样本迁移**：`0.3531`（原 SNN）→ **`0.5789`**（活跃窗 `0.6453`）。
- **单元测试**：`tests/test_gelneuro_unified_snn.py` 等 5 个测试集共 **22/22 PASS**（含 80 维流式因果性、静默归零、无损升级、8-bit 量化与 `SNNPacketEncoder` 剥离分类头验证）。
### 7.4 Isaac Sim 5.1 仿真接入与双场景实测验证（2026-12-11）
- **单指压痕仿真（`scripts/isaacsim_dual_tactile.py`）**：
  - 接入流式 80 维 `SNNPacketEncoder`（`bin_us=1000`，按 `10 ms` 因果窗在线推进，输出记录于 `result.json` 的 `snn_80d_phase_stats`）及 GelSight Sparsh 接口检查。
  - 无头验收命令：`bash scripts/isaacsim.sh --dual-tactile-demo --headless --output-dir outputs/isaacsim/dual-tactile-80d`
  - 实测通过（`DUAL_TACTILE_PASS`）：双侧 FEM 压痕 `2.31 mm`，251 个 10 ms 窗口全程数值有限；80 维编码范数在 `idle → press/hold/release` 从 `3.29` 跃升至 `13.53–20.58`。
  - **关键发现（Sim-to-Real 极性标定）**：当前仿真内腔 LED 光照下按压为 OFF 主导（`bal50ms_mean = -0.315`）、松开为 ON 主导（`+0.091`），与真机按压 ON 主导反相；后续仿真闭环训练或直接零样本迁移时需做极性翻转或内腔光照对齐。另外 `.venv/isaacsim-5.1` 缺少 `rich` 导致 `third_party/sparsh` 导入未启用，补装 `rich` 即可开启 Sparsh。
- **11-DoF 动态抓鱼仿真（`scripts/isaacsim_anygrasp_fish.py`）**：
  - 默认开启 `--tactile-encoder`（可用 `--no-tactile-encoder` 关闭，支持 `--snn-checkpoint` 指定权重）：保留 60 Hz 刚体接触稳定抓捕物理，隐藏静态不透明凝胶渲染层并将双指内视相机裁剪面设为 `[24.35, 65] mm` 接触窗，实时驱动 `DVSEventSimulator` 与 80 维 `SNNPacketEncoder` 在线流式编码。
  - 无头验收命令：`bash scripts/isaacsim.sh --anygrasp-demo --headless --mode catch --seconds 15 --seed 42 --output-dir outputs/isaacsim/anygrasp-tactile-80d`
  - 实测通过（`ANYGRASP_FISH_PASS`）：3.6 s 完成动态追踪、抓起至 `19.73 cm` 并投框（1/1 成功）；80 维编码器在线流式处理 `1,300,169` 条事件，各阶段事件数与编码范数呈现清晰物理响应——`close_gripper`（53.3 万事件，范数 45.93）与 `lift`（55.1 万事件，43.60）显著爆发，`move_to_bin` 稳态持握时迅速回落（1.09 万事件，30.85），`release` 放鱼再次抬升（6.15 万事件，40.63），`ready` 空载归静（92 事件）。
### 7.5 独立仿真触觉数据集与仿真域 80 维编码器验证（2026-12-11）
> **严格隔离约定**：原有真机数据集（`data/raw/tactile/`）与真机归档权重（`artifacts/checkpoints/gelneuro-snn-20261111/`、`outputs/gelneuro-unified-80d-20261211/`）均完整保留、不做改动；以下为完全独立的仿真域数据集与仿真域模型。

- **固定 FEM 评测与三联画录像脚本**：`scripts/isaacsim_tactile_encoder_eval.py`
  - 固定刚体凸台 + GPU FEM 软体凝胶平移/压入/松开（实测压痕 `1.12–1.46 mm`，`dvs_threshold=0.15`，阻尼 `0.28`），导出外部接触+凝胶内视+`128×128` 事件流三联画 `tactile_stimulus.mp4`、`tactile_summary.png` 及 `<i8` 原始事件 `events.bin`。
  - 证实纯真机权重零样本测仿真时法向可分但切向四方向因点阵/视场域差塌缩，验证了建立仿真域编码器的必要性。
- **独立仿真数据集**：`data/sim/tactile_fem_20261211/`（由 `scripts/isaacsim_collect_tactile_sim_data.py` 采集）
  - 共 **18 组独立试次**（12 组训练 + 6 组严格留出测试），随机化压深（`0.61–1.94 mm`）、速度（`0.75–1.40×`）、偏心（`±1.8 mm`）、滑移行程与 DVS 阈值（`0.13–0.17`），涵盖 `quiet / press / release / slide(up/down/left/right) / rotate`。
- **仿真域 80 维统一编码器**：`outputs/gelneuro-sim-80d-20261211/sim-80d.pt`（由 `scripts/train_gelneuro_sim_80d.py` 训练，架构与真机版 `GelNeuroUnifiedSNN(include_polarity_traces=True)` 100% 同构，Speck2f 核映射 `(0, 1, 3, 2)` 通过）
  - **6 组未见留出试次实测指标**：
    - 切向三分类（`quiet / slide / rotate`）：FP32 Macro F1 **`0.9614`**（Acc `97.04%`）｜**INT8 Speck2f 量化 `0.9666`**（Acc `97.46%`）；
    - 四方向滑动（`up / down / left / right`）：FP32 Macro F1 **`0.9450`**（Acc `94.48%`）｜**INT8 Speck2f 量化 `0.9411`**（Acc `94.09%`）；
    - 法向三分类（`quiet / press / release`）：FP32 Macro F1 `0.6635`（`press` 误判为 `release` 为 `0/124`，残余误差主要来自压入前段未接触空窗）。
  - **全新未见 FEM 实时录像评测**（`outputs/isaacsim/tactile-sim-80d-eval/tactile_stimulus.mp4`）：
    - `quiet` **40/40（100%）**、`release` **50/50（100%）**、`press` 触胶段即时切换为 `press`；
    - 四方向滑动 `slide_pos_x → right (44/44)`、`slide_neg_x → left (44/44)`、`slide_pos_y → up (44/44)`、`slide_neg_y → down (44/44)`，**176/176 全程 100% 精准识别**。
### 7.6 开题报告完整具身框架落地：异步慢-快分层记忆与事件门控双动作头（2026-12-11）
严格按照开题报告第 4 章公式 (4-1)–(4-8)、第 5 章分阶段训练流程与表 5.1 消融矩阵，完成整个 NeuroFusion 异步视触融合具身策略主框架的代码实现：

- **异步慢-快分层接触记忆**（`src/neurofusion/models/hierarchical_memory.py`）：
  - `CausalObservation`（式 4-1）：严格校验证据可用时刻 $r_{i,j} \le t$，显式计算观测时效 $\Delta_{i,j}$；
  - `SlowContactMemory`（10–30 Hz，式 4-3 / 4-4）：$N_s=4, d_s=64$ 记忆槽 + 模态可学习时效惩罚多头注意力（$-\text{softplus}(\beta_i)\log(1+\Delta_j/\tau_0)$）+ 缺测掩码 $B_{m,j}$ + 任务阶段/质量门控残差写回，发布低维跨指共有接触参考 $b_m \in \mathbb{R}^{16}$、置信度 $q_b$ 与采集时刻 $s_b$；
  - `FastContactMemory`（60–200 Hz，式 4-5 / 4-6）：零图像编码、纯低维连续时间指数衰减 $h_k^- = \exp(-\lambda \odot \delta_k) \odot h_{k-1}$ + 时间感知 GRU，接入 80 维事件编码 $z(t_k)$、事件时效 $\phi(\Delta_e)$、本体状态 $p_k$、已执行动作 $a_{k-1}^{\text{exec}}$、任务阶段 $g_k$ 及按 $
ho_k$ 衰减的慢参考，内置表 5.1 全部消融开关（`use_obs_age` / `use_executed_action` / `use_slow_reference`）。
- **串行双动作头与事件门控残差修正**（`src/neurofusion/models/dual_action_head.py`）：
  - `SlowTaskHead`（$\pi_s$）：输出未来 $H=16$ 步 8 槽位基准动作段（支持 `chunk_mlp` / `act` / `diffusion_unet` / `diffusion_transformer`），支持快层任意时刻线性插值采样 $a_k^{	ext{base}}$；
  - `FastResidualHead`（$\pi_f$）：轻量级低维残差头（支持 200 Hz+ 高频推理）；
  - `EventHysteresisGate`（式 4-7）：双向迟滞平滑软门控 $\alpha_k = \beta \alpha_{k-1} + (1-\beta)\sigma(\kappa(s_k - s_{\text{th}}))$，支持 `event_hysteresis` / `always_on` / `always_off` 消融；
  - 阶段子空间映射矩阵 $B$（`stage1_gripper_only` / `stage2_pose_and_gripper` / `pose_only`）与安全投影 $\Pi_{\mathcal{U}}$（盒约束、步间变化率限幅与 6 号预留零位强制保零，式 4-8）。
- **统一具身策略与分阶段解耦训练器**：
  - `src/neurofusion/models/hierarchical_policy.py`（`HierarchicalNeuroFusionPolicy`、`HierarchicalConfig`、`HierarchicalState`、`LatencyTracker`），默认配置见 `configs/hierarchical-neurofusion.toml`；
  - `src/neurofusion/training/hierarchical_trainer.py`（`AsyncEpisode`、`StagedHierarchicalTrainer`）：实现阶段一（慢记忆+慢任务头）与阶段二（冻结慢支路、异步交错因果回放训练快记忆+快残差头+事件门控+无扰动零残差正则）。
- **回归测试与时延验证**：`tests/test_hierarchical_framework.py`（5 项核心测试覆盖因果校验、时效降权、遮挡丢帧、双向门控切换、子空间投影/安全限幅、表 5.1 消融、分阶段收敛与 80 维 `SNNPacketEncoder` 集成及 200 Hz 快层时延验收），与原有 22 项测试合并共 **27/27 PASS**。
### 7.7 纯视觉慢速 Diffusion 双动作头动态追踪对比验证（2026-12-11）
为了解耦验证慢速视觉策略的动态目标追踪能力，在严格屏蔽两个触觉模块（GelSight 与 GelNeuro 均设 `valid=0`，事件门控 `gate_mode="always_off"`，快速残差头不激活）的前提下，基于 `HierarchicalNeuroFusionPolicy` 慢支路分别训练并闭环评测了 **`diffusion_unet`**（1D 卷积 U-Net 去噪头）与 **`diffusion_transformer`**（时间自回归 Transformer 去噪头）两种 Diffusion 动作头：

- **纯视觉编码器与策略封装**：
  - 新增 `src/neurofusion/models/visual_encoders.py`（`DualRGBSpatialEncoder`）：双路 `96×128` RealSense RGB（固定第三视角 + 腕部手内视角）经 GroupNorm Conv + 2D `SpatialSoftmax` 输出 `128` 维空间坐标特征 `rgb_feat`，输入 `SlowContactMemory`（4 帧因果历史 `seq_len=4`）后驱动 `SlowTaskHead` 预测未来 $H=16$ 步（`~1.07 s` @ 15 Hz）8 槽位动作块 `[x, y, z, cos(2*yaw), sin(2*yaw), 0, 0, gripper_q]`。
  - 恢复项目既有的 `third_party/diffusion_policy` 与 `third_party/act` 依赖（保留 gitignore 状态）。
- **独立仿真追踪数据集**：`data/sim/tracking_demos_20261211/`（由 `scripts/isaacsim_collect_tracking_demos.py` 采集）
  - 共 **24 条独立随机轨迹**（20 训练 + 4 验证，每条 10 s @ 15 Hz = 3,000 训练帧 / 600 验证帧），专家追踪中位 XY 误差 `9.1–22.6 mm`；真机数据与权重完全未动。
- **训练与闭环仿真对比**（RTX 4090，80 epochs，训练脚本 `scripts/train_slow_diffusion_tracking.py`，闭环评测脚本 `scripts/isaacsim_eval_slow_diffusion.py`，输出权重 `outputs/slow-diffusion-tracking-20261211/`）：
  - **推理全程零真值、零 AnyGrasp 检测器、零触觉输入**，仅依赖实时双目 RealSense RGB 与 16 维机械臂本体状态，在未见随机轨迹 `seed=101` 上闭环运行 15 s（DDIM 10 步去噪 @ 15 Hz）：
    - `diffusion_unet`（4.30M 参数，训练 `111.3 s`）：离线验证首步 XY `8.0 mm` / 16 步块均 `15.3 mm` / 偏航 `15.5°`；**在线闭环中位 XY 误差 `51.0 mm`**（P90 `107.0 mm`，均值 `58.0 mm`），DDIM 推理中位耗时 **`29.1 ms`**（P95 `40.0 ms`）。
    - `diffusion_transformer`（5.09M 参数，训练 `107.6 s`）：离线验证首步 XY `4.2 mm` / 16 步块均 `11.7 mm` / 偏航 `20.4°`；**在线闭环中位 XY 误差 `39.4 mm`**（P90 `77.4 mm`，均值 `45.1 mm`，稳态段多次收敛至 `2.9–15.2 mm`），DDIM 推理中位耗时 **`19.4 ms`**（P95 `31.3 ms`）。
  - **结论**：两种纯视觉 Diffusion 动作头均可实现无真值连续动态追踪且在 15 Hz（`66.7 ms`）预算内实时运行；`diffusion_transformer` 在在线闭环精度（`-22.7%` 误差）与推理速度（`-33.5%` 耗时）上均显著优于 `diffusion_unet`，是后续引入抓取下探阶段与视触融合快层的优选慢速基座。
### 7.8 `--anygrasp-demo` 改造：最大张开夹爪近鱼体高度追踪与旧样本清理（2026-12-11）
针对此前高位悬停追踪（`pregrasp_offset_z=50 mm`）导致的抓取下探过深易撞车、以及示教数据混入大幅度垂直下探/腕部甩腕突变问题，对追踪与抓取基线做了以下重构：

- **清理旧追踪样本**：删除 `data/sim/tracking_demos_20261211/`（真机触觉数据与仿真 FEM 触觉数据 `data/sim/tactile_fem_20261211/` 完整保留）。
- **低空全开追踪策略**（`src/neurofusion/grasp/dynamic_planner.py`、`scripts/isaacsim_anygrasp_fish.py`）：
  - 夹爪追踪态改为**最大张开**（`gripper_open_q=0.0`，内宽 `~78–80 mm`，约鱼体宽度 `2.5×`）；
  - 默认 `pregrasp_offset_z` 由 `50 mm` 降至 **`6 mm`**（支持 `--pregrasp-offset-z` CLI 调节），`grasp_z_floor = z_ground + 0.044 m`，使双指贴近鱼体抓取高度水平伴随追踪，同时指尖底面始终高于 `33.5 mm` 托盘沿不撞车；
  - 仅在初始远距趋近或 `panda_joint7` 触发 180° 对称甩腕回正（`is_unwinding`）时平滑临时微抬至 `clearance_offset_z=36 mm` 避让鱼体，对准后即时回落至鱼体高度；
  - 同步将手内相机启用高度由 `0.055 m` 下调至 `0.036 m`，全开夹爪点云掩码宽度由 `0.022 m` 放宽至 `0.028 m`。
- **验收结果**（`tests/test_anygrasp_pipeline.py` + `tests/test_hierarchical_framework.py` **12/12 PASS**）：
  - `bash scripts/isaacsim.sh --anygrasp-demo --headless --mode track --seconds 15 --seed 42`：`ANYGRASP_FISH_PASS`，TCP 稳态贴近 `z=51–54 mm`，RGB-D 中位误差 **`9.4 mm`**、TCP 追踪中位误差 **`10.8 mm`**，15 s 全程鱼体高度维持 `2.8 cm`（零碰撞、零碰飞）；
  - `bash scripts/isaacsim.sh --anygrasp-demo --headless --mode catch --seconds 15 --seed 42`：`ANYGRASP_FISH_PASS`，无大幅度下探直接闭合抓起并投框（`1/1` 成功，最高抬升 `20.43 cm`）。
### 7.9 路线 A 落地：通用安全层 `WristSafetyLayer` + 甩腕过滤 + 抗本体捷径纯视觉 Diffusion 追踪（2026-12-11）
将机械臂硬件安全约束与高层视觉策略彻底解耦，完成路线 A 的完整闭环验证：

- **通用腕部与工作区安全层**（`src/neurofusion/sim/wrist_safety.py`，单元测试 `tests/test_wrist_safety.py` 2/2 PASS）：
  - `WristSafetyLayer` 统一接管工作区限幅、托盘/鱼体高度底限（`pos_min_z`）、平行夹爪 180° 对称最近分支选择、`panda_joint7` 防缠绕自动微抬翻腕（`clearance_z_min=84 mm`）及回落降速限幅，可供任意仿真/实机具身策略或脚本 demo 复用。
- **干净低空全开追踪数据集**：`data/sim/tracking_demos_routeA_20261211/`（40 条轨迹：34 训练 + 6 验证，共 6,000 帧 @ 15 Hz，包含初始下压锁定段，动作标签纯化为连续目标鱼位姿并写入 `valid_track` 掩码，训练期自动过滤 `2,026` 个含甩腕/短暂丢帧污染的窗口，保留 `2,462` 训练 / `496` 验证高纯度窗口）。
- **关键诊断与抗因果混淆（Anti-Causal-Confusion）修复**：
  - v1 对比实验发现：将低噪声 4 帧本体状态直接融入慢视觉记忆会诱发模仿学习经典的“本体捷径（Causal Confusion）”，离线误差看似低至 `5.1 mm`，但在线闭环误差退化至 `89.7–97.3 mm`；
  - v2 修复：恢复 `SlowContactMemory` 纯双目 4 帧 RGB 驱动，保留 16 维完整机械臂本体状态（含 `q1..q7`、`p_tcp`、`cos2yaw/sin2yaw`、`v_tcp`、`q_grip`）送入动作头并施加训练期本体噪声（`σ=0.10`）与 `30%` 随机失活，强迫网络依靠双目视觉主动纠偏。
- **未见轨迹闭环实测对比**（`seed=101`，15 s，零真值、零深度、零触觉，输出 `outputs/slow-diffusion-routeA-v2-20261211/`）：
  - `diffusion_unet` + `WristSafetyLayer`（`z_floor=72 mm`，仅略高于鱼顶 `60 mm`）：**在线闭环中位 XY 误差 `18.29 mm`**（P90 **`33.28 mm`**，均值 `19.93 mm`，较 7.7 节旧版 `50.99 mm` 降低 **`64.1%`**），15 s 全程鱼体高度维持 `2.8 cm`（零碰撞），安全层平稳触发 1 次 180° 换向，DDIM 中位耗时 `29.22 ms`。
  - `diffusion_transformer` + `WristSafetyLayer`（`z_floor=72 mm`）：**在线闭环中位 XY 误差 `32.16 mm`**（P90 `80.42 mm`，均值 `37.89 mm`，较旧版 `39.42 mm` 降低 `18.4%`），鱼体高度 `2.8 cm`（零碰撞），安全层触发 1 次 180° 换向，DDIM 中位耗时 `19.38 ms`。
  - `diffusion_unet` 极限贴鱼高度（`z_floor=44 mm`，实测 `tcp.z ≈ 52 mm`）：前 9 s 稳定锁在 `10.7–26.5 mm`（全程中位 `28.24 mm`），仅在 9.5 s 急转弯因 `yaw_err=56.6°` 超过 `24 mm` 夹爪物理裕度擦碰鱼体一次（`fish_max_z=4.89 cm`）。
### 7.10 偏航损失改进消融实验（v3 / v4）与角速度前馈优化（2026-12-11）
在完整保留 Route-A v2 模型（`outputs/slow-diffusion-routeA-v2-20261211/`）的基础上，系统验证了偏航加权损失、$x_0$ 余弦角度辅助监督、二阶空间矩视觉编码器及 IK 角速度前馈（`target_omega`）对在线闭环偏航精度的影响（同口径未见轨迹 `seed=101`，15 s，`z_floor=72 mm`）：

- **代码升级**：
  - `scripts/train_slow_diffusion_tracking.py`：新增分维度+近步加权去噪 MSE、SNR 加权 $x_0$ 直接余弦角度+单位圆约束损失、训练期零噪 `aux_pose_head` 视觉朝向辅助监督，并以 `xy16 + 0.5*yaw` 综合指标挑选 `best.pt`。
  - `src/neurofusion/models/visual_encoders.py`：向后兼容地新增可选 `include_second_moments=True`（输出二阶中心矩 $4(v_{xx}-v_{yy})$ 与 $8v_{xy}$）。
  - `scripts/isaacsim_eval_slow_diffusion.py`：补齐 IK 偏航角速度前馈 `target_omega = 0.65 * yaw_rate_ff` 及 `policy_pred_yaw_abs_median_deg` 诊断指标。
- **全口径闭环对比（均全程零碰撞 `fish_max_z = 2.8 cm`）**：
  - **v2 `diffusion_unet`（保留版）+ `target_omega`**：离线偏航 `15.8°` ｜ **在线 XY 中位 `20.12 mm`（P90 `34.23 mm`）｜在线偏航 `32.61°`**（无前馈时 `18.29 mm / 38.54°`，仅加角速度前馈即降偏航 `15.4%`）。
  - **v3 `diffusion_transformer`（`outputs/slow-diffusion-routeA-v3-yaw-20261211/`）+ `target_omega`**：离线偏航 `17.0° → 12.3°` ｜ **在线 XY 中位 `32.16 → 27.67 mm`（P90 `80.42 → 56.22 mm`，-30.1%）｜在线偏航 `43.62° → 30.77°`（-29.5%）**，DDIM 中位耗时 `20.4 ms`。
  - **v3 `diffusion_unet`**：离线偏航降至 `11.8°`，但过重的偏航权重（`3.5 + 0.6 + 0.25`）在 U-Net 中挤占了 XY 容量（闭环 XY 升至 `68.91 mm`，偏航 `38.96°`）。
  - **v4 二阶空间矩 + `50%` 本体失活（`outputs/slow-diffusion-routeA-v4-moments-20261211/`）**：离线偏航创最低 `11.3°`，但过高比例本体失活（`50%`）削弱了闭环视觉-本体对齐（XY 退化至 `87.5–106.6 mm`）。
- **核心结论**：
  1. 改损失函数 + 补角速度前馈使 `diffusion_transformer` 闭环偏航下降 **`29.5%`**（`43.6° → 30.8°`）且 XY P90 下降 **`30.1%`**；
  2. 拆分诊断证明底层 IK 滞后 `< 1°`（`tcp_yaw = 30.77°` vs `pred_yaw = 31.32°`），纯靠改损失函数已触及当前数据集 `~30°` 闭环偏航下界——根因是专家示教中腕部相机 `ih_rgb` 里 95%+ 帧鱼体都接近水平（`med|tcp_yaw - fish_yaw| = 2.9°`），且固定相机 `96×128` 中鱼体仅约 `14×6` 像素；后续若要进一步把闭环偏航压到 `10–15°` 以内，最直接的杠杆是提高输入图像分辨率（如 `160×120` 或鱼体局部裁剪）或在采数时注入轻微偏航扰动（DAgger / noisy-yaw）让手内相机见过倾斜的鱼。
