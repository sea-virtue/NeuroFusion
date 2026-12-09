# 双触觉 Franka 与移动平台仿真设计说明

本文档记录 NeuroFusion 在 Isaac Sim 5.1 中搭建的**双触觉机械臂 + 动态移动载体**仿真架构、设计取舍、尺寸匹配约定与使用方式，供后续接入工作物体、视觉追踪与精细触觉控制策略时参考。

---

## 1. 项目最终目标与仿真定位

本项目的最终目标是将两类能力统一到同一套双触觉机械臂系统中：

1. **大范围动态追踪（全局规划）**：在机械臂可达工作空间内存在持续运动的物体时，借助外部视觉与全臂规划，让末端始终维持“摸得到 / 随时可切入操作”的相对位姿。
2. **高频精细触觉操作（局部闭环）**：在动态或准静态接触条件下，融合两侧异构触觉头完成类似 RDP（Reactive Diffusion Policy）削黄瓜皮一类需要精细力/形变/滑移感知的任务（如动态抓取易碎物体、在移动载体上持续贴合或使用工具作业）。

---

## 2. 整机模型与双触觉传感器约定

### 2.1 11-DoF 整机资产
- 统一整机 USD（位于仓库外层资产目录，遵循非破坏性装配，不改动上游原文件）：
  - `assets/robots/neurofusion/assemblies/franka_panda_rh_p12_rn_dual_tactile.usd`
- 自由度组成：7-DoF Franka Panda 机械臂 + 4-DoF ROBOTIS RH-P12-RN 平行连杆夹爪（`rh_l1`、`rh_p12_rn`、`rh_l2`、`rh_r2`）。
- 夹爪张开时两侧凝胶面净距：**`78.7 mm`**（与真机实测 `78–79 mm` 一致）。

### 2.2 双侧触觉头布局与坐标系方向
夹爪开合轴为 **Y 轴**，`+X` 为垂直于开合平面的机器人正前方：

| 参考坐标系 | Speck 事件触觉侧（`rh_p12_rn_l2`）位置 | Speck 凝胶法向 / 相机视线（朝内） | 对侧 GelSight Mini（`rh_p12_rn_r2`）视线 | `+X` 物理含义 |
| --- | --- | --- | --- | --- |
| 夹爪基座系 `rh_p12_rn_base` | `y = -43.4 mm` | **`+Y`** `[0, +1, 0]` | **`-Y`** `[0, -1, 0]` | 夹爪正前方 |
| 世界/基座系 `panda_link0`（Ready Pose） | `y = +43.1 mm`（正前方看在右侧） | **`-Y`** `[0, -1, 0]` | **`+Y`** `[0, +1, 0]` | 机械臂正前方 |
| 法兰系 `panda_link8`（45° 偏角） | `[-30.7, -30.7, 146.8] mm` | `[+0.707, +0.707, 0]` | `[-0.707, -0.707, 0]` | 法兰局部 X |
| 凝胶自身局部系 `gelpad` | 原点 | 局部 **`+Z`**（相机光轴为 `-Z`） | 局部 **`+Z`** | 沿指节向上 |

### 2.3 双触觉仿真链路
- **传统 GelSight Mini 侧（`r2`）**：GPU FEM 软体凝胶（每步随指尖刚体位姿实时更新底层 143 个锚点节点）+ 内置红绿蓝侧向 LED 照明 + `320×240` 内视 RGB 与深度图（近裁剪 `24.35 mm`，压痕深度与回弹残差可稳定到亚 0.05 mm 级）。
- **Speck 事件触觉侧（`l2`）**：同款 GPU FEM 软体凝胶与内部光学腔，内视相机渲染 `256×256` 降采样至 Speck2f 原生 **`128×128`**，经 `src/neurofusion/sim/event_camera.py` 中的 `DVSEventSimulator` 做对数亮度差分，输出与真机 `SpeckSource` 严格一致的 `int64 [N, 4]` 事件数组 `[x, y, timestamp_us, polarity]`（`0=OFF, 1=ON`）。
- 已验证该模拟事件流可直接输入 `neurofusion.models.events.voxelize` 与 `neurofusion.models.gelneuro_pressure_readout.GelNeuroPressureReadout`。

---

## 3. 移动载体（小车）的设计思路与尺寸匹配

### 3.1 资产来源与定位
- 资产路径：`assets/objects/vehicles/racecar/racecar.usda`
- 资产来源：Bullet3 官方 `data/racecar`（MIT RACECAR 1/10 阿克曼小车）导出的中立位姿纯视觉静态网格（原始尺寸 `424.9 × 290.0 × 160.1 mm`，前轮位于 `+X`，轮底位于 `z = 0`）。
- 与 `scripts/isaacsim_tracking.py` 的关系：`isaacsim_tracking.py`（`--tracking-demo`）保留为旧版原装 Franka + 固定椭圆轨迹的 RGB 视觉跟踪基线；新建的 `scripts/isaacsim_franka_car.py`（`--car-demo`）面向我们组装好的 11-DoF 双触觉整机与自由跑动场景。

### 3.2 为什么不强绑定“严格阿克曼前轮转向”
项目研究的核心是**机械臂全局动态追踪 + 双触觉精细操作**，小车只是**动态承载平台与运动扰动源**，而不是自动驾驶被控对象。因此采用**通用有界光滑自由运动**而非严格阿克曼约束，主要考虑如下：

1. **避免策略过拟合特定底盘**：真机阶段可能会采用差速小车、麦克纳姆轮全向车、电动滑台甚至人手移动物体。若仿真锁死阿克曼最小转弯半径与三点掉头，追踪策略反而容易过拟合到阿克曼轨迹特征，影响跨平台迁移。
2. **适配桌面紧凑工作空间**：机械臂前方舒适可达区约 `40 × 50 cm`，在如此紧凑的区域内，严格阿克曼车主要时间会被限制在反复倒车掉头上，轨迹模式反而单一。
3. **保留两条通用物理底线以支持后续 Sim-to-Real**：
   - **连续有界的运动学扰动**：线速度、角速度与加速度均平滑受限（不瞬移、不直角折返），并支持**随机平滑启停（`--pause-prob`）**与随机变速，既通用又能直接考验视觉追踪响应与 Speck 事件相机对突发加减速/启停的微秒级敏感度。
   - **接触阶段的物理真实性留口**：大范围追踪阶段使用运动学驱动小车即可；后续在小车顶面安装具体工作物体并进入精细接触/抓取/工具作业时，重点确保**车顶工作物体与双触觉软体凝胶之间的真实接触、形变与滑移物理**。

### 3.3 小车与夹爪的尺寸匹配（默认 `car_scale = 0.30`）
为配合双触觉夹爪 **`78.7 mm`** 的张开凝胶净距，小车默认缩放由基线脚本的 `0.44` 调整为 **`0.30`**：

| 部件 / 指标 | 数值（`scale = 0.30`） | 与夹爪配合说明 |
| --- | --- | --- |
| 整车外包尺寸（长 × 宽 × 高） | `127.5 × 87.0 × 48.0 mm` | 在 `39 × 52 cm` 活动区内有 `3–6×` 车身自由运动空间 |
| 车身顶面平台（长 × 宽） | 约 `88.5 × 60.0 mm` | 平台宽 `60 mm` 小于夹爪张开净距 `78.7 mm` |
| 顶面平台高度 `z` | `24.0 mm` | 四轮贴齐 `z = 0` 基座平面，底盘高度低、稳定性好 |
| 推荐上方工作物体宽度 | **`30–55 mm`**（高 `25–50 mm`） | 两侧可留出 `12–24 mm` 下探余量，便于双触觉指尖跨入并夹持/施力而不碰车身 |

---

## 4. AnyGrasp 风格动态抓鱼模块（双 RealSense RGB-D）

对照 [AnyGrasp (arXiv:2212.08333)](../../项目规划/papers/AnyGrasp_2212.08333.pdf) 的空间-时间连续抓取架构，在不依赖未开源预训练权重的前提下，构建了完全模块化的 `src/neurofusion/grasp/` 包，并在 `scripts/isaacsim_anygrasp_fish.py` 中实现了双 RealSense 动态抓鱼闭环：

### 4.1 简化鱼资产与双 RealSense 布置
- **鱼模型资产**：`assets/objects/neurofusion/fish/spindle_fish.usd`（扁纺锤形闭合网格，长 `76 mm` × 宽 `26 mm` × 高 `28 mm`，`35 g` 动态刚体 + 凸包碰撞 + 平底龙骨防侧翻，支持按实例覆盖颜色，如珊瑚橙/青色/金色/翠绿）。
- **小车托盘**：在 `0.30×` Racecar 顶面（`z = 24 mm`）安装带 `5.5 mm` 矮边的高摩擦托盘，使 1–2 条独立刚体鱼随车以约 **`0.06–0.08 m/s`** 自由跑动而不滑落，同时鱼身上部 `22 mm` 完全裸露便于夹爪跨入抓起。
- **双 RealSense D435i RGB-D 相机**（零遮挡布置；感知链路严格基于融合后的真实 RGB-D 点云与深度自动估计的地面高度 `estimate_ground_plane_z`，绝不读取仿真真值驱动控制）：
  - **前上方固定第三视角深度相机** `/World/ThirdPersonRealSense`（布置在工作区 `+X` 前上方朝 `-X` 俯看，机械臂位于小车后方 `-X`，彻底消除跟踪逼近时的手臂遮挡）
  - **腕部手眼深度相机** `/World/Robot/panda_link8/InHandRealSense`（对应论文 Fig. 5，下探至 `5.5 cm` 仍保持近距精对准）
- **实时多视角与可选多视角录制导出接口**：
  - GUI 模式下默认同时打开 **Main Overview**、**Fixed RealSense D435i**、**Wrist In-Hand RealSense** 三个独立实时视窗（可用 `--no-multi-viewport` 关闭），并在 3D 视口中用**双绿色夹爪对准标尺**实时显示纯 RGB-D 点云解算出的抓取中心与偏航角。
  - 提供**默认关闭**的 `--record-h5 <path.h5>` 与 `--export-video <path.mp4>` 接口（`src/neurofusion/sim/multiview.py`）：按统一时间戳保存 `main_overview`、`realsense_rgb`、`realsense_depth`、`wrist_inhand_rgb` 及机器人状态，并预留了 `gelsight_rgb` / `speck_dvs` 等后续触觉视角扩展槽位，一键合成四宫格/多宫格视频。

### 4.2 模块化代码布局
- 抓取感知与动态规划包（纯 NumPy，与 Isaac Sim 解耦）：
  - `src/neurofusion/grasp/types.py`：7-DoF `GraspPose`、`CameraObservation`、`GripperGeometry` 以及可插拔 `GraspDetector` 协议（后续可无缝替换为学习版 GSNet/AnyGrasp 权重）。
  - `src/neurofusion/grasp/pointcloud.py`：RealSense 针孔 RGB-D 反投影、USD↔ROS 光学系转换、`4 mm` 体素融合与纯深度地面高度估计 `estimate_ground_plane_z`。
  - `src/neurofusion/grasp/postprocess.py`：AnyGrasp Section IV.B/D 后处理——重心稳定度打分（COG）、三长方体简化夹爪碰撞检测、`Gripper-Centering` 对称居中对齐。
  - `src/neurofusion/grasp/detector.py`：`AnalyticAnyGraspDetector`（颜色感知欧氏点云聚类 → PCA 主轴 → 密集 7-DoF 抓取采样 → 柱状邻域几何+RGB 特征描述符提取）。
  - `src/neurofusion/grasp/tracker.py`：`TemporalGraspTracker`（特征余弦相似度时序关联 + 30 Hz 临界阻尼 Alpha-Beta 滤波 + 60 Hz 平滑插值预测 `predict_at`）。
  - `src/neurofusion/grasp/dynamic_planner.py`：`DynamicGraspPlanner`（完整复现论文 Algorithm 1，支持 `--mode track` 纯持续跟踪与 `--mode catch` 稳定跟住 `0.65 s` 后再下探抓捕投放，并内置**腕部 `panda_joint7` 限位感知的 `180°` 对称回绕（Anti-Windup）**，彻底解决小车无限同向旋转导致的腕部卡限位问题）。
- 仿真控制与传感器模块（`src/neurofusion/sim/`）：
  - `src/neurofusion/sim/franka_ik.py`：面向 11-DoF 双触觉整机的 7-DoF 阻尼最小二乘雅可比微分 IK（自动将 `panda_link8` 雅可比平移至双侧凝胶中点 TCP，支持笛卡尔速度/角速度前馈、PhysX 关节速度下发与 7-DoF 零空间 `q7` 居中加权）。
  - `src/neurofusion/sim/multiview.py`：深度图 Jet 伪彩着色、多视角宫格拼接、`MultiViewEpisodeRecorder`（HDF5 gzip）与 `export_h5_to_video`（多视角 MP4 导出，支持后续无缝叠加触觉画面）。
  - `src/neurofusion/sim/event_camera.py`：Speck2f / GelNeuro 对数亮度 DVS 事件相机模拟器。
  - `src/neurofusion/sim/roaming_vehicle.py`：`ArenaBounds` 与 `BoundedCarRoamer`。
- 单元测试（`.venv/live` 下全部 13 项通过）：
  - `tests/test_anygrasp_pipeline.py`、`tests/test_roaming_vehicle.py`、`tests/test_sim_event_camera.py`
- Isaac Sim 5.1 场景与验证脚本：
  - `scripts/isaacsim_dual_tactile.py`（`--dual-tactile-demo`）：双触觉整机夹持压痕与 Speck DVS + GelSight 同步验证。
  - `scripts/isaacsim_franka_car.py`（`--car-demo`）：11-DoF 双触觉 Franka + 基座平面自由跑动 Racecar 场景。
  - `scripts/isaacsim_anygrasp_fish.py`（`--anygrasp-demo`）：双 RealSense + AnyGrasp 动态抓鱼（支持 1 或 2 条不同颜色的鱼连续抓捕投框）。

### 4.3 常用命令
```bash
# 1. 运行全部仿真与抓取单元测试（无需启动 Isaac Sim）
PYTHONPATH=src .venv/live/bin/python -m unittest tests/test_anygrasp_pipeline.py tests/test_sim_event_camera.py tests/test_roaming_vehicle.py -v

# 2. AnyGrasp 动态抓鱼（窗口实时观看，默认同时弹出主视角 + 固定 RealSense + 腕部相机三视窗，默认不录盘）
bash scripts/isaacsim.sh --anygrasp-demo                      # 稳态跟踪 0.65s 后自动下探抓捕投框（单鱼）
bash scripts/isaacsim.sh --anygrasp-demo --mode track         # 纯持续动态跟踪模式（不下探，专门看视觉跟踪效果）
bash scripts/isaacsim.sh --anygrasp-demo --num-fish 2         # 双色鱼连续跟踪抓捕

# 3. 按需导出多视角 HDF5 与四宫格 MP4 视频（默认关闭，需要时加参数即可）
bash scripts/isaacsim.sh --anygrasp-demo --headless --seconds 12 --record-h5 outputs/isaacsim/demo.h5 --export-video outputs/isaacsim/demo_multiview.mp4

# 4. 仅从已录制的 HDF5 离线合成多视角视频
PYTHONPATH=src .venv/isaacsim-5.1/bin/python -m neurofusion.sim.multiview outputs/isaacsim/demo.h5 outputs/isaacsim/demo_multiview.mp4

# 4. 双侧触觉（Speck DVS + GelSight Mini）独立验证
bash scripts/isaacsim.sh --dual-tactile-demo --headless --output-dir outputs/isaacsim/dual-tactile

# 5. 双触觉 Franka + 自由跑动小车基础场景
bash scripts/isaacsim.sh --car-demo
```

---

## 5. 后续扩展路线

1. **叠入双侧 FEM 软体触觉闭环**：将 `isaacsim_dual_tactile.py` 中的双 FEM 软体凝胶、GelSight 深度图和 `DVSEventSimulator` 接入 `isaacsim_anygrasp_fish.py`，在动态抓鱼接触瞬间获取滑移与压痕反馈（对应论文中约半数失败源于滑脱的痛点，用双触觉闭环抑制滑脱与过压）。
2. **替换为学习版抓取/操作策略**：利用 `GraspDetector` 协议接入学习版点云抓取模型或分层视觉-触觉策略（如 RDP 类高频力控），扩展到易碎物抓取与移动表面工具作业。
