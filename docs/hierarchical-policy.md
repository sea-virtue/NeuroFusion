# 异步慢-快分层视触融合与事件门控策略（v3）

> 分支：`feat/async-hierarchical-policy`（基于 `main @ 120150e`）  
> 对应研究方案：本科毕业设计开题报告《面向动态目标追踪与精细接触操作的异步视触融合与闭环学习》（v3）

本模块在不修改既有已上机验证底层组件（GelNeuro SNN、Speck2f 片上部署与四尺度读出、ROBOTIS 夹爪驱动、100 Hz 滑移重抓取闭环、双触觉采集与原有单层 `NeuroFusionPolicy` 基线）的前提下，新增异步慢-快分层接触记忆与串行事件门控双动作头实现，并内置开题报告表 5.1 所需的全套配置化消融开关。

---

## 1. 模块清单与职责

| 文件 | 职责 |
|---|---|
| `src/neurofusion/models/hierarchical_memory.py` | `TaskPhase`（5 阶段枚举）、`HierarchicalMemoryConfig`、`SlowContactMemory`（式 4-3/4-4 时效加权历史注意力与 `concat` 消融基线）、`FastContactMemory`（式 4-5/4-6 连续时间指数衰减 GRU 与慢参考衰减 $w_k$） |
| `src/neurofusion/models/hierarchical_policy.py` | `GateConfig`、`ABLATION_PRESETS`、`HierarchicalObservation`、`HierarchicalState`、`EventGatedDualActionHead`（式 4-7/4-8 串行双动作头、迟滞软门控与阶段子空间掩码）、`HierarchicalNeuroFusionPolicy` |
| `src/neurofusion/training/hierarchical_pipeline.py` | 配置加载、合成冒烟与真实 `.pt` 序列回放训练、消融 CLI 开关、梯度检查与检查点保存/恢复 |
| `configs/pipeline-hierarchical.toml` | 默认分层架构与 10 种消融预设配置文件 |
| `tests/test_hierarchical_policy.py` | 因果时间校验、全缺测无 NaN、阶段一/二掩码、迟滞门控切换、SNN/预计算双输入、10 种消融预设与检查点往返一致性单测 |

---

## 2. 核心数据流与接口约定

### 2.1 因果观测协议（`HierarchicalObservation`）
所有输入消息必须满足物理因果约束 `0 <= captured_ns <= available_ns` 且 `available_ns` 单调不减，禁止未来信息泄露：

- `kind='rgb'`：全局场景图像 `(B, 3, 224, 224)` → `ImageBackbone`（ResNet18 / DINOv2-Small）→ `rgb_feat (B, 128)`，触发慢层更新。
- `kind='frame'`：左指 GelSight 图像（Sparsh 6 通道或 ResNet 3 通道）→ `ImageBackbone` → `frame_feat (B, 128)`，触发慢层更新。
- `kind='event'`：右指 GelNeuro 原始事件包 `N×4 [x, y, device_us, polarity]` → 复用 `SNNPacketEncoder`（归档权重 `artifacts/checkpoints/gelneuro-snn-20261111/final/all-data.pt`）→ `e_k (B, 64)`，触发快层更新。
- `kind='event_features'`：直接输入外部预计算的 64 维片上四尺度（50/150/500/1500 ms）读出特征 `(B, 64)`，便于直连 Speck2f 实机流，触发快层更新。
- `kind='robot'` / `arm_executed` / `gripper_executed`：更新本体状态 `q_k (B, 16)` 与已确认执行动作 `executed (B, 8)`（槽位 6 强制为 0），计算执行动作增量 $\Delta a_{\text{exec}}$，严禁用模型提案自回填。
- `kind='phase'`：更新 5 类任务阶段（`FREE_TRACKING=0`、`CONTACT_HOLD=1`、`ACTIVE_RELEASE=2`、`PERTURBATION_RECOVERY=3`、`DETACH_RETRACK=4`）；切入 `DETACH_RETRACK` 时自动衰减快层局部接触记忆。
- `kind='control'`：按当前时刻推进快层并计算双动作头合成输出。

### 2.2 动作合同与阶段子空间掩码 $M_{\text{phase}}$
- **保持原有 7 + 1 = 8 槽位双设备合同不变**：槽位 `0..5` 为 Franka 6 维有效运动分量，槽位 `6` 为 Franka 预留零位（始终为 `0.0`），槽位 `7` 为独立串口控制的 ROBOTIS 夹爪指令。
- **阶段子空间掩码 $M_{\text{phase}}$** 控制快层残差 $\Delta a_k$ 允许叠加的维度（慢层基准动作 $a_{\text{slow}}$ 始终覆盖全部有效维度）：
  - 非接触/脱离阶段（`FREE_TRACKING` / `DETACH_RETRACK`）：全 0 屏蔽，且软门控 $g_k$ 趋向 0，零干扰视觉追击；
  - `residual_stage = "stage1_gripper"`（第一阶段基础抓持防滑）：接触阶段仅放开槽位 7（独立夹爪），不扰动机械臂 `0..5`；
  - `residual_stage = "stage2_full"`（第二阶段动态软曲面刮削）：接触阶段放开 6 维机械臂位姿 + 夹爪残差，槽位 6 仍恒为 0。

---

## 3. 配置化消融模式（对齐开题报告表 5.1）

编辑 `configs/pipeline-hierarchical.toml` 中 `[ablation]` 段的 `preset` 字段即可一键切换以下 10 种模式，也可保持 `preset = "full"` 后自由组合 `[memory]` 与 `[gate]` 下的单个布尔开关：

| 预设名 (`preset`) | 关闭/改动项 | 实验对照用途 |
|---|---|---|
| `full` | 全部开启 | 本文完整架构 |
| `slow_only` | `use_event_tactile=false`, `use_fast_memory=false`, `use_fast_head=false` | 仅慢层与慢任务头（不使用事件触觉、快层记忆与快速动作头） |
| `no_fast_head` | `use_fast_head=false`, `gate.mode="always_off"` | 保留事件触觉与慢/快记忆，仅关闭快速残差动作头 |
| `no_event` | `use_event_tactile=false` | 去事件触觉（仅 RGB + GelSight） |
| `no_gelsight` | `use_gelsight=false` | 去左指帧式触觉（仅 RGB + GelNeuro） |
| `no_obs_age` | `use_obs_age=false` | 去观测时效惩罚与衰减 |
| `no_executed_action` | `use_executed_action=false` | 去已执行动作增量（“主动松手 vs 意外滑移”歧义消融） |
| `no_slow_ref` | `use_slow_reference=false` | 去慢层跨指共有参考 $w_k r_t$ |
| `static_residual` | `gate.mode="always_on"` | 静态残差叠加（无事件门控） |
| `concat_slow` | `slow_fusion_mode="concat"` | 慢层退化为最新特征拼接 MLP（去历史注意力） |

---

## 4. 运行与测试命令

在 WSL Ubuntu-20.04 的 `minist` 环境下运行：

```bash
cd ~/neurofusion/neurofusion
source ~/miniconda3/etc/profile.d/conda.sh
conda activate minist

# 1. 运行分层策略与全部 10 种消融预设单测
PYTHONPATH=src python -m unittest discover -s tests -p 'test_hierarchical_policy.py' -v

# 2. 完整架构端到端冒烟训练（加载真实预训练视觉/Sparsh 骨干与归档 SNN，合成序列 3 步）
PYTHONPATH=src python -m neurofusion.training.hierarchical_pipeline --steps 3

# 3. 命令行快速切换消融模式与阶段掩码
PYTHONPATH=src python -m neurofusion.training.hierarchical_pipeline --preset slow_only --steps 3
PYTHONPATH=src python -m neurofusion.training.hierarchical_pipeline --preset no_fast_head --steps 3
PYTHONPATH=src python -m neurofusion.training.hierarchical_pipeline --residual-stage stage2_full --steps 3

# 4. 使用真实录制序列 .pt 训练并保存检查点
PYTHONPATH=src python -m neurofusion.training.hierarchical_pipeline \
  --data path/to/train.pt --validation-data path/to/val.pt \
  --checkpoint outputs/hier-run.pt --output outputs/hier-run.json
```

---

## 5. 当前实测性能与验证边界

- **软件单测与冒烟验证**：`test_hierarchical_policy.py` 8/8 通过（含 10 种消融预设的独立前向、反向梯度与 8 槽位输出检查）；加载真实 ResNet18 + Sparsh-DINO Small + 归档 SNN 时总参数 `33,496,683`，可训练参数 `386,315`，冻结骨干零梯度。
- **本机 CPU 2 线程单步耗时（基于真实试次 `20261106T075405Z_slide_bbc9f973` 离线实测）**：
  - 快层单步（时间感知 GRU + 残差头 + 迟滞门控）：中位 **`0.340 ms`**（P95 `0.414 ms`，等效 ~2,938 Hz）；
  - 慢层单步（$M=4$ 历史注意力 + 慢 MLP 头，不含图像骨干）：中位 **`0.352 ms`**（P95 `0.408 ms`）；
  - 主机 CPU `SNNPacketEncoder`（5 ms 窗）：中位 **`1.328 ms`**；片上 SNN 模式主机 4 尺度读出：约 **`0.018 ms`**（实机受 Speck2fModuleDevKit FX3 USB 固件约 10 ms 批传输间隔限制，主机独立交付约 ~99 Hz）。
- **尚未验证的能力**：当前尚未完成真实多阶段对齐数据集上的策略训练、Franka 机械臂实机 1 kHz 伺服闭环以及动态软曲面安全刮削真机实验（对应项目规划 `P02–P05`）。
