"""Serial slow-fast dual action heads & event-gated residual correction (Thesis Eq. 4-7, 4-8).

Implements:
- SlowTaskHead (pi_s): reads slow memory M_m, proprioception p_m, and stage g_m to
  output a short-horizon base action chunk A_m^base in [B, H, 8] (6 arm + 1 reserved 0 + 1 gripper).
- FastResidualHead (pi_f): lightweight sub-millisecond MLP reading [h_k, a_k^base, p_k, g_k]
  to predict bounded local correction residual eta_k.
- EventHysteresisGate (Eq. 4-7): bidirectional smooth soft gate
    s_k = max(gamma_z * ||z(t_k)||_2, psi(h_k))
    alpha_k = beta * alpha_{k-1} + (1 - beta) * sigmoid(kappa * (s_k - s_th))
  supporting Table 5.1 ablations ("event_hysteresis" | "always_on" | "always_off").
- Subspace projection B (Stage 1: 1D gripper-only; Stage 2: 6-DoF pose + gripper)
  and SafetyProjector Pi_U (position & delta-rate clamping, slot-6 reserved zero).
- SerialDualActionHead (Eq. 4-8): a_k^cmd = Pi_U(a_k^base + alpha_k * B * eta_k).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .hierarchical_memory import NUM_TASK_STAGES
from .split_actions import ACTIVE, DeviceProposal, pack_actions


SUBSPACE_PRESETS: dict[str, tuple[float, ...]] = {
    # Stage 1 (Proposal Sec 5.2): 1D anti-slip gripper width residual only (slot 7)
    "stage1_gripper_only": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0),
    # Stage 2 (Proposal Sec 5.2): 6-DoF local EEF pose compliance/backoff + gripper
    "stage2_pose_and_gripper": (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0),
    # Surface wiping without changing tool grip: 6-DoF EEF pose only
    "pose_only": (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0),
}


@dataclass(frozen=True)
class SafetyBounds:
    """Safety projection Pi_U bounds in the 8-slot action layout."""

    action_min: tuple[float, ...] = (-1.0, -1.0, -1.0, -1.0, -1.0, -1.0, 0.0, -1.0)
    action_max: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0)
    max_delta: tuple[float, ...] = (0.15, 0.15, 0.15, 0.20, 0.20, 0.20, 0.0, 0.25)

    def __post_init__(self):
        if not (len(self.action_min) == len(self.action_max) == len(self.max_delta) == 8):
            raise ValueError("SafetyBounds tuples must have length 8")
        if any(lo > hi for lo, hi in zip(self.action_min, self.action_max)):
            raise ValueError("action_min must be <= action_max for every slot")
        if any(d < 0.0 for d in self.max_delta):
            raise ValueError("max_delta must be nonnegative")


@dataclass(frozen=True)
class DualActionConfig:
    """Configuration for SerialDualActionHead (Proposal Sec 4.4)."""

    slow_memory_dim: int = 256      # N_s * d_s = 4 * 64
    fast_memory_dim: int = 64       # d_f = 64
    robot_dim: int = 16
    stage_dim: int = 16
    action_dim: int = 8             # 6 arm + 1 reserved zero + 1 gripper
    horizon: int = 16               # Base action chunk length H
    chunk_dt_s: float = 0.05        # Time spacing per chunk step (20 Hz default)
    slow_head_kind: str = "chunk_mlp"  # "chunk_mlp" | "act" | "diffusion_unet" | "diffusion_transformer"
    slow_hidden_dim: int = 256
    fast_hidden_dim: int = 128
    residual_scale: float = 0.35    # Max residual magnitude eta_max per active dim
    subspace_preset: str = "stage2_pose_and_gripper"
    # Eq. (4-7) Event hysteresis soft gate hyperparameters
    gate_mode: str = "event_hysteresis"  # "event_hysteresis" | "always_on" | "always_off"
    gate_beta: float = 0.70         # First-order smoothing factor beta in [0, 1)
    gate_kappa: float = 2.5         # Switching slope kappa > 0
    gate_threshold: float = 1.2     # Trigger threshold s_th
    event_norm_scale: float = 0.25  # Scales ||z(t_k)||_2 to match psi(h_k) range
    safety: SafetyBounds = SafetyBounds()

    def __post_init__(self):
        if self.action_dim != 8:
            raise ValueError("NeuroFusion split-action contract requires action_dim=8")
        if self.horizon < 1:
            raise ValueError("horizon must be >= 1")
        if self.slow_head_kind not in ("chunk_mlp", "act", "diffusion_unet", "diffusion_transformer"):
            raise ValueError(f"Unknown slow_head_kind: {self.slow_head_kind}")
        if self.subspace_preset not in SUBSPACE_PRESETS:
            raise ValueError(f"Unknown subspace_preset: {self.subspace_preset}")
        if self.gate_mode not in ("event_hysteresis", "always_on", "always_off"):
            raise ValueError(f"Unknown gate_mode: {self.gate_mode}")
        if not 0.0 <= self.gate_beta < 1.0:
            raise ValueError("gate_beta must be in [0, 1)")
        if self.gate_kappa <= 0.0:
            raise ValueError("gate_kappa must be > 0")


@dataclass(frozen=True)
class ActionStepOutput:
    """Structured output from one fast-rate control step (Eq. 4-7 & 4-8)."""

    cmd: torch.Tensor               # [B, 8] final safe command a_k^cmd
    base_action: torch.Tensor       # [B, 8] sampled base action a_k^base
    residual_raw: torch.Tensor      # [B, 8] packed un-gated B * eta_k
    residual_applied: torch.Tensor  # [B, 8] gated alpha_k * B * eta_k
    alpha: torch.Tensor             # [B, 1] soft gate weight in [0, 1]
    activity_score: torch.Tensor    # [B, 1] contact activity s_k


class SafetyProjector(nn.Module):
    """Safety projection Pi_U enforcing box limits, delta-rate limits, and slot-6 zero."""

    def __init__(self, bounds: SafetyBounds = SafetyBounds()):
        super().__init__()
        self.register_buffer("act_min", torch.tensor(bounds.action_min, dtype=torch.float32))
        self.register_buffer("act_max", torch.tensor(bounds.action_max, dtype=torch.float32))
        self.register_buffer("max_delta", torch.tensor(bounds.max_delta, dtype=torch.float32))

    def forward(self, cmd: torch.Tensor, prev_cmd: torch.Tensor | None = None) -> torch.Tensor:
        out = cmd
        if prev_cmd is not None:
            delta = (out - prev_cmd).clamp(-self.max_delta, self.max_delta)
            out = prev_cmd + delta
        out = out.clamp(self.act_min, self.act_max)
        # Strictly enforce reserved slot 6 == 0.0
        zero_mask = torch.ones_like(out)
        zero_mask[..., 6] = 0.0
        return out * zero_mask


class SlowTaskHead(nn.Module):
    """Slow-rate base trajectory / action-chunk generator pi_s (10-30 Hz)."""

    def __init__(self, config: DualActionConfig):
        super().__init__()
        self.config = config
        self.stage_embed = nn.Embedding(NUM_TASK_STAGES, config.stage_dim)
        cond_dim = config.slow_memory_dim + config.robot_dim + config.stage_dim
        self.cond_dim = cond_dim

        if config.slow_head_kind == "chunk_mlp":
            h = config.slow_hidden_dim
            self.net = nn.Sequential(
                nn.Linear(cond_dim, h),
                nn.SiLU(),
                nn.Linear(h, h),
                nn.SiLU(),
                nn.Linear(h, config.horizon * 7),
            )
            self.upstream_head = None
        else:
            from .action_heads import ACTActionHead, DiffusionActionHead

            if config.slow_head_kind == "act":
                self.upstream_head = ACTActionHead(cond_dim, config.robot_dim, 7, config.horizon)
            else:
                self.upstream_head = DiffusionActionHead(
                    config.slow_head_kind, cond_dim, 7, config.horizon,
                )
            self.net = None

    def _build_condition(self, slow_memory: torch.Tensor, robot_state: torch.Tensor, stage_ids: torch.Tensor) -> torch.Tensor:
        B = slow_memory.shape[0]
        flat_mem = slow_memory.reshape(B, -1)
        g_m = self.stage_embed(stage_ids.to(device=slow_memory.device, dtype=torch.long))
        return torch.cat((flat_mem, robot_state, g_m), dim=-1)

    def predict_chunk(
        self,
        slow_memory: torch.Tensor,
        robot_state: torch.Tensor,
        stage_ids: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Return base action chunk [B, H, 8] with slot 6 strictly zero."""
        cond = self._build_condition(slow_memory, robot_state, stage_ids)
        B = cond.shape[0]
        if self.net is not None:
            active = self.net(cond).view(B, self.config.horizon, 7)
        else:
            active = self.upstream_head.sample(cond, generator=generator)
        return pack_actions(active)

    def chunk_loss(
        self,
        slow_memory: torch.Tensor,
        robot_state: torch.Tensor,
        stage_ids: torch.Tensor,
        target_chunk_8: torch.Tensor,
    ) -> torch.Tensor:
        """Compute supervised loss against target action chunk [B, H, 8]."""
        if target_chunk_8.ndim != 3 or target_chunk_8.shape[1:] != (self.config.horizon, 8):
            raise ValueError(f"Expected target chunk [B, {self.config.horizon}, 8], got {tuple(target_chunk_8.shape)}")
        target_active = target_chunk_8[..., ACTIVE]
        cond = self._build_condition(slow_memory, robot_state, stage_ids)
        if self.net is not None:
            pred = self.net(cond).view(cond.shape[0], self.config.horizon, 7)
            return F.smooth_l1_loss(pred, target_active)
        return self.upstream_head.loss(cond, target_active)

    @staticmethod
    def sample_from_chunk(chunk: torch.Tensor, elapsed_s: float, chunk_dt_s: float) -> torch.Tensor:
        """Sample a_k^base from [B, H, 8] at elapsed_s using smooth linear interpolation."""
        H = chunk.shape[1]
        if H == 1 or elapsed_s <= 0.0:
            return chunk[:, 0]
        pos = max(0.0, float(elapsed_s) / float(chunk_dt_s))
        i0 = min(int(pos), H - 1)
        i1 = min(i0 + 1, H - 1)
        frac = pos - i0 if i1 > i0 else 0.0
        return (1.0 - frac) * chunk[:, i0] + frac * chunk[:, i1]


class FastResidualHead(nn.Module):
    """Lightweight fast residual head pi_f running at 60-200 Hz."""

    def __init__(self, config: DualActionConfig):
        super().__init__()
        self.config = config
        self.stage_embed = nn.Embedding(NUM_TASK_STAGES, config.stage_dim)
        in_dim = config.fast_memory_dim + config.action_dim + config.robot_dim + config.stage_dim
        h = config.fast_hidden_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, h),
            nn.SiLU(),
            nn.Linear(h, h),
            nn.SiLU(),
            nn.Linear(h, 7),
        )
        # Initialize final layer near zero so initial residual starts safely near 0.
        nn.init.zeros_(self.net[-1].bias)
        nn.init.normal_(self.net[-1].weight, std=1e-3)

    def forward(
        self,
        fast_memory: torch.Tensor,
        base_action: torch.Tensor,
        robot_state: torch.Tensor,
        stage_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Return bounded residual eta_k packed into [B, 8] (slot 6 == 0)."""
        g_k = self.stage_embed(stage_ids.to(device=fast_memory.device, dtype=torch.long))
        inp = torch.cat((fast_memory, base_action, robot_state, g_k), dim=-1)
        eta_7 = torch.tanh(self.net(inp)) * self.config.residual_scale
        return pack_actions(eta_7)


class EventHysteresisGate(nn.Module):
    """Bidirectional hysteresis-smoothed event soft gate (Proposal Eq. 4-7).

    s_k = max(gamma_z * ||z(t_k)||_2, psi(h_k))
    alpha_k = beta * alpha_{k-1} + (1 - beta) * sigmoid(kappa * (s_k - s_th))
    """

    def __init__(self, config: DualActionConfig):
        super().__init__()
        self.config = config
        self.psi_head = nn.Sequential(
            nn.Linear(config.fast_memory_dim, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        # Initialize psi bias slightly negative so silent free tracking keeps s_k < s_th
        nn.init.constant_(self.psi_head[-1].bias, -2.0)

    def forward(
        self,
        event_feat: torch.Tensor,
        fast_memory: torch.Tensor,
        prev_alpha: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute (alpha_k, s_k), both of shape [B, 1]."""
        cfg = self.config
        B = fast_memory.shape[0]
        dev = fast_memory.device
        dtype = fast_memory.dtype

        z_norm = torch.linalg.norm(event_feat, dim=-1, keepdim=True) * cfg.event_norm_scale
        psi_val = F.softplus(self.psi_head(fast_memory))
        s_k = torch.maximum(z_norm, psi_val)

        if cfg.gate_mode == "always_off":
            return torch.zeros(B, 1, device=dev, dtype=dtype), s_k
        if cfg.gate_mode == "always_on":
            return torch.ones(B, 1, device=dev, dtype=dtype), s_k

        target = torch.sigmoid(cfg.gate_kappa * (s_k - cfg.gate_threshold))
        alpha_k = cfg.gate_beta * prev_alpha + (1.0 - cfg.gate_beta) * target
        return alpha_k, s_k


class SerialDualActionHead(nn.Module):
    """Complete serial slow-fast action composition (Proposal Eq. 4-7 & 4-8)."""

    def __init__(self, config: DualActionConfig = DualActionConfig()):
        super().__init__()
        self.config = config
        self.slow_head = SlowTaskHead(config)
        self.fast_head = FastResidualHead(config)
        self.gate = EventHysteresisGate(config)
        self.safety = SafetyProjector(config.safety)
        self.register_buffer(
            "subspace_mask",
            torch.tensor(SUBSPACE_PRESETS[config.subspace_preset], dtype=torch.float32),
        )

    def set_subspace_mask(self, mask_8: tuple[float, ...] | torch.Tensor):
        """Dynamically switch stage subspace projection matrix B (e.g., Stage 1 vs Stage 2)."""
        t = torch.as_tensor(mask_8, dtype=self.subspace_mask.dtype, device=self.subspace_mask.device)
        if t.shape != (8,) or float(t[6]) != 0.0:
            raise ValueError("Subspace mask must have shape (8,) with reserved slot 6 == 0.0")
        self.subspace_mask.copy_(t)

    def compose_fast_command(
        self,
        *,
        base_action: torch.Tensor,
        fast_memory: torch.Tensor,
        event_feat: torch.Tensor,
        robot_state: torch.Tensor,
        stage_ids: torch.Tensor,
        prev_alpha: torch.Tensor,
        prev_cmd: torch.Tensor | None = None,
        apply_safety: bool = True,
    ) -> ActionStepOutput:
        """Compute Eq. (4-7) & (4-8): a_k^cmd = Pi_U(a_k^base + alpha_k * B * eta_k)."""
        eta_packed = self.fast_head(fast_memory, base_action, robot_state, stage_ids)
        b_eta = eta_packed * self.subspace_mask
        alpha_k, s_k = self.gate(event_feat, fast_memory, prev_alpha)
        applied = alpha_k * b_eta
        raw_cmd = base_action + applied
        cmd = self.safety(raw_cmd, prev_cmd=prev_cmd) if apply_safety else raw_cmd
        return ActionStepOutput(
            cmd=cmd,
            base_action=base_action,
            residual_raw=b_eta,
            residual_applied=applied,
            alpha=alpha_k,
            activity_score=s_k,
        )

    @staticmethod
    def to_device_proposal(cmd_8: torch.Tensor, time_ns: int, revision: int, normalized: bool = True) -> DeviceProposal:
        """Package a single [8] command into the Franka + ROBOTIS DeviceProposal contract."""
        if cmd_8.shape != (8,) or not torch.isfinite(cmd_8).all() or abs(float(cmd_8[6])) > 1e-7:
            raise ValueError("Expected finite [8] action with reserved slot 6 == 0")
        vals = cmd_8.detach().cpu().tolist()
        vals[6] = 0.0
        return DeviceProposal(time_ns, revision, tuple(vals[:7]), (vals[7],), normalized)
