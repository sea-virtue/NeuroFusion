"""Asynchronous slow-fast hierarchical contact memory (Thesis Eq. 4-1, 4-3 to 4-6).

Implements:
- CausalObservation: enforces r_{i,j} <= t and computes observation age Delta_{i,j}.
- SlowContactMemory (10-30 Hz): N_s x d_s slot memory updated via age-penalized
  causal historical multi-head attention (Eq. 4-3) and task/quality-gated residual
  writeback (Eq. 4-4), publishing a calibrated low-dim cross-finger contact
  reference (b_m, q_b, s_b) for the fast layer.
- FastContactMemory (60-200 Hz): continuous-time exponential state decay +
  time-aware GRU (Eq. 4-5) conditioned on 80-dim on-chip event features z(t_k),
  event age encoding phi(Delta_e), proprioception p_k, executed action a_{k-1}^exec,
  task stage g_k, and age-decayed slow reference rho_k * b_m (Eq. 4-6).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
import math

import torch
from torch import nn
from torch.nn import functional as F


class TaskStage(IntEnum):
    """Bidirectional manipulation task stages (Proposal Section 1.2 & 4.3)."""

    TRACKING = 0          # Free-space visual tracking (non-contact)
    APPROACH_CONTACT = 1  # Pre-grasp descent / contact establishment
    HOLD_STABILIZE = 2    # Contact maintenance & anti-slip stabilization
    ACTIVE_RELEASE = 3    # Planned in-hand release / controlled sliding
    SURFACE_WIPE = 4      # Continuous compliant soft-surface scraping/wiping
    RECOVER_RETRACK = 5   # Post-detachment handback to visual re-tracking


NUM_TASK_STAGES = len(TaskStage)


@dataclass(frozen=True)
class CausalObservation:
    """One causal sensor observation (Proposal Eq. 4-1)."""

    modality: str               # "rgb" | "gelsight" | "gelneuro"
    features: torch.Tensor      # [B, D]
    captured_ns: int            # s_{i,j}: aligned capture timestamp (ns)
    available_ns: int           # r_{i,j}: host-readable commit timestamp (ns)
    valid: torch.Tensor         # [B] bool or float in {0, 1}
    quality: torch.Tensor | None = None  # optional [B] reliability in [0, 1]

    def check_causal(self, decision_ns: int) -> float:
        """Enforce r_{i,j} <= t and return observation age Delta_{i,j} in seconds."""
        if self.available_ns > decision_ns:
            raise ValueError(
                f"Causal violation for {self.modality}: available_ns={self.available_ns} > decision_ns={decision_ns}"
            )
        return max(0.0, (decision_ns - self.captured_ns) * 1e-9)


@dataclass(frozen=True)
class SlowReference:
    """Calibrated cross-finger shared contact reference published by the slow layer."""

    b_m: torch.Tensor           # [B, ref_dim] low-dim shared contact reference
    q_b: torch.Tensor           # [B, 1] base confidence in (0, 1)
    captured_ns: int            # s_b: timestamp of the underlying slow frame (ns)
    valid: torch.Tensor         # [B, 1] indicator I_valid in {0, 1}

    def detach(self) -> SlowReference:
        return SlowReference(
            b_m=self.b_m.detach(),
            q_b=self.q_b.detach(),
            captured_ns=self.captured_ns,
            valid=self.valid.detach(),
        )


@dataclass(frozen=True)
class SlowMemoryConfig:
    """Hyperparameters for SlowContactMemory (default: N_s=4, d_s=64, Eq. 4-3/4-4)."""

    num_slots: int = 4
    slot_dim: int = 64
    num_heads: int = 4
    rgb_dim: int = 128
    gelsight_dim: int = 128
    fast_summary_dim: int = 64
    ref_dim: int = 16
    stage_dim: int = 16
    tau_0_s: float = 0.05       # Time normalization constant tau_0 (50 ms)
    max_age_s: float = 2.0      # Observations older than this are masked out
    use_obs_age: bool = True    # Table 5.1 ablation: disable age penalty when False

    def __post_init__(self):
        if self.num_slots <= 0 or self.slot_dim <= 0 or self.num_heads <= 0:
            raise ValueError("num_slots, slot_dim, num_heads must be positive")
        if self.slot_dim % self.num_heads != 0:
            raise ValueError("slot_dim must be divisible by num_heads")
        if self.tau_0_s <= 0 or self.max_age_s <= 0:
            raise ValueError("tau_0_s and max_age_s must be positive")


@dataclass(frozen=True)
class FastMemoryConfig:
    """Hyperparameters for FastContactMemory (default: d_f=64, Eq. 4-5/4-6)."""

    hidden_dim: int = 64
    event_dim: int = 80         # Upgraded 80-dim GelNeuroUnifiedSNN (or 64-dim legacy)
    age_embed_dim: int = 8
    robot_dim: int = 16
    action_dim: int = 8
    stage_dim: int = 16
    ref_dim: int = 16
    tau_b_s: float = 0.25       # Slow reference staleness decay constant tau_b (250 ms)
    use_obs_age: bool = True    # Table 5.1 ablation: disable event age & decay
    use_executed_action: bool = True  # Table 5.1 ablation: mask executed action feedback
    use_slow_reference: bool = True   # Table 5.1 ablation: zero out slow reference rho_k * b_m

    def __post_init__(self):
        if self.hidden_dim <= 0 or self.event_dim <= 0 or self.tau_b_s <= 0:
            raise ValueError("hidden_dim, event_dim, tau_b_s must be positive")


class AgeEncoder(nn.Module):
    """Smooth continuous encoding phi(Delta) of observation age (seconds)."""

    def __init__(self, out_dim: int = 8, tau_scales_s: tuple[float, ...] = (0.01, 0.05, 0.2, 1.0)):
        super().__init__()
        self.register_buffer("scales", torch.tensor(tau_scales_s, dtype=torch.float32))
        in_dim = len(tau_scales_s) * 2
        self.proj = nn.Sequential(nn.Linear(in_dim, out_dim), nn.SiLU(), nn.Linear(out_dim, out_dim))

    def forward(self, age_s: torch.Tensor) -> torch.Tensor:
        """Encode age_s of shape [B, 1] -> [B, out_dim]."""
        clamped = age_s.clamp_min(0.0)
        log_feat = torch.log1p(clamped / self.scales)
        exp_feat = torch.exp(-clamped / self.scales)
        return self.proj(torch.cat((log_feat, exp_feat), dim=-1))


class SlowContactMemory(nn.Module):
    """Age-penalized historical attention slow memory (Proposal Eq. 4-3 & 4-4).

    Evidence tokens stacked into U_m:
      [0] RGB scene token (modality 0)
      [1] GelSight frame token (modality 1)
      [2] Recent fast-memory summary token (modality 2)
      [3 .. 3+N_s-1] Previous memory slots M_{m-1} (modality 3, always valid)
    """

    def __init__(self, config: SlowMemoryConfig = SlowMemoryConfig()):
        super().__init__()
        self.config = config
        d = config.slot_dim
        self.num_heads = config.num_heads
        self.head_dim = d // config.num_heads

        # Initial learnable memory slots M_0
        self.init_slots = nn.Parameter(torch.randn(1, config.num_slots, d) * 0.02)
        # Modality type embeddings (0: rgb, 1: gelsight, 2: fast_summary, 3: memory_slot)
        self.modality_embed = nn.Parameter(torch.randn(4, d) * 0.02)
        # Per-modality learnable age penalty beta_i (constrained >= 0 via softplus)
        self.beta_raw = nn.Parameter(torch.tensor([0.5, 0.5, 0.2, 0.0], dtype=torch.float32))

        self.stage_embed = nn.Embedding(NUM_TASK_STAGES, config.stage_dim)
        self.stage_to_slot = nn.Linear(config.stage_dim, d)

        self.rgb_proj = nn.Linear(config.rgb_dim, d)
        self.gs_proj = nn.Linear(config.gelsight_dim, d)
        self.fast_proj = nn.Linear(config.fast_summary_dim, d)

        # Eq. (4-3) Q, K, V projections
        self.w_q = nn.Linear(d, d, bias=False)
        self.w_k = nn.Linear(d, d, bias=False)
        self.w_v = nn.Linear(d, d, bias=False)

        # Eq. (4-4) Feed-forward F(.) + gated residual writeback G_m + LayerNorm
        self.ffn = nn.Sequential(nn.Linear(d, d * 2), nn.GELU(), nn.Linear(d * 2, d))
        self.gate_net = nn.Sequential(
            nn.Linear(d + config.stage_dim + 3, d),
            nn.Sigmoid(),
        )
        self.norm = nn.LayerNorm(d)

        # Shared cross-finger contact reference publisher: M_m -> (b_m, q_b)
        self.ref_proj = nn.Sequential(
            nn.Linear(config.num_slots * d, d),
            nn.SiLU(),
            nn.Linear(d, config.ref_dim),
        )
        self.conf_proj = nn.Sequential(
            nn.Linear(config.num_slots * d + 2, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
            nn.Sigmoid(),
        )

    def initial_memory(self, batch_size: int, device: torch.device | None = None) -> torch.Tensor:
        dev = device or self.init_slots.device
        return self.init_slots.to(dev).expand(batch_size, -1, -1).clone()

    def initial_reference(self, batch_size: int, time_ns: int = 0, device: torch.device | None = None) -> SlowReference:
        dev = device or self.init_slots.device
        return SlowReference(
            b_m=torch.zeros(batch_size, self.config.ref_dim, device=dev),
            q_b=torch.zeros(batch_size, 1, device=dev),
            captured_ns=time_ns,
            valid=torch.zeros(batch_size, 1, device=dev),
        )

    def forward(
        self,
        prev_memory: torch.Tensor,
        *,
        rgb_feat: torch.Tensor | None,
        gs_feat: torch.Tensor | None,
        fast_summary: torch.Tensor,
        stage_ids: torch.Tensor,
        decision_ns: int,
        rgb_age_s: torch.Tensor | None = None,
        gs_age_s: torch.Tensor | None = None,
        fast_age_s: torch.Tensor | None = None,
        rgb_valid: torch.Tensor | None = None,
        gs_valid: torch.Tensor | None = None,
        fast_valid: torch.Tensor | None = None,
        gs_quality: torch.Tensor | None = None,
        ref_captured_ns: int | None = None,
    ) -> tuple[torch.Tensor, SlowReference, torch.Tensor]:
        """Execute one slow-layer update (Eq. 4-3 & 4-4).

        Returns:
            memory: [B, N_s, d_s] updated slow memory slots M_m
            slow_ref: SlowReference(b_m, q_b, captured_ns, valid)
            attn_weights: [B, num_heads, N_s, 3 + N_s] attention weights A_m
        """
        cfg = self.config
        B, Ns, d = prev_memory.shape
        dev = prev_memory.device
        dtype = prev_memory.dtype

        def _zeros_feat(dim: int) -> torch.Tensor:
            return torch.zeros(B, dim, device=dev, dtype=dtype)

        def _as_col(val: torch.Tensor | None, default: float) -> torch.Tensor:
            if val is None:
                return torch.full((B, 1), default, device=dev, dtype=dtype)
            t = val.to(device=dev, dtype=dtype)
            return t.reshape(B, 1)

        rgb_x = _zeros_feat(cfg.rgb_dim) if rgb_feat is None else rgb_feat
        gs_x = _zeros_feat(cfg.gelsight_dim) if gs_feat is None else gs_feat

        v_rgb = _as_col(rgb_valid, 0.0 if rgb_feat is None else 1.0)
        v_gs = _as_col(gs_valid, 0.0 if gs_feat is None else 1.0)
        v_fast = _as_col(fast_valid, 1.0)
        q_gs = _as_col(gs_quality, 1.0) * v_gs

        a_rgb = _as_col(rgb_age_s, 0.0).clamp_min(0.0)
        a_gs = _as_col(gs_age_s, 0.0).clamp_min(0.0)
        a_fast = _as_col(fast_age_s, 0.0).clamp_min(0.0)

        # Mask out observations exceeding max_age_s
        v_rgb = v_rgb * (a_rgb <= cfg.max_age_s).to(dtype)
        v_gs = v_gs * (a_gs <= cfg.max_age_s).to(dtype)

        # Project multi-source tokens & stack evidence matrix U_m: [B, 3 + N_s, d_s]
        tok_rgb = self.rgb_proj(rgb_x) + self.modality_embed[0]
        tok_gs = self.gs_proj(gs_x) + self.modality_embed[1]
        tok_fast = self.fast_proj(fast_summary) + self.modality_embed[2]
        tok_mem = prev_memory + self.modality_embed[3]

        u_m = torch.cat((tok_rgb.unsqueeze(1), tok_gs.unsqueeze(1), tok_fast.unsqueeze(1), tok_mem), dim=1)

        # Task stage condition g_m broadcast to all slots
        g_vec = self.stage_embed(stage_ids.to(device=dev, dtype=torch.long))  # [B, stage_dim]
        g_slot = self.stage_to_slot(g_vec).unsqueeze(1).expand(-1, Ns, -1)    # [B, N_s, d_s]

        # Multi-head Q, K, V
        q_in = prev_memory + g_slot
        Q = self.w_q(q_in).view(B, Ns, self.num_heads, self.head_dim).transpose(1, 2)       # [B, H, N_s, dh]
        K = self.w_k(u_m).view(B, 3 + Ns, self.num_heads, self.head_dim).transpose(1, 2)    # [B, H, E, dh]
        V = self.w_v(u_m).view(B, 3 + Ns, self.num_heads, self.head_dim).transpose(1, 2)    # [B, H, E, dh]

        logits = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)            # [B, H, N_s, E]

        # Observation age penalty: -softplus(beta_i) * log(1 + Delta_j / tau_0)  (Eq. 4-3)
        if cfg.use_obs_age:
            ages = torch.cat((a_rgb, a_gs, a_fast, torch.zeros(B, Ns, device=dev, dtype=dtype)), dim=1)  # [B, E]
            betas = F.softplus(self.beta_raw)
            mod_betas = torch.cat((betas[:3], betas[3].expand(Ns)), dim=0).view(1, 1, 1, 3 + Ns)
            age_penalty = mod_betas * torch.log1p(ages / cfg.tau_0_s).view(B, 1, 1, 3 + Ns)
            logits = logits - age_penalty

        # Causal & missing-sensor mask B_{m,j}: valid -> 0, invalid -> -inf (memory slots always valid)
        valid_ev = torch.cat((v_rgb, v_gs, v_fast, torch.ones(B, Ns, device=dev, dtype=dtype)), dim=1)  # [B, E]
        mask_bias = torch.where(valid_ev > 0.5, torch.zeros_like(valid_ev), torch.full_like(valid_ev, -1e9))
        logits = logits + mask_bias.view(B, 1, 1, 3 + Ns)

        attn = torch.softmax(logits, dim=-1)  # [B, H, N_s, E]
        ctx = torch.matmul(attn, V).transpose(1, 2).contiguous().view(B, Ns, d)  # [B, N_s, d]

        # Eq. (4-4) Gated residual writeback M_m = LN(M_{m-1} + G_m * F(ctx))
        ev_qual = torch.cat((v_rgb, q_gs, v_fast), dim=-1).unsqueeze(1).expand(-1, Ns, -1)  # [B, N_s, 3]
        g_bcast = g_vec.unsqueeze(1).expand(-1, Ns, -1)
        gate = self.gate_net(torch.cat((prev_memory, g_bcast, ev_qual), dim=-1))
        memory = self.norm(prev_memory + gate * self.ffn(ctx))

        # Publish low-dim shared contact reference (b_m, q_b, s_b, valid)
        flat_mem = memory.reshape(B, Ns * d)
        b_m = self.ref_proj(flat_mem)
        raw_conf = self.conf_proj(torch.cat((flat_mem, v_rgb, q_gs), dim=-1))
        # Reference is valid whenever at least RGB or GelSight is valid in this slow step
        ref_valid = ((v_rgb + v_gs) > 0.5).to(dtype)
        # Modulate confidence by sensor availability / GelSight quality
        qual_scale = torch.clamp(0.5 * v_rgb + 0.5 * q_gs + 0.5 * (v_rgb * (1.0 - v_gs)), 0.0, 1.0)
        q_b = raw_conf * qual_scale * ref_valid

        slow_ref = SlowReference(
            b_m=b_m,
            q_b=q_b,
            captured_ns=decision_ns if ref_captured_ns is None else int(ref_captured_ns),
            valid=ref_valid,
        )
        return memory, slow_ref, attn


class FastContactMemory(nn.Module):
    """Time-aware continuous-decay GRU fast memory (Proposal Eq. 4-5 & 4-6).

    Runs at 60-200 Hz strictly on low-dimensional inputs (zero image encoders).
    """

    def __init__(self, config: FastMemoryConfig = FastMemoryConfig()):
        super().__init__()
        self.config = config
        # Positive per-channel decay rate vector lambda (via softplus)
        self.lambda_raw = nn.Parameter(torch.full((config.hidden_dim,), -1.0, dtype=torch.float32))
        self.age_encoder = AgeEncoder(config.age_embed_dim)
        self.stage_embed = nn.Embedding(NUM_TASK_STAGES, config.stage_dim)

        in_dim = (
            config.event_dim
            + config.age_embed_dim
            + config.robot_dim
            + config.action_dim
            + config.stage_dim
            + config.ref_dim
            + 3  # validity flags m_k: [event_valid, slow_ref_valid, executed_valid]
        )
        self.gru = nn.GRUCell(in_dim, config.hidden_dim)

    def initial_memory(self, batch_size: int, device: torch.device | None = None) -> torch.Tensor:
        dev = device or self.lambda_raw.device
        return torch.zeros(batch_size, self.config.hidden_dim, device=dev)

    def compute_slow_ref_weight(self, slow_ref: SlowReference, decision_ns: int) -> torch.Tensor:
        """Compute Eq. (4-6): rho_k = I_valid * q_b * exp(-max(0, t_k - s_b) / tau_b)."""
        if not self.config.use_slow_reference:
            return torch.zeros_like(slow_ref.q_b)
        age_s = max(0.0, (decision_ns - slow_ref.captured_ns) * 1e-9)
        decay = math.exp(-age_s / self.config.tau_b_s)
        return slow_ref.valid * slow_ref.q_b * decay

    def forward(
        self,
        prev_h: torch.Tensor,
        *,
        event_feat: torch.Tensor,
        event_age_s: torch.Tensor,
        robot_state: torch.Tensor,
        executed_action: torch.Tensor,
        stage_ids: torch.Tensor,
        slow_ref: SlowReference,
        dt_s: float,
        decision_ns: int,
        event_valid: torch.Tensor | None = None,
        executed_valid: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Execute one fast-layer update (Eq. 4-5 & 4-6).

        Returns:
            h_k: [B, d_f] updated fast contact memory
            rho_k: [B, 1] effective slow reference trust weight
        """
        cfg = self.config
        B = prev_h.shape[0]
        dev = prev_h.device
        dtype = prev_h.dtype

        if dt_s < 0.0:
            raise ValueError(f"dt_s must be nonnegative, got {dt_s}")

        # Eq. (4-5a) Continuous-time exponential prior decay: h_k^- = exp(-lambda * delta_k) * h_{k-1}
        if cfg.use_obs_age and dt_s > 0.0:
            lam = F.softplus(self.lambda_raw).to(device=dev, dtype=dtype)
            h_prior = torch.exp(-lam * float(dt_s)) * prev_h
        else:
            h_prior = prev_h

        # Eq. (4-6) Slow reference staleness attenuation
        rho_k = self.compute_slow_ref_weight(slow_ref, decision_ns)
        ref_weighted = rho_k * slow_ref.b_m

        # Event age encoding phi(Delta_e)
        e_age = event_age_s.to(device=dev, dtype=dtype).reshape(B, 1).clamp_min(0.0)
        if not cfg.use_obs_age:
            e_age = torch.zeros_like(e_age)
        phi_age = self.age_encoder(e_age)

        # Validity flags m_k
        v_ev = torch.ones(B, 1, device=dev, dtype=dtype) if event_valid is None else event_valid.to(dev, dtype).reshape(B, 1)
        v_ex = torch.ones(B, 1, device=dev, dtype=dtype) if executed_valid is None else executed_valid.to(dev, dtype).reshape(B, 1)
        v_ref = (rho_k > 1e-4).to(dtype)
        m_k = torch.cat((v_ev, v_ref, v_ex), dim=-1)

        # Executed action feedback (masked out in Table 5.1 ablation when use_executed_action=False)
        exec_in = executed_action * v_ex if cfg.use_executed_action else torch.zeros_like(executed_action)
        g_k = self.stage_embed(stage_ids.to(device=dev, dtype=torch.long))

        gru_in = torch.cat(
            (event_feat * v_ev, phi_age, robot_state, exec_in, g_k, ref_weighted, m_k),
            dim=-1,
        )
        h_k = self.gru(gru_in, h_prior)
        return h_k, rho_k

    @staticmethod
    def decay_on_contact_release(h_k: torch.Tensor, retain: float = 0.1) -> torch.Tensor:
        """Smoothly clear stale local contact state upon confirmed detachment."""
        if not 0.0 <= retain <= 1.0:
            raise ValueError("retain must be in [0, 1]")
        return h_k * float(retain)
