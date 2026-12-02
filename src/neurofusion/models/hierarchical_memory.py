"""Asynchronous slow-fast hierarchical contact memory (Proposal v3, Section 4.3).

Slow layer (10-30 Hz, frame-triggered):
    Age-penalized, causally masked multi-head historical attention over
    [RGB, GelSight, fast-layer summary, history slots], conditioned on task phase.
    Publishes a low-dimensional shared contact reference r_t and base confidence w_0.

Fast layer (60-200 Hz, fixed control tick):
    Continuous-time exponential-decay GRU operating on 64-d Speck2f/SNN multi-scale
    event features, encoded event age, robot state, executed action delta, task phase,
    age-decayed slow reference w_k * r_t, and sensor validity flags. Never consumes
    high-dimensional visual images directly.
"""
from dataclasses import dataclass
from enum import IntEnum
import math
import torch
from torch import nn
import torch.nn.functional as F


class TaskPhase(IntEnum):
    FREE_TRACKING = 0
    CONTACT_HOLD = 1
    ACTIVE_RELEASE = 2
    PERTURBATION_RECOVERY = 3
    DETACH_RETRACK = 4


@dataclass(frozen=True)
class HierarchicalMemoryConfig:
    slow_slots: int = 4
    slow_dim: int = 64
    slow_heads: int = 4
    fast_dim: int = 64
    context_dim: int = 128
    frame_dim: int = 128
    event_dim: int = 64
    robot_dim: int = 16
    executed_dim: int = 8
    reference_dim: int = 16
    num_phases: int = 5
    phase_dim: int = 16
    event_age_dim: int = 8
    tau_norm_s: float = 0.1
    slow_ref_tau_s: float = 0.2
    max_obs_age_s: float = 1.0
    # Modular & ablation switches (Proposal Table 5.1)
    use_rgb: bool = True
    use_gelsight: bool = True
    use_event_tactile: bool = True
    use_fast_memory: bool = True
    use_obs_age: bool = True
    use_executed_action: bool = True
    use_slow_reference: bool = True
    slow_fusion_mode: str = 'attention'  # 'attention' | 'concat'

    def __post_init__(self):
        ints = (
            'slow_slots', 'slow_dim', 'slow_heads', 'fast_dim', 'context_dim',
            'frame_dim', 'event_dim', 'robot_dim', 'executed_dim', 'reference_dim',
            'num_phases', 'phase_dim', 'event_age_dim',
        )
        for name in ints:
            val = getattr(self, name)
            if type(val) is not int or val <= 0:
                raise ValueError(f'{name} must be a positive integer')
        if self.slow_dim % self.slow_heads != 0:
            raise ValueError('slow_dim must be divisible by slow_heads')
        if self.tau_norm_s <= 0 or self.slow_ref_tau_s <= 0 or self.max_obs_age_s <= 0:
            raise ValueError('Time constants and max_obs_age_s must be positive')
        if self.slow_fusion_mode not in ('attention', 'concat'):
            raise ValueError(f'Unknown slow_fusion_mode: {self.slow_fusion_mode}')

    @property
    def slow_flat_dim(self) -> int:
        return self.slow_slots * self.slow_dim


class SlowContactMemory(nn.Module):
    """Eq. (4-3) and (4-4): age-penalized masked historical attention memory."""

    def __init__(self, config: HierarchicalMemoryConfig = HierarchicalMemoryConfig()):
        super().__init__()
        self.config = config
        d = config.slow_dim
        self.head_dim = d // config.slow_heads

        self.rgb_proj = nn.Linear(config.context_dim, d)
        self.frame_proj = nn.Linear(config.frame_dim, d)
        self.fast_summary_proj = nn.Linear(config.fast_dim, d)
        self.phase_proj = nn.Linear(config.phase_dim, d)

        self.slot_pos = nn.Parameter(torch.randn(1, config.slow_slots, d) * 0.02)
        # Modality embeddings for [RGB, GelSight, fast_summary, history_slot]
        self.modality_emb = nn.Parameter(torch.randn(1, 4, d) * 0.02)
        # Learnable per-modality age decay raw parameters (RGB, GelSight, fast_summary)
        self.age_decay_raw = nn.Parameter(torch.zeros(3))

        self.w_q = nn.Linear(d, d)
        self.w_k = nn.Linear(d, d)
        self.w_v = nn.Linear(d, d)
        self.w_o = nn.Linear(d, d)

        # Residual write-back gate conditioned on task phase and evidence quality
        self.write_gate = nn.Sequential(
            nn.Linear(d + config.phase_dim + 3, d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        self.norm1 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, d * 2), nn.GELU(), nn.Linear(d * 2, d))
        self.norm2 = nn.LayerNorm(d)

        # Latest-feature concatenation baseline for Table 5.1 ablation ('concat')
        self.concat_mlp = nn.Sequential(
            nn.Linear(d * 3 + config.phase_dim, config.slow_flat_dim),
            nn.SiLU(),
            nn.Linear(config.slow_flat_dim, config.slow_flat_dim),
        )

        # Low-dim shared contact reference r_t and base confidence w_0
        self.ref_head = nn.Linear(config.slow_flat_dim, config.reference_dim)
        self.conf_head = nn.Linear(config.slow_flat_dim, 1)

    def forward(
        self,
        slow_memory: torch.Tensor,
        rgb_feat: torch.Tensor,
        frame_feat: torch.Tensor,
        fast_summary: torch.Tensor,
        phase_emb: torch.Tensor,
        obs_ages_s: torch.Tensor,
        obs_valid: torch.Tensor,
        obs_quality: torch.Tensor,
    ):
        """Update M-slot slow memory.

        Args:
            slow_memory: (B, M, d_s)
            rgb_feat: (B, context_dim)
            frame_feat: (B, frame_dim)
            fast_summary: (B, fast_dim)
            phase_emb: (B, phase_dim)
            obs_ages_s: (B, 3) nonnegative ages in seconds for [RGB, GelSight, fast_summary]
            obs_valid: (B, 3) bool mask of valid, non-expired observations
            obs_quality: (B, 3) quality/reliability scores in [0, 1]
        Returns:
            new_slow_memory: (B, M, d_s)
            slow_ref: (B, reference_dim)
            base_conf: (B, 1) in (0, 1)
            attn_weights: (B, heads, M, 3 + M)
        """
        cfg = self.config
        B, M, d = slow_memory.shape
        H, dh = cfg.slow_heads, self.head_dim

        # Project evidence tokens: [RGB, GelSight, fast_summary, history_slots...]
        tok_rgb = self.rgb_proj(rgb_feat).unsqueeze(1) + self.modality_emb[:, 0:1]
        tok_frame = self.frame_proj(frame_feat).unsqueeze(1) + self.modality_emb[:, 1:2]
        tok_fast = self.fast_summary_proj(fast_summary).unsqueeze(1) + self.modality_emb[:, 2:3]

        # Causal & missing/expired mask: invalid or expired evidence gets masked out
        not_expired = obs_ages_s <= cfg.max_obs_age_s
        effective_valid = obs_valid.bool() & not_expired                # (B, 3)

        if cfg.slow_fusion_mode == 'concat':
            # Baseline: concatenate latest valid projected features + phase without historical attention
            v = effective_valid.to(tok_rgb.dtype)
            cat_in = torch.cat([
                tok_rgb.squeeze(1) * v[:, 0:1],
                tok_frame.squeeze(1) * v[:, 1:2],
                tok_fast.squeeze(1) * v[:, 2:3],
                phase_emb,
            ], dim=-1)
            updated = self.concat_mlp(cat_in).view(B, M, d)
            attn = torch.zeros(B, H, M, 3 + M, device=updated.device, dtype=updated.dtype)
            flat = updated.flatten(1)
            return updated, self.ref_head(flat), torch.sigmoid(self.conf_head(flat)), attn

        tok_hist = slow_memory + self.slot_pos + self.modality_emb[:, 3:4]
        evidence = torch.cat([tok_rgb, tok_frame, tok_fast, tok_hist], dim=1)  # (B, 3+M, d)

        # Query from previous slow memory + slot position + phase condition
        phase_q = self.phase_proj(phase_emb).unsqueeze(1).expand(B, M, d)
        query_in = slow_memory + self.slot_pos + phase_q

        Q = self.w_q(query_in).view(B, M, H, dh).transpose(1, 2)        # (B, H, M, dh)
        K = self.w_k(evidence).view(B, 3 + M, H, dh).transpose(1, 2)    # (B, H, 3+M, dh)
        V = self.w_v(evidence).view(B, 3 + M, H, dh).transpose(1, 2)    # (B, H, 3+M, dh)

        logits = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(dh)   # (B, H, M, 3+M)

        # Age penalty for the 3 sensor evidence tokens (history slots have 0 age penalty)
        if cfg.use_obs_age:
            alpha = F.softplus(self.age_decay_raw)                      # (3,)
            norm_ages = obs_ages_s.clamp_min(0.0) / cfg.tau_norm_s      # (B, 3)
            age_penalty = norm_ages * alpha.unsqueeze(0)                # (B, 3)
            pad_zero = torch.zeros(B, M, device=logits.device, dtype=logits.dtype)
            full_penalty = torch.cat([age_penalty, pad_zero], dim=1)    # (B, 3+M)
            logits = logits - full_penalty[:, None, None, :]

        hist_valid = torch.ones(B, M, device=logits.device, dtype=torch.bool)
        full_valid = torch.cat([effective_valid, hist_valid], dim=1)    # (B, 3+M)
        logits = logits.masked_fill(~full_valid[:, None, None, :], float('-inf'))

        attn = torch.softmax(logits, dim=-1)                            # (B, H, M, 3+M)
        read = torch.matmul(attn, V).transpose(1, 2).contiguous().view(B, M, d)
        read = self.w_o(read)

        # Gated residual write-back conditioned on task phase and evidence quality
        masked_quality = obs_quality * effective_valid.to(obs_quality.dtype)
        gate_in = torch.cat([
            read,
            phase_emb.unsqueeze(1).expand(B, M, -1),
            masked_quality.unsqueeze(1).expand(B, M, -1),
        ], dim=-1)
        gate = torch.sigmoid(self.write_gate(gate_in))

        updated = self.norm1(slow_memory + gate * read)
        updated = self.norm2(updated + self.ffn(updated))

        flat = updated.flatten(1)
        slow_ref = self.ref_head(flat)
        base_conf = torch.sigmoid(self.conf_head(flat))
        return updated, slow_ref, base_conf, attn


class FastContactMemory(nn.Module):
    """Eq. (4-5) and (4-6): continuous-time exponential decay + GRU fast contact memory."""

    def __init__(self, config: HierarchicalMemoryConfig = HierarchicalMemoryConfig()):
        super().__init__()
        self.config = config
        self.decay_raw = nn.Parameter(torch.zeros(config.fast_dim))
        self.age_encoder = nn.Sequential(
            nn.Linear(1, config.event_age_dim),
            nn.SiLU(),
            nn.Linear(config.event_age_dim, config.event_age_dim),
        )
        # Input: [e_k, event_age_emb, q_k, a_delta, phase_emb, w_k * r_t, valid_flags(3)]
        gru_in_dim = (
            config.event_dim
            + config.event_age_dim
            + config.robot_dim
            + config.executed_dim
            + config.phase_dim
            + config.reference_dim
            + 3
        )
        self.gru = nn.GRUCell(gru_in_dim, config.fast_dim)
        self.contact_conf_head = nn.Linear(config.fast_dim, 1)

    def slow_reference_weight(
        self,
        base_conf: torch.Tensor,
        ref_age_s: torch.Tensor,
        ref_valid: torch.Tensor,
    ) -> torch.Tensor:
        """Eq. (4-6): w_k = I_valid * w_0 * exp(-max(t_k - t_ref, 0) / tau_ref)."""
        cfg = self.config
        if not cfg.use_slow_reference:
            return torch.zeros_like(base_conf)
        clamped_age = ref_age_s.clamp_min(0.0)
        not_expired = (clamped_age <= cfg.max_obs_age_s) & ref_valid.bool()
        decay = torch.exp(-clamped_age / cfg.slow_ref_tau_s) if cfg.use_obs_age else torch.ones_like(clamped_age)
        return not_expired.to(base_conf.dtype) * base_conf * decay

    def forward(
        self,
        fast_memory: torch.Tensor,
        dt_s: torch.Tensor,
        event_feat: torch.Tensor,
        event_age_s: torch.Tensor,
        robot: torch.Tensor,
        executed_delta: torch.Tensor,
        phase_emb: torch.Tensor,
        slow_ref: torch.Tensor,
        slow_ref_conf: torch.Tensor,
        slow_ref_age_s: torch.Tensor,
        valid_flags: torch.Tensor,
    ):
        """Advance fast contact memory by dt_s seconds.

        Args:
            fast_memory: (B, fast_dim)
            dt_s: (B, 1) nonnegative elapsed seconds since last fast update
            event_feat: (B, event_dim) 64-d Speck2f/SNN multi-scale feature e_k
            event_age_s: (B, 1) nonnegative age in seconds of event_feat
            robot: (B, robot_dim)
            executed_delta: (B, executed_dim) confirmed executed action delta
            phase_emb: (B, phase_dim)
            slow_ref: (B, reference_dim)
            slow_ref_conf: (B, 1)
            slow_ref_age_s: (B, 1)
            valid_flags: (B, 3) float flags [event_valid, slow_ref_valid, exec_valid]
        Returns:
            new_fast_memory: (B, fast_dim)
            contact_conf: (B, 1) residual contact confidence in (0, 1)
            ref_weight: (B, 1) applied slow reference weight w_k
        """
        cfg = self.config
        # Eq. (4-5) continuous-time exponential decay prior
        gamma = F.softplus(self.decay_raw).unsqueeze(0)                 # (1, fast_dim)
        prior = torch.exp(-gamma * dt_s.clamp_min(0.0)) * fast_memory

        # Encode event observation age
        if cfg.use_obs_age:
            age_emb = self.age_encoder(torch.log1p(event_age_s.clamp_min(0.0)))
        else:
            age_emb = torch.zeros(fast_memory.shape[0], cfg.event_age_dim,
                                  device=fast_memory.device, dtype=fast_memory.dtype)

        # Executed action ablation
        exec_in = executed_delta if cfg.use_executed_action else torch.zeros_like(executed_delta)

        # Eq. (4-6) slow reference weight & conditioning
        ref_weight = self.slow_reference_weight(slow_ref_conf, slow_ref_age_s, valid_flags[:, 1:2] > 0.5)
        weighted_ref = ref_weight * slow_ref

        gru_in = torch.cat([
            event_feat,
            age_emb,
            robot,
            exec_in,
            phase_emb,
            weighted_ref,
            valid_flags,
        ], dim=-1)
        new_fast = self.gru(gru_in, prior)
        contact_conf = torch.sigmoid(self.contact_conf_head(new_fast))
        return new_fast, contact_conf, ref_weight

    @staticmethod
    def decay_on_detach(fast_memory: torch.Tensor, factor: float = 0.0) -> torch.Tensor:
        """Attenuate or clear fast local contact memory after confirmed contact loss."""
        if not 0.0 <= factor <= 1.0:
            raise ValueError('factor must be in [0, 1]')
        return fast_memory * factor
