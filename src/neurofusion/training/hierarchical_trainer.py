"""Staged decoupled training & offline causal replay for HierarchicalNeuroFusionPolicy (Proposal Sec 5.1).

Follows the progressive decoupled training protocol:
  Stage 1 (train_slow_stage): train SlowContactMemory + SlowTaskHead on slow-rate
      visual/tactile frames and base action chunk targets.
  Stage 2 (train_fast_stage): freeze slow branch; train FastContactMemory +
      FastResidualHead + EventHysteresisGate on fast-rate event streams using:
        - Projected residual supervision (a^ref - a^base) during active contact/perturbation
        - Zero-residual regularization during undisturbed free-tracking (||eta_k||^2 -> 0)
        - Bidirectional soft gate supervision (alpha_k -> 0 in tracking, -> 1 in contact/slip)
  Stage 3 (train_joint_finetune): optional low-LR end-to-end joint fine-tuning.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from ..models.hierarchical_memory import TaskStage
from ..models.hierarchical_policy import HierarchicalNeuroFusionPolicy
from ..models.split_actions import ACTIVE


@dataclass(frozen=True)
class AsyncEpisode:
    """Standardized asynchronous multi-rate causal episode for offline training/replay."""

    # Slow stream (length M, e.g. 20 Hz)
    slow_times_ns: list[int]
    rgb_feats: torch.Tensor          # [M, rgb_dim]
    gs_feats: torch.Tensor           # [M, gelsight_dim]
    rgb_valid: torch.Tensor          # [M]
    gs_valid: torch.Tensor           # [M]
    gs_quality: torch.Tensor         # [M]
    slow_robot_states: torch.Tensor  # [M, robot_dim]
    slow_stages: torch.Tensor        # [M] int64 TaskStage
    target_base_chunks: torch.Tensor  # [M, H, 8]

    # Fast stream (length K, e.g. 100-200 Hz)
    fast_times_ns: list[int]
    event_feats: torch.Tensor        # [K, event_dim]
    event_ages_s: torch.Tensor       # [K]
    event_valid: torch.Tensor        # [K]
    fast_robot_states: torch.Tensor  # [K, robot_dim]
    executed_actions: torch.Tensor   # [K, 8]
    fast_stages: torch.Tensor        # [K] int64 TaskStage
    target_ref_actions: torch.Tensor  # [K, 8] full reference action a^ref
    contact_active: torch.Tensor     # [K] float in {0.0, 1.0} (1 during contact/slip, 0 in free tracking)


class StagedHierarchicalTrainer:
    """Progressive decoupled trainer for HierarchicalNeuroFusionPolicy."""

    def __init__(self, policy: HierarchicalNeuroFusionPolicy, device: torch.device | None = None):
        self.policy = policy
        self.device = device or next(policy.parameters()).device

    def train_slow_stage(
        self,
        episodes: list[AsyncEpisode],
        *,
        epochs: int = 20,
        lr: float = 2e-3,
        weight_decay: float = 1e-4,
    ) -> list[float]:
        """Stage 1: train SlowContactMemory + SlowTaskHead."""
        self.policy.freeze_slow_branch(False)
        self.policy.freeze_fast_branch(True)
        params = [p for p in self.policy.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
        losses: list[float] = []

        for _ in range(epochs):
            self.policy.slow_memory.train()
            self.policy.action_head.slow_head.train()
            ep_loss = 0.0
            for ep in episodes:
                opt.zero_grad(set_to_none=True)
                state = self.policy.initial_state(1, time_ns=ep.slow_times_ns[0], device=self.device)
                step_losses = []
                for m, t_ns in enumerate(ep.slow_times_ns):
                    r_x = ep.rgb_feats[m : m + 1].to(self.device)
                    g_x = ep.gs_feats[m : m + 1].to(self.device)
                    r_v = ep.rgb_valid[m : m + 1].to(self.device)
                    g_v = ep.gs_valid[m : m + 1].to(self.device)
                    g_q = ep.gs_quality[m : m + 1].to(self.device)
                    rob = ep.slow_robot_states[m : m + 1].to(self.device)
                    stg = ep.slow_stages[m : m + 1].to(self.device)
                    tgt = ep.target_base_chunks[m : m + 1].to(self.device)

                    state, _ = self.policy.slow_step(
                        state,
                        robot_state=rob,
                        stage_ids=stg,
                        decision_ns=t_ns,
                        rgb_feat=r_x,
                        gs_feat=g_x,
                        rgb_captured_ns=t_ns,
                        rgb_available_ns=t_ns,
                        gs_captured_ns=t_ns,
                        gs_available_ns=t_ns,
                        rgb_valid=r_v,
                        gs_valid=g_v,
                        gs_quality=g_q,
                    )
                    step_losses.append(
                        self.policy.action_head.slow_head.chunk_loss(state.slow_memory, rob, stg, tgt)
                    )
                loss = torch.stack(step_losses).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                ep_loss += float(loss.detach())
            losses.append(ep_loss / max(1, len(episodes)))
        return losses

    def train_fast_stage(
        self,
        episodes: list[AsyncEpisode],
        *,
        epochs: int = 30,
        lr: float = 3e-3,
        weight_decay: float = 1e-4,
        zero_reg_weight: float = 0.25,
        gate_bce_weight: float = 0.30,
    ) -> list[float]:
        """Stage 2: freeze slow branch; train FastContactMemory + FastResidualHead + EventHysteresisGate.

        Performs strictly causal asynchronous interleaved replay of slow frames and fast ticks.
        """
        self.policy.freeze_slow_branch(True)
        self.policy.freeze_fast_branch(False)
        params = [p for p in self.policy.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
        subspace = self.policy.action_head.subspace_mask.to(self.device)
        losses: list[float] = []

        for _ in range(epochs):
            self.policy.fast_memory.train()
            self.policy.action_head.fast_head.train()
            self.policy.action_head.gate.train()
            ep_loss = 0.0
            for ep in episodes:
                opt.zero_grad(set_to_none=True)
                t0 = min(ep.slow_times_ns[0], ep.fast_times_ns[0])
                state = self.policy.initial_state(1, time_ns=t0, device=self.device)
                slow_idx = 0
                M = len(ep.slow_times_ns)
                step_losses = []

                for k, t_ns in enumerate(ep.fast_times_ns):
                    # Commit all slow frames causally available at or before t_ns (frozen no_grad)
                    while slow_idx < M and ep.slow_times_ns[slow_idx] <= t_ns:
                        st_ns = ep.slow_times_ns[slow_idx]
                        with torch.no_grad():
                            state, _ = self.policy.slow_step(
                                state,
                                robot_state=ep.slow_robot_states[slow_idx : slow_idx + 1].to(self.device),
                                stage_ids=ep.slow_stages[slow_idx : slow_idx + 1].to(self.device),
                                decision_ns=st_ns,
                                rgb_feat=ep.rgb_feats[slow_idx : slow_idx + 1].to(self.device),
                                gs_feat=ep.gs_feats[slow_idx : slow_idx + 1].to(self.device),
                                rgb_captured_ns=st_ns,
                                rgb_available_ns=st_ns,
                                gs_captured_ns=st_ns,
                                gs_available_ns=st_ns,
                                rgb_valid=ep.rgb_valid[slow_idx : slow_idx + 1].to(self.device),
                                gs_valid=ep.gs_valid[slow_idx : slow_idx + 1].to(self.device),
                                gs_quality=ep.gs_quality[slow_idx : slow_idx + 1].to(self.device),
                            )
                        slow_idx += 1

                    ev_x = ep.event_feats[k : k + 1].to(self.device)
                    ev_age_ns = int(round(float(ep.event_ages_s[k]) * 1e9))
                    ev_v = ep.event_valid[k : k + 1].to(self.device)
                    rob = ep.fast_robot_states[k : k + 1].to(self.device)
                    ex_a = ep.executed_actions[k : k + 1].to(self.device)
                    stg = ep.fast_stages[k : k + 1].to(self.device)
                    ref_a = ep.target_ref_actions[k : k + 1].to(self.device)
                    contact = ep.contact_active[k : k + 1].to(self.device).reshape(1, 1)

                    out, state, _ = self.policy.fast_step(
                        state,
                        event_feat=ev_x,
                        robot_state=rob,
                        executed_action=ex_a,
                        stage_ids=stg,
                        decision_ns=t_ns,
                        event_captured_ns=t_ns - ev_age_ns,
                        event_available_ns=t_ns,
                        event_valid=ev_v,
                        apply_safety=False,  # Train against smooth unconstrained residual target
                    )
                    # Projected residual supervision: (a^ref - a^base) projected into subspace B
                    target_res = (ref_a - out.base_action.detach()) * subspace
                    res_loss = F.smooth_l1_loss(out.residual_applied[..., ACTIVE], target_res[..., ACTIVE])
                    # Zero-residual regularization when undisturbed / non-contact
                    undisturbed = 1.0 - contact
                    zero_reg = (undisturbed * out.residual_raw[..., ACTIVE].square()).mean()
                    # Gate switching supervision (only active in event_hysteresis mode)
                    if self.policy.config.action.gate_mode == "event_hysteresis":
                        alpha_clamped = out.alpha.clamp(1e-5, 1.0 - 1e-5)
                        gate_loss = F.binary_cross_entropy(alpha_clamped, contact)
                    else:
                        gate_loss = res_loss * 0.0
                    step_losses.append(res_loss + zero_reg_weight * zero_reg + gate_bce_weight * gate_loss)

                loss = torch.stack(step_losses).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                ep_loss += float(loss.detach())
            losses.append(ep_loss / max(1, len(episodes)))
        return losses


def make_synthetic_dynamic_episode(
    *,
    rgb_dim: int = 128,
    gelsight_dim: int = 128,
    event_dim: int = 80,
    robot_dim: int = 16,
    horizon: int = 16,
    slow_hz: int = 20,
    fast_hz: int = 100,
    duration_s: float = 1.2,
    seed: int = 0,
) -> AsyncEpisode:
    """Create a clearly tagged synthetic multi-rate episode for software verification.

    Timeline:
      0.00 - 0.35 s : Free tracking (no contact, zero events, alpha -> 0)
      0.35 - 0.85 s : Contact + slip perturbation (strong events, residual correction active)
      0.85 - 1.20 s : Detachment & visual re-tracking (events stop, alpha -> 0)
    """
    gen = torch.Generator().manual_seed(seed)
    M = int(round(duration_s * slow_hz))
    K = int(round(duration_s * fast_hz))
    slow_dt_ns = int(round(1e9 / slow_hz))
    fast_dt_ns = int(round(1e9 / fast_hz))

    slow_times_ns = [m * slow_dt_ns for m in range(M)]
    fast_times_ns = [k * fast_dt_ns for k in range(K)]

    # Target trajectory driven by a smooth sinusoid encoded into RGB features
    t_slow = torch.linspace(0.0, duration_s, M)
    target_xy = torch.stack((0.3 * torch.sin(4.0 * t_slow), 0.25 * torch.cos(3.0 * t_slow)), dim=-1)
    rgb_feats = torch.randn(M, rgb_dim, generator=gen) * 0.05
    rgb_feats[:, :2] = target_xy * 2.0
    gs_feats = torch.randn(M, gelsight_dim, generator=gen) * 0.05
    rgb_valid = torch.ones(M)
    gs_valid = torch.ones(M)
    gs_quality = torch.full((M,), 0.9)
    # Simulate a brief 2-frame visual occlusion at mid-contact
    if M > 12:
        rgb_valid[10:12] = 0.0

    slow_robot = torch.zeros(M, robot_dim)
    slow_stages = torch.zeros(M, dtype=torch.long)
    target_chunks = torch.zeros(M, horizon, 8)
    for m in range(M):
        ts = float(t_slow[m])
        if ts < 0.35:
            slow_stages[m] = TaskStage.TRACKING
        elif ts < 0.85:
            slow_stages[m] = TaskStage.HOLD_STABILIZE
            gs_feats[m, :4] = 1.0
        else:
            slow_stages[m] = TaskStage.RECOVER_RETRACK
        for h in range(horizon):
            th = ts + h * (1.0 / slow_hz)
            target_chunks[m, h, 0] = 0.3 * float(torch.sin(torch.tensor(4.0 * th)))
            target_chunks[m, h, 1] = 0.25 * float(torch.cos(torch.tensor(3.0 * th)))
            target_chunks[m, h, 7] = 0.2 if 0.35 <= th < 0.85 else -0.4

    t_fast = torch.linspace(0.0, duration_s, K)
    event_feats = torch.zeros(K, event_dim)
    event_ages_s = torch.full((K,), 0.005)
    event_valid = torch.ones(K)
    fast_robot = torch.zeros(K, robot_dim)
    executed_actions = torch.zeros(K, 8)
    fast_stages = torch.zeros(K, dtype=torch.long)
    target_ref_actions = torch.zeros(K, 8)
    contact_active = torch.zeros(K)

    for k in range(K):
        tk = float(t_fast[k])
        base_x = 0.3 * float(torch.sin(torch.tensor(4.0 * tk)))
        base_y = 0.25 * float(torch.cos(torch.tensor(3.0 * tk)))
        base_g = 0.2 if 0.35 <= tk < 0.85 else -0.4
        target_ref_actions[k, 0] = base_x
        target_ref_actions[k, 1] = base_y
        target_ref_actions[k, 7] = base_g
        if tk < 0.35:
            fast_stages[k] = TaskStage.TRACKING
        elif tk < 0.85:
            fast_stages[k] = TaskStage.HOLD_STABILIZE
            contact_active[k] = 1.0
            # Strong 80-dim slip event burst -> needs +0.20 gripper tightening residual!
            event_feats[k, :16] = 1.5
            event_feats[k, 64] = 0.65
            target_ref_actions[k, 7] = base_g + 0.20
        else:
            fast_stages[k] = TaskStage.RECOVER_RETRACK
        if k > 0:
            executed_actions[k] = target_ref_actions[k - 1]

    return AsyncEpisode(
        slow_times_ns=slow_times_ns,
        rgb_feats=rgb_feats,
        gs_feats=gs_feats,
        rgb_valid=rgb_valid,
        gs_valid=gs_valid,
        gs_quality=gs_quality,
        slow_robot_states=slow_robot,
        slow_stages=slow_stages,
        target_base_chunks=target_chunks,
        fast_times_ns=fast_times_ns,
        event_feats=event_feats,
        event_ages_s=event_ages_s,
        event_valid=event_valid,
        fast_robot_states=fast_robot,
        executed_actions=executed_actions,
        fast_stages=fast_stages,
        target_ref_actions=target_ref_actions,
        contact_active=contact_active,
    )
