"""Complete asynchronous slow-fast embodied NeuroFusion policy (Thesis Chapter 4).

Connects:
  1. Optional raw encoders (RGB backbone, GelSight Sparsh, 80-dim SNNPacketEncoder)
     OR direct pre-encoded feature tensors for fast causal replay & simulation.
  2. SlowContactMemory (10-30 Hz) + FastContactMemory (60-200 Hz).
  3. SerialDualActionHead + EventHysteresisGate + SafetyProjector (Eq. 4-7, 4-8).
  4. Segmented latency profiler (Proposal Sec 5.3: t0, te, tm, tc, tp -> median/P95).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
import tomllib

import numpy as np
import torch
from torch import nn

from .dual_action_head import ActionStepOutput, DualActionConfig, SafetyBounds, SerialDualActionHead
from .hierarchical_memory import (
    FastContactMemory,
    FastMemoryConfig,
    SlowContactMemory,
    SlowMemoryConfig,
    SlowReference,
    TaskStage,
)


@dataclass(frozen=True)
class HierarchicalConfig:
    """Top-level configuration for HierarchicalNeuroFusionPolicy."""

    slow: SlowMemoryConfig = SlowMemoryConfig()
    fast: FastMemoryConfig = FastMemoryConfig()
    action: DualActionConfig = DualActionConfig()
    use_raw_encoders: bool = False
    rgb_encoder: str = "resnet18"
    tactile_encoder: str = "sparsh_dino_small"
    event_checkpoint: str | None = None
    event_bin_us: int = 1000
    event_include_polarity_traces: bool = True
    frozen_encoders: bool = True
    pretrained_encoders: bool = True

    def __post_init__(self):
        if self.slow.num_slots * self.slow.slot_dim != self.action.slow_memory_dim:
            raise ValueError("slow.num_slots * slow.slot_dim must equal action.slow_memory_dim")
        if self.fast.hidden_dim != self.action.fast_memory_dim:
            raise ValueError("fast.hidden_dim must equal action.fast_memory_dim")
        if self.slow.ref_dim != self.fast.ref_dim:
            raise ValueError("slow.ref_dim must equal fast.ref_dim")
        if self.slow.fast_summary_dim != self.fast.hidden_dim:
            raise ValueError("slow.fast_summary_dim must equal fast.hidden_dim")
        if self.fast.robot_dim != self.action.robot_dim:
            raise ValueError("fast.robot_dim must equal action.robot_dim")

    @classmethod
    def load(cls, path: str | Path) -> HierarchicalConfig:
        with Path(path).open("rb") as f:
            raw = tomllib.load(f)
        slow_cfg = SlowMemoryConfig(**raw.get("slow_memory", {}))
        fast_cfg = FastMemoryConfig(**raw.get("fast_memory", {}))
        act_raw = dict(raw.get("dual_action", {}))
        if "safety" in act_raw:
            s = act_raw.pop("safety")
            act_raw["safety"] = SafetyBounds(
                action_min=tuple(s["action_min"]),
                action_max=tuple(s["action_max"]),
                max_delta=tuple(s["max_delta"]),
            )
        act_cfg = DualActionConfig(**act_raw)
        enc_raw = raw.get("encoders", {})
        return cls(
            slow=slow_cfg,
            fast=fast_cfg,
            action=act_cfg,
            use_raw_encoders=bool(enc_raw.get("use_raw_encoders", False)),
            rgb_encoder=str(enc_raw.get("rgb_encoder", "resnet18")),
            tactile_encoder=str(enc_raw.get("tactile_encoder", "sparsh_dino_small")),
            event_checkpoint=enc_raw.get("event_checkpoint"),
            event_bin_us=int(enc_raw.get("event_bin_us", 1000)),
            event_include_polarity_traces=bool(enc_raw.get("event_include_polarity_traces", True)),
            frozen_encoders=bool(enc_raw.get("frozen_encoders", True)),
            pretrained_encoders=bool(enc_raw.get("pretrained_encoders", True)),
        )


@dataclass(frozen=True)
class HierarchicalState:
    """Complete causal state carried across asynchronous slow and fast steps."""

    slow_memory: torch.Tensor       # [B, N_s, d_s]
    slow_ref: SlowReference         # (b_m, q_b, captured_ns, valid)
    base_chunk: torch.Tensor        # [B, H, 8] latest slow base action chunk
    chunk_origin_ns: int            # timestamp when base_chunk was committed
    fast_memory: torch.Tensor       # [B, d_f]
    fast_time_ns: int               # timestamp of last fast step
    prev_alpha: torch.Tensor        # [B, 1] previous hysteresis soft gate alpha_{k-1}
    prev_cmd: torch.Tensor          # [B, 8] previous issued command (for Pi_U rate clamping)
    event_state: object = None      # optional SNNPacketEncoder streaming state
    slow_revision: int = 0
    fast_revision: int = 0

    def detach(self) -> HierarchicalState:
        def _det(val):
            if isinstance(val, torch.Tensor):
                return val.detach()
            if isinstance(val, tuple):
                return tuple(_det(v) for v in val)
            return val

        return replace(
            self,
            slow_memory=self.slow_memory.detach(),
            slow_ref=self.slow_ref.detach(),
            base_chunk=self.base_chunk.detach(),
            fast_memory=self.fast_memory.detach(),
            prev_alpha=self.prev_alpha.detach(),
            prev_cmd=self.prev_cmd.detach(),
            event_state=_det(self.event_state),
        )


class LatencyTracker:
    """Segmented latency tracker per Proposal Sec 5.3 (t0, te, tm, tc, tp)."""

    def __init__(self):
        self.records: list[dict[str, float]] = []

    def record(
        self,
        *,
        t0_ns: int,
        te_ns: int,
        tm_ns: int,
        tc_ns: int,
        tp_ns: int | None = None,
    ):
        row = {
            "feat_ms": (te_ns - t0_ns) * 1e-6,
            "mem_ms": (tm_ns - te_ns) * 1e-6,
            "cmd_ms": (tc_ns - tm_ns) * 1e-6,
            "policy_total_ms": (tc_ns - t0_ns) * 1e-6,
        }
        if tp_ns is not None:
            row["physical_total_ms"] = (tp_ns - t0_ns) * 1e-6
        self.records.append(row)

    def summary(self) -> dict[str, dict[str, float]]:
        if not self.records:
            return {}
        keys = self.records[0].keys()
        out = {}
        for k in keys:
            vals = np.array([r[k] for r in self.records if k in r], dtype=np.float64)
            out[k] = {
                "median_ms": round(float(np.median(vals)), 4),
                "p95_ms": round(float(np.percentile(vals, 95)), 4),
                "max_ms": round(float(np.max(vals)), 4),
            }
        return out


class HierarchicalNeuroFusionPolicy(nn.Module):
    """Asynchronous slow-fast visual-tactile embodied policy (Thesis Chapter 4)."""

    def __init__(self, config: HierarchicalConfig = HierarchicalConfig()):
        super().__init__()
        self.config = config
        self.slow_memory = SlowContactMemory(config.slow)
        self.fast_memory = FastContactMemory(config.fast)
        self.action_head = SerialDualActionHead(config.action)

        # Optional raw sensor encoders (lazy-built only when use_raw_encoders=True)
        self.rgb_encoder = None
        self.tactile_encoder = None
        self.event_encoder = None
        if config.use_raw_encoders:
            from .encoders import ImageBackbone
            from .snn_adapter import SNNPacketEncoder

            enc_kw = dict(pretrained=config.pretrained_encoders, frozen=config.frozen_encoders)
            self.rgb_encoder = ImageBackbone(config.rgb_encoder, config.slow.rgb_dim, **enc_kw)
            self.tactile_encoder = ImageBackbone(config.tactile_encoder, config.slow.gelsight_dim, **enc_kw)
            self.event_encoder = SNNPacketEncoder(
                checkpoint=config.event_checkpoint,
                bin_us=config.event_bin_us,
                frozen=config.frozen_encoders,
                load_checkpoint=config.event_checkpoint is not None,
                include_polarity_traces=config.event_include_polarity_traces,
            )
            if self.event_encoder.output_dim != config.fast.event_dim:
                raise ValueError(
                    f"SNNPacketEncoder outputs {self.event_encoder.output_dim} dims, "
                    f"but fast.event_dim={config.fast.event_dim}"
                )

    def initial_state(self, batch_size: int, time_ns: int = 0, device: torch.device | None = None) -> HierarchicalState:
        dev = device or next(self.parameters()).device
        return HierarchicalState(
            slow_memory=self.slow_memory.initial_memory(batch_size, dev),
            slow_ref=self.slow_memory.initial_reference(batch_size, time_ns=time_ns, device=dev),
            base_chunk=torch.zeros(batch_size, self.config.action.horizon, 8, device=dev),
            chunk_origin_ns=int(time_ns),
            fast_memory=self.fast_memory.initial_memory(batch_size, dev),
            fast_time_ns=int(time_ns),
            prev_alpha=torch.zeros(batch_size, 1, device=dev),
            prev_cmd=torch.zeros(batch_size, 8, device=dev),
            event_state=None,
            slow_revision=0,
            fast_revision=0,
        )

    def encode_raw_events(
        self,
        packets: list,
        start_us: int,
        end_us: int,
        state: HierarchicalState,
    ) -> tuple[torch.Tensor, object]:
        """Encode raw [x, y, timestamp_us, polarity] packets via 80-dim SNNPacketEncoder."""
        if self.event_encoder is None:
            raise RuntimeError("Raw event encoder not initialized; set use_raw_encoders=True")
        return self.event_encoder(packets, start_us, end_us, state.event_state)

    def slow_step(
        self,
        state: HierarchicalState,
        *,
        robot_state: torch.Tensor,
        stage_ids: torch.Tensor,
        decision_ns: int,
        rgb_feat: torch.Tensor | None = None,
        gs_feat: torch.Tensor | None = None,
        rgb_captured_ns: int | None = None,
        rgb_available_ns: int | None = None,
        gs_captured_ns: int | None = None,
        gs_available_ns: int | None = None,
        rgb_valid: torch.Tensor | None = None,
        gs_valid: torch.Tensor | None = None,
        gs_quality: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[HierarchicalState, torch.Tensor]:
        """Execute one slow-rate update (10-30 Hz): update M_m, publish b_m, generate base chunk.

        Strictly enforces causal constraint r_{i,j} <= decision_ns (Eq. 4-1).
        """
        if rgb_available_ns is not None and rgb_available_ns > decision_ns:
            raise ValueError(f"Causal violation: rgb_available_ns={rgb_available_ns} > decision_ns={decision_ns}")
        if gs_available_ns is not None and gs_available_ns > decision_ns:
            raise ValueError(f"Causal violation: gs_available_ns={gs_available_ns} > decision_ns={decision_ns}")

        B = state.slow_memory.shape[0]
        dev = state.slow_memory.device

        rgb_age = None
        if rgb_captured_ns is not None:
            rgb_age = torch.full((B, 1), max(0.0, (decision_ns - rgb_captured_ns) * 1e-9), device=dev)
        gs_age = None
        if gs_captured_ns is not None:
            gs_age = torch.full((B, 1), max(0.0, (decision_ns - gs_captured_ns) * 1e-9), device=dev)
        fast_age = torch.full((B, 1), max(0.0, (decision_ns - state.fast_time_ns) * 1e-9), device=dev)

        # Pick the most recent valid slow frame capture timestamp as s_b
        ref_cap = decision_ns
        if gs_captured_ns is not None and rgb_captured_ns is not None:
            ref_cap = max(gs_captured_ns, rgb_captured_ns)
        elif gs_captured_ns is not None:
            ref_cap = gs_captured_ns
        elif rgb_captured_ns is not None:
            ref_cap = rgb_captured_ns

        new_mem, new_ref, attn = self.slow_memory(
            state.slow_memory,
            rgb_feat=rgb_feat,
            gs_feat=gs_feat,
            fast_summary=state.fast_memory.detach(),
            stage_ids=stage_ids,
            decision_ns=decision_ns,
            rgb_age_s=rgb_age,
            gs_age_s=gs_age,
            fast_age_s=fast_age,
            rgb_valid=rgb_valid,
            gs_valid=gs_valid,
            gs_quality=gs_quality,
            ref_captured_ns=ref_cap,
        )
        new_chunk = self.action_head.slow_head.predict_chunk(
            new_mem, robot_state, stage_ids, generator=generator,
        )
        next_state = replace(
            state,
            slow_memory=new_mem,
            slow_ref=new_ref,
            base_chunk=new_chunk,
            chunk_origin_ns=int(decision_ns),
            slow_revision=state.slow_revision + 1,
        )
        return next_state, attn

    def fast_step(
        self,
        state: HierarchicalState,
        *,
        event_feat: torch.Tensor,
        robot_state: torch.Tensor,
        executed_action: torch.Tensor,
        stage_ids: torch.Tensor,
        decision_ns: int,
        event_captured_ns: int | None = None,
        event_available_ns: int | None = None,
        event_valid: torch.Tensor | None = None,
        executed_valid: torch.Tensor | None = None,
        apply_safety: bool = True,
        new_event_state: object = None,
    ) -> tuple[ActionStepOutput, HierarchicalState, torch.Tensor]:
        """Execute one fast-rate step (60-200 Hz): update h_k, compute alpha_k & a_k^cmd.

        Strictly enforces causal constraint r_e <= decision_ns and decision_ns >= fast_time_ns.
        Never runs RGB/GelSight encoders or slow attention!
        """
        if event_available_ns is not None and event_available_ns > decision_ns:
            raise ValueError(f"Causal violation: event_available_ns={event_available_ns} > decision_ns={decision_ns}")
        if decision_ns < state.fast_time_ns:
            raise ValueError(f"Time went backwards: decision_ns={decision_ns} < fast_time_ns={state.fast_time_ns}")

        B = state.fast_memory.shape[0]
        dev = state.fast_memory.device
        dt_s = (decision_ns - state.fast_time_ns) * 1e-9
        ev_age_s = 0.0 if event_captured_ns is None else max(0.0, (decision_ns - event_captured_ns) * 1e-9)
        event_age = torch.full((B, 1), ev_age_s, device=dev)

        # Eq. (4-5) & (4-6): Fast time-aware GRU update
        h_k, rho_k = self.fast_memory(
            state.fast_memory,
            event_feat=event_feat,
            event_age_s=event_age,
            robot_state=robot_state,
            executed_action=executed_action,
            stage_ids=stage_ids,
            slow_ref=state.slow_ref,
            dt_s=dt_s,
            decision_ns=decision_ns,
            event_valid=event_valid,
            executed_valid=executed_valid,
        )

        # Sample current step base action from latest slow chunk
        elapsed_chunk_s = max(0.0, (decision_ns - state.chunk_origin_ns) * 1e-9)
        base_action = self.action_head.slow_head.sample_from_chunk(
            state.base_chunk, elapsed_chunk_s, self.config.action.chunk_dt_s,
        )

        # Eq. (4-7) & (4-8): Event-gated residual composition + safety projection Pi_U
        prev_cmd = state.prev_cmd if state.fast_revision > 0 else None
        out = self.action_head.compose_fast_command(
            base_action=base_action,
            fast_memory=h_k,
            event_feat=event_feat,
            robot_state=robot_state,
            stage_ids=stage_ids,
            prev_alpha=state.prev_alpha,
            prev_cmd=prev_cmd,
            apply_safety=apply_safety,
        )

        next_state = replace(
            state,
            fast_memory=h_k,
            fast_time_ns=int(decision_ns),
            prev_alpha=out.alpha,
            prev_cmd=out.cmd,
            event_state=state.event_state if new_event_state is None else new_event_state,
            fast_revision=state.fast_revision + 1,
        )
        return out, next_state, rho_k

    def on_contact_release(self, state: HierarchicalState, retain: float = 0.1) -> HierarchicalState:
        """Decay local fast contact state upon confirmed object detachment (Proposal Sec 4.3)."""
        return replace(
            state,
            fast_memory=self.fast_memory.decay_on_contact_release(state.fast_memory, retain=retain),
        )

    def freeze_slow_branch(self, frozen: bool = True):
        """Freeze/unfreeze slow memory and slow task head for Stage 2 residual training (Sec 5.1)."""
        for module in (self.slow_memory, self.action_head.slow_head):
            module.requires_grad_(not frozen)
            if frozen:
                module.eval()

    def freeze_fast_branch(self, frozen: bool = True):
        """Freeze/unfreeze fast memory, fast residual head, and event gate."""
        for module in (self.fast_memory, self.action_head.fast_head, self.action_head.gate):
            module.requires_grad_(not frozen)
            if frozen:
                module.eval()
