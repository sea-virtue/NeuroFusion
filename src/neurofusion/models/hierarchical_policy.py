"""Asynchronous slow-fast hierarchical policy with event-gated residual correction.

Implements Proposal v3 Sections 4.1, 4.2, and 4.4 while strictly reusing existing
hardware-validated encoders (ImageBackbone, SNNPacketEncoder/PacketEncoder) and
the 8-slot Franka + independent ROBOTIS action contract (SplitActionHead).
"""
from dataclasses import dataclass, replace
import torch
from torch import nn
from .candidates import CandidateConfig
from .encoders import ImageBackbone
from .events import PacketEncoder, voxelize
from .snn_adapter import SNNPacketEncoder
from .split_actions import ACTIVE, DeviceProposal, SplitActionHead, pack_actions
from .hierarchical_memory import (
    FastContactMemory,
    HierarchicalMemoryConfig,
    SlowContactMemory,
    TaskPhase,
)


@dataclass(frozen=True)
class GateConfig:
    mode: str = 'event_hysteresis'  # 'event_hysteresis' | 'always_on' | 'always_off'
    residual_stage: str = 'stage1_gripper'  # 'stage1_gripper' | 'stage2_full'
    use_fast_head: bool = True
    beta_contact: float = 1.0
    smooth_lambda: float = 0.35
    slope_kappa: float = 4.0
    threshold_theta: float = 1.0
    max_residual: float = 0.25
    action_clip: float = 1.5
    detach_memory_factor: float = 0.1

    def __post_init__(self):
        if self.mode not in ('event_hysteresis', 'always_on', 'always_off'):
            raise ValueError(f'Unknown gate mode: {self.mode}')
        if self.residual_stage not in ('stage1_gripper', 'stage2_full'):
            raise ValueError(f'Unknown residual_stage: {self.residual_stage}')
        if not 0.0 < self.smooth_lambda <= 1.0:
            raise ValueError('smooth_lambda must be in (0, 1]')
        if self.slope_kappa <= 0 or self.max_residual <= 0 or self.action_clip <= 0:
            raise ValueError('slope_kappa, max_residual, and action_clip must be positive')
        if not 0.0 <= self.detach_memory_factor <= 1.0:
            raise ValueError('detach_memory_factor must be in [0, 1]')


# Ready-to-use ablation presets aligned with Proposal Table 5.1
ABLATION_PRESETS: dict[str, dict[str, dict]] = {
    'full': {
        'memory': {},
        'gate': {},
    },
    'slow_only': {
        'memory': {'use_event_tactile': False, 'use_fast_memory': False},
        'gate': {'use_fast_head': False, 'mode': 'always_off'},
    },
    'no_fast_head': {
        'memory': {},
        'gate': {'use_fast_head': False, 'mode': 'always_off'},
    },
    'no_event': {
        'memory': {'use_event_tactile': False},
        'gate': {},
    },
    'no_gelsight': {
        'memory': {'use_gelsight': False},
        'gate': {},
    },
    'no_obs_age': {
        'memory': {'use_obs_age': False},
        'gate': {},
    },
    'no_executed_action': {
        'memory': {'use_executed_action': False},
        'gate': {},
    },
    'no_slow_ref': {
        'memory': {'use_slow_reference': False},
        'gate': {},
    },
    'static_residual': {
        'memory': {},
        'gate': {'mode': 'always_on'},
    },
    'concat_slow': {
        'memory': {'slow_fusion_mode': 'concat'},
        'gate': {},
    },
}


def apply_ablation_preset(
    memory: HierarchicalMemoryConfig,
    gate: GateConfig,
    preset: str,
) -> tuple[HierarchicalMemoryConfig, GateConfig]:
    if preset not in ABLATION_PRESETS:
        raise ValueError(f'Unknown ablation preset {preset!r}; choose from {sorted(ABLATION_PRESETS)}')
    spec = ABLATION_PRESETS[preset]
    return replace(memory, **spec['memory']), replace(gate, **spec['gate'])


@dataclass(frozen=True)
class HierarchicalObservation:
    """Causally timestamped observation supporting both raw packets and 64-d chip readout."""
    kind: str
    available_ns: int
    value: object = None
    captured_ns: int | None = None
    start_us: int | None = None
    end_us: int | None = None
    valid: bool = True
    quality: float = 1.0
    capture_time_basis: str = 'host_mapped_device'


@dataclass(frozen=True)
class HierarchicalState:
    slow_memory: torch.Tensor
    slow_ref: torch.Tensor
    slow_ref_conf: torch.Tensor
    fast_memory: torch.Tensor
    contact_conf: torch.Tensor
    rgb_feat: torch.Tensor
    frame_feat: torch.Tensor
    last_event_feat: torch.Tensor
    slow_action: torch.Tensor
    gate: torch.Tensor
    robot: torch.Tensor
    executed: torch.Tensor
    prev_executed: torch.Tensor
    phase: torch.Tensor
    time_ns: int
    fast_time_ns: int
    revision: int = 0
    slow_revision: int = 0
    fast_revision: int = 0
    rgb_ns: int | None = None
    rgb_valid: bool = False
    rgb_quality: float = 0.0
    frame_ns: int | None = None
    frame_valid: bool = False
    frame_quality: float = 0.0
    slow_ref_ns: int | None = None
    slow_ref_valid: bool = False
    event_ns: int | None = None
    event_valid: bool = False
    exec_valid: bool = False
    event_state: object = None
    event_end_us: int | None = None

    def detach(self):
        def _detach(value):
            if isinstance(value, torch.Tensor):
                return value.detach()
            if isinstance(value, tuple):
                return tuple(_detach(item) for item in value)
            return value

        tensor_fields = (
            'slow_memory', 'slow_ref', 'slow_ref_conf', 'fast_memory', 'contact_conf',
            'rgb_feat', 'frame_feat', 'last_event_feat', 'slow_action', 'gate',
            'robot', 'executed', 'prev_executed', 'phase', 'event_state',
        )
        return replace(self, **{k: _detach(getattr(self, k)) for k in tensor_fields})


@dataclass(frozen=True)
class ControlStepOutput:
    state: HierarchicalState
    slow_condition: torch.Tensor
    slow_action: torch.Tensor      # (B, 8) packed baseline action
    residual_action: torch.Tensor  # (B, 8) packed gated & masked residual
    composed_action: torch.Tensor  # (B, 8) packed clipped final action
    gate: torch.Tensor             # (B, 1) soft gate g_k in [0, 1]


class EventGatedDualActionHead(nn.Module):
    """Eq. (4-7) and (4-8): serial slow task head + event-gated fast residual head."""

    def __init__(
        self,
        candidate: CandidateConfig = CandidateConfig(),
        memory_config: HierarchicalMemoryConfig = HierarchicalMemoryConfig(),
        gate_config: GateConfig = GateConfig(),
    ):
        super().__init__()
        self.candidate = candidate
        self.memory_config = memory_config
        self.gate_config = gate_config

        # Reuse SplitActionHead (supports MLP / ACT / Diffusion U-Net / Diffusion Transformer)
        self.slow_head = SplitActionHead(
            candidate,
            memory_dim=memory_config.slow_flat_dim,
            context_dim=memory_config.phase_dim,
            robot_dim=memory_config.robot_dim,
        )

        # Lightweight fast residual MLP: [h_k, a_slow (7), q_k, phase_emb] -> delta_a (7)
        fast_in_dim = memory_config.fast_dim + 7 + memory_config.robot_dim + memory_config.phase_dim
        self.fast_head = nn.Sequential(
            nn.Linear(fast_in_dim, 128),
            nn.SiLU(),
            nn.Linear(128, 64),
            nn.SiLU(),
            nn.Linear(64, 7),
        )
        # Initialize final residual layer near zero so initial perturbation is minimal
        nn.init.zeros_(self.fast_head[-1].bias)
        nn.init.normal_(self.fast_head[-1].weight, std=0.01)

        # Build phase subspace mask table (num_phases, 7)
        mask = torch.zeros(memory_config.num_phases, 7)
        active_phases = (
            int(TaskPhase.CONTACT_HOLD),
            int(TaskPhase.ACTIVE_RELEASE),
            int(TaskPhase.PERTURBATION_RECOVERY),
        )
        for p in active_phases:
            if p < memory_config.num_phases:
                if gate_config.residual_stage == 'stage1_gripper':
                    mask[p, 6] = 1.0  # 7th active index -> slot 7 (independent ROBOTIS gripper)
                else:
                    mask[p, :] = 1.0  # 6-DoF arm pose + gripper
        self.register_buffer('phase_subspace_mask', mask)

    def slow_condition(self, slow_memory: torch.Tensor, phase_emb: torch.Tensor, robot: torch.Tensor) -> torch.Tensor:
        return torch.cat([slow_memory.flatten(1), phase_emb, robot], dim=-1)

    def compute_gate(
        self,
        prev_gate: torch.Tensor,
        event_feat: torch.Tensor,
        contact_conf: torch.Tensor,
        phase: torch.Tensor,
    ) -> torch.Tensor:
        """Eq. (4-7): hysteresis-smoothed soft gate driven by ||e_k||_2 and contact confidence."""
        cfg = self.gate_config
        if cfg.mode == 'always_off':
            return torch.zeros_like(prev_gate)
        if cfg.mode == 'always_on':
            return torch.ones_like(prev_gate)

        event_norm = torch.linalg.vector_norm(event_feat, ord=2, dim=-1, keepdim=True)
        activity = event_norm + cfg.beta_contact * contact_conf
        # Non-contact tracking / detach phases naturally push target gate toward 0
        non_contact = (phase == int(TaskPhase.FREE_TRACKING)) | (phase == int(TaskPhase.DETACH_RETRACK))
        raw_gate = torch.sigmoid(cfg.slope_kappa * (activity - cfg.threshold_theta))
        raw_gate = torch.where(non_contact.unsqueeze(-1), torch.zeros_like(raw_gate), raw_gate)
        return (1.0 - cfg.smooth_lambda) * prev_gate + cfg.smooth_lambda * raw_gate

    def predict_slow_active(self, slow_cond: torch.Tensor, *, generator=None) -> torch.Tensor:
        """Predict 7 active normalized baseline action components."""
        if self.candidate.action_head == 'mlp':
            return self.slow_head.head(slow_cond)
        if self.training:
            # For ACT / Diffusion during training, slow_head.loss() handles training;
            # provide detached sample as baseline condition for residual head.
            with torch.no_grad():
                was_training = self.slow_head.training
                self.slow_head.eval()
                sampled = self.slow_head.head.sample(slow_cond, generator=generator)
                if was_training:
                    self.slow_head.train()
            return sampled[:, 0] if sampled.ndim == 3 else sampled
        sampled = self.slow_head.head.sample(slow_cond, generator=generator)
        return sampled[:, 0] if sampled.ndim == 3 else sampled

    def predict_residual_active(
        self,
        fast_memory: torch.Tensor,
        slow_active: torch.Tensor,
        robot: torch.Tensor,
        phase_emb: torch.Tensor,
    ) -> torch.Tensor:
        """Predict bounded 7 active residual action components."""
        fast_in = torch.cat([fast_memory, slow_active, robot, phase_emb], dim=-1)
        return self.gate_config.max_residual * torch.tanh(self.fast_head(fast_in))

    def compose(
        self,
        slow_active: torch.Tensor,
        residual_active: torch.Tensor,
        gate: torch.Tensor,
        phase: torch.Tensor,
    ):
        """Eq. (4-8): a_k = Clip(a_slow + g_k * M_phase * delta_a)."""
        subspace = self.phase_subspace_mask[phase]  # (B, 7)
        gated_res = gate * subspace * residual_active
        composed = (slow_active + gated_res).clamp(-self.gate_config.action_clip, self.gate_config.action_clip)
        return pack_actions(slow_active), pack_actions(gated_res), pack_actions(composed)

    def fit_normalizer(self, training_actions: torch.Tensor):
        self.slow_head.fit_normalizer(training_actions)

    def to_physical(self, packed_actions: torch.Tensor) -> torch.Tensor:
        if not bool(self.slow_head.calibrated):
            raise RuntimeError('Physical units require training-set calibration')
        active = packed_actions[..., ACTIVE]
        phys = active * self.slow_head.scale + self.slow_head.center
        return pack_actions(phys)


class HierarchicalNeuroFusionPolicy(nn.Module):
    """Full Proposal v3 policy: frozen/trainable encoders + async slow-fast memory + gated dual head."""

    def __init__(
        self,
        memory: HierarchicalMemoryConfig = HierarchicalMemoryConfig(),
        candidate: CandidateConfig = CandidateConfig(),
        gate: GateConfig = GateConfig(),
        *,
        load_event_checkpoint: bool = True,
    ):
        super().__init__()
        self.memory_config = memory
        self.candidate = candidate
        self.gate_config = gate
        if memory.executed_dim != 8:
            raise ValueError('Current split-action contract requires eight feedback slots')

        kwargs = dict(pretrained=candidate.pretrained, frozen=candidate.frozen_encoders)
        self.rgb = ImageBackbone(candidate.rgb_encoder, memory.context_dim, **kwargs)
        self.tactile = ImageBackbone(candidate.tactile_encoder, memory.frame_dim, **kwargs)
        if candidate.event_encoder == 'snn':
            if memory.event_dim != 64:
                raise ValueError('Trained SNN provides 64 features')
            self.events = SNNPacketEncoder(
                candidate.event_checkpoint,
                bin_us=candidate.event_bin_us,
                frozen=candidate.frozen_event_encoder,
                load_checkpoint=load_event_checkpoint,
            )
        else:
            self.events = PacketEncoder(memory.event_dim)

        self.phase_embedding = nn.Embedding(memory.num_phases, memory.phase_dim)
        self.slow_memory = SlowContactMemory(memory)
        self.fast_memory = FastContactMemory(memory)
        self.actions = EventGatedDualActionHead(candidate, memory, gate)

    def initial_state(self, batch_size: int, time_ns: int = 0, phase: int = int(TaskPhase.FREE_TRACKING)) -> HierarchicalState:
        if batch_size <= 0 or type(time_ns) is not int or time_ns < 0:
            raise ValueError('Positive batch and nonnegative integer time required')
        if not 0 <= phase < self.memory_config.num_phases:
            raise ValueError('Initial phase out of range')
        param = next(self.parameters())
        z = lambda *shape: param.new_zeros(batch_size, *shape)
        cfg = self.memory_config
        return HierarchicalState(
            slow_memory=z(cfg.slow_slots, cfg.slow_dim),
            slow_ref=z(cfg.reference_dim),
            slow_ref_conf=z(1),
            fast_memory=z(cfg.fast_dim),
            contact_conf=z(1),
            rgb_feat=z(cfg.context_dim),
            frame_feat=z(cfg.frame_dim),
            last_event_feat=z(cfg.event_dim),
            slow_action=z(7),
            gate=z(1),
            robot=z(cfg.robot_dim),
            executed=z(8),
            prev_executed=z(8),
            phase=torch.full((batch_size,), phase, dtype=torch.long, device=param.device),
            time_ns=time_ns,
            fast_time_ns=time_ns,
        )

    def _run_slow_update(self, state: HierarchicalState, now_ns: int) -> HierarchicalState:
        B = state.slow_memory.shape[0]
        device, dtype = state.slow_memory.device, state.slow_memory.dtype
        rgb_age = 0.0 if state.rgb_ns is None else max(now_ns - state.rgb_ns, 0) / 1e9
        frame_age = 0.0 if state.frame_ns is None else max(now_ns - state.frame_ns, 0) / 1e9
        fast_age = max(now_ns - state.fast_time_ns, 0) / 1e9

        obs_ages = torch.tensor([[rgb_age, frame_age, fast_age]], device=device, dtype=dtype).expand(B, 3)
        obs_valid = torch.tensor(
            [[
                state.rgb_valid and self.memory_config.use_rgb,
                state.frame_valid and self.memory_config.use_gelsight,
                (state.fast_revision > 0) and self.memory_config.use_fast_memory,
            ]],
            device=device,
            dtype=torch.bool,
        ).expand(B, 3)
        obs_quality = torch.tensor(
            [[
                state.rgb_quality if self.memory_config.use_rgb else 0.0,
                state.frame_quality if self.memory_config.use_gelsight else 0.0,
                1.0 if ((state.fast_revision > 0) and self.memory_config.use_fast_memory) else 0.0,
            ]],
            device=device,
            dtype=dtype,
        ).expand(B, 3)

        phase_emb = self.phase_embedding(state.phase)
        new_slow, slow_ref, base_conf, _ = self.slow_memory(
            state.slow_memory,
            state.rgb_feat,
            state.frame_feat,
            state.fast_memory,
            phase_emb,
            obs_ages,
            obs_valid,
            obs_quality,
        )
        # Reference timestamp is the freshest valid slow sensor capture timestamp
        valid_caps = [ts for ts, ok in ((state.rgb_ns, state.rgb_valid), (state.frame_ns, state.frame_valid)) if ok and ts is not None]
        ref_ns = max(valid_caps) if valid_caps else state.slow_ref_ns
        ref_valid = bool(valid_caps)
        slow_cond = self.actions.slow_condition(new_slow, phase_emb, state.robot)
        slow_active = self.actions.predict_slow_active(slow_cond)

        return replace(
            state,
            slow_memory=new_slow,
            slow_ref=slow_ref,
            slow_ref_conf=base_conf,
            slow_ref_ns=ref_ns,
            slow_ref_valid=ref_valid,
            slow_action=slow_active,
            slow_revision=state.slow_revision + 1,
        )

    def _run_fast_update(self, state: HierarchicalState, now_ns: int) -> HierarchicalState:
        if not self.memory_config.use_fast_memory:
            return replace(
                state,
                fast_memory=torch.zeros_like(state.fast_memory),
                contact_conf=torch.zeros_like(state.contact_conf),
                fast_time_ns=now_ns,
            )
        B = state.fast_memory.shape[0]
        device, dtype = state.fast_memory.device, state.fast_memory.dtype
        dt_s = torch.full((B, 1), max(now_ns - state.fast_time_ns, 0) / 1e9, device=device, dtype=dtype)
        event_age_val = 0.0 if state.event_ns is None else max(now_ns - state.event_ns, 0) / 1e9
        event_age_s = torch.full((B, 1), event_age_val, device=device, dtype=dtype)
        ref_age_val = 0.0 if state.slow_ref_ns is None else max(now_ns - state.slow_ref_ns, 0) / 1e9
        ref_age_s = torch.full((B, 1), ref_age_val, device=device, dtype=dtype)
        event_ok = state.event_valid and self.memory_config.use_event_tactile
        valid_flags = torch.tensor(
            [[float(event_ok), float(state.slow_ref_valid), float(state.exec_valid)]],
            device=device,
            dtype=dtype,
        ).expand(B, 3)

        phase_emb = self.phase_embedding(state.phase)
        exec_delta = state.executed - state.prev_executed
        event_in = state.last_event_feat if self.memory_config.use_event_tactile else torch.zeros_like(state.last_event_feat)
        new_fast, contact_conf, _ = self.fast_memory(
            state.fast_memory,
            dt_s,
            event_in,
            event_age_s,
            state.robot,
            exec_delta,
            phase_emb,
            state.slow_ref,
            state.slow_ref_conf,
            ref_age_s,
            valid_flags,
        )
        return replace(
            state,
            fast_memory=new_fast,
            contact_conf=contact_conf,
            fast_time_ns=now_ns,
            fast_revision=state.fast_revision + 1,
        )

    def step(self, state: HierarchicalState, observation: HierarchicalObservation) -> HierarchicalState:
        if observation.capture_time_basis not in ('host_mapped_device', 'host_receipt_proxy'):
            raise ValueError('Unknown capture time basis')
        now = observation.available_ns
        if type(now) is not int or now < state.time_ns:
            raise ValueError('Replay messages must have nondecreasing integer availability times')
        valid_kinds = ('rgb', 'frame', 'event', 'event_features', 'robot', 'arm_executed', 'gripper_executed', 'phase', 'control')
        if observation.kind not in valid_kinds:
            raise ValueError(f'Unknown observation kind: {observation.kind}')
        if observation.kind in ('rgb', 'frame', 'event', 'event_features') and observation.captured_ns is None:
            raise ValueError('Map and supply source capture/window-close time; do not invent unknown timestamps')
        captured = observation.captured_ns if observation.captured_ns is not None else now
        if type(captured) is not int or not 0 <= captured <= now:
            raise ValueError('Captured time must be mapped to host clock and cannot be in the future')

        B = state.slow_memory.shape[0]
        current = replace(state, time_ns=now, revision=state.revision + 1)
        kind, value = observation.kind, observation.value

        if kind == 'rgb':
            if observation.valid and self.memory_config.use_rgb:
                if value.ndim != 4 or value.shape[0] != B or not torch.isfinite(value).all():
                    raise ValueError('RGB images need a matching batch and finite BCHW tensor')
                rgb_feat = self.rgb(value)
                rgb_ns = captured if state.rgb_ns is None else max(state.rgb_ns, captured)
                current = replace(current, rgb_feat=rgb_feat, rgb_ns=rgb_ns, rgb_valid=True, rgb_quality=float(observation.quality))
            else:
                current = replace(current, rgb_valid=False, rgb_quality=0.0)
            current = self._run_slow_update(current, now)

        elif kind == 'frame':
            if observation.valid and self.memory_config.use_gelsight:
                if value.ndim != 4 or value.shape[0] != B or not torch.isfinite(value).all():
                    raise ValueError('Tactile images need a matching batch and finite BCHW tensor')
                frame_feat = self.tactile(value)
                frame_ns = captured if state.frame_ns is None else max(state.frame_ns, captured)
                current = replace(current, frame_feat=frame_feat, frame_ns=frame_ns, frame_valid=True, frame_quality=float(observation.quality))
            else:
                current = replace(current, frame_valid=False, frame_quality=0.0)
            current = self._run_slow_update(current, now)

        elif kind == 'event':
            if observation.valid and self.memory_config.use_event_tactile:
                if observation.start_us is None or observation.end_us is None:
                    raise ValueError('Event packet needs an explicit device-time window')
                if len(value) != B:
                    raise ValueError('One raw event packet per batch member required')
                if self.candidate.event_encoder == 'snn':
                    if state.event_end_us is not None and observation.start_us != state.event_end_us:
                        raise ValueError('SNN windows must be contiguous, including empty windows; reset per episode')
                    feature, event_state = self.events(value, observation.start_us, observation.end_us, state.event_state)
                    current = replace(current, event_state=event_state, event_end_us=observation.end_us)
                else:
                    feature = self.events(voxelize(value, observation.start_us, observation.end_us, device=state.fast_memory.device))
                event_ns = captured if state.event_ns is None else max(state.event_ns, captured)
                current = replace(current, last_event_feat=feature, event_ns=event_ns, event_valid=True)
            else:
                current = replace(current, last_event_feat=torch.zeros_like(current.last_event_feat), event_valid=False)
            current = self._run_fast_update(current, now)

        elif kind == 'event_features':
            if observation.valid and self.memory_config.use_event_tactile:
                if not isinstance(value, torch.Tensor) or value.shape != (B, self.memory_config.event_dim) or not torch.isfinite(value).all():
                    raise ValueError(f'event_features must be finite tensor of shape ({B}, {self.memory_config.event_dim})')
                event_ns = captured if state.event_ns is None else max(state.event_ns, captured)
                current = replace(current, last_event_feat=value, event_ns=event_ns, event_valid=True)
            else:
                current = replace(current, last_event_feat=torch.zeros_like(current.last_event_feat), event_valid=False)
            current = self._run_fast_update(current, now)

        elif kind == 'robot':
            if value.shape != (B, self.memory_config.robot_dim) or not torch.isfinite(value).all():
                raise ValueError('Robot feedback has wrong shape or nonfinite values')
            current = replace(current, robot=value)

        elif kind == 'arm_executed':
            if value.shape != (B, 7) or not torch.isfinite(value).all():
                raise ValueError('Arm executed feedback must have shape (B, 7) and be finite')
            if (value[:, 6] != 0).any():
                raise ValueError('Arm feedback slot 6 is reserved, not a gripper signal')
            new_exec = torch.cat([value, current.executed[:, 7:]], dim=-1)
            current = replace(current, prev_executed=current.executed, executed=new_exec, exec_valid=True)

        elif kind == 'gripper_executed':
            if value.shape != (B, 1) or not torch.isfinite(value).all():
                raise ValueError('Gripper executed feedback must have shape (B, 1) and be finite')
            new_exec = torch.cat([current.executed[:, :7], value], dim=-1)
            current = replace(current, prev_executed=current.executed, executed=new_exec, exec_valid=True)

        elif kind == 'phase':
            if isinstance(value, int):
                phase_tensor = torch.full((B,), value, dtype=torch.long, device=state.phase.device)
            elif isinstance(value, torch.Tensor) and value.shape == (B,):
                phase_tensor = value.to(device=state.phase.device, dtype=torch.long)
            else:
                raise ValueError('Phase must be an int or LongTensor of shape (B,)')
            if ((phase_tensor < 0) | (phase_tensor >= self.memory_config.num_phases)).any():
                raise ValueError('Phase value out of range')
            # Attenuate fast local contact memory when transitioning into DETACH_RETRACK
            entered_detach = (phase_tensor == int(TaskPhase.DETACH_RETRACK)) & (state.phase != int(TaskPhase.DETACH_RETRACK))
            if entered_detach.any():
                decayed = FastContactMemory.decay_on_detach(current.fast_memory, self.gate_config.detach_memory_factor)
                new_fast = torch.where(entered_detach.unsqueeze(-1), decayed, current.fast_memory)
                current = replace(current, fast_memory=new_fast)
            current = replace(current, phase=phase_tensor)

        elif kind == 'control':
            current = self._run_fast_update(current, now)

        return current

    def evaluate_control(self, state: HierarchicalState, *, generator=None) -> ControlStepOutput:
        """Compute slow baseline, fast residual, hysteresis gate, and composed safe action."""
        phase_emb = self.phase_embedding(state.phase)
        slow_cond = self.actions.slow_condition(state.slow_memory, phase_emb, state.robot)
        slow_active = self.actions.predict_slow_active(slow_cond, generator=generator)
        if self.gate_config.use_fast_head:
            residual_active = self.actions.predict_residual_active(state.fast_memory, slow_active, state.robot, phase_emb)
            gate = self.actions.compute_gate(state.gate, state.last_event_feat, state.contact_conf, state.phase)
        else:
            residual_active = torch.zeros_like(slow_active)
            gate = torch.zeros_like(state.gate)
        slow_8, res_8, composed_8 = self.actions.compose(slow_active, residual_active, gate, state.phase)
        new_state = replace(state, slow_action=slow_active, gate=gate)
        return ControlStepOutput(
            state=new_state,
            slow_condition=slow_cond,
            slow_action=slow_8,
            residual_action=res_8,
            composed_action=composed_8,
            gate=gate,
        )

    def rollout(self, observations, state: HierarchicalState):
        """Replay causal observation sequence and emit control outputs at each control tick."""
        controls: list[ControlStepOutput] = []
        for observation in observations:
            state = self.step(state, observation)
            if observation.kind == 'control':
                out = self.evaluate_control(state)
                state = out.state
                controls.append(out)
        return state, controls

    @torch.no_grad()
    def propose(self, state: HierarchicalState, physical: bool = False) -> list[DeviceProposal]:
        out = self.evaluate_control(state)
        actions = self.actions.to_physical(out.composed_action) if physical else out.composed_action
        return [
            SplitActionHead.proposal(action, state.time_ns, state.revision, not physical)
            for action in actions
        ]
