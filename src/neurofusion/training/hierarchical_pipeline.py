"""Training & causal-replay entry for the Proposal v3 hierarchical policy."""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import tomllib
import torch
import torch.nn.functional as F
from ..models.candidates import CandidateConfig
from ..models.hierarchical_memory import HierarchicalMemoryConfig, TaskPhase
from ..models.hierarchical_policy import (
    ABLATION_PRESETS,
    GateConfig,
    HierarchicalNeuroFusionPolicy,
    HierarchicalObservation,
    apply_ablation_preset,
)
from ..models.split_actions import ACTIVE, ACTION_LAYOUT


def load_hierarchical_configuration(path, *, preset_override: str | None = None):
    with Path(path).open('rb') as stream:
        config = tomllib.load(stream)
    memory = HierarchicalMemoryConfig(**config['memory'])
    candidate = CandidateConfig(**config['models'])
    gate = GateConfig(**config['gate'])
    preset = preset_override or config.get('ablation', {}).get('preset', 'full')
    if preset and preset != 'full':
        memory, gate = apply_ablation_preset(memory, gate, preset)
    return memory, candidate, gate


def smoke_data(candidate: CandidateConfig, batch: int = 2, *, use_event_features: bool = False):
    """Explicitly synthetic smoke sequence covering tracking -> contact -> perturbation -> detach."""
    torch.manual_seed(17)
    tactile_channels = 6 if candidate.tactile_encoder == 'sparsh_dino_small' else 3
    observations = [
        HierarchicalObservation('phase', 0, int(TaskPhase.FREE_TRACKING)),
        HierarchicalObservation('robot', 0, torch.randn(batch, 16)),
        HierarchicalObservation('rgb', 0, torch.rand(batch, 3, 224, 224), captured_ns=0),
        HierarchicalObservation('frame', 0, torch.rand(batch, tactile_channels, 224, 224), captured_ns=0),
        HierarchicalObservation('control', 10_000_000),
        HierarchicalObservation('phase', 20_000_000, int(TaskPhase.PERTURBATION_RECOVERY)),
        HierarchicalObservation('arm_executed', 21_000_000, torch.zeros(batch, 7)),
        HierarchicalObservation('gripper_executed', 22_000_000, torch.full((batch, 1), 0.2)),
    ]
    if use_event_features:
        observations.append(
            HierarchicalObservation('event_features', 25_000_000, torch.rand(batch, 64) * 2.0, captured_ns=25_000_000)
        )
    else:
        packets = [
            torch.tensor([[30, 40, 1000, 1], [32, 42, 2000, 0], [34, 43, 4000, 1]], dtype=torch.float64)
            for _ in range(batch)
        ]
        observations.append(
            HierarchicalObservation('event', 25_000_000, packets, captured_ns=25_000_000, start_us=0, end_us=5000)
        )
    observations.extend([
        HierarchicalObservation('control', 30_000_000),
        HierarchicalObservation('phase', 40_000_000, int(TaskPhase.DETACH_RETRACK)),
        HierarchicalObservation('control', 50_000_000),
    ])
    shape = (batch, 8) if candidate.action_head == 'mlp' else (batch, candidate.horizon, 8)
    targets = []
    for _ in range(3):
        t = torch.rand(shape) * 0.04 - 0.02
        t[..., 6] = 0.0  # Reserved Franka slot 6 must stay zero
        targets.append(t)
    return observations, targets


def recorded_data(path, device):
    data = torch.load(path, map_location=device, weights_only=True)
    observations = [HierarchicalObservation(**item) for item in data['observations']]
    return observations, data['targets']


def move_observations(observations, device):
    def _move(value):
        if isinstance(value, torch.Tensor):
            return value.to(device)
        if isinstance(value, list):
            return [_move(item) for item in value]
        return value

    return [replace(item, value=_move(item.value)) for item in observations]


def hierarchical_sequence_loss(
    model: HierarchicalNeuroFusionPolicy,
    observations,
    targets,
    *,
    residual_reg_weight: float = 0.01,
):
    if not observations or not targets:
        raise ValueError('A sequence and action labels are required')
    batch_size = targets[0].shape[0]
    state = model.initial_state(batch_size, observations[0].available_ns)
    state, controls = model.rollout(observations, state)
    if len(controls) != len(targets):
        raise ValueError('One action label per control message required')

    losses = []
    for out, target in zip(controls, targets):
        # 1. Slow task head supervision (supports MLP / ACT / Diffusion)
        slow_loss = model.actions.slow_head.loss(out.slow_condition, target)
        # 2. Composed action supervision on immediate step
        immediate_target = target[:, 0] if target.ndim == 3 else target
        norm_target = model.actions.slow_head.normalize(immediate_target)
        composed_active = out.composed_action[..., ACTIVE]
        composed_loss = F.smooth_l1_loss(composed_active, norm_target)
        # 3. Mild regularization keeping residual near zero when unneeded
        res_reg = out.residual_action[..., ACTIVE].pow(2).mean()
        losses.append(slow_loss + composed_loss + residual_reg_weight * res_reg)

    return torch.stack(losses).mean(), state, controls


def save_hierarchical_checkpoint(path, model: HierarchicalNeuroFusionPolicy):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as stream:
        torch.save(
            {
                'architecture': 'hierarchical_v3',
                'memory': asdict(model.memory_config),
                'candidate': asdict(model.candidate),
                'gate': asdict(model.gate_config),
                'model': model.state_dict(),
                'action_layout': ACTION_LAYOUT,
            },
            stream,
        )


def restore_hierarchical_checkpoint(path, device='cpu') -> HierarchicalNeuroFusionPolicy:
    data = torch.load(path, map_location='cpu', weights_only=True)
    candidate = CandidateConfig(**data['candidate'])
    model = HierarchicalNeuroFusionPolicy(
        HierarchicalMemoryConfig(**data['memory']),
        replace(candidate, pretrained=False),
        GateConfig(**data['gate']),
        load_event_checkpoint=False,
    )
    model.load_state_dict(data['model'], strict=True)
    model.candidate = candidate
    return model.to(device)


def run(
    memory: HierarchicalMemoryConfig,
    candidate: CandidateConfig,
    gate: GateConfig,
    *,
    steps: int = 3,
    device: str = 'cpu',
    data=None,
    validation=None,
    checkpoint=None,
    use_event_features: bool = False,
):
    if steps <= 0:
        raise ValueError('steps must be positive')
    torch.manual_seed(7)
    torch.set_num_threads(2)
    model = HierarchicalNeuroFusionPolicy(memory, candidate, gate).to(device)
    observations, targets = recorded_data(data, device) if data else smoke_data(candidate, use_event_features=use_event_features)
    observations = move_observations(observations, device)
    targets = [t.to(device) for t in targets]
    model.actions.fit_normalizer(torch.cat([t.reshape(-1, 8) for t in targets], dim=0))

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    losses = []
    first_gradients = {}
    for step_idx in range(steps):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss, state, _ = hierarchical_sequence_loss(model, observations, targets)
        if not torch.isfinite(loss):
            raise RuntimeError('Nonfinite hierarchical sequence loss')
        loss.backward()
        if step_idx == 0:
            modules = [
                ('rgb_projection', model.rgb.projection),
                ('tactile_projection', model.tactile.projection),
                ('slow_memory', model.slow_memory),
                ('fast_memory', model.fast_memory),
                ('slow_head', model.actions.slow_head),
                ('fast_head', model.actions.fast_head),
            ]
            for name, mod in modules:
                first_gradients[name] = sum(p.grad.abs().sum().item() for p in mod.parameters() if p.grad is not None)
            if candidate.frozen_encoders:
                assert all(p.grad is None for p in model.rgb.backbone.parameters())
                assert all(p.grad is None for p in model.tactile.backbone.parameters())
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(loss.item())

    model.eval()
    with torch.no_grad():
        state, controls = model.rollout(observations, model.initial_state(targets[0].shape[0], observations[0].available_ns))
        proposals = [prop for out in controls for prop in model.propose(out.state, physical=True)]
        gates = [out.gate.mean().item() for out in controls]

    report = {
        'architecture': 'hierarchical_v3',
        'synthetic': data is None,
        'scope': 'Proposal v3 hierarchical sequence fitting and software inference; no real robot commands',
        'memory': asdict(memory),
        'models': asdict(candidate),
        'gate': asdict(gate),
        'device': device,
        'losses': losses,
        'gates_mean': gates,
        'first_gradient_sums': first_gradients,
        'parameters': sum(p.numel() for p in model.parameters()),
        'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
        'action_layout': ACTION_LAYOUT,
        'proposals': [asdict(item) for item in proposals],
        'robot_commands_sent': 0,
    }
    if validation:
        val_obs, val_targets = recorded_data(validation, device)
        with torch.no_grad():
            val_loss, _, _ = hierarchical_sequence_loss(model, val_obs, val_targets)
        report['validation_loss'] = val_loss.item()
    if checkpoint:
        save_hierarchical_checkpoint(checkpoint, model)
        loaded = restore_hierarchical_checkpoint(checkpoint, device).eval()
        with torch.no_grad():
            other, _ = loaded.rollout(observations, loaded.initial_state(targets[0].shape[0], observations[0].available_ns))
        assert torch.allclose(other.slow_memory, state.slow_memory, atol=1e-6)
        assert torch.allclose(other.fast_memory, state.fast_memory, atol=1e-6)
        report['checkpoint_roundtrip'] = True
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/pipeline-hierarchical.toml')
    parser.add_argument('--preset', choices=sorted(ABLATION_PRESETS), help='Named Table 5.1 ablation preset')
    parser.add_argument('--head', choices=['mlp', 'act', 'diffusion_unet', 'diffusion_transformer'])
    parser.add_argument('--gate-mode', choices=['event_hysteresis', 'always_on', 'always_off'])
    parser.add_argument('--residual-stage', choices=['stage1_gripper', 'stage2_full'])
    parser.add_argument('--slow-fusion-mode', choices=['attention', 'concat'])
    parser.add_argument('--no-rgb', action='store_true')
    parser.add_argument('--no-gelsight', action='store_true')
    parser.add_argument('--no-event', action='store_true')
    parser.add_argument('--no-fast-memory', action='store_true')
    parser.add_argument('--no-fast-head', action='store_true')
    parser.add_argument('--no-obs-age', action='store_true')
    parser.add_argument('--no-executed-action', action='store_true')
    parser.add_argument('--no-slow-ref', action='store_true')
    parser.add_argument('--use-event-features', action='store_true')
    parser.add_argument('--steps', type=int, default=3)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--data', type=Path)
    parser.add_argument('--validation-data', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--checkpoint', type=Path)
    args = parser.parse_args()

    memory, candidate, gate = load_hierarchical_configuration(args.config, preset_override=args.preset)
    if args.head:
        candidate = replace(candidate, action_head=args.head)
    if args.gate_mode:
        gate = replace(gate, mode=args.gate_mode)
    if args.residual_stage:
        gate = replace(gate, residual_stage=args.residual_stage)
    if args.slow_fusion_mode:
        memory = replace(memory, slow_fusion_mode=args.slow_fusion_mode)
    if args.no_rgb:
        memory = replace(memory, use_rgb=False)
    if args.no_gelsight:
        memory = replace(memory, use_gelsight=False)
    if args.no_event:
        memory = replace(memory, use_event_tactile=False)
    if args.no_fast_memory:
        memory = replace(memory, use_fast_memory=False)
    if args.no_fast_head:
        gate = replace(gate, use_fast_head=False, mode='always_off')
    if args.no_obs_age:
        memory = replace(memory, use_obs_age=False)
    if args.no_executed_action:
        memory = replace(memory, use_executed_action=False)
    if args.no_slow_ref:
        memory = replace(memory, use_slow_reference=False)

    report = run(
        memory,
        candidate,
        gate,
        steps=args.steps,
        device=args.device,
        data=args.data,
        validation=args.validation_data,
        checkpoint=args.checkpoint,
        use_event_features=args.use_event_features,
    )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x') as stream:
            json.dump(report, stream, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
