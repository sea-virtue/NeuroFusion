"""Unit tests for Proposal v3 asynchronous slow-fast hierarchical policy."""
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
import torch

from neurofusion.models.candidates import CandidateConfig
from neurofusion.models.hierarchical_memory import (
    FastContactMemory,
    HierarchicalMemoryConfig,
    SlowContactMemory,
    TaskPhase,
)
from neurofusion.models.hierarchical_policy import (
    ABLATION_PRESETS,
    GateConfig,
    HierarchicalNeuroFusionPolicy,
    HierarchicalObservation,
    apply_ablation_preset,
)
from neurofusion.training.hierarchical_pipeline import (
    hierarchical_sequence_loss,
    load_hierarchical_configuration,
    restore_hierarchical_checkpoint,
    save_hierarchical_checkpoint,
    smoke_data,
)


def _light_candidate(action_head='mlp', event_encoder='cnn'):
    """Fast, offline-safe config without downloading/loading large pretrained weights."""
    return CandidateConfig(
        rgb_encoder='resnet18',
        tactile_encoder='resnet18',
        action_head=action_head,
        frozen_encoders=True,
        pretrained=False,
        event_encoder=event_encoder,
        frozen_event_encoder=True,
    )


class HierarchicalMemoryTests(unittest.TestCase):
    def test_slow_memory_masks_invalid_and_expired_without_nan(self):
        cfg = HierarchicalMemoryConfig(max_obs_age_s=0.5)
        slow = SlowContactMemory(cfg).eval()
        B = 2
        S = torch.randn(B, cfg.slow_slots, cfg.slow_dim)
        rgb = torch.randn(B, cfg.context_dim)
        frame = torch.randn(B, cfg.frame_dim)
        fast = torch.randn(B, cfg.fast_dim)
        phase = torch.randn(B, cfg.phase_dim)

        # Case 1: All three sensor modalities invalid or expired -> history slots keep attention finite
        ages = torch.tensor([[2.0, 2.0, 2.0], [0.1, 0.1, 0.1]])
        valid = torch.tensor([[False, False, False], [False, False, False]])
        quality = torch.ones(B, 3)
        out, ref, conf, attn = slow(S, rgb, frame, fast, phase, ages, valid, quality)
        self.assertTrue(torch.isfinite(out).all())
        self.assertTrue(torch.isfinite(ref).all())
        self.assertTrue(((conf > 0) & (conf < 1)).all())
        # Zero attention weight on all 3 masked sensor tokens
        self.assertTrue(torch.allclose(attn[..., :3], torch.zeros_like(attn[..., :3])))

        # Case 2: Older valid observation receives strictly lower attention than fresher identical one
        ages_fresh = torch.tensor([[0.01, 0.01, 0.01]])
        ages_stale = torch.tensor([[0.45, 0.01, 0.01]])
        valid_one = torch.tensor([[True, True, True]])
        q_one = torch.ones(1, 3)
        _, _, _, attn_fresh = slow(S[:1], rgb[:1], frame[:1], fast[:1], phase[:1], ages_fresh, valid_one, q_one)
        _, _, _, attn_stale = slow(S[:1], rgb[:1], frame[:1], fast[:1], phase[:1], ages_stale, valid_one, q_one)
        self.assertLess(attn_stale[..., 0].mean().item(), attn_fresh[..., 0].mean().item())

    def test_fast_memory_decay_and_slow_reference_expiry(self):
        cfg = HierarchicalMemoryConfig(slow_ref_tau_s=0.1, max_obs_age_s=0.5)
        fast = FastContactMemory(cfg).eval()
        base_conf = torch.tensor([[0.8], [0.8]])
        # Sample 0 fresh (0.01s), Sample 1 expired (1.0s > max_obs_age_s)
        ref_age = torch.tensor([[0.01], [1.0]])
        ref_valid = torch.tensor([[True], [True]])
        w = fast.slow_reference_weight(base_conf, ref_age, ref_valid)
        self.assertGreater(w[0].item(), 0.5)
        self.assertEqual(w[1].item(), 0.0)

        # Ablation: use_slow_reference=False forces weight to 0
        fast_no_ref = FastContactMemory(replace(cfg, use_slow_reference=False)).eval()
        w_off = fast_no_ref.slow_reference_weight(base_conf, ref_age, ref_valid)
        self.assertTrue(torch.all(w_off == 0.0))


class HierarchicalPolicyTests(unittest.TestCase):
    def test_causal_timestamp_enforcement(self):
        model = HierarchicalNeuroFusionPolicy(
            HierarchicalMemoryConfig(), _light_candidate(), GateConfig(), load_event_checkpoint=False
        ).eval()
        state = model.initial_state(1, time_ns=10_000_000)

        # Future captured_ns (> available_ns) must fail
        with self.assertRaises(ValueError):
            model.step(state, HierarchicalObservation('event_features', 20_000_000, torch.zeros(1, 64), captured_ns=25_000_000))

        # Decreasing available_ns must fail
        with self.assertRaises(ValueError):
            model.step(state, HierarchicalObservation('control', 5_000_000))

        # Missing captured_ns on sensor observation must fail
        with self.assertRaises(ValueError):
            model.step(state, HierarchicalObservation('event_features', 20_000_000, torch.zeros(1, 64)))

    def test_stage1_vs_stage2_subspace_mask_and_reserved_zero(self):
        B = 2
        for stage in ('stage1_gripper', 'stage2_full'):
            gate_cfg = GateConfig(mode='always_on', residual_stage=stage, max_residual=0.5)
            model = HierarchicalNeuroFusionPolicy(
                HierarchicalMemoryConfig(), _light_candidate(), gate_cfg, load_event_checkpoint=False
            ).eval()
            state = model.initial_state(B, time_ns=0, phase=int(TaskPhase.PERTURBATION_RECOVERY))
            state = model.step(
                state,
                HierarchicalObservation('event_features', 5_000_000, torch.ones(B, 64), captured_ns=5_000_000),
            )
            out = model.evaluate_control(state)
            # Slot 6 is always reserved zero
            self.assertTrue(torch.all(out.composed_action[:, 6] == 0.0))
            self.assertTrue(torch.all(out.residual_action[:, 6] == 0.0))
            if stage == 'stage1_gripper':
                # Arm slots 0..5 must have strictly zero residual
                self.assertTrue(torch.all(out.residual_action[:, :6] == 0.0))
            else:
                # Stage 2 allows arm residual
                self.assertGreater(out.residual_action[:, :6].abs().sum().item(), 0.0)

    def test_hysteresis_gate_tracking_contact_detach_switching(self):
        gate_cfg = GateConfig(mode='event_hysteresis', smooth_lambda=0.5, threshold_theta=1.0, slope_kappa=5.0)
        model = HierarchicalNeuroFusionPolicy(
            HierarchicalMemoryConfig(), _light_candidate(), gate_cfg, load_event_checkpoint=False
        ).eval()
        state = model.initial_state(1, time_ns=0, phase=int(TaskPhase.FREE_TRACKING))

        # Free tracking with zero events -> gate stays 0
        state = model.step(state, HierarchicalObservation('control', 10_000_000))
        out_free = model.evaluate_control(state)
        state = out_free.state
        self.assertAlmostEqual(out_free.gate.item(), 0.0, places=6)

        # Enter contact/perturbation with strong 64-d event burst -> gate rises
        state = model.step(state, HierarchicalObservation('phase', 15_000_000, int(TaskPhase.PERTURBATION_RECOVERY)))
        state = model.step(
            state,
            HierarchicalObservation('event_features', 20_000_000, torch.ones(1, 64) * 2.0, captured_ns=20_000_000),
        )
        out_hit = model.evaluate_control(state)
        state = out_hit.state
        self.assertGreater(out_hit.gate.item(), 0.4)

        # Transition to DETACH_RETRACK -> fast memory attenuated and gate decays smoothly
        fast_norm_before = state.fast_memory.norm().item()
        state = model.step(state, HierarchicalObservation('phase', 25_000_000, int(TaskPhase.DETACH_RETRACK)))
        self.assertLess(state.fast_memory.norm().item(), fast_norm_before + 1e-6)
        out_detach = model.evaluate_control(state)
        self.assertLess(out_detach.gate.item(), out_hit.gate.item())

    def test_snn_checkpoint_and_precomputed_event_features_both_work(self):
        cfg_path = Path('configs/pipeline-hierarchical.toml')
        memory_cfg, candidate_cfg, gate_cfg = load_hierarchical_configuration(cfg_path)
        # Keep pretrained=False for image backbones in unit test, but load real archived SNN checkpoint
        candidate_cfg = replace(candidate_cfg, tactile_encoder='resnet18', pretrained=False)
        model = HierarchicalNeuroFusionPolicy(memory_cfg, candidate_cfg, gate_cfg, load_event_checkpoint=True).eval()

        # Mode A: raw event packet through SNNPacketEncoder
        obs_raw, targets = smoke_data(candidate_cfg, batch=2, use_event_features=False)
        state_a, controls_a = model.rollout(obs_raw, model.initial_state(2, 0))
        self.assertEqual(len(controls_a), len(targets))
        self.assertEqual(state_a.last_event_feat.shape, (2, 64))

        # Mode B: precomputed 64-d chip readout feature directly
        obs_feat, _ = smoke_data(candidate_cfg, batch=2, use_event_features=True)
        state_b, controls_b = model.rollout(obs_feat, model.initial_state(2, 0))
        self.assertEqual(len(controls_b), len(targets))
        self.assertTrue(torch.isfinite(state_b.fast_memory).all())

    def test_differentiable_training_ablations_and_checkpoint_roundtrip(self):
        candidate = _light_candidate(action_head='mlp', event_encoder='cnn')
        obs, targets = smoke_data(candidate, batch=2, use_event_features=True)

        for mem_kwargs, gate_mode in [
            ({}, 'event_hysteresis'),
            ({'use_obs_age': False}, 'event_hysteresis'),
            ({'use_executed_action': False}, 'event_hysteresis'),
            ({'use_slow_reference': False}, 'event_hysteresis'),
            ({}, 'always_on'),
            ({}, 'always_off'),
        ]:
            mem_cfg = HierarchicalMemoryConfig(**mem_kwargs)
            gate_cfg = GateConfig(mode=gate_mode, residual_stage='stage2_full')
            model = HierarchicalNeuroFusionPolicy(mem_cfg, candidate, gate_cfg, load_event_checkpoint=False)
            model.actions.fit_normalizer(torch.cat([t.reshape(-1, 8) for t in targets], dim=0))

            loss, state, controls = hierarchical_sequence_loss(model, obs, targets)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            # Frozen image backbones must receive no gradients
            self.assertTrue(all(p.grad is None for p in model.rgb.backbone.parameters()))
            self.assertTrue(all(p.grad is None for p in model.tactile.backbone.parameters()))
            # Slow memory must receive gradients
            slow_grad = sum(p.grad.abs().sum().item() for p in model.slow_memory.parameters() if p.grad is not None)
            self.assertGreater(slow_grad, 0.0)

        # Checkpoint roundtrip determinism
        model = HierarchicalNeuroFusionPolicy(
            HierarchicalMemoryConfig(), candidate, GateConfig(residual_stage='stage2_full'), load_event_checkpoint=False
        ).eval()
        model.actions.fit_normalizer(torch.cat([t.reshape(-1, 8) for t in targets], dim=0))
        with torch.no_grad():
            state_before, _ = model.rollout(obs, model.initial_state(2, 0))
            proposals = model.propose(state_before, physical=True)
            self.assertEqual(len(proposals), 2)
            self.assertEqual(proposals[0].franka[6], 0.0)

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = Path(tmpdir) / 'hier.pt'
            save_hierarchical_checkpoint(ckpt, model)
            restored = restore_hierarchical_checkpoint(ckpt).eval()
            with torch.no_grad():
                state_after, _ = restored.rollout(obs, restored.initial_state(2, 0))
            self.assertTrue(torch.allclose(state_before.slow_memory, state_after.slow_memory, atol=1e-6))
            self.assertTrue(torch.allclose(state_before.fast_memory, state_after.fast_memory, atol=1e-6))

    def test_all_ablation_presets_run_independently(self):
        candidate = _light_candidate(action_head='mlp', event_encoder='cnn')
        obs, targets = smoke_data(candidate, batch=2, use_event_features=True)
        for preset in sorted(ABLATION_PRESETS):
            mem_cfg, gate_cfg = apply_ablation_preset(
                HierarchicalMemoryConfig(), GateConfig(residual_stage='stage2_full'), preset
            )
            model = HierarchicalNeuroFusionPolicy(mem_cfg, candidate, gate_cfg, load_event_checkpoint=False)
            model.actions.fit_normalizer(torch.cat([t.reshape(-1, 8) for t in targets], dim=0))
            loss, state, controls = hierarchical_sequence_loss(model, obs, targets)
            self.assertTrue(torch.isfinite(loss), f'Nonfinite loss in preset {preset}')
            loss.backward()

            # Check exact modular bypass invariants
            if preset == 'slow_only':
                self.assertTrue(torch.all(state.fast_memory == 0.0))
                self.assertTrue(torch.all(state.last_event_feat == 0.0))
                self.assertTrue(all(torch.all(c.residual_action == 0.0) for c in controls))
            elif preset == 'no_fast_head':
                self.assertGreater(state.fast_memory.abs().sum().item(), 0.0)
                self.assertTrue(all(torch.all(c.residual_action == 0.0) for c in controls))
            elif preset == 'no_event':
                self.assertTrue(torch.all(state.last_event_feat == 0.0))
            elif preset == 'no_gelsight':
                self.assertFalse(state.frame_valid)

            model.eval()
            with torch.no_grad():
                proposals = model.propose(state, physical=True)
            self.assertEqual(len(proposals), 2)
            self.assertEqual(proposals[0].franka[6], 0.0)


if __name__ == '__main__':
    unittest.main()
