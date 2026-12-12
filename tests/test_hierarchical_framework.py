"""Comprehensive unit, ablation, staged-training, and latency tests for HierarchicalNeuroFusionPolicy."""

from pathlib import Path
import time
import unittest

import torch

from neurofusion.models.dual_action_head import DualActionConfig, SUBSPACE_PRESETS, SafetyBounds
from neurofusion.models.hierarchical_memory import (
    CausalObservation,
    FastMemoryConfig,
    SlowMemoryConfig,
    TaskStage,
)
from neurofusion.models.hierarchical_policy import (
    HierarchicalConfig,
    HierarchicalNeuroFusionPolicy,
    LatencyTracker,
)
from neurofusion.models.snn_adapter import SNNPacketEncoder
from neurofusion.training.hierarchical_trainer import (
    StagedHierarchicalTrainer,
    make_synthetic_dynamic_episode,
)


class HierarchicalFrameworkTests(unittest.TestCase):
    def test_toml_config_loads_and_builds_policy(self):
        cfg = HierarchicalConfig.load(Path("configs/hierarchical-neurofusion.toml"))
        policy = HierarchicalNeuroFusionPolicy(cfg)
        self.assertEqual(cfg.slow.num_slots, 4)
        self.assertEqual(cfg.slow.slot_dim, 64)
        self.assertEqual(cfg.fast.hidden_dim, 64)
        self.assertEqual(cfg.fast.event_dim, 80)
        self.assertEqual(cfg.action.horizon, 16)
        state = policy.initial_state(2)
        self.assertEqual(tuple(state.slow_memory.shape), (2, 4, 64))
        self.assertEqual(tuple(state.fast_memory.shape), (2, 64))

    def test_causal_enforcement_and_slow_age_penalty(self):
        obs = CausalObservation(
            modality="rgb",
            features=torch.zeros(1, 128),
            captured_ns=100_000_000,
            available_ns=120_000_000,
            valid=torch.ones(1),
        )
        with self.assertRaises(ValueError):
            obs.check_causal(110_000_000)
        self.assertAlmostEqual(obs.check_causal(150_000_000), 0.05, places=6)

        policy = HierarchicalNeuroFusionPolicy().eval()
        st = policy.initial_state(1, time_ns=0)
        rob = torch.zeros(1, 16)
        stg = torch.tensor([TaskStage.TRACKING])
        rgb = torch.ones(1, 128)
        gs = torch.ones(1, 128)

        # Future available_ns must be rejected
        with self.assertRaises(ValueError):
            policy.slow_step(st, robot_state=rob, stage_ids=stg, decision_ns=10_000_000,
                             rgb_feat=rgb, rgb_available_ns=20_000_000)

        # Fresh RGB should receive strictly higher attention than stale RGB (Eq. 4-3)
        with torch.no_grad():
            _, attn_fresh = policy.slow_step(
                st, robot_state=rob, stage_ids=stg, decision_ns=100_000_000,
                rgb_feat=rgb, gs_feat=gs, rgb_captured_ns=100_000_000, gs_captured_ns=100_000_000,
            )
            _, attn_stale = policy.slow_step(
                st, robot_state=rob, stage_ids=stg, decision_ns=1_000_000_000,
                rgb_feat=rgb, gs_feat=gs, rgb_captured_ns=100_000_000, gs_captured_ns=1_000_000_000,
            )
            # Token index 0 is RGB
            self.assertGreater(float(attn_fresh[..., 0].mean()), float(attn_stale[..., 0].mean()))

            # Complete sensor dropout (rgb_valid=0, gs_valid=0) must remain finite & zero-weight dropped tokens
            st_drop, attn_drop = policy.slow_step(
                st, robot_state=rob, stage_ids=stg, decision_ns=200_000_000,
                rgb_feat=rgb * 1e4, gs_feat=gs * 1e4,
                rgb_valid=torch.zeros(1), gs_valid=torch.zeros(1),
            )
            self.assertTrue(torch.isfinite(st_drop.slow_memory).all())
            self.assertLess(float(attn_drop[..., 0].max()), 1e-6)
            self.assertLess(float(attn_drop[..., 1].max()), 1e-6)
            self.assertEqual(float(st_drop.slow_ref.valid.item()), 0.0)

    def test_fast_staleness_decay_and_bidirectional_event_gate(self):
        policy = HierarchicalNeuroFusionPolicy().eval()
        st = policy.initial_state(1, time_ns=0)
        rob = torch.zeros(1, 16)
        ex = torch.zeros(1, 8)
        stg_tr = torch.tensor([TaskStage.TRACKING])
        stg_hd = torch.tensor([TaskStage.HOLD_STABILIZE])

        with torch.no_grad():
            # Commit one slow frame at t=0
            st, _ = policy.slow_step(
                st, robot_state=rob, stage_ids=stg_tr, decision_ns=0,
                rgb_feat=torch.randn(1, 128), gs_feat=torch.randn(1, 128),
                rgb_captured_ns=0, gs_captured_ns=0,
            )
            # 1. Free tracking (silent events) -> alpha stays very small (~0)
            alphas_free = []
            rhos = []
            t_ns = 0
            for _ in range(15):
                t_ns += 10_000_000  # 10 ms (100 Hz)
                out, st, rho = policy.fast_step(
                    st, event_feat=torch.zeros(1, 80), robot_state=rob,
                    executed_action=ex, stage_ids=stg_tr, decision_ns=t_ns,
                )
                alphas_free.append(float(out.alpha.item()))
                rhos.append(float(rho.item()))
            self.assertLess(alphas_free[-1], 0.15)
            # Slow reference weight rho_k must decay monotonically as slow frame ages (Eq. 4-6)
            self.assertGreater(rhos[0], rhos[-1])

            # 2. Sudden contact/slip event burst -> alpha smoothly ramps up toward 1.0
            burst = torch.ones(1, 80) * 1.2
            alphas_contact = []
            for _ in range(20):
                t_ns += 10_000_000
                out, st, _ = policy.fast_step(
                    st, event_feat=burst, robot_state=rob,
                    executed_action=ex, stage_ids=stg_hd, decision_ns=t_ns,
                )
                alphas_contact.append(float(out.alpha.item()))
            self.assertGreater(alphas_contact[-1], 0.85)

            # 3. Detachment + contact release -> events stop, alpha smoothly decays back toward 0
            st = policy.on_contact_release(st, retain=0.05)
            alphas_recover = []
            for _ in range(25):
                t_ns += 10_000_000
                out, st, _ = policy.fast_step(
                    st, event_feat=torch.zeros(1, 80), robot_state=rob,
                    executed_action=ex, stage_ids=stg_tr, decision_ns=t_ns,
                )
                alphas_recover.append(float(out.alpha.item()))
            self.assertLess(alphas_recover[-1], 0.15)

    def test_subspace_projection_safety_bounds_and_ablations(self):
        # Stage 1 gripper-only subspace: slots 0..6 must have ZERO residual!
        cfg_s1 = HierarchicalConfig(
            action=DualActionConfig(
                subspace_preset="stage1_gripper_only",
                gate_mode="always_on",
                safety=SafetyBounds(
                    action_min=(-0.5, -0.5, -0.5, -0.5, -0.5, -0.5, 0.0, -0.5),
                    action_max=(0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.0, 0.5),
                    max_delta=(0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.0, 0.1),
                ),
            )
        )
        policy = HierarchicalNeuroFusionPolicy(cfg_s1).eval()
        # Amplify fast residual weights to trigger safety clamping
        with torch.no_grad():
            policy.action_head.fast_head.net[-1].weight.fill_(1.0)
            policy.action_head.fast_head.net[-1].bias.fill_(2.0)

        st = policy.initial_state(1)
        out, st, _ = policy.fast_step(
            st, event_feat=torch.ones(1, 80), robot_state=torch.zeros(1, 16),
            executed_action=torch.zeros(1, 8), stage_ids=torch.tensor([TaskStage.HOLD_STABILIZE]),
            decision_ns=10_000_000,
        )
        # Slots 0..6 residual strictly 0; slot 7 nonzero
        self.assertEqual(float(out.residual_applied[0, :7].abs().max()), 0.0)
        self.assertGreater(abs(float(out.residual_applied[0, 7])), 0.1)
        # Slot 6 strictly zero in final command; box limits obeyed
        self.assertEqual(float(out.cmd[0, 6]), 0.0)
        self.assertLessEqual(float(out.cmd.abs().max()), 0.5 + 1e-6)
        # DeviceProposal contract works cleanly
        prop = policy.action_head.to_device_proposal(out.cmd[0], 10_000_000, st.fast_revision)
        self.assertEqual(len(prop.franka), 7)
        self.assertEqual(prop.franka[6], 0.0)
        self.assertEqual(len(prop.robotis), 1)

        # Verify Table 5.1 ablations run cleanly without errors
        for abl_cfg in (
            HierarchicalConfig(slow=SlowMemoryConfig(use_obs_age=False), fast=FastMemoryConfig(use_obs_age=False)),
            HierarchicalConfig(fast=FastMemoryConfig(use_executed_action=False)),
            HierarchicalConfig(fast=FastMemoryConfig(use_slow_reference=False)),
            HierarchicalConfig(action=DualActionConfig(gate_mode="always_off")),
        ):
            p = HierarchicalNeuroFusionPolicy(abl_cfg).eval()
            s = p.initial_state(1)
            s, _ = p.slow_step(s, robot_state=torch.zeros(1, 16), stage_ids=torch.tensor([0]), decision_ns=0,
                               rgb_feat=torch.ones(1, 128), gs_feat=torch.ones(1, 128))
            o, s, r = p.fast_step(s, event_feat=torch.ones(1, 80), robot_state=torch.zeros(1, 16),
                                  executed_action=torch.ones(1, 8), stage_ids=torch.tensor([2]), decision_ns=10_000_000)
            self.assertTrue(torch.isfinite(o.cmd).all())
            if abl_cfg.action.gate_mode == "always_off":
                self.assertEqual(float(o.alpha.item()), 0.0)
                self.assertEqual(float(o.residual_applied.abs().max()), 0.0)
            if not abl_cfg.fast.use_slow_reference:
                self.assertEqual(float(r.item()), 0.0)

    def test_staged_decoupled_training_and_80d_snn_compatibility(self):
        torch.manual_seed(7)
        cfg = HierarchicalConfig(
            action=DualActionConfig(subspace_preset="stage1_gripper_only", residual_scale=0.35),
        )
        policy = HierarchicalNeuroFusionPolicy(cfg)
        episodes = [make_synthetic_dynamic_episode(seed=i, duration_s=0.9) for i in range(2)]
        trainer = StagedHierarchicalTrainer(policy)

        # Stage 1: slow branch loss decreases cleanly
        slow_losses = trainer.train_slow_stage(episodes, epochs=12, lr=5e-3)
        self.assertLess(slow_losses[-1], slow_losses[0] * 0.5)

        # Stage 2: slow branch stays strictly frozen while fast residual + gate converge
        slow_w_before = policy.slow_memory.w_q.weight.detach().clone()
        fast_losses = trainer.train_fast_stage(episodes, epochs=25, lr=5e-3, gate_bce_weight=0.05)
        self.assertLess(fast_losses[-1], fast_losses[0])
        torch.testing.assert_close(policy.slow_memory.w_q.weight, slow_w_before)

        # Verify actual learned residual corrects the +0.20 slip during contact while staying ~0 in free tracking
        policy.eval()
        ep = episodes[0]
        st_eval = policy.initial_state(1, time_ns=0)
        slow_i = 0
        free_res, contact_err = [], []
        with torch.no_grad():
            for k, t_ns in enumerate(ep.fast_times_ns):
                while slow_i < len(ep.slow_times_ns) and ep.slow_times_ns[slow_i] <= t_ns:
                    st_ns = ep.slow_times_ns[slow_i]
                    st_eval, _ = policy.slow_step(
                        st_eval, robot_state=ep.slow_robot_states[slow_i:slow_i+1],
                        stage_ids=ep.slow_stages[slow_i:slow_i+1], decision_ns=st_ns,
                        rgb_feat=ep.rgb_feats[slow_i:slow_i+1], gs_feat=ep.gs_feats[slow_i:slow_i+1],
                    )
                    slow_i += 1
                out_e, st_eval, _ = policy.fast_step(
                    st_eval, event_feat=ep.event_feats[k:k+1], robot_state=ep.fast_robot_states[k:k+1],
                    executed_action=ep.executed_actions[k:k+1], stage_ids=ep.fast_stages[k:k+1],
                    decision_ns=t_ns, apply_safety=False,
                )
                if k < 25:
                    free_res.append(abs(float(out_e.residual_applied[0, 7])))
                elif 45 <= k < 80:
                    target_r = float(ep.target_ref_actions[k, 7] - out_e.base_action[0, 7])
                    contact_err.append(abs(float(out_e.residual_applied[0, 7]) - target_r))
        self.assertLess(sum(free_res) / len(free_res), 0.03)
        self.assertLess(sum(contact_err) / len(contact_err), 0.06)

        # Verify direct compatibility with our 80-dim SNNPacketEncoder + 200 Hz fast-step latency
        snn_adapter = SNNPacketEncoder(bin_us=1000, load_checkpoint=False, include_polarity_traces=True).eval()
        pkt = torch.tensor([[60, 60, 100, 1], [62, 62, 500, 1], [64, 64, 900, 0]], dtype=torch.int64)
        policy.eval()
        st = policy.initial_state(1)
        tracker = LatencyTracker()
        with torch.no_grad():
            feat80, ev_st = snn_adapter([pkt], 0, 1000)
            self.assertEqual(tuple(feat80.shape), (1, 80))
            rob = torch.zeros(1, 16)
            ex = torch.zeros(1, 8)
            stg = torch.tensor([TaskStage.HOLD_STABILIZE])
            # Warmup + measure 50 fast steps
            for i in range(55):
                t0 = time.perf_counter_ns()
                te = time.perf_counter_ns()
                out, st, _ = policy.fast_step(
                    st, event_feat=feat80, robot_state=rob, executed_action=ex,
                    stage_ids=stg, decision_ns=(i + 1) * 5_000_000, new_event_state=ev_st,
                )
                tc = time.perf_counter_ns()
                if i >= 5:
                    tracker.record(t0_ns=t0, te_ns=te, tm_ns=tc, tc_ns=tc)
        stats = tracker.summary()
        # Fast step must easily satisfy 200 Hz budget (< 5.0 ms P95)
        self.assertLess(stats["policy_total_ms"]["p95_ms"], 5.0)


if __name__ == "__main__":
    unittest.main()
