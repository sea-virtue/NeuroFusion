"""Train pure-vision Slow Diffusion Policy (diffusion_unet & diffusion_transformer).

Uses the NeuroFusion HierarchicalNeuroFusionPolicy slow branch ONLY:
  DualRGBSpatialEncoder -> SlowContactMemory (gs_valid=0, fast_valid=0)
  -> SlowTaskHead (DiffusionActionHead: diffusion_unet | diffusion_transformer)
Both tactile modules (GelSight & GelNeuro) and the fast residual branch are
strictly disabled (gate_mode="always_off").

Trains on RTX 4090 CUDA with EMA weights, evaluates DDIM 10-step held-out
validation chunk error (XY mm, Z mm, symmetric yaw deg), and saves checkpoints
to outputs/slow-diffusion-tracking-20261211/<kind>/.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import time

import h5py
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from neurofusion.models.dual_action_head import DualActionConfig
from neurofusion.models.hierarchical_memory import SlowMemoryConfig, TaskStage
from neurofusion.models.hierarchical_policy import HierarchicalConfig, HierarchicalNeuroFusionPolicy
from neurofusion.models.split_actions import ACTIVE, pack_actions
from neurofusion.models.visual_encoders import DualRGBSpatialEncoder


def symmetric_yaw_err_deg(cos2_pred: np.ndarray, sin2_pred: np.ndarray,
                          cos2_gt: np.ndarray, sin2_gt: np.ndarray) -> np.ndarray:
    """180-degree symmetric yaw error in degrees from (cos 2y, sin 2y)."""
    y_p = 0.5 * np.arctan2(sin2_pred, cos2_pred)
    y_g = 0.5 * np.arctan2(sin2_gt, cos2_gt)
    diff = np.abs(np.arctan2(np.sin(2.0 * (y_p - y_g)), np.cos(2.0 * (y_p - y_g)))) * 0.5
    return np.degrees(diff)


class SlowVisionDiffusionPolicy(nn.Module):
    """Pure-vision slow branch wrapper around HierarchicalNeuroFusionPolicy (no tactile)."""

    def __init__(self, slow_head_kind: str = "diffusion_unet", horizon: int = 16,
                 inference_steps: int = 10, include_second_moments: bool = False):
        super().__init__()
        self.slow_head_kind = slow_head_kind
        self.horizon = horizon
        self.include_second_moments = bool(include_second_moments)
        self.visual = DualRGBSpatialEncoder(
            output_dim=128, num_keypoints=32, include_second_moments=include_second_moments,
        )
        cfg = HierarchicalConfig(
            slow=SlowMemoryConfig(num_slots=4, slot_dim=64, num_heads=4, rgb_dim=128, gelsight_dim=128),
            action=DualActionConfig(
                slow_memory_dim=256,
                robot_dim=16,
                horizon=horizon,
                chunk_dt_s=1.0 / 15.0,
                slow_head_kind=slow_head_kind,
                gate_mode="always_off",  # Strictly disable fast tactile residual branch!
            ),
        )
        self.policy = HierarchicalNeuroFusionPolicy(cfg)
        self.policy.action_head.slow_head.upstream_head.inference_steps = inference_steps
        # Freeze unused fast branch parameters so optimizer only trains visual + slow memory + diffusion head
        self.policy.freeze_fast_branch(True)

        # Training-only zero-noise auxiliary pose/orientation probe on SlowContactMemory
        # Gives DualRGBSpatialEncoder crisp orientation gradients without slowing down inference.
        self.aux_pose_head = nn.Sequential(
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Linear(128, 4),  # normalized [x, y, cos(2*yaw), sin(2*yaw)] at step 0
        )

        # Normalization buffers (fitted strictly on training split)
        self.register_buffer("rob_mean", torch.zeros(16))
        self.register_buffer("rob_std", torch.ones(16))
        self.register_buffer("act_center", torch.zeros(7))
        self.register_buffer("act_scale", torch.ones(7))

    def normalize_robot(self, rob: torch.Tensor) -> torch.Tensor:
        return (rob - self.rob_mean) / self.rob_std

    def normalize_action_chunk(self, chunk_8: torch.Tensor) -> torch.Tensor:
        active = chunk_8[..., ACTIVE]
        norm_7 = ((active - self.act_center) / self.act_scale).clamp(-1.0, 1.0)
        return pack_actions(norm_7)

    def unnormalize_action_chunk(self, norm_chunk_8: torch.Tensor) -> torch.Tensor:
        active = norm_chunk_8[..., ACTIVE]
        phys_7 = active * self.act_scale + self.act_center
        return pack_actions(phys_7)

    def rollout_slow_memory(self, tp_seq: torch.Tensor, ih_seq: torch.Tensor,
                            stage_ids: torch.Tensor,
                            dt_ns: int = 66_666_667) -> torch.Tensor:
        """Roll a causal L-frame dual-RGB sequence through SlowContactMemory (pure vision, no proprio shortcut)."""
        B, L, C, H, W = tp_seq.shape
        dev = tp_seq.device
        rgb_all = self.visual(tp_seq.reshape(B * L, C, H, W), ih_seq.reshape(B * L, C, H, W)).view(B, L, -1)
        mem = self.policy.slow_memory.initial_memory(B, dev)
        zero_fast = torch.zeros(B, self.policy.config.slow.fast_summary_dim, device=dev)
        zeros_v = torch.zeros(B, 1, device=dev)
        ones_v = torch.ones(B, 1, device=dev)
        for t in range(L):
            mem, _, _ = self.policy.slow_memory(
                mem,
                rgb_feat=rgb_all[:, t],
                gs_feat=None,
                fast_summary=zero_fast,
                stage_ids=stage_ids,
                decision_ns=t * dt_ns,
                rgb_valid=ones_v,
                gs_valid=zeros_v,
                fast_valid=zeros_v,
            )
        return mem

    def _prepare_rob_cur(self, rob: torch.Tensor) -> torch.Tensor:
        if rob.ndim == 3:
            rob = rob[:, -1]
        return self.normalize_robot(rob)

    def compute_loss(self, tp_seq: torch.Tensor, ih_seq: torch.Tensor,
                     rob_seq: torch.Tensor, target_chunk_8: torch.Tensor,
                     xy_weight: float = 2.0, yaw_weight: float = 2.5,
                     x0_yaw_weight: float = 0.25, aux_weight: float = 0.20,
                     rob_noise_std: float = 0.15, rob_drop_prob: float = 0.50) -> torch.Tensor:
        B = tp_seq.shape[0]
        dev = tp_seq.device
        stages = torch.full((B,), TaskStage.TRACKING, dtype=torch.long, device=dev)
        mem = self.rollout_slow_memory(tp_seq, ih_seq, stages)
        rob_n = self._prepare_rob_cur(rob_seq)
        if self.training:
            # Anti-causal-confusion regularization: inject noise & proprio dropout so policy
            # uses robot state as context but MUST rely on dual-RGB visual servoing to correct errors.
            rob_n = rob_n + rob_noise_std * torch.randn_like(rob_n)
            keep_mask = (torch.rand(B, 1, device=dev) >= rob_drop_prob).float()
            rob_n = rob_n * keep_mask

        tgt_n = self.normalize_action_chunk(target_chunk_8)
        actions = tgt_n[..., ACTIVE]  # [B, H, 7]: [x, y, z, cos2y, sin2y, zero_pad, gripper_q]
        slow_head = self.policy.action_head.slow_head
        cond = slow_head._build_condition(mem, rob_n, stages)
        up = slow_head.upstream_head

        noise = torch.randn_like(actions)
        steps = torch.randint(100, (B,), device=dev)
        noisy = up.scheduler.add_noise(actions, noise, steps)
        pred_noise = up(noisy, steps, cond)

        # 1) Per-dimension + near-horizon weighted noise MSE
        dim_w = torch.tensor([xy_weight, xy_weight, 0.7, yaw_weight, yaw_weight, 0.15, 0.15], device=dev, dtype=actions.dtype)
        dim_w = dim_w / dim_w.mean()
        H = actions.shape[1]
        step_w = torch.linspace(1.25, 0.85, H, device=dev, dtype=actions.dtype).view(1, H, 1)
        mse_elem = (pred_noise - noise).pow(2)
        loss_eps = (mse_elem * dim_w.view(1, 1, 7) * step_w).mean()

        # 2) SNR-weighted direct x0 cosine-angle + unit-circle auxiliary loss on (cos 2*yaw, sin 2*yaw)
        alphas_cumprod = up.scheduler.alphas_cumprod.to(device=dev, dtype=actions.dtype)
        alpha_bar = alphas_cumprod[steps].view(B, 1, 1)
        sqrt_ab = alpha_bar.sqrt().clamp_min(0.15)
        sqrt_one_minus = (1.0 - alpha_bar).clamp_min(1e-6).sqrt()
        x0_hat = (noisy - sqrt_one_minus * pred_noise) / sqrt_ab

        cs_hat = x0_hat[..., 3:5]
        cs_gt = actions[..., 3:5]
        norm_hat = cs_hat.pow(2).sum(dim=-1).add(1e-6).sqrt()
        cos_sim = (cs_hat * cs_gt).sum(dim=-1) / norm_hat
        snr_w = (alpha_bar.squeeze(-1) ** 2) * step_w.squeeze(-1)  # [B, H]
        loss_cos = ((1.0 - cos_sim) * snr_w).mean()
        loss_unit = ((norm_hat - 1.0).pow(2) * snr_w).mean()
        loss_x0_yaw = loss_cos + 0.25 * loss_unit

        # 3) Zero-noise auxiliary pose/orientation supervision on SlowContactMemory (step 0)
        aux_pred = self.aux_pose_head(mem.reshape(B, -1))
        aux_xy_loss = torch.nn.functional.smooth_l1_loss(aux_pred[:, :2], actions[:, 0, :2])
        aux_cs = aux_pred[:, 2:4]
        aux_norm = aux_cs.pow(2).sum(dim=-1).add(1e-6).sqrt()
        aux_cos = (aux_cs * actions[:, 0, 3:5]).sum(dim=-1) / aux_norm
        aux_yaw_loss = (1.0 - aux_cos).mean() + 0.25 * (aux_norm - 1.0).pow(2).mean()
        loss_aux = 0.35 * aux_xy_loss + aux_yaw_loss

        return loss_eps + x0_yaw_weight * loss_x0_yaw + aux_weight * loss_aux

    @torch.no_grad()
    def sample_chunk(self, tp_seq: torch.Tensor, ih_seq: torch.Tensor,
                     rob_seq: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
        B = tp_seq.shape[0]
        stages = torch.full((B,), TaskStage.TRACKING, dtype=torch.long, device=tp_seq.device)
        mem = self.rollout_slow_memory(tp_seq, ih_seq, stages)
        rob_n = self._prepare_rob_cur(rob_seq)
        norm_chunk = self.policy.action_head.slow_head.predict_chunk(mem, rob_n, stages, generator=generator)
        return self.unnormalize_action_chunk(norm_chunk)


class TrackingChunkDataset(Dataset):
    """Causal sliding-window dataset of (L=4 RGB+proprio history -> H=16 clean non-unwinding action chunk)."""

    def __init__(self, ep_paths: list[Path], seq_len: int = 4, horizon: int = 16, augment: bool = False):
        self.seq_len = seq_len
        self.horizon = horizon
        self.augment = augment
        self.episodes = []
        self.index = []
        skipped_unwind = 0
        for ep_i, p in enumerate(ep_paths):
            with h5py.File(p, "r") as hf:
                tp = hf["tp_rgb"][:]         # [T, 96, 128, 3] uint8
                ih = hf["ih_rgb"][:]         # [T, 96, 128, 3] uint8
                rob = hf["robot_state"][:]   # [T, 16] float32
                act = hf["action_8"][:]      # [T, 8] float32
                valid = hf["valid_track"][:] if "valid_track" in hf else np.ones(len(rob), dtype=bool)
            T = len(rob)
            self.episodes.append((tp, ih, rob, act, valid))
            for t in range(seq_len - 1, T - horizon + 1):
                s0 = t - seq_len + 1
                # Exclude any window containing wrist-unwind or lost-target frames
                if bool(valid[s0 : t + horizon].all()):
                    self.index.append((ep_i, t))
                else:
                    skipped_unwind += 1
        self.skipped_unwind = skipped_unwind

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int):
        ep_i, t = self.index[idx]
        tp, ih, rob, act, _ = self.episodes[ep_i]
        s0 = t - self.seq_len + 1
        tp_seq = torch.from_numpy(tp[s0 : t + 1]).permute(0, 3, 1, 2).float() / 255.0
        ih_seq = torch.from_numpy(ih[s0 : t + 1]).permute(0, 3, 1, 2).float() / 255.0
        if self.augment:
            # Mild brightness/contrast jitter for visual robustness (no spatial flip!)
            scale = float(0.90 + 0.20 * torch.rand(()))
            bias = float(-0.04 + 0.08 * torch.rand(()))
            tp_seq = (tp_seq * scale + bias).clamp(0.0, 1.0)
            ih_seq = (ih_seq * scale + bias).clamp(0.0, 1.0)
        rob_seq = torch.from_numpy(rob[s0 : t + 1]).float()  # [L, 16]
        chunk = torch.from_numpy(act[t : t + self.horizon]).float()
        return tp_seq, ih_seq, rob_seq, chunk


def fit_normalizers(model: SlowVisionDiffusionPolicy, train_ds: TrackingChunkDataset):
    all_rob = np.concatenate([ep[2][ep[4]] for ep in train_ds.episodes if ep[4].any()], axis=0)
    all_act = np.concatenate([ep[3][ep[4]] for ep in train_ds.episodes if ep[4].any()], axis=0)
    rob_mean = torch.from_numpy(all_rob.mean(axis=0)).float()
    rob_std = torch.from_numpy(all_rob.std(axis=0)).float().clamp_min(1e-2)

    active = torch.from_numpy(all_act[:, ACTIVE]).float()
    lo, hi = active.amin(0), active.amax(0)
    # Give a small 5% margin so unseen trajectories don't clip right at boundary
    span = (hi - lo).clamp_min(1e-3)
    center = 0.5 * (hi + lo)
    scale = 0.55 * span
    # Keep cos/sin slots in exact [-1, 1]
    center[3], scale[3] = 0.0, 1.0
    center[4], scale[4] = 0.0, 1.0

    model.rob_mean.copy_(rob_mean)
    model.rob_std.copy_(rob_std)
    model.act_center.copy_(center)
    model.act_scale.copy_(scale)


@torch.no_grad()
def evaluate_validation(model: SlowVisionDiffusionPolicy, val_loader: DataLoader, device: torch.device) -> dict:
    model.eval()
    xy0_errs, xy_all_errs, z_errs, yaw_errs = [], [], [], []
    t0 = time.perf_counter()
    n_batches = 0
    for tp_s, ih_s, rob, chunk in val_loader:
        tp_s, ih_s, rob = tp_s.to(device), ih_s.to(device), rob.to(device)
        pred = model.sample_chunk(tp_s, ih_s, rob).cpu().numpy()  # [B, H, 8]
        gt = chunk.numpy()
        dxy = np.linalg.norm(pred[..., :2] - gt[..., :2], axis=-1) * 1000.0  # [B, H] mm
        dz = np.abs(pred[..., 2] - gt[..., 2]) * 1000.0
        dyaw = symmetric_yaw_err_deg(pred[..., 3], pred[..., 4], gt[..., 3], gt[..., 4])
        xy0_errs.append(dxy[:, 0])
        xy_all_errs.append(dxy.reshape(-1))
        z_errs.append(dz.reshape(-1))
        yaw_errs.append(dyaw.reshape(-1))
        n_batches += 1
        if n_batches >= 6:  # 6*64 = 384 val chunks is super fast & statistically tight
            break
    elapsed = time.perf_counter() - t0
    xy0 = np.concatenate(xy0_errs)
    xy_all = np.concatenate(xy_all_errs)
    z_all = np.concatenate(z_errs)
    yaw_all = np.concatenate(yaw_errs)
    return {
        "val_step0_xy_median_mm": round(float(np.median(xy0)), 2),
        "val_step0_xy_mean_mm": round(float(np.mean(xy0)), 2),
        "val_horizon16_xy_median_mm": round(float(np.median(xy_all)), 2),
        "val_horizon16_z_median_mm": round(float(np.median(z_all)), 2),
        "val_horizon16_yaw_median_deg": round(float(np.median(yaw_all)), 2),
        "eval_seconds": round(elapsed, 2),
    }


def train_one_kind(kind: str, train_paths: list[Path], val_paths: list[Path],
                   out_root: Path, args: argparse.Namespace, device: torch.device) -> dict:
    print(f"\n================ TRAINING {kind} ================", flush=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    train_ds = TrackingChunkDataset(train_paths, seq_len=args.seq_len, horizon=args.horizon, augment=True)
    val_ds = TrackingChunkDataset(val_paths, seq_len=args.seq_len, horizon=args.horizon, augment=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=False, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=0, pin_memory=False)

    model = SlowVisionDiffusionPolicy(
        kind, horizon=args.horizon, inference_steps=args.inference_steps,
        include_second_moments=args.second_moments,
    ).to(device)
    fit_normalizers(model, train_ds)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    trainable = [p for p in model.parameters() if p.requires_grad]
    n_params = sum(p.numel() for p in trainable)
    print(
        f"[{kind}] trainable_params={n_params:,}, train_samples={len(train_ds)} "
        f"(skipped_unwind={train_ds.skipped_unwind}), val_samples={len(val_ds)}",
        flush=True,
    )

    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.05)

    out_dir = out_root / kind
    out_dir.mkdir(parents=True, exist_ok=True)
    best_val_xy = 1e9
    best_metrics = {}
    history = []
    t0 = time.perf_counter()

    for epoch in range(args.epochs):
        model.train()
        ep_losses = []
        for tp_s, ih_s, rob, chunk in train_loader:
            tp_s = tp_s.to(device, non_blocking=True)
            ih_s = ih_s.to(device, non_blocking=True)
            rob = rob.to(device, non_blocking=True)
            chunk = chunk.to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            loss = model.compute_loss(
                tp_s, ih_s, rob, chunk,
                xy_weight=args.xy_weight,
                yaw_weight=args.yaw_weight,
                x0_yaw_weight=args.x0_yaw_weight,
                aux_weight=args.aux_weight,
                rob_noise_std=args.rob_noise_std,
                rob_drop_prob=args.rob_drop_prob,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            ep_losses.append(float(loss.detach()))

            # EMA update
            ema_decay = min(0.995, (1.0 + epoch * len(train_loader)) / (10.0 + epoch * len(train_loader)))
            with torch.no_grad():
                for p_ema, p_cur in zip(ema_model.parameters(), model.parameters()):
                    p_ema.mul_(ema_decay).add_(p_cur, alpha=1.0 - ema_decay)
        sched.step()
        mean_loss = float(np.mean(ep_losses))

        if epoch == 0 or (epoch + 1) % args.eval_every == 0 or epoch == args.epochs - 1:
            vm = evaluate_validation(ema_model, val_loader, device)
            row = {"epoch": epoch + 1, "train_loss": round(mean_loss, 5), **vm}
            history.append(row)
            print(
                f"[{kind}] ep={epoch+1:03d}/{args.epochs} loss={mean_loss:.5f} | "
                f"val_xy0={vm['val_step0_xy_median_mm']:.1f}mm "
                f"val_xy16={vm['val_horizon16_xy_median_mm']:.1f}mm "
                f"val_yaw={vm['val_horizon16_yaw_median_deg']:.1f}deg "
                f"t={time.perf_counter()-t0:.1f}s",
                flush=True,
            )
            score = vm["val_horizon16_xy_median_mm"] + 0.5 * vm["val_horizon16_yaw_median_deg"]
            if score < best_val_xy:
                best_val_xy = score
                best_metrics = dict(row)
                torch.save({
                    "kind": kind,
                    "horizon": args.horizon,
                    "seq_len": args.seq_len,
                    "inference_steps": args.inference_steps,
                    "include_second_moments": args.second_moments,
                    "xy_weight": args.xy_weight,
                    "yaw_weight": args.yaw_weight,
                    "x0_yaw_weight": args.x0_yaw_weight,
                    "aux_weight": args.aux_weight,
                    "state_dict": {k: v.cpu() for k, v in ema_model.state_dict().items()},
                    "best_val": best_metrics,
                }, out_dir / "best.pt")

    summary = {
        "kind": kind,
        "trainable_params": n_params,
        "train_seconds": round(time.perf_counter() - t0, 1),
        "best_val": best_metrics,
        "history": history,
        "checkpoint": str(out_dir / "best.pt"),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/sim/tracking_demos_20261211"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/slow-diffusion-tracking-20261211"))
    parser.add_argument("--kinds", nargs="+", default=["diffusion_unet", "diffusion_transformer"])
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seq-len", type=int, default=4)
    parser.add_argument("--horizon", type=int, default=16)
    parser.add_argument("--inference-steps", type=int, default=10)
    parser.add_argument("--eval-every", type=int, default=15)
    parser.add_argument("--second-moments", action="store_true")
    parser.add_argument("--xy-weight", type=float, default=2.0)
    parser.add_argument("--yaw-weight", type=float, default=2.5)
    parser.add_argument("--x0-yaw-weight", type=float, default=0.25)
    parser.add_argument("--aux-weight", type=float, default=0.20)
    parser.add_argument("--rob-noise-std", type=float, default=0.15)
    parser.add_argument("--rob-drop-prob", type=float, default=0.50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest = json.loads((args.data_dir / "manifest.json").read_text(encoding="utf-8"))
    train_paths = [args.data_dir / ep["file"] for ep in manifest["episodes"] if ep["split"] == "train"]
    val_paths = [args.data_dir / ep["file"] for ep in manifest["episodes"] if ep["split"] == "val"]
    print(f"Device={device}, train_eps={len(train_paths)}, val_eps={len(val_paths)}", flush=True)

    all_summaries = {}
    for kind in args.kinds:
        all_summaries[kind] = train_one_kind(kind, train_paths, val_paths, args.output_dir, args, device)

    (args.output_dir / "comparison.json").write_text(json.dumps(all_summaries, indent=2, ensure_ascii=False))
    print("\n=== SLOW DIFFUSION OFFLINE VALIDATION COMPARISON ===", flush=True)
    for k, s in all_summaries.items():
        bv = s["best_val"]
        print(
            f"  {k:22s} | params={s['trainable_params']:9,d} | train={s['train_seconds']:5.1f}s | "
            f"xy0={bv['val_step0_xy_median_mm']:4.1f}mm xy16={bv['val_horizon16_xy_median_mm']:4.1f}mm "
            f"yaw={bv['val_horizon16_yaw_median_deg']:4.1f}deg",
            flush=True,
        )


if __name__ == "__main__":
    main()
