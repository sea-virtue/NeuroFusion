"""Train and evaluate an 80-dim unified GelNeuroUnifiedSNN strictly on the Isaac Sim FEM dataset.

Leaves all real-hardware datasets and real-hardware checkpoints completely untouched.
Uses strict trial-level train/test split (12 train trials, 6 unseen held-out test trials),
trains the exact 80-dim GelNeuroUnifiedSNN (4-layer Speck2f IAF SNN + 4-scale SNN traces
+ 4-scale polarity/spatial traces) jointly on:
  1. Normal loading/unloading: quiet / press / release
  2. Tangent state: quiet / slide / rotate
  3. Slide direction: up / down / left / right

Evaluates both float32 hard-spike (alpha=1.0) and 8-bit Speck2f quantized (quantized_copy)
performance on the 6 strictly held-out test trials.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from neurofusion.models.gelneuro_unified_snn import GelNeuroUnifiedSNN
from neurofusion.models.snn_adapter import count_bins
from neurofusion.training.train_gelneuro_unified import CLASSES, DIRECTIONS, IGNORE, classification
from neurofusion.training.pressure_labels import PRESSURE_CLASSES


TANGENT_SIM_CLASSES = ("quiet", "slide", "rotate")


def load_sim_trial(trial_dir: Path, bin_us: int):
    meta = json.loads((trial_dir / "labels.json").read_text(encoding="utf-8"))
    raw = np.fromfile(trial_dir / "events.bin", dtype="<i8")
    events = raw.reshape(-1, 4) if len(raw) else np.empty((0, 4), dtype=np.int64)
    total_us = int(meta["total_us"])
    end_aligned = max(bin_us, ((total_us // bin_us) + 1) * bin_us)
    counts = count_bins([events], 0, end_aligned, bin_us, torch.device("cpu"))[0]  # [T, 2, 32, 32]
    T = counts.shape[0]

    y_normal = torch.full((T,), IGNORE, dtype=torch.long)
    y_tangent = torch.full((T,), IGNORE, dtype=torch.long)
    y_dir = torch.full((T,), IGNORE, dtype=torch.long)

    normal_map = {name: idx for idx, name in enumerate(PRESSURE_CLASSES)}
    tangent_map = {name: idx for idx, name in enumerate(CLASSES)}
    dir_map = {name: idx for idx, name in enumerate(DIRECTIONS)}

    for seg in meta["segments"]:
        i0 = int(seg["start_us"]) // bin_us
        i1 = min(T, max(i0 + 1, int(seg["end_us"]) // bin_us))
        # Trim 1 boundary bin on short transitions to avoid elastic-rebound edge smear
        if (i1 - i0) >= 6 and seg["normal_label"] in ("press", "release"):
            i0_use, i1_use = i0 + 1, i1 - 1
        else:
            i0_use, i1_use = i0, i1
        if seg["normal_label"] in normal_map:
            y_normal[i0_use:i1_use] = normal_map[seg["normal_label"]]
        if seg["tangent_label"] in tangent_map:
            y_tangent[i0:i1] = tangent_map[seg["tangent_label"]]
        if seg["dir_label"] in dir_map:
            y_dir[i0:i1] = dir_map[seg["dir_label"]]

    return {
        "name": meta["name"],
        "split": meta["split"],
        "counts": counts,
        "y_normal": y_normal,
        "y_tangent": y_tangent,
        "y_dir": y_dir,
        "params": meta["params"],
    }


def collate_trials(items, device):
    max_t = max(it["counts"].shape[0] for it in items)
    B = len(items)
    x = torch.zeros((B, max_t, 2, 32, 32), dtype=torch.float32, device=device)
    yn = torch.full((B, max_t), IGNORE, dtype=torch.long, device=device)
    yt = torch.full((B, max_t), IGNORE, dtype=torch.long, device=device)
    yd = torch.full((B, max_t), IGNORE, dtype=torch.long, device=device)
    for i, it in enumerate(items):
        t = it["counts"].shape[0]
        x[i, :t] = it["counts"].to(device)
        yn[i, :t] = it["y_normal"].to(device)
        yt[i, :t] = it["y_tangent"].to(device)
        yd[i, :t] = it["y_dir"].to(device)
    return x, yn, yt, yd


def augment_counts(x: torch.Tensor, rng: torch.Generator) -> torch.Tensor:
    """Apply rate thinning (Binomial Event Dropout) + mild +/-1 bin spatial shift."""
    out = x.clone()
    B = out.shape[0]
    for i in range(B):
        if float(torch.rand((), device=out.device, generator=rng)) < 0.6:
            keep = float(0.4 + 0.6 * torch.rand((), device=out.device, generator=rng))
            out[i] = (out[i] * keep + torch.rand_like(out[i])).floor()
        if float(torch.rand((), device=out.device, generator=rng)) < 0.5:
            dx = int(torch.randint(-1, 2, (), device=out.device, generator=rng))
            dy = int(torch.randint(-1, 2, (), device=out.device, generator=rng))
            if dx != 0 or dy != 0:
                out[i] = torch.roll(out[i], shifts=(dy, dx), dims=(-2, -1))
    return out


@torch.no_grad()
def evaluate_split(model: GelNeuroUnifiedSNN, trials: list[dict], device: torch.device):
    model.eval()
    conf_n = np.zeros((3, 3), dtype=int)
    conf_t = np.zeros((3, 3), dtype=int)  # quiet, slide, rotate
    conf_d = np.zeros((4, 4), dtype=int)

    for it in trials:
        c = it["counts"].unsqueeze(0).to(device)
        t_log, d_log, p_log, _, _ = model.predict_all(c, alpha=1.0)
        pn = p_log[0].argmax(-1).cpu()
        pt = t_log[0, :, :3].argmax(-1).cpu()  # 3 active sim classes: quiet, slide, rotate
        pd = d_log[0].argmax(-1).cpu()

        yn, yt, yd = it["y_normal"], it["y_tangent"], it["y_dir"]
        vn = yn != IGNORE
        vt = (yt >= 0) & (yt < 3)
        vd = yd != IGNORE

        conf_n += torch.bincount((yn[vn] * 3 + pn[vn]), minlength=9).reshape(3, 3).numpy()
        conf_t += torch.bincount((yt[vt] * 3 + pt[vt]), minlength=9).reshape(3, 3).numpy()
        conf_d += torch.bincount((yd[vd] * 4 + pd[vd]), minlength=16).reshape(4, 4).numpy()

    return {
        "normal": classification(conf_n, PRESSURE_CLASSES),
        "tangent": classification(conf_t, TANGENT_SIM_CLASSES),
        "direction": classification(conf_d, DIRECTIONS),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/sim/tactile_fem_20261211"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/gelneuro-sim-80d-20261211"))
    parser.add_argument("--bin-ms", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--transition", type=int, default=15)
    parser.add_argument("--epochs", type=int, default=55)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    manifest = json.loads((args.data_dir / "manifest.json").read_text(encoding="utf-8"))
    bin_us = args.bin_ms * 1000
    train_trials, test_trials = [], []
    for row in manifest["trials"]:
        item = load_sim_trial(args.data_dir / row["name"], bin_us)
        (test_trials if item["split"] == "test" else train_trials).append(item)

    print(f"Loaded sim dataset on {device}: train={len(train_trials)} trials, held-out test={len(test_trials)} trials", flush=True)

    # Class weights from training split ONLY (zero test leakage).
    yn_all = torch.cat([it["y_normal"][it["y_normal"] != IGNORE] for it in train_trials])
    yt_all = torch.cat([it["y_tangent"][(it["y_tangent"] >= 0) & (it["y_tangent"] < 3)] for it in train_trials])
    yd_all = torch.cat([it["y_dir"][it["y_dir"] != IGNORE] for it in train_trials])

    wn = torch.bincount(yn_all, minlength=3).float().clamp_min(1.0)
    wn = (wn.sum() / (3.0 * wn)).to(device)
    wt = torch.bincount(yt_all, minlength=3).float().clamp_min(1.0)
    wt = (wt.sum() / (3.0 * wt)).to(device)
    wd = torch.bincount(yd_all, minlength=4).float().clamp_min(1.0)
    wd = (wd.sum() / (4.0 * wd)).to(device)

    model = GelNeuroUnifiedSNN(bin_us=bin_us, include_polarity_traces=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    total_epochs = args.warmup + args.transition + args.epochs
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_epochs, eta_min=1e-4)

    aug_rng = torch.Generator(device=device).manual_seed(args.seed)
    order_rng = np.random.default_rng(args.seed)
    t0 = time.perf_counter()

    for epoch in range(total_epochs):
        if epoch < args.warmup:
            alpha = 0.0
        elif epoch < args.warmup + args.transition:
            alpha = (epoch - args.warmup + 1) / args.transition
        else:
            alpha = 1.0

        model.train()
        perm = order_rng.permutation(len(train_trials))
        ep_losses = []
        for start in range(0, len(perm), 4):
            batch = [train_trials[int(i)] for i in perm[start:start + 4]]
            x, yn, yt, yd = collate_trials(batch, device)
            x = augment_counts(x, aug_rng)

            optimizer.zero_grad(set_to_none=True)
            t_log, d_log, p_log, _, _ = model.predict_all(x, alpha=alpha)

            vn = yn != IGNORE
            vt = (yt >= 0) & (yt < 3)
            vd = yd != IGNORE

            loss_n = F.cross_entropy(p_log[vn], yn[vn], weight=wn) if vn.any() else x.sum() * 0
            loss_t = F.cross_entropy(t_log[vt][:, :3], yt[vt], weight=wt) if vt.any() else x.sum() * 0
            loss_d = F.cross_entropy(d_log[vd], yd[vd], weight=wd) if vd.any() else x.sum() * 0
            spike_pen = 0.02 * F.relu(model.last_activity * model.rate_scale - 4.0).square().mean()

            loss = 2.0 * loss_n + loss_t + 1.2 * loss_d + spike_pen
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            ep_losses.append(float(loss.detach()))
        scheduler.step()

        if epoch == 0 or (epoch + 1) % 10 == 0 or epoch == total_epochs - 1:
            te = evaluate_split(model, test_trials, device)
            print(
                f"epoch={epoch+1:02d}/{total_epochs} alpha={alpha:.2f} loss={np.mean(ep_losses):.4f} | "
                f"TEST normal_f1={te['normal']['macro_f1']:.4f} "
                f"tangent_f1={te['tangent']['macro_f1']:.4f} "
                f"dir_f1={te['direction']['macro_f1']:.4f}",
                flush=True,
            )

    train_s = time.perf_counter() - t0
    model.eval()
    test_fp32 = evaluate_split(model, test_trials, device)
    train_fp32 = evaluate_split(model, train_trials, device)

    quant_model, quant_layers = model.quantized_copy()
    quant_model.eval()
    test_int8 = evaluate_split(quant_model, test_trials, device)
    res_est = model.resource_estimate()

    # Save simulation-domain 80-dim checkpoint (completely separate from real checkpoints!).
    ckpt = {
        "model": {k: v.cpu() for k, v in model.state_dict().items()},
        "bin_us": bin_us,
        "native_feature_step_us": 1_000,
        "kind": "unified-iaf-multitask-80d-sim",
        "domain": "isaacsim-fem-gelneuro",
        "include_polarity_traces": True,
        "feature_dim": 80,
        "input_gain": model.input_gain,
        "trace_tau_ms": [50, 150, 500, 1500],
        "classes": CLASSES,
        "directions": DIRECTIONS,
        "pressure_classes": PRESSURE_CLASSES,
        "train_trials": [it["name"] for it in train_trials],
        "test_trials": [it["name"] for it in test_trials],
    }
    ckpt_path = args.output_dir / "sim-80d.pt"
    torch.save(ckpt, ckpt_path)

    metrics = {
        "checkpoint": str(ckpt_path),
        "device": str(device),
        "train_seconds": round(train_s, 2),
        "train_trials": len(train_trials),
        "test_trials": len(test_trials),
        "speck2f_resource_estimate": res_est,
        "train_fp32": train_fp32,
        "heldout_test_fp32": test_fp32,
        "heldout_test_int8_speck2f": test_int8,
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False))

    print("\n=== SIMULATION 80-DIM ENCODER HELD-OUT TEST SUMMARY ===", flush=True)
    for label, res in (("FP32 (hard spikes)", test_fp32), ("INT8 (Speck2f quantized)", test_int8)):
        print(
            f"  {label:24s} | "
            f"Normal(3-cls) F1={res['normal']['macro_f1']:.4f} Acc={res['normal']['accuracy']:.4f} | "
            f"Tangent(3-cls) F1={res['tangent']['macro_f1']:.4f} Acc={res['tangent']['accuracy']:.4f} | "
            f"SlideDir(4-cls) F1={res['direction']['macro_f1']:.4f} Acc={res['direction']['accuracy']:.4f}",
            flush=True,
        )
    print(f"Saved checkpoint: {ckpt_path} (Speck2f cores={res_est['candidate_cores']})", flush=True)


if __name__ == "__main__":
    main()
