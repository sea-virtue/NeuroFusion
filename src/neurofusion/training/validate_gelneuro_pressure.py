"""Rescore held-out pressure folds after shifting the reviewed phase labels."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ..models.gelneuro_unified_snn import GelNeuroUnifiedSNN
from .pressure_labels import PRESSURE_CLASSES, prepare_pressure, split_pressure
from .train_gelneuro_temporal import configure_device
from .train_gelneuro_unified import IGNORE, classification
from .train_gelneuro_unified_snn import evaluate_pressure, raw_counts


def shift_targets(target, bins):
    """Shift labels on the original time grid without wrapping around either edge."""
    if bins == 0:
        return target
    shifted = torch.full_like(target, IGNORE)
    if bins > 0:
        shifted[bins:] = target[:-bins]
    else:
        shifted[:bins] = target[-bins:]
    return shifted


def evaluate_folds(data, labels, checkpoints, shifts_ms, device):
    device = configure_device(device, 4)
    paths = [checkpoints / f"fold{fold}" for fold in range(3)]
    reports = [json.loads(path.with_suffix(".json").read_text()) for path in paths]
    bin_us = reports[0]["config"]["bin_ms"] * 1000
    if 0 not in shifts_ms or any(shift * 1000 % bin_us for shift in shifts_ms):
        raise ValueError("Shifts must include zero and be integer multiples of the checkpoint bin width")
    trials, sequences = prepare_pressure(data, labels, bin_us)
    counts = {name: (raw_counts(values), target, direction, ends)
              for name, (values, target, direction, ends) in sequences.items()}
    metric_names = ("task", "event_bins")
    confusions = {
        shift: {key: np.zeros((len(PRESSURE_CLASSES), len(PRESSURE_CLASSES)), dtype=int)
                for key in metric_names}
        for shift in shifts_ms
    }

    for fold, (path, report) in enumerate(zip(paths, reports)):
        train, heldout = split_pressure(trials, fold)
        if (report["fold"] != fold or report["config"]["bin_ms"] * 1000 != bin_us or
                set(report["train_trials"]) != {trial.name for trial in train} or
                set(report["heldout_trials"]) != {trial.name for trial in heldout}):
            raise ValueError(f"Training and holdout recordings do not match {path.name}")
        checkpoint = torch.load(path.with_suffix(".pt"), map_location="cpu", weights_only=True)
        if (checkpoint["kind"] != "unified-iaf-pressure" or
                tuple(checkpoint["classes"]) != PRESSURE_CLASSES or checkpoint["bin_us"] != bin_us):
            raise ValueError(f"Unexpected pressure checkpoint configuration in {path.name}")
        model = GelNeuroUnifiedSNN.from_checkpoint(checkpoint, bin_us).to(device).eval()
        for shift, matrices in confusions.items():
            bins = shift * 1000 // bin_us
            shifted = {}
            has_events = False
            for trial in heldout:
                values, target, direction, ends = counts[trial.name]
                target = shift_targets(target, bins)
                valid = target != IGNORE
                if not valid.any():
                    raise ValueError(f"Shift {shift} ms leaves no labeled bins in {trial.name}")
                has_events |= bool((valid & values.flatten(1).any(1)).any())
                shifted[trial.name] = values, target, direction, ends
            if not has_events:
                raise ValueError(f"Shift {shift} ms leaves no labeled event bins in {path.name}")
            metrics = evaluate_pressure(model, heldout, shifted, device)
            for key in metric_names:
                if shift == 0 and metrics[key]["confusion"] != report[key]["confusion"]:
                    raise ValueError(f"Unshifted predictions do not reproduce {path.name} {key}")
                matrices[key] += metrics[key]["confusion"]
    return {
        "bin_us": bin_us,
        "recordings": len(trials),
        "positive_shift": "Move label intervals later while leaving model inputs unchanged",
        "by_shift_ms": {shift: {key: classification(matrix, PRESSURE_CLASSES)
                                for key, matrix in matrices.items()}
                        for shift, matrices in confusions.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/raw/tactile"))
    parser.add_argument("--pressure-labels", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--shifts-ms", type=int, nargs="+", default=[-100, -50, 0, 50, 100])
    args = parser.parse_args()
    report = evaluate_folds(args.data, args.pressure_labels, args.checkpoints,
                            args.shifts_ms, args.device)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    for shift, metrics in report["by_shift_ms"].items():
        print(f"{shift:+d} ms: macro F1 {metrics['task']['macro_f1']:.4f}, "
              f"event-bin macro F1 {metrics['event_bins']['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
