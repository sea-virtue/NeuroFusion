"""Compare count and polarity readouts on the pressure task's recording-level folds."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from ..models.gelneuro_pressure_readout import (
    BIN_US, HISTORY_BINS, PRESSURE_READOUT_KIND, GelNeuroPressureReadout, pressure_features,
)
from .pressure_labels import PRESSURE_CLASSES, prepare_pressure, split_pressure
from .train_gelneuro_unified import classification, IGNORE
from .train_gelneuro_unified_snn import raw_counts
from .validate_gelneuro_pressure import shift_targets


PENALTIES = (0.005, 0.025, 0.1)
LABEL_SHIFTS_MS = (-100, -50, 0, 50, 100)


def load_sequences(data, labels):
    trials, prepared = prepare_pressure(data, labels, BIN_US)
    records = {}
    for trial in trials:
        values, target, _, ends = prepared[trial.name]
        counts = raw_counts(values).sum(dim=(-2, -1))
        # Check that spatial pooling has preserved every native OFF and ON count.
        bins = (trial.events[:, 2] - (ends[0] - BIN_US)) // BIN_US
        keep = (bins >= 0) & (bins < len(ends))
        native = np.bincount(bins[keep] * 2 + trial.events[keep, 3],
                             minlength=2 * len(ends)).reshape(-1, 2)
        if not np.array_equal(native, counts.numpy()):
            raise ValueError(f"Native polarity totals disagree with pooled totals: {trial.name}")
        records[trial.name] = (counts, target)
    return trials, records


def prepared_features(records, use_polarity):
    return {name: (pressure_features(counts, use_polarity), target, counts.sum(-1) > 0)
            for name, (counts, target) in records.items()}


def fit(trials, features, use_polarity, penalty):
    values = torch.cat([features[trial.name][0] for trial in trials]).double()
    target = torch.cat([features[trial.name][1] for trial in trials])
    labeled = target != IGNORE
    values, target = values[labeled], target[labeled]
    weights = 1 / (len(PRESSURE_CLASSES) * target.bincount(minlength=len(PRESSURE_CLASSES))[target])
    model = GelNeuroPressureReadout(use_polarity).double()
    with torch.no_grad():
        model.mean.copy_(values.mean(0))
        model.scale.copy_(values.std(0).clamp_min(0.05))
        model.head.weight.zero_()
        model.head.bias.zero_()
    optimizer = torch.optim.LBFGS(model.head.parameters(), max_iter=80, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = (F.cross_entropy(model.classify_features(values), target, reduction="none") * weights).sum()
        loss = loss + penalty * model.head.weight.square().sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    return model.float().eval()


@torch.inference_mode()
def predictions(model, trials, features):
    return [(target, active, model.classify_features(values).argmax(-1))
            for values, target, active in (features[trial.name] for trial in trials)]


def confusions(rows, shift_ms=0):
    size = len(PRESSURE_CLASSES)
    totals = np.zeros((2, size, size), dtype=int)
    for target, active, predicted in rows:
        target = shift_targets(target, shift_ms * 1000 // BIN_US)
        valid = target != IGNORE
        for i, mask in enumerate((valid, valid & active)):
            encoded = target[mask] * size + predicted[mask]
            totals[i] += torch.bincount(encoded, minlength=size ** 2).reshape(size, size).numpy()
    return totals


def scores(matrices):
    return {key: classification(matrix, PRESSURE_CLASSES)
            for key, matrix in zip(("task", "event_bins"), matrices)}


def choose_penalty(trials, features, use_polarity):
    results = {}
    for penalty in PENALTIES:
        heldout_predictions = []
        for i, trial in enumerate(trials):
            training = trials[:i] + trials[i + 1:]
            model = fit(training, features, use_polarity, penalty)
            heldout_predictions.extend(predictions(model, [trial], features))
        results[penalty] = scores(confusions(heldout_predictions))["task"]["macro_f1"]
    return max(results, key=lambda penalty: (results[penalty], penalty)), results


def evaluate(trials, records, use_polarity):
    features = prepared_features(records, use_polarity)
    heldout_predictions, folds = [], []
    for fold in range(3):
        train, heldout = split_pressure(trials, fold)
        penalty, inner_scores = choose_penalty(train, features, use_polarity)
        model = fit(train, features, use_polarity, penalty)
        rows = predictions(model, heldout, features)
        heldout_predictions.extend(rows)
        folds.append({
            "fold": fold,
            "train_trials": [trial.name for trial in train],
            "heldout_trials": [trial.name for trial in heldout],
            "penalty": penalty,
            "inner_macro_f1": inner_scores,
            **scores(confusions(rows)),
        })
    return {
        **scores(confusions(heldout_predictions)),
        "shift_ms": {shift: scores(confusions(heldout_predictions, shift)) for shift in LABEL_SHIFTS_MS},
        "folds": folds,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/raw/tactile"))
    parser.add_argument("--pressure-labels", type=Path, required=True)
    parser.add_argument("--transfer-labels", type=Path, help="Optional independent recordings for the final readout")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    trials, records = load_sequences(args.data, args.pressure_labels)
    transfer_trials, transfer_records = [], {}
    if args.transfer_labels:
        transfer_trials, transfer_records = load_sequences(args.data, args.transfer_labels)
        if set(records) & set(transfer_records):
            raise ValueError("Transfer recordings overlap the training data")
    args.out.mkdir(parents=True, exist_ok=False)
    report = {
        "bin_us": BIN_US, "history_bins": HISTORY_BINS, "classes": PRESSURE_CLASSES,
        "selection": "Leave one training recording out for L2 selection within each outer fold",
        "source_labels": str(args.pressure_labels),
    }
    for name, use_polarity in (("counts_only", False), ("counts_and_polarity", True)):
        report[name] = evaluate(trials, records, use_polarity)
        print(f"{name}: macro F1 {report[name]['task']['macro_f1']:.4f}", flush=True)
    features = prepared_features(records, use_polarity=True)
    penalty, inner_scores = choose_penalty(trials, features, use_polarity=True)
    final = fit(trials, features, use_polarity=True, penalty=penalty)
    report["final"] = {"train_trials": list(records), "penalty": penalty, "inner_macro_f1": inner_scores}
    if transfer_trials:
        transfer = prepared_features(transfer_records, use_polarity=True)
        transfer_scores = scores(confusions(predictions(final, transfer_trials, transfer)))
        report["transfer"] = {
            "source_labels": str(args.transfer_labels), "test_trials": list(transfer_records), **transfer_scores,
        }
        print(f"transfer: macro F1 {transfer_scores['task']['macro_f1']:.4f}", flush=True)
    with (args.out / "all-data.pt").open("xb") as stream:
        torch.save({"kind": PRESSURE_READOUT_KIND, "bin_us": BIN_US, "history_bins": HISTORY_BINS,
                    "classes": PRESSURE_CLASSES, "use_polarity": True,
                    "model": final.state_dict(), **report["final"]}, stream)
    with (args.out / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
