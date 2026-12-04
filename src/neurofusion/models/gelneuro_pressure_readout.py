"""Causal host-side pressure classification from GelNeuro ON/OFF counts."""

import torch
from torch import nn


PRESSURE_READOUT_KIND = "gelneuro-pressure-polarity"
BIN_US = 10_000
HISTORY_BINS = (1, 3, 6, 12, 20, 35)


def pressure_features(counts, use_polarity=True):
    """Summarize the current and previous bins in OFF, ON order."""
    if counts.ndim != 2 or counts.shape[1] != 2 or not len(counts):
        raise ValueError("Expected nonempty [time, 2] OFF/ON counts")
    cumulative = torch.cat((counts.new_zeros(1, 2), counts.cumsum(0)), dim=0)
    ends = torch.arange(1, len(counts) + 1, device=counts.device)
    widths = torch.tensor(HISTORY_BINS, device=counts.device)
    starts = (ends[:, None] - widths).clamp_min(0)
    totals = cumulative[ends, None, :] - cumulative[starts]
    activity = totals.sum(-1)
    rates = activity.log1p()
    if not use_polarity:
        return rates
    balance = (totals[..., 1] - totals[..., 0]) / (activity + 6)
    return torch.cat((rates, balance), dim=1)


class GelNeuroPressureReadout(nn.Module):
    bin_us = BIN_US

    def __init__(self, use_polarity=True):
        super().__init__()
        self.use_polarity = use_polarity
        width = len(HISTORY_BINS) * (2 if use_polarity else 1)
        self.register_buffer("mean", torch.zeros(width))
        self.register_buffer("scale", torch.ones(width))
        self.head = nn.Linear(width, 3)

    @classmethod
    def from_checkpoint(cls, checkpoint):
        if (checkpoint["kind"] != PRESSURE_READOUT_KIND or checkpoint["bin_us"] != BIN_US or
                tuple(checkpoint["history_bins"]) != HISTORY_BINS):
            raise ValueError("Unsupported GelNeuro pressure readout configuration")
        model = cls(use_polarity=checkpoint["use_polarity"])
        model.load_state_dict(checkpoint["model"])
        return model

    def classify_features(self, features):
        return self.head((features - self.mean) / self.scale)

    def forward(self, counts, history=None):
        """Return three logits per current bin and the bounded streaming history."""
        if not len(counts):
            raise ValueError("At least one current bin is required")
        series = counts if history is None else torch.cat((history, counts))
        features = pressure_features(series, self.use_polarity)
        logits = self.classify_features(features[-len(counts):])
        return logits, series[-(HISTORY_BINS[-1] - 1):].detach()
