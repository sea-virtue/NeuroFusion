import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from neurofusion.demos.balloon_grip.pressure import PressureModel
from neurofusion.models.gelneuro_pressure_readout import (
    BIN_US, HISTORY_BINS, PRESSURE_READOUT_KIND, GelNeuroPressureReadout, pressure_features,
)


class PressureReadoutTests(unittest.TestCase):
    def test_same_count_opposite_polarity_changes_only_balance(self):
        on = pressure_features(torch.tensor([[0., 12.]]))
        off = pressure_features(torch.tensor([[12., 0.]]))
        n = len(HISTORY_BINS)
        torch.testing.assert_close(on[:, :n], off[:, :n])
        torch.testing.assert_close(on[:, n:], -off[:, n:])
        self.assertTrue(torch.all(on[:, n:] > 0))

    def test_chunked_prediction_matches_causal_batch(self):
        torch.manual_seed(20)
        model = GelNeuroPressureReadout().eval()
        counts = torch.randint(0, 13, (75, 2)).float()
        with torch.inference_mode():
            full, _ = model(counts)
            history = None
            chunks = []
            for chunk in counts.split([5, 21, 1, 48]):
                logits, history = model(chunk, history)
                chunks.append(logits)
                self.assertLessEqual(len(history), HISTORY_BINS[-1] - 1)
        torch.testing.assert_close(torch.cat(chunks), full)

    def test_demo_uses_counts_and_keeps_history_across_empty_bins(self):
        model = GelNeuroPressureReadout().eval()
        checkpoint = {"kind": PRESSURE_READOUT_KIND, "bin_us": BIN_US,
                      "classes": ("quiet", "press", "release"), "history_bins": HISTORY_BINS,
                      "use_polarity": True, "model": model.state_dict()}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pressure.pt"
            torch.save(checkpoint, path)
            demo = PressureModel(path, confidence=0.55, release_confidence=0.55)
            events = np.array([[127, 0, 501, 0], [70, 2, 600, 1], [23, 3, 900, 1]], dtype=np.int64)
            first = demo.predict(events, 0, BIN_US, 1)
            second = demo.predict(np.empty((0, 4), dtype=np.int64), BIN_US, 2 * BIN_US, 2)
        with torch.inference_mode():
            expected, _ = model(torch.tensor([[1., 2.], [0., 0.]]))
        torch.testing.assert_close(torch.tensor([list(first.probabilities.values()),
                                                 list(second.probabilities.values())]), expected.softmax(-1))
        demo.reset()
        self.assertIsNone(demo.state)
