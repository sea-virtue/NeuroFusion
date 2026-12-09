import unittest

import numpy as np
import torch

from neurofusion.models.events import voxelize
from neurofusion.models.gelneuro_pressure_readout import BIN_US, GelNeuroPressureReadout
from neurofusion.sim.event_camera import (
    DVSEventConfig,
    DVSEventSimulator,
    events_to_polarity_counts,
    render_event_frame,
)


class DVSEventSimulatorTests(unittest.TestCase):
    def test_static_scene_emits_no_events(self):
        sim = DVSEventSimulator(DVSEventConfig(sensor_size=(16, 16), pos_threshold=0.1, neg_threshold=0.1))
        frame = np.full((16, 16, 3), 120, dtype=np.uint8)
        self.assertEqual(len(sim.step(frame, 0)), 0)
        self.assertEqual(len(sim.step(frame, 5_000)), 0)
        self.assertEqual(len(sim.step(frame, 10_000)), 0)

    def test_brightening_emits_on_and_darkening_emits_off(self):
        sim = DVSEventSimulator(DVSEventConfig(
            sensor_size=(16, 16), pos_threshold=0.12, neg_threshold=0.12,
            refractory_us=500, spatial_smooth=False,
        ))
        base = np.full((16, 16, 3), 100, dtype=np.uint8)
        sim.step(base, 0)

        changed = base.copy()
        changed[4:8, 4:8] = 170   # brighten -> ON (1)
        changed[10:14, 10:14] = 45  # darken -> OFF (0)
        events = sim.step(changed, 10_000)

        self.assertEqual(events.dtype, np.int64)
        self.assertEqual(events.shape[1], 4)
        self.assertTrue(np.all(events[1:, 2] >= events[:-1, 2]))
        self.assertTrue(np.all((events[:, 2] > 0) & (events[:, 2] <= 10_000)))

        on_events = events[events[:, 3] == 1]
        off_events = events[events[:, 3] == 0]
        self.assertGreater(len(on_events), 0)
        self.assertGreater(len(off_events), 0)
        self.assertTrue(np.all((on_events[:, 0] >= 4) & (on_events[:, 0] < 8)))
        self.assertTrue(np.all((on_events[:, 1] >= 4) & (on_events[:, 1] < 8)))
        self.assertTrue(np.all((off_events[:, 0] >= 10) & (off_events[:, 0] < 14)))
        self.assertTrue(np.all((off_events[:, 1] >= 10) & (off_events[:, 1] < 14)))

        # Returning to base reverses polarities in the exact same regions.
        rebound = sim.step(base, 20_000)
        rebound_off = rebound[rebound[:, 3] == 0]
        rebound_on = rebound[rebound[:, 3] == 1]
        self.assertTrue(np.all((rebound_off[:, 0] >= 4) & (rebound_off[:, 0] < 8)))
        self.assertTrue(np.all((rebound_on[:, 0] >= 10) & (rebound_on[:, 0] < 14)))

    def test_output_feeds_voxelize_and_pressure_readout(self):
        sim = DVSEventSimulator(DVSEventConfig(sensor_size=(128, 128), pos_threshold=0.1, neg_threshold=0.1))
        base = np.full((128, 128, 3), 90, dtype=np.uint8)
        sim.step(base, 0)
        pressed = base.copy()
        pressed[40:88, 40:88] = 180
        events = sim.step(pressed, 10_000)

        voxels = voxelize([events], start_us=0, end_us=10_001, sensor_size=(128, 128))
        self.assertEqual(tuple(voxels.shape), (1, 8, 32, 32))
        self.assertGreater(float(voxels.sum()), 0.0)

        counts = events_to_polarity_counts(events, start_us=0, end_us=30_000, bin_us=BIN_US)
        self.assertEqual(counts.shape, (3, 2))
        self.assertGreater(int(counts[0, 1]), 0)
        model = GelNeuroPressureReadout().eval()
        with torch.inference_mode():
            logits, history = model(torch.from_numpy(counts).float())
        self.assertEqual(tuple(logits.shape), (3, 3))
        self.assertTrue(torch.isfinite(logits).all())
        self.assertEqual(history.shape[1], 2)

        img = render_event_frame(events)
        self.assertEqual(img.shape, (128, 128, 3))
        self.assertEqual(img.dtype, np.uint8)
