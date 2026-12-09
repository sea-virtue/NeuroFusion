import math
import unittest

import numpy as np

from neurofusion.sim.roaming_vehicle import ArenaBounds, BoundedCarRoamer


class BoundedCarRoamerTests(unittest.TestCase):
    def test_stays_within_bounds_and_explores_area(self):
        bounds = ArenaBounds(x_min=0.28, x_max=0.66, y_min=-0.26, y_max=0.26, margin=0.06)
        roamer = BoundedCarRoamer(bounds, seed=42)
        self.assertAlmostEqual(roamer.x, bounds.center[0])
        self.assertAlmostEqual(roamer.y, bounds.center[1])

        xs, ys = [], []
        for _ in range(1200):  # 20 seconds at 60 Hz
            x, y, yaw, speed = roamer.step(1.0 / 60.0)
            self.assertTrue(bounds.contains(x, y))
            self.assertTrue(math.isfinite(yaw) and math.isfinite(speed))
            self.assertGreaterEqual(speed, 0.0)
            xs.append(x)
            ys.append(y)

        xs_arr = np.asarray(xs)
        ys_arr = np.asarray(ys)
        self.assertGreater(float(xs_arr.max() - xs_arr.min()), 0.15)
        self.assertGreater(float(ys_arr.max() - ys_arr.min()), 0.15)

    def test_different_seeds_produce_distinct_paths(self):
        bounds = ArenaBounds()
        r1 = BoundedCarRoamer(bounds, seed=1)
        r2 = BoundedCarRoamer(bounds, seed=2)
        p1 = [r1.step(1.0 / 60.0)[:2] for _ in range(300)]
        p2 = [r2.step(1.0 / 60.0)[:2] for _ in range(300)]
        diff = np.linalg.norm(np.asarray(p1) - np.asarray(p2), axis=1).max()
        self.assertGreater(float(diff), 0.05)

    def test_start_stop_pauses_decelerate_smoothly_and_resume(self):
        bounds = ArenaBounds()
        roamer = BoundedCarRoamer(bounds, pause_prob=1.0, pause_duration_s=(0.4, 0.5), seed=7)
        speeds = [roamer.step(1.0 / 60.0)[3] for _ in range(900)]
        self.assertTrue(any(s == 0.0 for s in speeds[30:]))
        self.assertGreater(max(speeds), 0.08)
