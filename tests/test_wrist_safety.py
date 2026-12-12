"""Unit tests for the reusable WristSafetyLayer."""

import math
import unittest

import numpy as np

from neurofusion.sim.wrist_safety import WristSafetyConfig, WristSafetyLayer


class WristSafetyLayerTests(unittest.TestCase):
    def test_workspace_clamp_and_180_symmetry(self):
        layer = WristSafetyLayer(WristSafetyConfig())
        # Target below tray Z floor -> clamped to pos_min[2] = 0.044
        cmd = layer.filter_cos2_sin2(
            raw_target_pos=np.array([0.45, 0.0, 0.010]),
            cos2_yaw=math.cos(2.0 * (math.pi + 0.1)),
            sin2_yaw=math.sin(2.0 * (math.pi + 0.1)),
            tcp_pos=np.array([0.45, 0.0, 0.050]),
            tcp_yaw=0.0,
            q7_rad=0.2,
            q7_to_yaw_sign=-1.0,
        )
        self.assertAlmostEqual(float(cmd.target_pos[2]), 0.044, places=5)
        self.assertFalse(cmd.is_unwinding)
        # 180-deg symmetry picks +0.1 rad instead of spinning pi+0.1 rad
        self.assertAlmostEqual(cmd.desired_yaw_rad, 0.1, places=4)

    def test_anti_windup_triggers_clearance_lift_and_releases(self):
        layer = WristSafetyLayer(WristSafetyConfig())
        # Near +2.35 rad q7 limit -> triggers unwind AND lifts Z to clearance_z_min
        cmd = layer.filter_command(
            raw_target_pos=np.array([0.45, 0.0, 0.050]),
            raw_target_yaw=0.0,
            tcp_pos=np.array([0.45, 0.0, 0.050]),
            tcp_yaw=0.0,
            q7_rad=2.35,
            q7_to_yaw_sign=-1.0,
        )
        self.assertTrue(cmd.is_unwinding)
        self.assertTrue(cmd.clearance_active)
        self.assertGreaterEqual(float(cmd.target_pos[2]), 0.082 - 1e-6)
        self.assertGreater(cmd.desired_yaw_rad, math.radians(50.0))
        self.assertEqual(layer.unwind_count, 1)

        # Past release threshold on opposite side -> stops unwinding and descends smoothly
        cmd2 = layer.filter_command(
            raw_target_pos=np.array([0.45, 0.0, 0.050]),
            raw_target_yaw=0.0,
            tcp_pos=np.array([0.45, 0.0, 0.082]),
            tcp_yaw=0.0,
            q7_rad=-0.30,
            q7_to_yaw_sign=-1.0,
            dt=1.0 / 60.0,
        )
        self.assertFalse(cmd2.is_unwinding)
        # Smooth descent rate limit keeps Z moving gently downward rather than snapping instantaneously
        self.assertGreater(float(cmd2.target_pos[2]), 0.050)
        self.assertLess(float(cmd2.target_pos[2]), 0.082)


if __name__ == "__main__":
    unittest.main()
