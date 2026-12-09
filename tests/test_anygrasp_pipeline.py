import math
import unittest

import numpy as np

from neurofusion.grasp import (
    AnalyticAnyGraspDetector,
    AnalyticDetectorConfig,
    CameraObservation,
    DynamicGraspConfig,
    DynamicGraspPlanner,
    GraspPhase,
    GripperGeometry,
    TemporalGraspTracker,
    TrackerConfig,
    center_gripper,
    check_gripper_collision,
    fuse_pointclouds,
    rgbd_to_world_pointcloud,
)
from neurofusion.grasp.types import yaw_to_downward_rotation
from neurofusion.sim.franka_ik import FrankaDifferentialIK, shift_jacobian_to_tcp


def _synthetic_fish_cloud(center, yaw, rgb, n_long=14, n_ring=10):
    """Generate a synthetic flattened-spindle fish surface point cloud in world coordinates."""
    pts = []
    c, s = math.cos(yaw), math.sin(yaw)
    for u in np.linspace(-0.035, 0.035, n_long):
        env = max(0.25, math.cos(u / 0.038 * math.pi * 0.5))
        hy = 0.013 * env
        hz = 0.014 * env
        for th in np.linspace(0.0, 2.0 * math.pi, n_ring, endpoint=False):
            lx = u
            ly = hy * math.cos(th)
            lz = 0.014 + hz * math.sin(th)
            wx = center[0] + c * lx - s * ly
            wy = center[1] + s * lx + c * ly
            wz = center[2] + lz
            pts.append((wx, wy, wz))
    pts_arr = np.asarray(pts, dtype=np.float64)
    cols_arr = np.tile(np.asarray(rgb, dtype=np.float32), (len(pts_arr), 1))
    return pts_arr, cols_arr


class AnyGraspPipelineTests(unittest.TestCase):
    def test_rgbd_backprojection_and_voxel_fusion(self):
        # Overhead ROS camera at (0.45, 0.0, 1.0) looking straight down along +Z_cam = -Z_world.
        t_wc = np.array([
            [1.0, 0.0, 0.0, 0.45],
            [0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 1.0],
            [0.0, 0.0, 0.0, 1.0],
        ])
        k = np.array([[500.0, 0.0, 16.0], [0.0, 500.0, 16.0], [0.0, 0.0, 1.0]])
        depth = np.full((32, 32), 0.95, dtype=np.float32)  # plane at z = 0.05 m
        rgb = np.full((32, 32, 3), [240, 80, 50], dtype=np.uint8)
        obs = CameraObservation(rgb=rgb, depth=depth, intrinsics=k, extrinsics_world_from_cam=t_wc, timestamp_s=0.0)

        pts, cols = rgbd_to_world_pointcloud(obs, stride=1)
        self.assertEqual(len(pts), 32 * 32)
        np.testing.assert_allclose(pts[:, 2], 0.05, atol=1e-5)
        self.assertAlmostEqual(float(pts[:, 0].mean()), 0.45, delta=0.005)

        fused_pts, fused_cols = fuse_pointclouds([(pts, cols), (pts, cols)], voxel_size=0.004)
        self.assertGreater(len(fused_pts), 10)
        self.assertLessEqual(len(fused_pts), len(pts))
        self.assertAlmostEqual(float(fused_cols[:, 0].mean()), 240.0 / 255.0, delta=0.01)

    def test_detector_postprocessing_and_collision_rejection(self):
        gripper = GripperGeometry()
        detector = AnalyticAnyGraspDetector(AnalyticDetectorConfig())
        pts, cols = _synthetic_fish_cloud(center=(0.45, 0.02, 0.026), yaw=0.35, rgb=(0.95, 0.35, 0.20))

        grasps = detector.detect(pts, cols, gripper)
        self.assertGreater(len(grasps), 0)
        top = grasps[0]
        # Top grasp should align closely with the fish COG and narrow waist width (~26 mm + margin).
        self.assertLess(float(np.linalg.norm(top.translation[:2] - np.array([0.45, 0.02]))), 0.020)
        self.assertLess(top.width, 0.055)
        self.assertTrue(check_gripper_collision(top, pts, gripper))

        # Place an explicit obstacle right inside the right finger volume -> must fail collision check.
        right_finger_pt = top.translation + top.rotation[:, 1] * (0.5 * top.width + 0.008)
        obstacle = np.tile(right_finger_pt, (8, 1))
        self.assertFalse(check_gripper_collision(top, obstacle, gripper))

        # Gripper centering shifts an off-center grasp back toward the fish waist midline.
        off = top.copy()
        off.translation = top.translation + top.rotation[:, 1] * 0.012
        centered = center_gripper(off, pts, gripper)
        err_before = abs(float(np.dot(off.translation - np.array([0.45, 0.02, off.translation[2]]), top.rotation[:, 1])))
        err_after = abs(float(np.dot(centered.translation - np.array([0.45, 0.02, centered.translation[2]]), top.rotation[:, 1])))
        self.assertLess(err_after, err_before)

    def test_temporal_tracker_stays_locked_on_same_color_and_predicts_momentum(self):
        gripper = GripperGeometry()
        detector = AnalyticAnyGraspDetector(AnalyticDetectorConfig())
        tracker = TemporalGraspTracker(TrackerConfig(prediction_horizon_s=0.15))

        # Two fish moving side-by-side in +X at 0.12 m/s with distinct colors (orange vs cyan).
        vx = 0.12
        first_color = None
        last_matched = None
        last_pred = None
        for step in range(8):
            t = step * 0.05
            p1, c1 = _synthetic_fish_cloud((0.36 + vx * t, -0.024, 0.026), 0.0, (0.95, 0.32, 0.18))
            p2, c2 = _synthetic_fish_cloud((0.36 + vx * t, +0.024, 0.026), 0.0, (0.12, 0.72, 0.85))
            pts = np.concatenate([p1, p2], axis=0)
            cols = np.concatenate([c1, c2], axis=0)
            cands = detector.detect(pts, cols, gripper)
            matched, pred = tracker.update(cands, timestamp_s=t)
            self.assertIsNotNone(matched)
            if first_color is None:
                first_color = matched.object_color.copy()
            else:
                # Must stay locked on the same colored fish (no correspondence switch).
                self.assertLess(float(np.linalg.norm(matched.object_color - first_color)), 0.25)
            last_matched, last_pred = matched, pred

        # Predicted future X must lead current matched X along +X motion direction.
        self.assertGreater(last_pred.translation[0], last_matched.translation[0] + 0.008)

    def test_dynamic_planner_algorithm1_lifecycle(self):
        gripper = GripperGeometry()
        detector = AnalyticAnyGraspDetector(AnalyticDetectorConfig())
        planner = DynamicGraspPlanner(config=DynamicGraspConfig(
            mode="catch", min_dwell_s=0.10,
            descend_timeout_s=0.1, close_duration_s=0.1, lift_duration_s=0.1,
            bin_duration_s=0.1, release_duration_s=0.1,
        ))
        pts, cols = _synthetic_fish_cloud((0.45, 0.0, 0.026), 0.0, (0.95, 0.35, 0.20))
        cands = detector.detect(pts, cols, gripper)

        # Far away -> enters PREGRASP_SERVO
        cmd = planner.step(0.0, np.array([0.45, 0.0, 0.35]), yaw_to_downward_rotation(0.0), cands)
        self.assertEqual(cmd.phase, GraspPhase.PREGRASP_SERVO)

        # Enter trigger envelope -> dwell starts, must stay in PREGRASP_SERVO until min_dwell_s elapses.
        near_pos = cmd.predicted_grasp.translation + np.array([0.0, 0.0, 0.045])
        cmd = planner.step(0.05, near_pos, yaw_to_downward_rotation(0.0), cands)
        self.assertEqual(cmd.phase, GraspPhase.PREGRASP_SERVO)
        cmd = planner.step(0.16, near_pos, yaw_to_downward_rotation(0.0), cands)
        self.assertEqual(cmd.phase, GraspPhase.DESCEND_GRASP)

        # Reach grasp point -> CLOSE_GRIPPER -> LIFT -> MOVE_TO_BIN -> RELEASE -> READY
        cmd = planner.step(0.20, cmd.target_pos, cmd.target_rot, cands)
        self.assertEqual(cmd.phase, GraspPhase.CLOSE_GRIPPER)
        cmd = planner.step(0.35, cmd.target_pos, cmd.target_rot, [])
        self.assertEqual(cmd.phase, GraspPhase.LIFT)
        cmd = planner.step(0.50, np.array([0.45, 0.0, 0.28]), cmd.target_rot, [])
        self.assertEqual(cmd.phase, GraspPhase.MOVE_TO_BIN)
        cmd = planner.step(0.65, np.asarray(planner.config.bin_xyz), cmd.target_rot, [])
        self.assertEqual(cmd.phase, GraspPhase.RELEASE)
        cmd = planner.step(0.85, np.asarray(planner.config.bin_xyz), cmd.target_rot, [])
        self.assertEqual(cmd.phase, GraspPhase.READY)
        self.assertEqual(planner.completed_cycles, 1)

        # Track-only mode stays in PREGRASP_SERVO indefinitely without descending.
        track_planner = DynamicGraspPlanner(config=DynamicGraspConfig(mode="track", min_dwell_s=0.0))
        for k in range(5):
            t_cmd = track_planner.step(k * 0.1, near_pos, yaw_to_downward_rotation(0.0), cands)
            self.assertEqual(t_cmd.phase, GraspPhase.PREGRASP_SERVO)

    def test_wrist_limit_180_symmetric_unwind(self):
        gripper = GripperGeometry()
        detector = AnalyticAnyGraspDetector(AnalyticDetectorConfig())
        planner = DynamicGraspPlanner(config=DynamicGraspConfig(mode="track"))
        pts, cols = _synthetic_fish_cloud((0.45, 0.0, 0.026), 0.0, (0.95, 0.35, 0.20))
        cands = detector.detect(pts, cols, gripper)
        near_pos = np.array([0.45, 0.0, 0.095])

        # Normal wrist angle -> no unwind triggered.
        cmd = planner.step(0.0, near_pos, yaw_to_downward_rotation(0.0), cands, q7_rad=0.5, q7_to_yaw_sign=-1.0)
        self.assertFalse(cmd.is_unwinding)

        # Approaching +2.30 rad limit -> triggers unwind spinning tcp_yaw positively (driving q7 downward).
        cmd = planner.step(0.05, near_pos, yaw_to_downward_rotation(0.0), cands, q7_rad=2.35, q7_to_yaw_sign=-1.0)
        self.assertTrue(cmd.is_unwinding)
        cmd_yaw = math.atan2(float(cmd.target_rot[1, 0]), float(cmd.target_rot[0, 0]))
        self.assertGreater(cmd_yaw, math.radians(50.0))

        # Still mid-flip (q7=0.5 rad) -> stays unwinding.
        cmd = planner.step(0.10, near_pos, yaw_to_downward_rotation(1.2), cands, q7_rad=0.5, q7_to_yaw_sign=-1.0)
        self.assertTrue(cmd.is_unwinding)

        # Past opposite-half release threshold (q7=-0.30 rad) -> releases cleanly back to shortest-turn tracking.
        cmd = planner.step(0.15, near_pos, yaw_to_downward_rotation(2.4), cands, q7_rad=-0.30, q7_to_yaw_sign=-1.0)
        self.assertFalse(cmd.is_unwinding)

    def test_multiview_grid_and_depth_colorize(self):
        from neurofusion.sim.multiview import colorize_depth, compose_multiview_grid

        depth = np.linspace(0.3, 1.2, 64 * 48, dtype=np.float32).reshape(48, 64)
        d_rgb = colorize_depth(depth)
        self.assertEqual(d_rgb.shape, (48, 64, 3))
        self.assertEqual(d_rgb.dtype, np.uint8)
        grid = compose_multiview_grid({
            "Main": np.zeros((120, 160, 3), dtype=np.uint8),
            "Depth": d_rgb,
            "Wrist": np.full((120, 160, 3), 120, dtype=np.uint8),
        }, tile_size=(160, 120))
        self.assertEqual(grid.shape, (240, 320, 3))

    def test_differential_ik_moves_toward_target_and_shifts_jacobian(self):
        j_link8 = np.zeros((6, 7), dtype=np.float64)
        j_link8[:3, :3] = np.eye(3)
        j_link8[3:6, 3:6] = np.eye(3)
        j_tcp = shift_jacobian_to_tcp(j_link8, np.array([0.0, 0.0, -0.15]))
        # Rotation around X (col 3) with r=(0,0,-0.15) produces +0.15 linear velocity in Y.
        self.assertAlmostEqual(float(j_tcp[1, 3]), 0.15, places=6)

        ik = FrankaDifferentialIK()
        q0 = np.array([0.0, -0.35, 0.0, -2.05, 0.0, 1.70, 0.7854])
        q1 = ik.step(
            q0, np.array([0.45, 0.0, 0.30]), yaw_to_downward_rotation(0.0),
            j_tcp, np.array([0.50, 0.0, 0.25]), yaw_to_downward_rotation(0.0), dt=0.05,
        )
        self.assertEqual(q1.shape, (7,))
        self.assertGreater(q1[0], q0[0])
        self.assertLess(q1[2], q0[2])
