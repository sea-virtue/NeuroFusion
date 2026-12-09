"""Core data contracts and swappable detector protocol for 7-DoF dynamic grasping."""

from dataclasses import dataclass
import math
from typing import Protocol

import numpy as np


def yaw_to_downward_rotation(yaw: float) -> np.ndarray:
    """Build a right-handed 3x3 world rotation for a downward-pointing gripper.

    Matches our assembled RH-P12-RN gripper convention at Ready Pose (yaw = 0):
      - local +X: along object long axis  (cos(yaw), sin(yaw), 0)
      - local +Y: finger opening/closing  (sin(yaw), -cos(yaw), 0)
      - local +Z: approach downward       (0, 0, -1)
    """
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([
        [c, s, 0.0],
        [s, -c, 0.0],
        [0.0, 0.0, -1.0],
    ], dtype=np.float64)


def rotation_to_yaw(rotation: np.ndarray) -> float:
    """Extract gripper yaw angle around world +Z from a downward gripper rotation matrix."""
    return math.atan2(float(rotation[1, 0]), float(rotation[0, 0]))


def symmetric_yaw_error(yaw_a: float, yaw_b: float) -> float:
    """Parallel-jaw grippers are 180-degree symmetric around their approach axis."""
    diff = (yaw_a - yaw_b + math.pi) % (2.0 * math.pi) - math.pi
    if diff > 0.5 * math.pi:
        diff -= math.pi
    elif diff < -0.5 * math.pi:
        diff += math.pi
    return diff


@dataclass(frozen=True)
class GripperGeometry:
    """Simplified 3-box parallel-jaw gripper geometry matching AnyGrasp Section IV.D.

    All coordinates are in the TCP frame where:
      - origin = midpoint between fingertip gelpad centers
      - +Z     = downward approach direction
      - Y      = finger opening / closing axis
      - X      = finger width axis (perpendicular to closing motion)
    """

    max_width: float = 0.078
    min_width: float = 0.006
    finger_thickness_y: float = 0.018
    finger_width_x: float = 0.032
    finger_length_z: float = 0.044
    finger_tip_below_tcp_z: float = 0.016
    palm_width_y: float = 0.112
    palm_depth_x: float = 0.048
    palm_height_z: float = 0.042
    width_margin: float = 0.014
    collision_clearance: float = 0.002


@dataclass(frozen=True)
class CameraObservation:
    """Single aligned RGB-D frame from a RealSense-like depth camera."""

    rgb: np.ndarray  # (H, W, 3) uint8
    depth: np.ndarray  # (H, W) float32 depth along optical Z (meters)
    intrinsics: np.ndarray  # (3, 3) pinhole K matrix
    extrinsics_world_from_cam: np.ndarray  # (4, 4) T_world_cam
    timestamp_s: float
    name: str = "realsense"
    convention: str = "ros"  # "ros" (+X right, +Y down, +Z forward) or "usd" (+X right, +Y up, -Z forward)


@dataclass
class GraspPose:
    """7-DoF parallel-jaw grasp G = [R, t, w] plus scoring and temporal-association features."""

    rotation: np.ndarray  # (3, 3) world rotation (col0=+X, col1=+Y closing, col2=+Z approach)
    translation: np.ndarray  # (3,) world TCP grasp center (meters)
    width: float  # required gripper opening width (meters)
    score: float  # final grasp quality score (incorporating COG stability)
    base_score: float  # geometric grasp quality before COG weighting
    cog_score: float  # normalized vertical/lateral distance penalty to object COG in [0, 1)
    feature: np.ndarray  # L2-normalized descriptor (geometry + local RGB) for temporal association
    object_color: np.ndarray  # (3,) mean RGB in [0, 1] of the grasped region
    source: str = "analytic"

    @property
    def yaw(self) -> float:
        return rotation_to_yaw(self.rotation)

    def copy(self) -> "GraspPose":
        return GraspPose(
            rotation=self.rotation.copy(),
            translation=self.translation.copy(),
            width=float(self.width),
            score=float(self.score),
            base_score=float(self.base_score),
            cog_score=float(self.cog_score),
            feature=self.feature.copy(),
            object_color=self.object_color.copy(),
            source=self.source,
        )


class GraspDetector(Protocol):
    """Pluggable interface so analytic and future learned GSNet/AnyGrasp models share one contract."""

    def detect(
        self,
        points_world: np.ndarray,
        colors_rgb: np.ndarray,
        gripper: GripperGeometry,
    ) -> list[GraspPose]:
        ...
