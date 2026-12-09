"""Analytic 7-DoF RGB-D grasp detector implementing AnyGrasp spatial principles.

Designed behind the ``GraspDetector`` protocol so it runs immediately from simulated or
real RealSense RGB-D point clouds without requiring GraspNet-1Billion checkpoints, while
preserving the exact 7-DoF grasp + geometry/RGB feature contract for temporal tracking.
"""

from collections import deque
from dataclasses import dataclass
import math

import numpy as np

from .postprocess import center_gripper, check_gripper_collision, compute_cog_stability
from .types import GraspPose, GripperGeometry, yaw_to_downward_rotation


@dataclass(frozen=True)
class AnalyticDetectorConfig:
    """Clustering and dense grasp-sampling parameters."""

    # Ignore points below this Z (filters out ground plane & low car deck).
    target_z_min: float = 0.031
    target_z_max: float = 0.160
    # Reject dark neutral chassis/lidar pixels (optional saturation/brightness filter; 0 disables).
    min_color_saturation: float = 0.20
    cluster_radius: float = 0.015
    cluster_color_tol: float = 0.30  # prevent differently colored adjacent objects from merging
    min_cluster_points: int = 12
    max_object_span: float = 0.16
    min_object_span: float = 0.018
    spine_samples: tuple[float, ...] = (-0.28, -0.14, 0.0, 0.14, 0.28)
    yaw_offsets_rad: tuple[float, ...] = (-0.18, 0.0, 0.18)
    depth_offsets_m: tuple[float, ...] = (0.0, -0.005)
    top_n: int = 40


def _rgb_saturation(colors: np.ndarray) -> np.ndarray:
    cmax = colors.max(axis=1)
    cmin = colors.min(axis=1)
    return np.where(cmax > 1e-5, (cmax - cmin) / np.maximum(cmax, 1e-5), 0.0)


def _euclidean_clusters(
    points: np.ndarray,
    colors: np.ndarray,
    radius: float,
    color_tol: float,
    min_points: int,
) -> list[np.ndarray]:
    """Fast grid-hashed BFS color-aware Euclidean clustering (zero external dependency)."""
    if len(points) < min_points:
        return []
    cell = radius
    grid_keys = np.floor(points / cell).astype(np.int64)
    buckets: dict[tuple[int, int, int], list[int]] = {}
    for idx, key in enumerate(grid_keys):
        k = (int(key[0]), int(key[1]), int(key[2]))
        buckets.setdefault(k, []).append(idx)

    visited = np.zeros(len(points), dtype=bool)
    r2 = radius * radius
    c2 = color_tol * color_tol if color_tol > 0.0 else float("inf")
    clusters: list[np.ndarray] = []

    for start in range(len(points)):
        if visited[start]:
            continue
        queue = deque([start])
        visited[start] = True
        members = []
        while queue:
            cur = queue.popleft()
            members.append(cur)
            p = points[cur]
            col = colors[cur]
            gx, gy, gz = int(grid_keys[cur, 0]), int(grid_keys[cur, 1]), int(grid_keys[cur, 2])
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        nbrs = buckets.get((gx + dx, gy + dy, gz + dz))
                        if not nbrs:
                            continue
                        for nb in nbrs:
                            if not visited[nb]:
                                diff = points[nb] - p
                                if float(diff @ diff) <= r2:
                                    cdiff = colors[nb] - col
                                    if float(cdiff @ cdiff) <= c2:
                                        visited[nb] = True
                                        queue.append(nb)
        if len(members) >= min_points:
            clusters.append(np.asarray(members, dtype=np.int64))
    return clusters


def _build_grasp_feature(
    grasp_center: np.ndarray,
    rotation: np.ndarray,
    width: float,
    obj_extents: np.ndarray,
    obj_points: np.ndarray,
    obj_colors: np.ndarray,
    k_cylinder: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """Build an L2-normalized local geometry + cylinder-grouped RGB feature vector.

    Mirrors AnyGrasp Section IV.B.2: concatenates local cylinder-grouped RGB texture
    descriptors, local geometric extents, and grasp width so cosine similarity reliably
    tracks the same grasp on the same colored object across frames.
    """
    local = (obj_points - grasp_center) @ rotation
    radial = np.hypot(local[:, 0], local[:, 1])
    order = np.argsort(radial)
    pick = order[: min(k_cylinder, len(order))]
    cyl_colors = obj_colors[pick]
    mean_rgb = cyl_colors.mean(axis=0).astype(np.float64)
    std_rgb = cyl_colors.std(axis=0).astype(np.float64)
    # Chromaticity (illumination-invariant color cue for robust multi-fish association).
    rgb_sum = max(float(mean_rgb.sum()), 1e-4)
    chroma = mean_rgb / rgb_sum

    # Local offset from object centroid expressed in the object's local grasp frame.
    rel_centroid = (grasp_center - obj_points.mean(axis=0)) @ rotation
    geom_feat = np.array([
        width * 10.0,
        float(obj_extents[0]) * 10.0,
        float(obj_extents[1]) * 10.0,
        float(obj_extents[2]) * 10.0,
        float(rel_centroid[0]) * 20.0,
        float(rel_centroid[1]) * 20.0,
    ], dtype=np.float64)

    # Weight color & chromaticity prominently so similarly shaped fish of distinct colors never swap.
    vec = np.concatenate([
        mean_rgb * 3.0,
        chroma * 4.0,
        std_rgb * 1.0,
        geom_feat * 0.6,
    ])
    norm = float(np.linalg.norm(vec))
    if norm > 1e-8:
        vec = vec / norm
    return vec.astype(np.float32), mean_rgb.astype(np.float32)


class AnalyticAnyGraspDetector:
    """Dense 7-DoF RGB-D grasp detector with AnyGrasp COG scoring, centering, and collision filtering."""

    def __init__(self, config: AnalyticDetectorConfig | None = None):
        self.config = config or AnalyticDetectorConfig()

    def detect(
        self,
        points_world: np.ndarray,
        colors_rgb: np.ndarray,
        gripper: GripperGeometry,
    ) -> list[GraspPose]:
        if len(points_world) == 0:
            return []

        cfg = self.config
        z_mask = (points_world[:, 2] >= cfg.target_z_min) & (points_world[:, 2] <= cfg.target_z_max)
        if cfg.min_color_saturation > 0.0:
            sat = _rgb_saturation(colors_rgb)
            cand_mask = z_mask & (sat >= cfg.min_color_saturation)
        else:
            cand_mask = z_mask

        target_pts = points_world[cand_mask]
        target_cols = colors_rgb[cand_mask]
        if len(target_pts) < cfg.min_cluster_points:
            return []

        clusters = _euclidean_clusters(target_pts, target_cols, cfg.cluster_radius, cfg.cluster_color_tol, cfg.min_cluster_points)
        if not clusters:
            return []

        # Scene obstacle cloud for 3-box collision check (everything below/around targets, excluding the ground noise).
        obstacle_mask = points_world[:, 2] >= 0.008
        scene_obstacles = points_world[obstacle_mask]

        grasps: list[GraspPose] = []
        for idx in clusters:
            obj_pts = target_pts[idx]
            obj_cols = target_cols[idx]
            centroid = obj_pts.mean(axis=0)

            # 2D PCA in XY plane to find fish spine direction (major axis) and grasp waist (minor axis).
            xy = obj_pts[:, :2] - centroid[:2]
            cov = (xy.T @ xy) / max(len(xy) - 1, 1)
            eigvals, eigvecs = np.linalg.eigh(cov)
            major = eigvecs[:, 1]
            # Canonicalize sign so yaw is smooth across small perturbations.
            if major[0] < 0 or (abs(major[0]) < 1e-6 and major[1] < 0):
                major = -major
            base_yaw = math.atan2(float(major[1]), float(major[0]))

            # Compute object dimensions along PCA axes.
            r_obj = yaw_to_downward_rotation(base_yaw)
            local_obj = (obj_pts - centroid) @ r_obj
            extents = np.ptp(local_obj, axis=0)  # (length_x, width_y, height_z)
            length_x, width_y, height_z = float(extents[0]), float(extents[1]), float(extents[2])
            if length_x < cfg.min_object_span or length_x > cfg.max_object_span:
                continue
            if width_y > gripper.max_width - 0.004:
                continue

            # Place nominal TCP grasp height slightly below the top ridge (upper-middle body of the fish).
            z_top = float(np.percentile(obj_pts[:, 2], 95))
            z_bot = float(np.percentile(obj_pts[:, 2], 10))
            grasp_z_nom = max(z_bot + 0.008, z_top - min(0.011, 0.45 * max(height_z, 0.01)))

            # Build obstacle subset excluding points belonging to this target cluster itself.
            for frac in cfg.spine_samples:
                spine_offset = frac * length_x
                for dyaw in cfg.yaw_offsets_rad:
                    yaw = base_yaw + dyaw
                    rot = yaw_to_downward_rotation(yaw)
                    # Measure local cross-section width near this spine station.
                    station_center = np.array([
                        centroid[0] + spine_offset * math.cos(base_yaw),
                        centroid[1] + spine_offset * math.sin(base_yaw),
                        grasp_z_nom,
                    ], dtype=np.float64)
                    loc_slice = (obj_pts - station_center) @ rot
                    slice_mask = np.abs(loc_slice[:, 0]) <= 0.5 * gripper.finger_width_x
                    if int(np.count_nonzero(slice_mask)) < 4:
                        continue
                    local_width = float(np.percentile(loc_slice[slice_mask, 1], 95)
                                        - np.percentile(loc_slice[slice_mask, 1], 5))
                    req_width = float(np.clip(local_width + gripper.width_margin, gripper.min_width, gripper.max_width))
                    if req_width >= gripper.max_width:
                        continue

                    for dz in cfg.depth_offsets_m:
                        t_cand = station_center + np.array([0.0, 0.0, dz], dtype=np.float64)
                        # Geometric base score: prefers wider contact support, perpendicular yaw, and safe width margin.
                        yaw_term = math.cos(dyaw) ** 2
                        width_margin_term = float(np.clip((gripper.max_width - req_width) / gripper.max_width, 0.1, 1.0))
                        density_term = min(1.0, float(np.count_nonzero(slice_mask)) / 18.0)
                        base_score = 0.50 * yaw_term + 0.30 * width_margin_term + 0.20 * density_term

                        feat, mean_rgb = _build_grasp_feature(
                            t_cand, rot, req_width, extents, obj_pts, obj_cols,
                        )
                        cand = GraspPose(
                            rotation=rot,
                            translation=t_cand,
                            width=req_width,
                            score=base_score,
                            base_score=base_score,
                            cog_score=0.0,
                            feature=feat,
                            object_color=mean_rgb,
                            source="analytic_anygrasp",
                        )

                        # AnyGrasp Section IV.D: Gripper-Centering, COG stability weighting, 3-box collision check.
                        cand = center_gripper(cand, obj_pts, gripper)
                        cog_pen = compute_cog_stability(cand, obj_pts)
                        cand.cog_score = cog_pen
                        cand.score = cand.base_score * (1.0 - cog_pen)

                        if check_gripper_collision(cand, scene_obstacles, gripper):
                            grasps.append(cand)

        grasps.sort(key=lambda g: g.score, reverse=True)
        return grasps[: cfg.top_n]
