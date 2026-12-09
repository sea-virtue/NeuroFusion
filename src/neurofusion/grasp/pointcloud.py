"""RGB-D pinhole back-projection and multi-camera voxel point cloud fusion."""

from typing import Sequence

import numpy as np

from .types import CameraObservation


_USD_TO_ROS = np.diag([1.0, -1.0, -1.0, 1.0])


def usd_camera_to_ros_extrinsics(t_world_from_usd_cam: np.ndarray) -> np.ndarray:
    """Convert a USD camera pose (+X right, +Y up, -Z forward) to ROS optical (+X right, +Y down, +Z forward)."""
    return np.asarray(t_world_from_usd_cam, dtype=np.float64) @ _USD_TO_ROS


def rgbd_to_world_pointcloud(
    obs: CameraObservation,
    *,
    min_depth: float = 0.08,
    max_depth: float = 2.50,
    stride: int = 2,
    workspace_min: tuple[float, float, float] | None = None,
    workspace_max: tuple[float, float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Back-project an aligned RGB-D frame into world-frame (points [N, 3], colors [N, 3] in [0, 1])."""
    depth = np.asarray(obs.depth, dtype=np.float32)
    rgb = np.asarray(obs.rgb)
    if depth.ndim != 2 or rgb.ndim != 3 or rgb.shape[:2] != depth.shape:
        raise ValueError(f"Mismatched RGB {rgb.shape} and depth {depth.shape}")
    if stride < 1:
        raise ValueError("stride must be >= 1")

    h, w = depth.shape
    v_idx = np.arange(0, h, stride, dtype=np.float64)
    u_idx = np.arange(0, w, stride, dtype=np.float64)
    uu, vv = np.meshgrid(u_idx, v_idx)

    d_sub = depth[::stride, ::stride].astype(np.float64)
    rgb_sub = rgb[::stride, ::stride, :3].astype(np.float32)
    if rgb_sub.max(initial=0.0) > 1.5:
        rgb_sub = rgb_sub * (1.0 / 255.0)

    valid = np.isfinite(d_sub) & (d_sub >= min_depth) & (d_sub <= max_depth)
    if not np.any(valid):
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.float32)

    k = np.asarray(obs.intrinsics, dtype=np.float64)
    fx, fy, cx, cy = k[0, 0], k[1, 1], k[0, 2], k[1, 2]
    z = d_sub[valid]
    x = (uu[valid] - cx) * z / fx
    y = (vv[valid] - cy) * z / fy
    pts_cam = np.column_stack((x, y, z))

    t_wc = np.asarray(obs.extrinsics_world_from_cam, dtype=np.float64)
    if obs.convention == "usd":
        t_wc = usd_camera_to_ros_extrinsics(t_wc)
    elif obs.convention != "ros":
        raise ValueError(f"Unsupported camera convention: {obs.convention}")

    pts_world = pts_cam @ t_wc[:3, :3].T + t_wc[:3, 3]
    cols = rgb_sub[valid]

    if workspace_min is not None and workspace_max is not None:
        wmin = np.asarray(workspace_min, dtype=np.float64)
        wmax = np.asarray(workspace_max, dtype=np.float64)
        inside = np.all((pts_world >= wmin) & (pts_world <= wmax), axis=1)
        pts_world = pts_world[inside]
        cols = cols[inside]

    return pts_world, cols


def fuse_pointclouds(
    clouds: Sequence[tuple[np.ndarray, np.ndarray]],
    voxel_size: float = 0.004,
) -> tuple[np.ndarray, np.ndarray]:
    """Merge multi-camera point clouds and apply voxel-grid downsampling (matching AnyGrasp 4-5 mm)."""
    pts_list = [p for p, _ in clouds if len(p) > 0]
    col_list = [c for p, c in clouds if len(p) > 0]
    if not pts_list:
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.float32)

    pts = np.concatenate(pts_list, axis=0)
    cols = np.concatenate(col_list, axis=0)
    if voxel_size <= 0:
        return pts, cols

    keys = np.floor(pts / voxel_size).astype(np.int64)
    # Shift to positive keys for fast lexicographic unique indexing.
    keys -= keys.min(axis=0, keepdims=True)
    dims = keys.max(axis=0) + 1
    flat = (keys[:, 0] * dims[1] + keys[:, 1]) * dims[2] + keys[:, 2]
    _, inv, counts = np.unique(flat, return_inverse=True, return_counts=True)

    n_vox = len(counts)
    out_pts = np.zeros((n_vox, 3), dtype=np.float64)
    out_cols = np.zeros((n_vox, 3), dtype=np.float32)
    for axis in range(3):
        out_pts[:, axis] = np.bincount(inv, weights=pts[:, axis], minlength=n_vox) / counts
        out_cols[:, axis] = np.bincount(inv, weights=cols[:, axis], minlength=n_vox) / counts
    return out_pts, out_cols


def estimate_ground_plane_z(points_world: np.ndarray) -> float:
    """Estimate the dominant planar support surface height strictly from depth points."""
    if len(points_world) == 0:
        return 0.0
    zs = points_world[:, 2]
    low = zs[zs <= float(np.percentile(zs, 35)) + 0.01]
    if len(low) == 0:
        return float(np.percentile(zs, 10))
    return float(np.median(low))
