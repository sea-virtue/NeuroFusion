"""Reusable multi-view frame compositor and optional HDF5 episode recorder.

Supports combining arbitrary named views (e.g. main overview, fixed RealSense RGB & depth,
wrist in-hand RealSense, and future GelSight RGB / Speck event views) into a tiled frame
and optionally persisting synchronized episodes to HDF5 for later multi-angle video export.
"""

from pathlib import Path
from typing import Mapping

import numpy as np


def colorize_depth(
    depth: np.ndarray,
    *,
    min_depth: float = 0.20,
    max_depth: float = 1.40,
) -> np.ndarray:
    """Convert a float32 depth map (meters) into a clean uint8 RGB false-color image."""
    d = np.asarray(depth, dtype=np.float32)
    valid = np.isfinite(d) & (d >= min_depth) & (d <= max_depth)
    norm = np.clip((d - min_depth) / max(max_depth - min_depth, 1e-6), 0.0, 1.0)
    # Smooth perceptually readable blue -> teal -> yellow -> coral colormap (pure NumPy).
    r = np.clip(1.5 - np.abs(4.0 * norm - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * norm - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * norm - 1.0), 0.0, 1.0)
    rgb = np.stack((r, g, b), axis=-1)
    rgb[~valid] = 0.08
    return np.rint(rgb * 255.0).astype(np.uint8)


def _resize_rgb(img: np.ndarray, width: int, height: int) -> np.ndarray:
    arr = np.asarray(img, dtype=np.uint8)
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=-1)
    arr = arr[..., :3]
    if arr.shape[0] == height and arr.shape[1] == width:
        return arr.copy()
    # Fast nearest/area index resampling (no external dependency required).
    ys = np.linspace(0, arr.shape[0] - 1, height).astype(np.int64)
    xs = np.linspace(0, arr.shape[1] - 1, width).astype(np.int64)
    return arr[np.ix_(ys, xs)].copy()


def compose_multiview_grid(
    views: Mapping[str, np.ndarray],
    *,
    tile_size: tuple[int, int] = (320, 240),
    cols: int | None = None,
) -> np.ndarray:
    """Compose named RGB tiles into a single multi-angle RGB uint8 canvas."""
    items = [(k, v) for k, v in views.items() if v is not None]
    if not items:
        return np.zeros((tile_size[1], tile_size[0], 3), dtype=np.uint8)

    w, h = tile_size
    n = len(items)
    n_cols = cols or (2 if n <= 4 else 3)
    n_rows = (n + n_cols - 1) // n_cols
    canvas = np.full((n_rows * h, n_cols * w, 3), 20, dtype=np.uint8)

    try:
        import cv2
    except Exception:
        cv2 = None

    for idx, (label, img) in enumerate(items):
        r, c = divmod(idx, n_cols)
        tile = _resize_rgb(img, w, h)
        if cv2 is not None:
            cv2.rectangle(tile, (0, 0), (w, 22), (18, 20, 26), -1)
            cv2.putText(tile, label, (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 240, 245), 1, cv2.LINE_AA)
        canvas[r * h : (r + 1) * h, c * w : (c + 1) * w] = tile
    return canvas


class MultiViewEpisodeRecorder:
    """Optional synchronized multi-camera HDF5 episode recorder (no-op when disabled)."""

    def __init__(self, output_h5: Path | None = None):
        self.output_h5 = Path(output_h5).resolve() if output_h5 is not None else None
        self._timestamps: list[float] = []
        self._rgb_streams: dict[str, list[np.ndarray]] = {}
        self._depth_streams: dict[str, list[np.ndarray]] = {}
        self._states: dict[str, list[np.ndarray]] = {}

    @property
    def enabled(self) -> bool:
        return self.output_h5 is not None

    def append(
        self,
        timestamp_s: float,
        *,
        rgb_views: Mapping[str, np.ndarray | None] | None = None,
        depth_views: Mapping[str, np.ndarray | None] | None = None,
        states: Mapping[str, np.ndarray | float | int] | None = None,
    ):
        if not self.enabled:
            return
        self._timestamps.append(float(timestamp_s))
        if rgb_views:
            for name, frame in rgb_views.items():
                if frame is not None:
                    self._rgb_streams.setdefault(name, []).append(np.asarray(frame, dtype=np.uint8)[..., :3].copy())
        if depth_views:
            for name, depth in depth_views.items():
                if depth is not None:
                    self._depth_streams.setdefault(name, []).append(np.asarray(depth, dtype=np.float32).copy())
        if states:
            for name, value in states.items():
                self._states.setdefault(name, []).append(np.asarray(value, dtype=np.float32))

    def save(self) -> Path | None:
        if not self.enabled or not self._timestamps:
            return None
        import h5py

        self.output_h5.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(self.output_h5, "w") as h5:
            h5.create_dataset("timestamps_s", data=np.asarray(self._timestamps, dtype=np.float64))
            rgb_grp = h5.create_group("rgb")
            for name, frames in self._rgb_streams.items():
                rgb_grp.create_dataset(name, data=np.stack(frames, axis=0), compression="gzip", compression_opts=3)
            depth_grp = h5.create_group("depth")
            for name, frames in self._depth_streams.items():
                depth_grp.create_dataset(name, data=np.stack(frames, axis=0), compression="gzip", compression_opts=3)
            state_grp = h5.create_group("state")
            for name, values in self._states.items():
                state_grp.create_dataset(name, data=np.stack(values, axis=0))
        return self.output_h5


def export_h5_to_video(
    h5_path: Path,
    video_path: Path,
    *,
    fps: int = 20,
    tile_size: tuple[int, int] = (320, 240),
):
    """Render a recorded multi-view HDF5 episode into a composite multi-angle MP4 video."""
    import h5py
    import imageio.v2 as imageio

    h5_path = Path(h5_path)
    video_path = Path(video_path)
    video_path.parent.mkdir(parents=True, exist_ok=True)

    with h5py.File(h5_path, "r") as h5:
        n_frames = len(h5["timestamps_s"])
        rgb_keys = sorted(h5["rgb"].keys())
        depth_keys = sorted(h5["depth"].keys())
        with imageio.get_writer(str(video_path), fps=fps) as writer:
            for i in range(n_frames):
                views: dict[str, np.ndarray] = {}
                for k in rgb_keys:
                    if i < len(h5["rgb"][k]):
                        views[k] = h5["rgb"][k][i]
                for k in depth_keys:
                    if i < len(h5["depth"][k]):
                        views[f"{k}_depth"] = colorize_depth(h5["depth"][k][i])
                writer.append_data(compose_multiview_grid(views, tile_size=tile_size))
    return video_path
