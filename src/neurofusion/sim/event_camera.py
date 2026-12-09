"""Log-intensity DVS event camera simulator matching Speck2f / GelNeuro output format.

Produces int64 event arrays with columns ``[x, y, timestamp_us, polarity]``
(``0 = OFF``, ``1 = ON``), matching ``neurofusion.capture.schema.EVENT_COLUMNS``
and ``neurofusion.adapters.live_devices.SpeckSource.read()``.
"""

from dataclasses import dataclass

import numpy as np


SPECK_SENSOR_SIZE = (128, 128)


@dataclass(frozen=True)
class DVSEventConfig:
    """Parameters for per-pixel log-intensity contrast-change event generation."""

    sensor_size: tuple[int, int] = SPECK_SENSOR_SIZE  # (width, height)
    pos_threshold: float = 0.08
    neg_threshold: float = 0.08
    refractory_us: int = 1_000
    log_eps: float = 0.05
    max_events_per_pixel: int = 4
    spatial_smooth: bool = True

    def __post_init__(self):
        w, h = self.sensor_size
        if w < 1 or h < 1:
            raise ValueError("sensor_size dimensions must be positive")
        if self.pos_threshold <= 0 or self.neg_threshold <= 0:
            raise ValueError("Contrast thresholds must be positive")
        if self.refractory_us < 0:
            raise ValueError("refractory_us must be nonnegative")
        if self.log_eps <= 0:
            raise ValueError("log_eps must be positive")
        if self.max_events_per_pixel < 1:
            raise ValueError("max_events_per_pixel must be >= 1")


def _box_smooth_3x3(image: np.ndarray) -> np.ndarray:
    """Lightweight 3x3 binomial smoothing (no OpenCV/SciPy dependency)."""
    padded = np.pad(image, 1, mode="edge")
    return (
        padded[:-2, :-2] + 2.0 * padded[:-2, 1:-1] + padded[:-2, 2:]
        + 2.0 * padded[1:-1, :-2] + 4.0 * padded[1:-1, 1:-1] + 2.0 * padded[1:-1, 2:]
        + padded[2:, :-2] + 2.0 * padded[2:, 1:-1] + padded[2:, 2:]
    ) * (1.0 / 16.0)


def _to_luminance(frame: np.ndarray, expected_size: tuple[int, int]) -> np.ndarray:
    """Convert uint8/float RGB(A) or grayscale frame into [0, 1] luminance."""
    arr = np.asarray(frame, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[2] >= 3:
        # Rec. 709 luma from RGB (ignores alpha if RGBA).
        luma = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
    elif arr.ndim == 2:
        luma = arr
    else:
        raise ValueError(f"Expected 2D grayscale or 3D RGB(A) frame, got shape {arr.shape}")

    width, height = expected_size
    if luma.shape != (height, width):
        raise ValueError(f"Expected frame resolution {(height, width)} (HxW), got {luma.shape}")

    if np.issubdtype(np.asarray(frame).dtype, np.integer) or float(luma.max()) > 1.5:
        luma = luma * (1.0 / 255.0)
    return np.clip(luma, 0.0, 1.0)


class DVSEventSimulator:
    """Stateful contrast-change DVS simulator converting rendered frames to Speck events."""

    def __init__(self, config: DVSEventConfig | None = None):
        self.config = config or DVSEventConfig()
        self._ref_log: np.ndarray | None = None
        self._last_time_us: int | None = None
        self._last_event_us: np.ndarray | None = None

    def reset(self):
        self._ref_log = None
        self._last_time_us = None
        self._last_event_us = None

    def _log_intensity(self, frame: np.ndarray) -> np.ndarray:
        luma = _to_luminance(frame, self.config.sensor_size)
        if self.config.spatial_smooth:
            luma = _box_smooth_3x3(luma)
        return np.log(luma + self.config.log_eps)

    def step(self, frame: np.ndarray, timestamp_us: int) -> np.ndarray:
        """Process one rendered frame at ``timestamp_us`` and emit sorted int64 Nx4 events.

        The first frame initializes the per-pixel log-intensity reference and returns
        an empty ``(0, 4)`` array. Subsequent frames must have strictly increasing
        ``timestamp_us``.
        """
        if type(timestamp_us) is not int and not isinstance(timestamp_us, np.integer):
            raise TypeError("timestamp_us must be an integer")
        ts = int(timestamp_us)
        if ts < 0:
            raise ValueError("timestamp_us must be nonnegative")

        log_img = self._log_intensity(frame)
        if self._ref_log is None:
            self._ref_log = log_img.copy()
            self._last_time_us = ts
            self._last_event_us = np.full(log_img.shape, -10**12, dtype=np.int64)
            return np.empty((0, 4), dtype=np.int64)

        prev_ts = self._last_time_us
        if ts <= prev_ts:
            raise ValueError(f"timestamp_us must strictly increase: got {ts} after {prev_ts}")

        dt_us = ts - prev_ts
        delta = log_img - self._ref_log
        cfg = self.config

        # Positive (ON, polarity=1) and negative (OFF, polarity=0) crossings.
        pos_steps = np.floor(delta / cfg.pos_threshold).astype(np.int64)
        neg_steps = np.floor(-delta / cfg.neg_threshold).astype(np.int64)
        pos_steps = np.clip(pos_steps, 0, cfg.max_events_per_pixel)
        neg_steps = np.clip(neg_steps, 0, cfg.max_events_per_pixel)

        # Refractory gating relative to previous fired event at each pixel.
        if cfg.refractory_us > 0:
            ready = (ts - self._last_event_us) >= cfg.refractory_us
            pos_steps = np.where(ready, pos_steps, 0)
            neg_steps = np.where(ready, neg_steps, 0)

        chunks: list[np.ndarray] = []
        for steps, polarity, thresh, sign in (
            (pos_steps, 1, cfg.pos_threshold, 1.0),
            (neg_steps, 0, cfg.neg_threshold, -1.0),
        ):
            ys, xs = np.nonzero(steps > 0)
            if not len(xs):
                continue
            counts = steps[ys, xs]
            pixel_delta = np.abs(delta[ys, xs])
            max_k = int(counts.max())
            for k in range(1, max_k + 1):
                mask = counts >= k
                xk = xs[mask]
                yk = ys[mask]
                frac = np.clip((k * thresh) / np.maximum(pixel_delta[mask], 1e-9), 0.0, 1.0)
                tk = prev_ts + np.maximum(1, np.rint(frac * dt_us).astype(np.int64))
                tk = np.minimum(tk, ts)
                pk = np.full(len(xk), polarity, dtype=np.int64)
                chunks.append(np.column_stack((xk.astype(np.int64), yk.astype(np.int64), tk, pk)))

            self._ref_log[ys, xs] += sign * counts * thresh
            self._last_event_us[ys, xs] = ts

        self._last_time_us = ts
        if not chunks:
            return np.empty((0, 4), dtype=np.int64)

        events = np.concatenate(chunks, axis=0)
        order = np.argsort(events[:, 2], kind="stable")
        return events[order]


def events_to_polarity_counts(
    events: np.ndarray,
    start_us: int,
    end_us: int,
    bin_us: int = 10_000,
) -> np.ndarray:
    """Aggregate ``[x, y, timestamp_us, polarity]`` events into ``[T, 2]`` (OFF, ON) bin counts."""
    if end_us <= start_us or bin_us <= 0:
        raise ValueError("Require end_us > start_us and bin_us > 0")
    num_bins = int((end_us - start_us + bin_us - 1) // bin_us)
    counts = np.zeros((num_bins, 2), dtype=np.int64)
    if events is None or len(events) == 0:
        return counts
    arr = np.asarray(events, dtype=np.int64)
    bins = (arr[:, 2] - start_us) // bin_us
    keep = (bins >= 0) & (bins < num_bins)
    if np.any(keep):
        pol = arr[keep, 3]
        np.add.at(counts, (bins[keep], pol), 1)
    return counts


def render_event_frame(
    events: np.ndarray,
    sensor_size: tuple[int, int] = SPECK_SENSOR_SIZE,
    background: tuple[int, int, int] = (18, 20, 26),
) -> np.ndarray:
    """Render accumulated DVS events as an RGB uint8 image (ON = cyan/green, OFF = red/orange)."""
    width, height = sensor_size
    canvas = np.empty((height, width, 3), dtype=np.uint8)
    canvas[:, :] = background
    if events is None or len(events) == 0:
        return canvas
    arr = np.asarray(events, dtype=np.int64)
    on_map = np.zeros((height, width), dtype=np.int32)
    off_map = np.zeros((height, width), dtype=np.int32)
    on = arr[arr[:, 3] == 1]
    off = arr[arr[:, 3] == 0]
    if len(on):
        np.add.at(on_map, (on[:, 1], on[:, 0]), 1)
    if len(off):
        np.add.at(off_map, (off[:, 1], off[:, 0]), 1)
    scale = max(1.0, float(max(on_map.max(), off_map.max())))
    on_norm = np.clip(np.log1p(on_map) / np.log1p(scale), 0.0, 1.0)
    off_norm = np.clip(np.log1p(off_map) / np.log1p(scale), 0.0, 1.0)
    # Blend ON -> bright green/cyan, OFF -> bright coral/red.
    r = np.clip(background[0] + 235.0 * off_norm + 20.0 * on_norm, 0, 255)
    g = np.clip(background[1] + 225.0 * on_norm + 55.0 * off_norm, 0, 255)
    b = np.clip(background[2] + 190.0 * on_norm + 45.0 * off_norm, 0, 255)
    canvas[..., 0] = r.astype(np.uint8)
    canvas[..., 1] = g.astype(np.uint8)
    canvas[..., 2] = b.astype(np.uint8)
    return canvas
