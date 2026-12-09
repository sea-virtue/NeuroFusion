"""AnyGrasp Section IV.B.2 & V.B temporal grasp association and momentum pose prediction."""

from collections import deque
from dataclasses import dataclass
import math

import numpy as np

from .types import GraspPose, symmetric_yaw_error, yaw_to_downward_rotation


@dataclass(frozen=True)
class TrackerConfig:
    """Parameters for temporal correspondence matching, alpha-beta smoothing, and momentum prediction."""

    buffer_length: int = 10  # matches AnyGrasp Section V.B temporary buffer of length 10
    min_correspondence_score: float = 0.50
    max_step_translation_m: float = 0.12
    max_step_yaw_rad: float = math.radians(45.0)
    prediction_horizon_s: float = 0.12  # lookahead to compensate gripper approach/close latency
    max_predicted_shift_m: float = 0.035
    spatial_weight: float = 0.35
    feature_weight: float = 0.65
    # Critically-damped alpha-beta gains for 30 Hz RGB-D (fast tracking without voxel-noise overshoot).
    alpha_pos: float = 0.55
    beta_vel: float = 0.08
    alpha_yaw: float = 0.58
    max_velocity_mps: float = 0.14


class TemporalGraspTracker:
    """Track a selected 7-DoF grasp pose across frames and predict future pose from momentum."""

    def __init__(self, config: TrackerConfig | None = None):
        self.config = config or TrackerConfig()
        self.current: GraspPose | None = None
        self._buffer: deque[tuple[float, np.ndarray, float]] = deque(maxlen=self.config.buffer_length)
        self.last_correspondence: float = 0.0
        self._filt_pos: np.ndarray | None = None
        self._filt_vel: np.ndarray = np.zeros(3, dtype=np.float64)
        self._filt_yaw: float = 0.0
        self._filt_vyaw: float = 0.0
        self._last_time_s: float | None = None

    def reset(self):
        self.current = None
        self._buffer.clear()
        self.last_correspondence = 0.0
        self._filt_pos = None
        self._filt_vel = np.zeros(3, dtype=np.float64)
        self._filt_yaw = 0.0
        self._filt_vyaw = 0.0
        self._last_time_s = None

    @property
    def estimated_velocity(self) -> np.ndarray:
        return self._filt_vel.copy()

    @property
    def estimated_yaw_rate(self) -> float:
        return float(self._filt_vyaw)

    def _correspondence_score(self, prev: GraspPose, cand: GraspPose) -> float:
        # Cosine similarity between L2-normalized geometry+RGB grasp descriptors (Eqn. 6).
        f_sim = float(np.dot(prev.feature, cand.feature))
        # Smooth SE(3) spatial proximity consistency gate.
        dp = float(np.linalg.norm(cand.translation - prev.translation))
        dyaw = abs(symmetric_yaw_error(cand.yaw, prev.yaw))
        if dp > self.config.max_step_translation_m or dyaw > self.config.max_step_yaw_rad:
            return -1.0
        s_pos = math.exp(-((dp / 0.05) ** 2))
        s_yaw = math.exp(-((dyaw / math.radians(25.0)) ** 2))
        s_geom = 0.7 * s_pos + 0.3 * s_yaw
        return self.config.feature_weight * f_sim + self.config.spatial_weight * s_geom

    def update(self, candidates: list[GraspPose], timestamp_s: float) -> tuple[GraspPose | None, GraspPose | None]:
        """Update tracker with current frame's grasp candidates.

        Returns ``(matched_grasp G*_t, predicted_future_grasp G~*_t)``.
        Returns ``(None, None)`` if tracking is lost (empty candidates or no valid match).
        """
        if not candidates:
            return None, None

        if self.current is None:
            # Algorithm 1 Line 12: first frame selects highest grasp quality score.
            best = max(candidates, key=lambda g: g.score).copy()
            self.current = best
            self.last_correspondence = 1.0
            self._buffer.clear()
            self._buffer.append((timestamp_s, best.translation.copy(), best.yaw))
            self._filt_pos = best.translation.copy()
            self._filt_vel = np.zeros(3, dtype=np.float64)
            self._filt_yaw = best.yaw
            self._filt_vyaw = 0.0
            self._last_time_s = timestamp_s
            return best, best.copy()

        # Algorithm 1 Line 14: subsequent frames pick candidate with highest correspondence score.
        best_cand = None
        best_corr = -1.0
        for cand in candidates:
            corr = self._correspondence_score(self.current, cand)
            if corr > best_corr:
                best_corr = corr
                best_cand = cand

        if best_cand is None or best_corr < self.config.min_correspondence_score:
            return None, None

        matched = best_cand.copy()
        aligned_yaw = self._filt_yaw + symmetric_yaw_error(matched.yaw, self._filt_yaw)

        # Alpha-beta constant-velocity state update for smooth tracking under depth noise.
        dt = max(1e-3, timestamp_s - (self._last_time_s if self._last_time_s is not None else timestamp_s))
        pred_pos = self._filt_pos + self._filt_vel * dt
        resid_pos = matched.translation - pred_pos
        self._filt_pos = pred_pos + self.config.alpha_pos * resid_pos
        self._filt_vel = self._filt_vel + (self.config.beta_vel / dt) * resid_pos
        self._filt_vel[2] = 0.0  # planar carrier motion; reject depth Z velocity noise
        v_norm = float(np.linalg.norm(self._filt_vel[:2]))
        if v_norm > self.config.max_velocity_mps:
            self._filt_vel[:2] *= self.config.max_velocity_mps / v_norm

        pred_yaw = self._filt_yaw + self._filt_vyaw * dt
        resid_yaw = symmetric_yaw_error(aligned_yaw, pred_yaw)
        self._filt_yaw = pred_yaw + self.config.alpha_yaw * resid_yaw
        self._filt_vyaw = float(np.clip(self._filt_vyaw + (0.10 / dt) * resid_yaw, -2.0, 2.0))
        self._last_time_s = timestamp_s

        matched.translation = self._filt_pos.copy()
        matched.rotation = yaw_to_downward_rotation(self._filt_yaw)

        self.current = matched
        self.last_correspondence = best_corr
        self._buffer.append((timestamp_s, matched.translation.copy(), self._filt_yaw))

        predicted = self._predict_future_pose(matched)
        return matched, predicted

    def predict_at(self, timestamp_s: float) -> tuple[GraspPose | None, GraspPose | None]:
        """Propagate filtered tracker state smoothly between camera frames (no filter update)."""
        if self.current is None or self._filt_pos is None or self._last_time_s is None:
            return None, None
        dt_extrap = float(np.clip(timestamp_s - self._last_time_s, 0.0, 0.15))
        cur = self.current.copy()
        cur.translation = self._filt_pos + self._filt_vel * dt_extrap
        cur.rotation = yaw_to_downward_rotation(self._filt_yaw + self._filt_vyaw * dt_extrap)
        return cur, self._predict_future_pose(cur)

    def _predict_future_pose(self, latest: GraspPose) -> GraspPose:
        """Algorithm 1 Line 16: extrapolate future pose from filtered moving momentum."""
        pred = latest.copy()
        if len(self._buffer) < 3:
            return pred

        shift = self._filt_vel * self.config.prediction_horizon_s
        shift_norm = float(np.linalg.norm(shift))
        if shift_norm > self.config.max_predicted_shift_m:
            shift *= self.config.max_predicted_shift_m / shift_norm

        pred.translation = latest.translation + shift
        pred_yaw = latest.yaw + float(np.clip(self._filt_vyaw * self.config.prediction_horizon_s, -0.30, 0.30))
        pred.rotation = yaw_to_downward_rotation(pred_yaw)
        return pred
