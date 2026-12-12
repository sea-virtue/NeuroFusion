"""Reusable low-level workspace & 180-degree symmetric wrist anti-windup safety layer.

Decouples deterministic hardware safety (workspace bounds, tray-rim Z floor,
parallel-jaw 180-degree symmetric branch selection, and panda_joint7 anti-windup
with automatic collision-avoidance clearance lift) from high-level learned policies.

High-level policies (e.g. Diffusion Policy, ACT, or scripted planners) only need
to emit clean, continuous task-space targets (x, y, z, cos(2*yaw), sin(2*yaw));
this safety layer guarantees safe joint-limit-aware execution across any demo.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


def yaw_to_topdown_rotation(yaw_rad: float) -> np.ndarray:
    """Convert world Z yaw angle to top-down TCP rotation matrix (Z pointing -world_Z)."""
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    return np.array([[c, s, 0.0], [s, -c, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)


def wrap_angle(rad: float) -> float:
    return math.atan2(math.sin(rad), math.cos(rad))


def symmetric_nearest_yaw_error(target_yaw: float, current_yaw: float) -> float:
    """Shortest angular error (rad in [-pi/2, pi/2]) under 180-deg parallel-jaw symmetry."""
    err0 = wrap_angle(target_yaw - current_yaw)
    err1 = wrap_angle(target_yaw + math.pi - current_yaw)
    return err0 if abs(err0) <= abs(err1) else err1


@dataclass(frozen=True)
class WristSafetyConfig:
    """Workspace, collision-clearance, and panda_joint7 anti-windup thresholds."""

    pos_min: tuple[float, float, float] = (0.28, -0.24, 0.044)
    pos_max: tuple[float, float, float] = (0.62, 0.24, 0.36)
    max_ff_vel_mps: float = 0.35
    # panda_joint7 hard limits are +/-2.85 rad (+/-163 deg); trigger unwind with margin
    q7_unwind_trigger_rad: float = 2.30
    q7_unwind_cross_rad: float = 0.25
    unwind_carrot_rad: float = math.radians(68.0)
    # Temporary Z clearance lift during 180-deg flip or horizontal/yaw mismatch exceeding jaw clearance
    # Open jaw half-gap (~39 mm) minus fish half-width (~15 mm) = ~24 mm physical horizontal margin.
    clearance_z_min: float = 0.084
    xy_clearance_start_m: float = 0.018
    xy_clearance_full_m: float = 0.036
    yaw_clearance_start_rad: float = math.radians(16.0)
    yaw_clearance_full_rad: float = math.radians(32.0)
    # Smooth Z descent rate limit (m/s) when lowering back from clearance lift
    max_descent_rate_mps: float = 0.25


@dataclass(frozen=True)
class SafeTaskCommand:
    """Safety-filtered Cartesian command passed to Differential IK."""

    target_pos: np.ndarray        # (3,) clipped & clearance-protected world TCP target
    target_rot: np.ndarray        # (3, 3) top-down rotation with shortest branch / anti-windup
    target_vel: np.ndarray        # (3,) clipped feedforward linear velocity
    is_unwinding: bool
    clearance_active: bool
    desired_yaw_rad: float


class WristSafetyLayer:
    """Stateful safety filter sitting between any policy and FrankaDifferentialIK."""

    def __init__(self, config: WristSafetyConfig | None = None):
        self.config = config or WristSafetyConfig()
        self._unwinding: bool = False
        self._unwind_dir: float = 0.0
        self._unwind_target_q7_sign: int = 0
        self._prev_z_cmd: float | None = None
        self.unwind_count: int = 0

    def reset(self) -> None:
        self._unwinding = False
        self._unwind_dir = 0.0
        self._unwind_target_q7_sign = 0
        self._prev_z_cmd = None
        self.unwind_count = 0

    @property
    def is_unwinding(self) -> bool:
        return self._unwinding

    def filter_command(
        self,
        *,
        raw_target_pos: np.ndarray,
        raw_target_yaw: float,
        tcp_pos: np.ndarray,
        tcp_yaw: float,
        q7_rad: float,
        q7_to_yaw_sign: float,
        raw_target_vel: np.ndarray | None = None,
        dt: float = 1.0 / 60.0,
        enable_clearance_lift: bool = True,
    ) -> SafeTaskCommand:
        cfg = self.config
        pos = np.clip(np.asarray(raw_target_pos, dtype=np.float64).copy(), cfg.pos_min, cfg.pos_max)
        if raw_target_vel is None:
            vel = np.zeros(3, dtype=np.float64)
        else:
            vel = np.clip(
                np.asarray(raw_target_vel, dtype=np.float64).copy(),
                -cfg.max_ff_vel_mps,
                cfg.max_ff_vel_mps,
            )

        best_err = symmetric_nearest_yaw_error(float(raw_target_yaw), float(tcp_yaw))
        sign_q7 = 1.0 if float(q7_to_yaw_sign) >= 0.0 else -1.0

        # 180-deg symmetric wrist anti-windup state machine
        if not self._unwinding:
            q7_pred = float(q7_rad) + sign_q7 * best_err
            if q7_pred > cfg.q7_unwind_trigger_rad:
                self._unwinding = True
                self._unwind_target_q7_sign = -1
                self._unwind_dir = -sign_q7
                self.unwind_count += 1
            elif q7_pred < -cfg.q7_unwind_trigger_rad:
                self._unwinding = True
                self._unwind_target_q7_sign = +1
                self._unwind_dir = sign_q7
                self.unwind_count += 1
        else:
            if self._unwind_target_q7_sign < 0 and q7_rad <= -cfg.q7_unwind_cross_rad:
                self._unwinding = False
                self._unwind_dir = 0.0
                self._unwind_target_q7_sign = 0
            elif self._unwind_target_q7_sign > 0 and q7_rad >= cfg.q7_unwind_cross_rad:
                self._unwinding = False
                self._unwind_dir = 0.0
                self._unwind_target_q7_sign = 0

        if self._unwinding:
            des_yaw = float(tcp_yaw) + self._unwind_dir * cfg.unwind_carrot_rad
        else:
            des_yaw = float(tcp_yaw) + best_err

        # Collision-free Z clearance lift during unwind or large approach mismatch
        clearance_active = False
        if enable_clearance_lift:
            delta_xy = float(np.linalg.norm(pos[:2] - np.asarray(tcp_pos, dtype=np.float64)[:2]))
            xy_span = max(cfg.xy_clearance_full_m - cfg.xy_clearance_start_m, 1e-6)
            yaw_span = max(cfg.yaw_clearance_full_rad - cfg.yaw_clearance_start_rad, 1e-6)
            xy_ratio = float(np.clip((delta_xy - cfg.xy_clearance_start_m) / xy_span, 0.0, 1.0))
            yaw_ratio = float(np.clip((abs(best_err) - cfg.yaw_clearance_start_rad) / yaw_span, 0.0, 1.0))
            need_clear = 1.0 if self._unwinding else max(xy_ratio, yaw_ratio)
            if need_clear > 1e-3 and pos[2] < cfg.clearance_z_min:
                pos[2] = pos[2] + need_clear * (cfg.clearance_z_min - pos[2])
                clearance_active = True

        # Smooth descent rate limit so gripper lowers gently back to fish height after clearance lift
        if self._prev_z_cmd is not None and dt > 0.0:
            min_allowed_z = self._prev_z_cmd - cfg.max_descent_rate_mps * dt
            if pos[2] < min_allowed_z:
                pos[2] = max(cfg.pos_min[2], min_allowed_z)
        self._prev_z_cmd = float(pos[2])

        if self._unwinding:
            # Avoid pushing downward while mid-flip
            vel[2] = max(0.0, vel[2])

        return SafeTaskCommand(
            target_pos=pos,
            target_rot=yaw_to_topdown_rotation(des_yaw),
            target_vel=vel,
            is_unwinding=self._unwinding,
            clearance_active=clearance_active,
            desired_yaw_rad=des_yaw,
        )

    def filter_cos2_sin2(
        self,
        *,
        raw_target_pos: np.ndarray,
        cos2_yaw: float,
        sin2_yaw: float,
        tcp_pos: np.ndarray,
        tcp_yaw: float,
        q7_rad: float,
        q7_to_yaw_sign: float,
        raw_target_vel: np.ndarray | None = None,
        dt: float = 1.0 / 60.0,
        enable_clearance_lift: bool = True,
    ) -> SafeTaskCommand:
        raw_yaw = 0.5 * math.atan2(float(sin2_yaw), float(cos2_yaw))
        return self.filter_command(
            raw_target_pos=raw_target_pos,
            raw_target_yaw=raw_yaw,
            tcp_pos=tcp_pos,
            tcp_yaw=tcp_yaw,
            q7_rad=q7_rad,
            q7_to_yaw_sign=q7_to_yaw_sign,
            raw_target_vel=raw_target_vel,
            dt=dt,
            enable_clearance_lift=enable_clearance_lift,
        )
