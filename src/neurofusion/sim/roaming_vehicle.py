"""Bounded smooth free-roaming 2D vehicle motion controller."""

from dataclasses import dataclass
import math

import numpy as np


def _wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


@dataclass(frozen=True)
class ArenaBounds:
    """Axis-aligned planar roaming bounds (meters) on the robot base plane."""

    x_min: float = 0.28
    x_max: float = 0.66
    y_min: float = -0.26
    y_max: float = 0.26
    margin: float = 0.06

    def __post_init__(self):
        if not (self.x_min < self.x_max and self.y_min < self.y_max):
            raise ValueError("Arena bounds must satisfy x_min < x_max and y_min < y_max")
        if self.margin < 0:
            raise ValueError("margin must be nonnegative")
        if 2.0 * self.margin >= min(self.x_max - self.x_min, self.y_max - self.y_min):
            raise ValueError("margin is too large for the arena dimensions")

    @property
    def center(self) -> tuple[float, float]:
        return (0.5 * (self.x_min + self.x_max), 0.5 * (self.y_min + self.y_max))

    def contains(self, x: float, y: float, pad: float = 0.0) -> bool:
        return (
            (self.x_min + pad) <= x <= (self.x_max - pad)
            and (self.y_min + pad) <= y <= (self.y_max - pad)
        )


class BoundedCarRoamer:
    """Smooth Ackermann/unicycle free-roaming trajectory generator inside ArenaBounds."""

    def __init__(
        self,
        bounds: ArenaBounds | None = None,
        *,
        start_xy: tuple[float, float] | None = None,
        start_yaw: float = 0.0,
        min_speed: float = 0.08,
        max_speed: float = 0.22,
        max_yaw_rate: float = 2.4,
        max_yaw_accel: float = 6.0,
        pause_prob: float = 0.0,
        pause_duration_s: tuple[float, float] = (0.35, 0.90),
        seed: int | None = None,
    ):
        self.bounds = bounds or ArenaBounds()
        self.min_speed = float(min_speed)
        self.max_speed = float(max_speed)
        self.max_yaw_rate = float(max_yaw_rate)
        self.max_yaw_accel = float(max_yaw_accel)
        if not 0.0 <= pause_prob <= 1.0:
            raise ValueError("pause_prob must be in [0, 1]")
        if pause_duration_s[0] < 0 or pause_duration_s[1] < pause_duration_s[0]:
            raise ValueError("pause_duration_s must be a valid nonnegative (min, max) range")
        self.pause_prob = float(pause_prob)
        self.pause_duration_s = (float(pause_duration_s[0]), float(pause_duration_s[1]))
        self._rng = np.random.default_rng(seed)

        cx, cy = self.bounds.center
        sx, sy = start_xy if start_xy is not None else (cx, cy)
        self.x = float(np.clip(sx, self.bounds.x_min, self.bounds.x_max))
        self.y = float(np.clip(sy, self.bounds.y_min, self.bounds.y_max))
        self.yaw = _wrap_angle(float(start_yaw))
        self.speed = 0.0
        self.yaw_rate = 0.0
        self.target_speed = float(self._rng.uniform(self.min_speed, self.max_speed))
        self.waypoint = self._sample_waypoint()
        self._waypoint_age = 0.0
        self._pause_remaining = 0.0

    def _sample_waypoint(self) -> tuple[float, float]:
        b = self.bounds
        m = b.margin
        for _ in range(16):
            wx = float(self._rng.uniform(b.x_min + m, b.x_max - m))
            wy = float(self._rng.uniform(b.y_min + m, b.y_max - m))
            if math.hypot(wx - self.x, wy - self.y) >= 0.12:
                return (wx, wy)
        return b.center

    def step(self, dt: float) -> tuple[float, float, float, float]:
        """Advance vehicle pose by ``dt`` seconds and return ``(x, y, yaw, speed)``."""
        if dt <= 0:
            raise ValueError("dt must be positive")
        if self._pause_remaining > 0.0:
            self._pause_remaining = max(0.0, self._pause_remaining - dt)
            max_dv = 0.55 * dt
            self.speed = max(0.0, self.speed - max_dv)
            self.yaw_rate *= max(0.0, 1.0 - 6.0 * dt)
            self.x = float(np.clip(self.x + self.speed * math.cos(self.yaw) * dt,
                                   self.bounds.x_min, self.bounds.x_max))
            self.y = float(np.clip(self.y + self.speed * math.sin(self.yaw) * dt,
                                   self.bounds.y_min, self.bounds.y_max))
            return self.x, self.y, self.yaw, self.speed

        self._waypoint_age += dt
        dx = self.waypoint[0] - self.x
        dy = self.waypoint[1] - self.y
        dist = math.hypot(dx, dy)

        if dist < 0.055 or self._waypoint_age > 4.5:
            self.waypoint = self._sample_waypoint()
            self.target_speed = float(self._rng.uniform(self.min_speed, self.max_speed))
            self._waypoint_age = 0.0
            if self.pause_prob > 0.0 and float(self._rng.random()) < self.pause_prob:
                self._pause_remaining = float(self._rng.uniform(*self.pause_duration_s))
                return self.step(dt)
            dx = self.waypoint[0] - self.x
            dy = self.waypoint[1] - self.y

        # Combine waypoint attraction with smooth inward repulsion near arena walls.
        b = self.bounds
        rep_x = 0.0
        rep_y = 0.0
        wall_zone = max(0.08, b.margin * 1.35)
        if self.x - b.x_min < wall_zone:
            rep_x += ((wall_zone - (self.x - b.x_min)) / wall_zone) ** 2
        if b.x_max - self.x < wall_zone:
            rep_x -= ((wall_zone - (b.x_max - self.x)) / wall_zone) ** 2
        if self.y - b.y_min < wall_zone:
            rep_y += ((wall_zone - (self.y - b.y_min)) / wall_zone) ** 2
        if b.y_max - self.y < wall_zone:
            rep_y -= ((wall_zone - (b.y_max - self.y)) / wall_zone) ** 2

        norm = max(math.hypot(dx, dy), 1e-6)
        des_x = dx / norm + 2.2 * rep_x
        des_y = dy / norm + 2.2 * rep_y
        desired_yaw = math.atan2(des_y, des_x)
        heading_err = _wrap_angle(desired_yaw - self.yaw)

        desired_omega = float(np.clip(2.8 * heading_err, -self.max_yaw_rate, self.max_yaw_rate))
        max_domega = self.max_yaw_accel * dt
        self.yaw_rate += float(np.clip(desired_omega - self.yaw_rate, -max_domega, max_domega))
        self.yaw = _wrap_angle(self.yaw + self.yaw_rate * dt)

        # Slow down smoothly on sharp turns for realistic cornering.
        turn_factor = max(0.35, math.cos(min(abs(heading_err), math.pi * 0.5)))
        desired_v = self.target_speed * turn_factor
        max_dv = 0.45 * dt
        self.speed += float(np.clip(desired_v - self.speed, -max_dv, max_dv))

        nx = self.x + self.speed * math.cos(self.yaw) * dt
        ny = self.y + self.speed * math.sin(self.yaw) * dt

        # Hard containment safety clamp (with smooth inward redirect if edge is grazed).
        clamped = False
        if nx < b.x_min:
            nx = b.x_min
            clamped = True
        elif nx > b.x_max:
            nx = b.x_max
            clamped = True
        if ny < b.y_min:
            ny = b.y_min
            clamped = True
        elif ny > b.y_max:
            ny = b.y_max
            clamped = True

        self.x, self.y = nx, ny
        if clamped:
            self.waypoint = self._sample_waypoint()
            self._waypoint_age = 0.0
        return self.x, self.y, self.yaw, self.speed
