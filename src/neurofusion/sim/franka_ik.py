"""Damped least-squares differential IK servo controller for 7-DoF Franka + dual-tactile TCP."""

from dataclasses import dataclass

import numpy as np


# Official Franka Panda joint limits (rad) with a small safety margin.
FRANKA_Q_MIN = np.array([-2.85, -1.72, -2.85, -3.02, -2.85, 0.02, -2.85], dtype=np.float64)
FRANKA_Q_MAX = np.array([2.85, 1.72, 2.85, -0.10, 2.85, 3.70, 2.85], dtype=np.float64)
FRANKA_REST_Q = np.array([0.0, -0.35, 0.0, -2.05, 0.0, 1.70, 0.7854], dtype=np.float64)


def shift_jacobian_to_tcp(jacobian_link8: np.ndarray, r_link8_to_tcp_world: np.ndarray) -> np.ndarray:
    """Shift a 6xN geometric Jacobian [J_lin; J_ang] from panda_link8 to the dual-tactile TCP.

    Uses v_tcp = v_link8 + omega x r = v_link8 - [r]_x omega.
    """
    j_lin = np.asarray(jacobian_link8[:3], dtype=np.float64)
    j_ang = np.asarray(jacobian_link8[3:6], dtype=np.float64)
    rx, ry, rz = float(r_link8_to_tcp_world[0]), float(r_link8_to_tcp_world[1]), float(r_link8_to_tcp_world[2])
    r_skew = np.array([
        [0.0, -rz, ry],
        [rz, 0.0, -rx],
        [-ry, rx, 0.0],
    ], dtype=np.float64)
    j_tcp_lin = j_lin - r_skew @ j_ang
    return np.vstack((j_tcp_lin, j_ang))


def orientation_error_so3(current_rot: np.ndarray, target_rot: np.ndarray) -> np.ndarray:
    """Compute world-frame angular error vector aligning ``current_rot`` to ``target_rot``."""
    return 0.5 * (
        np.cross(current_rot[:, 0], target_rot[:, 0])
        + np.cross(current_rot[:, 1], target_rot[:, 1])
        + np.cross(current_rot[:, 2], target_rot[:, 2])
    )


@dataclass(frozen=True)
class DifferentialIKConfig:
    kp_pos: float = 6.5
    kp_rot: float = 5.0
    max_linear_vel: float = 0.55
    max_angular_vel: float = 3.6
    damping: float = 0.055
    nullspace_gain: float = 0.65
    # Emphasize wrist joint-7 centering in the 7-DoF elbow nullspace to maximize rotational headroom.
    nullspace_weights: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.2)
    q7_nullspace_center: float = 0.0
    max_joint_vel: float = 2.8


class FrankaDifferentialIK:
    """Resolved-rate 7-DoF servo controller with velocity feedforward and nullspace regularization."""

    def __init__(
        self,
        config: DifferentialIKConfig | None = None,
        rest_q: np.ndarray | None = None,
    ):
        self.config = config or DifferentialIKConfig()
        self.rest_q = np.asarray(FRANKA_REST_Q if rest_q is None else rest_q, dtype=np.float64)

    def compute_joint_velocity(
        self,
        q_cur: np.ndarray,
        tcp_pos: np.ndarray,
        tcp_rot: np.ndarray,
        jacobian_tcp: np.ndarray,
        target_pos: np.ndarray,
        target_rot: np.ndarray,
        target_vel: np.ndarray | None = None,
        target_omega: np.ndarray | None = None,
    ) -> np.ndarray:
        """Compute damped least-squares joint velocities ``dq`` with optional Cartesian feedforward."""
        cfg = self.config
        q = np.asarray(q_cur, dtype=np.float64)
        j = np.asarray(jacobian_tcp, dtype=np.float64)
        if q.shape != (7,) or j.shape != (6, 7):
            raise ValueError(f"Expected q (7,) and J (6, 7), got {q.shape} and {j.shape}")

        v_des = cfg.kp_pos * (np.asarray(target_pos, dtype=np.float64) - np.asarray(tcp_pos, dtype=np.float64))
        if target_vel is not None:
            v_des = v_des + np.asarray(target_vel, dtype=np.float64)
        v_norm = float(np.linalg.norm(v_des))
        if v_norm > cfg.max_linear_vel:
            v_des *= cfg.max_linear_vel / v_norm

        w_des = cfg.kp_rot * orientation_error_so3(
            np.asarray(tcp_rot, dtype=np.float64),
            np.asarray(target_rot, dtype=np.float64),
        )
        if target_omega is not None:
            w_des = w_des + np.asarray(target_omega, dtype=np.float64)
        w_norm = float(np.linalg.norm(w_des))
        if w_norm > cfg.max_angular_vel:
            w_des *= cfg.max_angular_vel / w_norm

        twist = np.concatenate((v_des, w_des))
        # Damped least squares: J^T (J J^T + lambda^2 I)^-1
        jjt = j @ j.T + (cfg.damping ** 2) * np.eye(6, dtype=np.float64)
        j_pinv = j.T @ np.linalg.solve(jjt, np.eye(6, dtype=np.float64))

        dq_task = j_pinv @ twist
        null_proj = np.eye(7, dtype=np.float64) - j_pinv @ j
        null_ref = self.rest_q.copy()
        null_ref[6] = cfg.q7_nullspace_center
        w_null = np.asarray(cfg.nullspace_weights, dtype=np.float64)
        dq_null = null_proj @ (cfg.nullspace_gain * w_null * (null_ref - q))
        return np.clip(dq_task + dq_null, -cfg.max_joint_vel, cfg.max_joint_vel)

    def step(
        self,
        q_cur: np.ndarray,
        tcp_pos: np.ndarray,
        tcp_rot: np.ndarray,
        jacobian_tcp: np.ndarray,
        target_pos: np.ndarray,
        target_rot: np.ndarray,
        dt: float,
        target_vel: np.ndarray | None = None,
        target_omega: np.ndarray | None = None,
    ) -> np.ndarray:
        """Compute the next clamped 7-DoF arm joint target ``q_next``."""
        dq = self.compute_joint_velocity(
            q_cur, tcp_pos, tcp_rot, jacobian_tcp, target_pos, target_rot,
            target_vel=target_vel, target_omega=target_omega,
        )
        return np.clip(np.asarray(q_cur, dtype=np.float64) + dq * dt, FRANKA_Q_MIN, FRANKA_Q_MAX)
