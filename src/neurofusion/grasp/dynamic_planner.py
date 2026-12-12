"""AnyGrasp Algorithm 1 dynamic pre-grasp servoing, catching, lifting, and drop-off state machine."""

from dataclasses import dataclass
from enum import Enum
import math

import numpy as np

from .tracker import TemporalGraspTracker
from .types import GraspPose, symmetric_yaw_error, yaw_to_downward_rotation


class GraspPhase(str, Enum):
    READY = "ready"
    PREGRASP_SERVO = "pregrasp_servo"
    DESCEND_GRASP = "descend_grasp"
    CLOSE_GRIPPER = "close_gripper"
    LIFT = "lift"
    MOVE_TO_BIN = "move_to_bin"
    RELEASE = "release"


@dataclass(frozen=True)
class DynamicGraspConfig:
    """Thresholds directly mirroring AnyGrasp Algorithm 1 (Section V.B)."""

    mode: str = "catch"  # "track" (continuous pre-grasp following) or "catch" (steady dwell -> grasp & drop)
    ready_xyz: tuple[float, float, float] = (0.44, 0.0, 0.36)
    bin_xyz: tuple[float, float, float] = (0.26, -0.32, 0.24)
    pregrasp_offset_z: float = 0.006  # track right near fish grasp height with maximally-open jaws
    clearance_offset_z: float = 0.036  # temporary clearance lift only while approaching/unwinding so jaws never knock fish
    trigger_dist_3d: float = 0.078  # 3D trigger envelope around G~*_t
    trigger_dist_xy: float = 0.022  # horizontal alignment threshold (2.2 cm, within 78.7 mm gripper gap)
    trigger_yaw_rad: float = math.radians(22.0)  # yaw alignment threshold (22 deg)
    min_dwell_s: float = 0.65  # require continuous steady lock before descending to catch
    lift_height_z: float = 0.28
    grasp_z_floor: float = 0.044  # safety floor keeping pad bottoms strictly above 33.5 mm tray rim
    descend_timeout_s: float = 0.60
    close_duration_s: float = 0.48
    lift_duration_s: float = 0.75
    bin_duration_s: float = 0.90
    release_duration_s: float = 0.35
    lost_target_timeout_s: float = 0.55
    gripper_open_q: float = 0.0  # maximum jaw opening for RH-P12-RN during tracking
    gripper_closed_q: float = 0.92
    workspace_radius_max: float = 0.68
    # Anti-windup 180-deg symmetric wrist flip thresholds for panda_joint7 (hard limits +/-2.85 rad).
    q7_unwind_trigger_rad: float = 2.30  # ~132 deg (31 deg margin before +/-163 deg hard stop)
    q7_unwind_cross_rad: float = 0.25  # unwind across 0 to +/-14 deg on opposite side (~146 deg swept); shortest-turn finishes to +/-48 deg
    unwind_carrot_rad: float = math.radians(72.0)  # unambiguous directional step avoiding 180-deg SO(3) singularity


@dataclass(frozen=True)
class PlannerCommand:
    """Target TCP pose and gripper angle issued to the robot servo controller."""

    phase: GraspPhase
    target_pos: np.ndarray  # (3,) desired world TCP position
    target_rot: np.ndarray  # (3, 3) desired world TCP orientation
    gripper_q: float  # desired RH-P12-RN joint angle (rad)
    tracked_grasp: GraspPose | None = None
    predicted_grasp: GraspPose | None = None
    dwell_elapsed_s: float = 0.0
    delta_xy_m: float = 0.0
    delta_yaw_deg: float = 0.0
    target_vel: np.ndarray | None = None  # (3,) world feedforward linear velocity (m/s)
    target_yaw_rate: float = 0.0  # world +Z feedforward angular velocity (rad/s)
    is_unwinding: bool = False  # True while executing a 180-deg symmetric wrist anti-windup flip


class DynamicGraspPlanner:
    """Stateful execution planner implementing AnyGrasp Algorithm 1."""

    def __init__(
        self,
        tracker: TemporalGraspTracker | None = None,
        config: DynamicGraspConfig | None = None,
    ):
        self.tracker = tracker or TemporalGraspTracker()
        self.config = config or DynamicGraspConfig()
        if self.config.mode not in ("track", "catch"):
            raise ValueError(f"Unsupported mode: {self.config.mode}")
        self.phase = GraspPhase.READY
        self._phase_start_s = 0.0
        self._last_seen_s = 0.0
        self._last_step_s: float | None = None
        self._dwell_s: float = 0.0
        self._unwind_dir: int = 0  # +1/-1 world yaw spin direction during 180-deg wrist anti-windup
        self._unwind_target_q7_sign: int = 0  # +1 if unwinding from negative q7 upward, -1 if from positive q7 downward
        self._committed_grasp: GraspPose | None = None
        self.completed_cycles = 0

    def reset(self, now_s: float = 0.0):
        self.tracker.reset()
        self.phase = GraspPhase.READY
        self._phase_start_s = now_s
        self._last_seen_s = now_s
        self._last_step_s = now_s
        self._dwell_s = 0.0
        self._unwind_dir = 0
        self._unwind_target_q7_sign = 0
        self._committed_grasp = None

    def _enter(self, phase: GraspPhase, now_s: float):
        self.phase = phase
        self._phase_start_s = now_s
        if phase != GraspPhase.PREGRASP_SERVO:
            self._dwell_s = 0.0
            self._unwind_dir = 0
            self._unwind_target_q7_sign = 0

    def step(
        self,
        now_s: float,
        tcp_pos: np.ndarray,
        tcp_rot: np.ndarray,
        candidates: list[GraspPose],
        new_observation: bool = True,
        q7_rad: float | None = None,
        q7_to_yaw_sign: float = -1.0,
    ) -> PlannerCommand:
        cfg = self.config
        ready_pos = np.asarray(cfg.ready_xyz, dtype=np.float64)
        ready_rot = yaw_to_downward_rotation(0.0)
        bin_pos = np.asarray(cfg.bin_xyz, dtype=np.float64)

        # Keep workspace-reachable candidates only.
        reachable = [
            g for g in candidates
            if float(np.hypot(g.translation[0], g.translation[1])) <= cfg.workspace_radius_max
        ]

        dt_step = 0.0 if self._last_step_s is None else float(np.clip(now_s - self._last_step_s, 0.0, 0.15))
        self._last_step_s = now_s

        if self.phase in (GraspPhase.READY, GraspPhase.PREGRASP_SERVO):
            if new_observation:
                matched, predicted = self.tracker.update(reachable, now_s)
            else:
                matched, predicted = self.tracker.predict_at(now_s)
            if predicted is None:
                self._dwell_s = 0.0
                if self.phase == GraspPhase.PREGRASP_SERVO and (now_s - self._last_seen_s) > cfg.lost_target_timeout_s:
                    # Algorithm 1 Lines 7-9: lost tracking -> empty buffer & return to ready.
                    self.tracker.reset()
                    self._enter(GraspPhase.READY, now_s)
                if self.phase == GraspPhase.READY:
                    return PlannerCommand(self.phase, ready_pos, ready_rot, cfg.gripper_open_q)
                # Brief dropout grace period: hold last committed pre-grasp pose without triggering grasp.
                last = self.tracker.current
                if last is None:
                    return PlannerCommand(GraspPhase.READY, ready_pos, ready_rot, cfg.gripper_open_q)
                hold_pos = last.translation.copy()
                hold_pos[2] = max(hold_pos[2], cfg.grasp_z_floor) + cfg.pregrasp_offset_z
                return PlannerCommand(self.phase, hold_pos, yaw_to_downward_rotation(last.yaw), cfg.gripper_open_q)

            self._last_seen_s = now_s
            if self.phase == GraspPhase.READY:
                self._enter(GraspPhase.PREGRASP_SERVO, now_s)

            # Clamp target grasp Z safely above support surface.
            grasp_pos = predicted.translation.copy()
            grasp_pos[2] = max(grasp_pos[2], cfg.grasp_z_floor)
            tcp_yaw = math.atan2(float(tcp_rot[1, 0]), float(tcp_rot[0, 0]))
            yaw_err = symmetric_yaw_error(predicted.yaw, tcp_yaw)
            sign_q7 = 1.0 if q7_to_yaw_sign >= 0.0 else -1.0

            # Wrist-limit-aware 180-deg symmetric anti-windup (Scheme A):
            # Parallel-jaw gripper is 180-deg symmetric; when panda_joint7 nears +/-2.15 rad,
            # spin unambiguously toward the opposite symmetric branch near center so continuous
            # clockwise/CCW car rotation never stalls against the +/-2.85 rad mechanical stop.
            if q7_rad is not None:
                if self._unwind_dir == 0:
                    q7_pred = q7_rad + yaw_err * sign_q7
                    if q7_pred > cfg.q7_unwind_trigger_rad:
                        self._unwind_target_q7_sign = -1  # drive q7 downward toward 0 / negative branch
                        self._unwind_dir = int(-sign_q7)
                    elif q7_pred < -cfg.q7_unwind_trigger_rad:
                        self._unwind_target_q7_sign = +1  # drive q7 upward toward 0 / positive branch
                        self._unwind_dir = int(sign_q7)
                else:
                    # Once q7 has unwound past 0 onto the opposite half (~146 deg swept), release back to
                    # shortest-turn which smoothly lands on the new symmetric branch (~+/-48 deg).
                    if self._unwind_target_q7_sign < 0 and q7_rad <= -cfg.q7_unwind_cross_rad:
                        self._unwind_dir = 0
                        self._unwind_target_q7_sign = 0
                    elif self._unwind_target_q7_sign > 0 and q7_rad >= cfg.q7_unwind_cross_rad:
                        self._unwind_dir = 0
                        self._unwind_target_q7_sign = 0

            is_unwinding = self._unwind_dir != 0
            if is_unwinding:
                cmd_yaw = tcp_yaw + self._unwind_dir * cfg.unwind_carrot_rad
            else:
                cmd_yaw = tcp_yaw + yaw_err
            grasp_rot = yaw_to_downward_rotation(cmd_yaw)

            # Algorithm 1 Lines 17-18: compute 3D error, horizontal XY error, and yaw error to G~*_t.
            delta_t = float(np.linalg.norm(grasp_pos - tcp_pos))
            delta_xy = float(np.linalg.norm(grasp_pos[:2] - tcp_pos[:2]))
            delta_r = abs(yaw_err)

            aligned = (
                not is_unwinding
                and delta_t <= cfg.trigger_dist_3d
                and delta_xy <= cfg.trigger_dist_xy
                and delta_r <= cfg.trigger_yaw_rad
            )
            if aligned:
                self._dwell_s += dt_step
            elif not is_unwinding and delta_xy <= 1.8 * cfg.trigger_dist_xy and delta_r <= 1.8 * cfg.trigger_yaw_rad:
                # Brief single-frame perception jitter decays dwell smoothly instead of hard-zeroing.
                self._dwell_s = max(0.0, self._dwell_s - 1.5 * dt_step)
            else:
                self._dwell_s = 0.0
            dwell_elapsed = self._dwell_s

            if cfg.mode == "catch" and aligned and dwell_elapsed >= cfg.min_dwell_s:
                self._committed_grasp = predicted.copy()
                self._committed_grasp.translation = grasp_pos
                self._committed_grasp.rotation = grasp_rot
                self._enter(GraspPhase.DESCEND_GRASP, now_s)
                return PlannerCommand(
                    self.phase, grasp_pos, grasp_rot, cfg.gripper_open_q,
                    tracked_grasp=matched, predicted_grasp=predicted, dwell_elapsed_s=dwell_elapsed,
                    delta_xy_m=delta_xy, delta_yaw_deg=math.degrees(delta_r),
                    target_vel=self.tracker.estimated_velocity,
                    target_yaw_rate=self.tracker.estimated_yaw_rate,
                    is_unwinding=False,
                )

            # Algorithm 1 Lines 24-25: servo to low open-jaw tracking pose right near fish height,
            # adding smooth clearance lift ONLY during wrist unwinding or large approach misalignment.
            xy_ratio = float(np.clip((delta_xy - 0.035) / 0.045, 0.0, 1.0))
            yaw_ratio = float(np.clip((delta_r - math.radians(28.0)) / math.radians(25.0), 0.0, 1.0))
            need_clear = 1.0 if is_unwinding else max(xy_ratio, yaw_ratio)
            z_offset = cfg.pregrasp_offset_z + need_clear * max(0.0, cfg.clearance_offset_z - cfg.pregrasp_offset_z)
            pregrasp_pos = grasp_pos + np.array([0.0, 0.0, z_offset], dtype=np.float64)
            ff_yaw_rate = 0.0 if is_unwinding else self.tracker.estimated_yaw_rate
            return PlannerCommand(
                self.phase, pregrasp_pos, grasp_rot, cfg.gripper_open_q,
                tracked_grasp=matched, predicted_grasp=predicted, dwell_elapsed_s=dwell_elapsed,
                delta_xy_m=delta_xy, delta_yaw_deg=math.degrees(delta_r),
                target_vel=self.tracker.estimated_velocity,
                target_yaw_rate=ff_yaw_rate,
                is_unwinding=is_unwinding,
            )

        # Active grasp execution phases (committed target with live XY tracking during descent & close).
        assert self._committed_grasp is not None
        g = self._committed_grasp
        elapsed = now_s - self._phase_start_s

        if self.phase == GraspPhase.DESCEND_GRASP:
            if new_observation:
                matched, predicted = self.tracker.update(reachable, now_s)
            else:
                matched, predicted = self.tracker.predict_at(now_s)
            if predicted is not None:
                # Blend gently toward fresh RGB-D pose so close-range finger occlusion never causes jumps.
                tcp_yaw = math.atan2(float(tcp_rot[1, 0]), float(tcp_rot[0, 0]))
                shortest_yaw = tcp_yaw + symmetric_yaw_error(predicted.yaw, tcp_yaw)
                g.translation[:2] = 0.65 * g.translation[:2] + 0.35 * predicted.translation[:2]
                g.translation[2] = max(predicted.translation[2], cfg.grasp_z_floor)
                g.rotation = yaw_to_downward_rotation(shortest_yaw)
            dist = float(np.linalg.norm(g.translation - tcp_pos))
            if dist <= 0.012 or elapsed >= cfg.descend_timeout_s:
                self._enter(GraspPhase.CLOSE_GRIPPER, now_s)
            ff_vel = self.tracker.estimated_velocity if predicted is not None else np.zeros(3, dtype=np.float64)
            return PlannerCommand(
                self.phase, g.translation.copy(), g.rotation.copy(), cfg.gripper_open_q,
                tracked_grasp=matched, predicted_grasp=predicted,
                target_vel=ff_vel,
                target_yaw_rate=self.tracker.estimated_yaw_rate if predicted is not None else 0.0,
            )

        if self.phase == GraspPhase.CLOSE_GRIPPER:
            # Glide smoothly with the tracker's RGB-D-estimated target velocity throughout finger closure.
            ff_vel = np.clip(self.tracker.estimated_velocity, -0.10, 0.10) if elapsed < 0.36 else np.zeros(3, dtype=np.float64)
            if elapsed < 0.36:
                g.translation[:2] = g.translation[:2] + ff_vel[:2] * dt_step
            if elapsed >= cfg.close_duration_s:
                self._enter(GraspPhase.LIFT, now_s)
            return PlannerCommand(
                self.phase, g.translation.copy(), g.rotation.copy(), cfg.gripper_closed_q,
                target_vel=ff_vel,
            )

        if self.phase == GraspPhase.LIFT:
            # Smooth upward lift ramp (0.30 m/s) so high-gain servoing never yanks the fish out of the pads.
            z_ramp = min(cfg.lift_height_z, float(g.translation[2]) + 0.30 * elapsed)
            lift_pos = np.array([g.translation[0], g.translation[1], z_ramp], dtype=np.float64)
            if (tcp_pos[2] >= cfg.lift_height_z - 0.03) or elapsed >= cfg.lift_duration_s:
                self._enter(GraspPhase.MOVE_TO_BIN, now_s)
            return PlannerCommand(self.phase, lift_pos, g.rotation.copy(), cfg.gripper_closed_q)

        if self.phase == GraspPhase.MOVE_TO_BIN:
            if float(np.linalg.norm(bin_pos - tcp_pos)) <= 0.035 or elapsed >= cfg.bin_duration_s:
                self._enter(GraspPhase.RELEASE, now_s)
            return PlannerCommand(self.phase, bin_pos, ready_rot, cfg.gripper_closed_q)

        if self.phase == GraspPhase.RELEASE:
            if elapsed >= cfg.release_duration_s:
                self.completed_cycles += 1
                self.reset(now_s)
            return PlannerCommand(self.phase, bin_pos, ready_rot, cfg.gripper_open_q)

        return PlannerCommand(GraspPhase.READY, ready_pos, ready_rot, cfg.gripper_open_q)
