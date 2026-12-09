"""AnyGrasp Section IV.B & IV.D post-processing: COG stability, gripper centering, 3-box collision."""

import numpy as np

from .types import GraspPose, GripperGeometry


def compute_cog_stability(grasp: GraspPose, object_points: np.ndarray) -> float:
    """Compute normalized distance to object COG in [0, 1] (AnyGrasp Section III.B & IV.B).

    Returns ``cog_penalty`` in [0, 1) where 0 means aligned directly with the object COG
    (highest stability -> multiplier ``1 - cog_penalty`` near 1.0).
    """
    if len(object_points) == 0:
        return 0.5
    cog = object_points.mean(axis=0)
    # Distance from grasp plane (along local X spine axis and vertical Z) to object centroid.
    rel_local = (cog - grasp.translation) @ grasp.rotation
    span = np.maximum(np.ptp(object_points, axis=0).max(), 0.02)
    # Penalize offset along the object spine (X) and vertical offset (Z).
    dist = float(np.hypot(rel_local[0], 0.5 * rel_local[2]))
    return float(np.clip(dist / (0.65 * span), 0.0, 0.92))


def center_gripper(
    grasp: GraspPose,
    target_points: np.ndarray,
    gripper: GripperGeometry,
) -> GraspPose:
    """AnyGrasp Section IV.D gripper-centering to prevent single-finger push-away.

    Transforms target points into the gripper TCP frame, finds outermost contact points
    inside the finger corridor along the closing axis Y, and shifts the grasp center along Y
    so both fingertips travel equal distance to contact.
    """
    if len(target_points) == 0:
        return grasp

    local = (target_points - grasp.translation) @ grasp.rotation
    half_x = 0.5 * gripper.finger_width_x
    in_corridor = (
        (np.abs(local[:, 0]) <= half_x)
        & (local[:, 2] >= -gripper.finger_length_z)
        & (local[:, 2] <= gripper.finger_tip_below_tcp_z)
        & (np.abs(local[:, 1]) <= 0.5 * gripper.max_width)
    )
    if int(np.count_nonzero(in_corridor)) < 3:
        return grasp

    y_vals = local[in_corridor, 1]
    y_min = float(np.percentile(y_vals, 5))
    y_max = float(np.percentile(y_vals, 95))
    y_shift = 0.5 * (y_min + y_max)
    fitted_width = float(np.clip((y_max - y_min) + gripper.width_margin, gripper.min_width, gripper.max_width))

    centered = grasp.copy()
    centered.translation = grasp.translation + grasp.rotation[:, 1] * y_shift
    centered.width = fitted_width
    return centered


def check_gripper_collision(
    grasp: GraspPose,
    scene_points: np.ndarray,
    gripper: GripperGeometry,
    *,
    max_allowed_points: int = 3,
) -> bool:
    """AnyGrasp Section IV.D simplified 3-box collision check (left finger, right finger, palm).

    Returns ``True`` if the grasp pose is collision-free, ``False`` if it collides with scene points.
    """
    if len(scene_points) == 0:
        return True

    local = (scene_points - grasp.translation) @ grasp.rotation
    c = gripper.collision_clearance
    half_open = 0.5 * max(grasp.width, gripper.min_width) + c
    half_fx = 0.5 * gripper.finger_width_x + c
    f_z_top = -gripper.finger_length_z
    f_z_bot = gripper.finger_tip_below_tcp_z

    # Box 1: Right finger (+Y side)
    right_hit = (
        (np.abs(local[:, 0]) <= half_fx)
        & (local[:, 1] >= half_open)
        & (local[:, 1] <= half_open + gripper.finger_thickness_y)
        & (local[:, 2] >= f_z_top)
        & (local[:, 2] <= f_z_bot)
    )
    # Box 2: Left finger (-Y side)
    left_hit = (
        (np.abs(local[:, 0]) <= half_fx)
        & (local[:, 1] <= -half_open)
        & (local[:, 1] >= -(half_open + gripper.finger_thickness_y))
        & (local[:, 2] >= f_z_top)
        & (local[:, 2] <= f_z_bot)
    )
    # Box 3: Palm / gripper base (above the fingers, Z < f_z_top)
    palm_hit = (
        (np.abs(local[:, 0]) <= 0.5 * gripper.palm_depth_x + c)
        & (np.abs(local[:, 1]) <= 0.5 * gripper.palm_width_y + c)
        & (local[:, 2] >= f_z_top - gripper.palm_height_z)
        & (local[:, 2] < f_z_top)
    )

    hits = int(np.count_nonzero(right_hit | left_hit | palm_hit))
    return hits <= max_allowed_points
