"""Assembled dual-tactile Franka Panda + RH-P12-RN with freely roaming Racecar on base plane.

Places our assembled 11-DoF dual-tactile Franka robot on the z = 0 ground plane with
the gripper positioned above the workspace center, and spawns the Racecar directly
underneath the gripper on the same z = 0 base plane to roam freely within configurable
planar bounds.
"""

import argparse
import json
import math
import os
import sys
import traceback
from pathlib import Path

import numpy as np

REPO_SRC = Path(__file__).resolve().parents[1] / "src"
if str(REPO_SRC) not in sys.path:
    sys.path.insert(0, str(REPO_SRC))

from neurofusion.sim.roaming_vehicle import ArenaBounds, BoundedCarRoamer  # noqa: E402


# Arm posture placing the dual-tactile gripper cleanly above (x ≈ 0.47 m, y = 0.0 m, z ≈ 0.44 m),
# well clear of the robot base so the Racecar can roam freely underneath.
HOVER_ARM_Q = (0.0, -0.35, 0.0, -2.05, 0.0, 1.70, 0.7854)
GRIPPER_OPEN_Q = 0.08
SPECK_GELPAD = "/World/Robot/rh_p12_rn/rh_p12_rn_l2/speck_gelsight_finger/gelsight_mini/gelpad"
GELSIGHT_GELPAD = "/World/Robot/rh_p12_rn/rh_p12_rn_r2/gelsight_finger/gelsight_mini/gelpad"


def build_arena_markers(stage, bounds: ArenaBounds):
    """Draw thin visual border strips on z = 0 showing the car's roaming boundary."""
    from pxr import Gf, UsdGeom

    root = UsdGeom.Xform.Define(stage, "/World/RoamingArena")
    thickness = 0.008
    height = 0.0015
    cx, cy = bounds.center
    span_x = bounds.x_max - bounds.x_min
    span_y = bounds.y_max - bounds.y_min
    color = [Gf.Vec3f(0.18, 0.72, 0.88)]

    strips = [
        ("North", (bounds.x_max, cy, height * 0.5), (thickness, span_y + thickness, height)),
        ("South", (bounds.x_min, cy, height * 0.5), (thickness, span_y + thickness, height)),
        ("East",  (cx, bounds.y_max, height * 0.5), (span_x + thickness, thickness, height)),
        ("West",  (cx, bounds.y_min, height * 0.5), (span_x + thickness, thickness, height)),
    ]
    for name, pos, size in strips:
        cube = UsdGeom.Cube.Define(stage, f"/World/RoamingArena/{name}")
        cube.CreateSizeAttr(1.0)
        cube.AddTranslateOp().Set(Gf.Vec3d(*pos))
        cube.AddScaleOp().Set(Gf.Vec3f(*size))
        cube.CreateDisplayColorPrimvar().Set(color)
    return root


def spawn_racecar(stage, vehicle_usd: Path, scale: float, start_xy: tuple[float, float], start_yaw: float):
    """Spawn the Racecar on z = 0 centered at its chassis midpoint, returning live xform ops."""
    from pxr import Gf, UsdGeom, UsdPhysics

    car_root = UsdGeom.Xform.Define(stage, "/World/RoamingCar")
    translate_op = car_root.AddTranslateOp()
    rotate_z_op = car_root.AddRotateZOp()
    translate_op.Set(Gf.Vec3d(float(start_xy[0]), float(start_xy[1]), 0.0))
    rotate_z_op.Set(math.degrees(start_yaw))

    # Enable kinematic rigid body so future arm/gripper interactions can detect physical contact.
    UsdPhysics.RigidBodyAPI.Apply(car_root.GetPrim()).CreateKinematicEnabledAttr(True)

    visual = UsdGeom.Xform.Define(stage, "/World/RoamingCar/Racecar")
    visual.GetPrim().GetReferences().AddReference(str(vehicle_usd))
    # Rear axle in racecar.usda sits at x=0 and chassis midpoint at x=0.1625; tire bottoms at z=0.
    visual.AddTranslateOp().Set(Gf.Vec3d(-0.1625 * scale, 0.0, 0.0))
    visual.AddScaleOp().Set(Gf.Vec3f(scale, scale, scale))
    return translate_op, rotate_z_op


def define_camera(stage, path: str, eye, look_at, up=(0, 0, 1), focal_length=26.0):
    from pxr import Gf, UsdGeom

    cam = UsdGeom.Camera.Define(stage, path)
    cam.CreateHorizontalApertureAttr(24.0)
    cam.CreateVerticalApertureAttr(18.0)
    cam.CreateFocalLengthAttr(focal_length)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 20.0))
    view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*look_at), Gf.Vec3d(*up))
    cam.AddTransformOp().Set(view.GetInverse())
    return cam.GetPath()


def save_verification_summary(output_dir: Path, snap_start, snap_mid, snap_top, traj, gripper_xyz, bounds, report):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.patches import Rectangle
    from PIL import Image

    Image.fromarray(snap_start).save(output_dir / "view-start.png")
    Image.fromarray(snap_mid).save(output_dir / "view-roaming.png")
    Image.fromarray(snap_top).save(output_dir / "view-top.png")

    fig = Figure(figsize=(13.2, 7.6), layout="constrained")
    FigureCanvasAgg(fig)
    gs = fig.add_gridspec(2, 2)

    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(snap_start)
    ax1.set_title("Start Pose (Car Directly Under Gripper)")
    ax1.set_axis_off()

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.imshow(snap_mid)
    ax2.set_title("Mid-Run Free Roaming")
    ax2.set_axis_off()

    ax3 = fig.add_subplot(gs[1, 0])
    ax3.imshow(snap_top)
    ax3.set_title("Top-Down Workspace View")
    ax3.set_axis_off()

    ax4 = fig.add_subplot(gs[1, 1])
    pts = np.asarray(traj, dtype=np.float64)
    ax4.add_patch(Rectangle(
        (bounds.x_min, bounds.y_min),
        bounds.x_max - bounds.x_min,
        bounds.y_max - bounds.y_min,
        fill=False, edgecolor="#1b9aaa", linewidth=2.0, linestyle="--", label="Roaming Bounds",
    ))
    ax4.plot(pts[:, 0], pts[:, 1], color="#e85d04", linewidth=2.0, label="Car Path")
    ax4.scatter([pts[0, 0]], [pts[0, 1]], color="#2a9d8f", s=65, zorder=5, label="Start (Under Gripper)")
    ax4.scatter([pts[-1, 0]], [pts[-1, 1]], color="#d62828", s=65, zorder=5, label="End")
    ax4.scatter([gripper_xyz[0]], [gripper_xyz[1]], marker="+", color="#1d3557", s=120, linewidths=2.2,
                zorder=6, label="Gripper XY")
    ax4.scatter([0.0], [0.0], marker="s", color="#333333", s=80, label="Franka Base")
    ax4.set_aspect("equal")
    ax4.set_xlim(-0.10, bounds.x_max + 0.12)
    ax4.set_ylim(bounds.y_min - 0.12, bounds.y_max + 0.12)
    ax4.set_xlabel("World X (m)")
    ax4.set_ylabel("World Y (m)")
    ax4.set_title(f"Free-Roaming Trajectory ({report['duration_s']:.1f} s, dist={report['travel_distance_m']:.2f} m)")
    ax4.grid(True, linestyle=":", alpha=0.6)
    ax4.legend(loc="upper left", fontsize=8)

    fig.savefig(output_dir / "franka-car-summary.png", dpi=160)
    (output_dir / "result.json").write_text(json.dumps(report, indent=2) + "\n")


def run(app, args, robot_usd: Path, vehicle_usd: Path):
    from isaacsim.core.api import World
    from isaacsim.core.prims import SingleArticulation
    from isaacsim.core.utils.stage import add_reference_to_stage, get_current_stage
    from isaacsim.core.utils.types import ArticulationAction
    from isaacsim.sensors.camera import Camera
    from pxr import Gf, UsdGeom, UsdLux, UsdPhysics

    physics_hz = 60.0
    dt = 1.0 / physics_hz
    world = World(stage_units_in_meters=1.0, physics_dt=dt, rendering_dt=dt)
    world.scene.add_ground_plane(z_position=0.0, color=np.array([0.52, 0.56, 0.60]))
    stage = get_current_stage()

    dome = UsdLux.DomeLight.Define(stage, "/World/Lighting/Fill")
    dome.CreateIntensityAttr(320.0)
    key = UsdLux.DistantLight.Define(stage, "/World/Lighting/Key")
    key.CreateIntensityAttr(850.0)
    UsdGeom.Xformable(key).AddRotateXYZOp().Set(Gf.Vec3f(30, -35, -25))

    add_reference_to_stage(usd_path=str(robot_usd), prim_path="/World/Robot")
    robot = world.scene.add(SingleArticulation(prim_path="/World/Robot", name="robot"))

    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.RevoluteJoint):
            drive = UsdPhysics.DriveAPI.Apply(prim, "angular")
            if prim.GetName().startswith("panda_joint"):
                drive.CreateStiffnessAttr(1e5)
                drive.CreateDampingAttr(1e4)
            else:
                drive.CreateStiffnessAttr(1200.0)
                drive.CreateDampingAttr(80.0)

    # First reset to pose the robot at the hover pose and measure exact gripper XY directly on z=0.
    world.reset()
    dof_names = list(robot.dof_names)
    q_hold = np.zeros(robot.num_dof, dtype=np.float32)
    for i, val in enumerate(HOVER_ARM_Q):
        q_hold[dof_names.index(f"panda_joint{i + 1}")] = val
    for name in ("rh_l1", "rh_p12_rn", "rh_l2", "rh_r2"):
        q_hold[dof_names.index(name)] = GRIPPER_OPEN_Q

    robot.set_joints_default_state(positions=q_hold)
    robot.set_joint_positions(q_hold)
    robot.apply_action(ArticulationAction(joint_positions=q_hold))
    for _ in range(15):
        world.step(render=False)

    cache = UsdGeom.XformCache()
    sp_pos = np.array(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(SPECK_GELPAD)).ExtractTranslation())
    gs_pos = np.array(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(GELSIGHT_GELPAD)).ExtractTranslation())
    gripper_xyz = 0.5 * (sp_pos + gs_pos)

    # Center the roaming arena right around the gripper projection on z = 0 (keeping safe base clearance).
    half_x = args.arena_half_x
    half_y = args.arena_half_y
    x_min = max(0.26, float(gripper_xyz[0]) - half_x)
    x_max = max(x_min + 0.24, float(gripper_xyz[0]) + half_x)
    y_min = float(gripper_xyz[1]) - half_y
    y_max = float(gripper_xyz[1]) + half_y
    bounds = ArenaBounds(x_min=x_min, x_max=x_max, y_min=y_min, y_max=y_max, margin=0.05)

    start_xy = (float(np.clip(gripper_xyz[0], bounds.x_min, bounds.x_max)),
                float(np.clip(gripper_xyz[1], bounds.y_min, bounds.y_max)))
    roamer = BoundedCarRoamer(
        bounds,
        start_xy=start_xy,
        start_yaw=0.0,
        min_speed=args.min_speed,
        max_speed=args.max_speed,
        pause_prob=args.pause_prob,
        seed=args.seed,
    )

    world.stop()
    build_arena_markers(stage, bounds)
    translate_op, rotate_z_op = spawn_racecar(stage, vehicle_usd, args.car_scale, start_xy, roamer.yaw)

    persp_path = define_camera(
        stage, "/World/OverviewCam",
        eye=(bounds.center[0] + 1.05, bounds.center[1] - 0.85, 0.85),
        look_at=(bounds.center[0] - 0.14, bounds.center[1], 0.30),
        up=(0, 0, 1),
        focal_length=24.0,
    )
    top_path = define_camera(
        stage, "/World/TopCam",
        eye=(bounds.center[0] - 0.08, bounds.center[1], 1.65),
        look_at=(bounds.center[0] - 0.08, bounds.center[1], 0.05),
        up=(1, 0, 0),
        focal_length=22.0,
    )

    persp_cam = top_cam = None
    if args.output_dir is not None:
        persp_cam = Camera(prim_path=str(persp_path), resolution=(640, 480))
        top_cam = Camera(prim_path=str(top_path), resolution=(640, 480))

    if not args.headless:
        from omni.kit.viewport.utility import get_active_viewport

        viewport = get_active_viewport()
        if viewport is not None:
            viewport.camera_path = persp_path

    world.reset()
    robot.set_joint_positions(q_hold)
    robot.apply_action(ArticulationAction(joint_positions=q_hold))
    if persp_cam is not None:
        persp_cam.initialize()
        top_cam.initialize()

    # Warm up rendering so cameras settle on the initial pose directly below the gripper.
    for _ in range(15):
        robot.apply_action(ArticulationAction(joint_positions=q_hold))
        world.step(render=True)

    snap_start = persp_cam.get_rgba()[:, :, :3].copy() if persp_cam is not None else None
    snap_mid = None
    snap_top = None

    total_steps = None if (args.seconds <= 0 and not args.headless) else max(1, int(round(args.seconds * physics_hz)))
    mid_step = (total_steps // 2) if total_steps is not None else -1
    traj = [(roamer.x, roamer.y)]
    out_of_bounds = 0
    step_idx = 0

    print(
        f"Scene ready: gripper_xyz={np.round(gripper_xyz, 4).tolist()}, "
        f"car_start={np.round(start_xy, 4).tolist()}, "
        f"bounds=X[{bounds.x_min:.2f}, {bounds.x_max:.2f}] Y[{bounds.y_min:.2f}, {bounds.y_max:.2f}]",
        flush=True,
    )

    while app.is_running():
        if total_steps is not None and step_idx >= total_steps:
            break
        x, y, yaw, _ = roamer.step(dt)
        if not bounds.contains(x, y):
            out_of_bounds += 1
        traj.append((x, y))
        translate_op.Set(Gf.Vec3d(x, y, 0.0))
        rotate_z_op.Set(math.degrees(yaw))
        robot.apply_action(ArticulationAction(joint_positions=q_hold))

        # Render every frame in GUI mode; render periodically + snapshot frames in headless mode for speed.
        need_render = (not args.headless) or (step_idx in (mid_step, (total_steps or 1) - 1)) or (step_idx % 10 == 0)
        world.step(render=need_render)
        if persp_cam is not None and step_idx == mid_step:
            snap_mid = persp_cam.get_rgba()[:, :, :3].copy()
            snap_top = top_cam.get_rgba()[:, :, :3].copy()
        step_idx += 1

    if persp_cam is not None and snap_mid is None:
        snap_mid = persp_cam.get_rgba()[:, :, :3].copy()
        snap_top = top_cam.get_rgba()[:, :, :3].copy()

    pts = np.asarray(traj, dtype=np.float64)
    travel_dist = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()) if len(pts) > 1 else 0.0
    x_span = float(pts[:, 0].max() - pts[:, 0].min())
    y_span = float(pts[:, 1].max() - pts[:, 1].min())

    report = {
        "robot_usd": str(robot_usd),
        "vehicle_usd": str(vehicle_usd),
        "car_scale": args.car_scale,
        "car_dimensions_mm": {
            "overall_length": round(424.9 * args.car_scale, 1),
            "overall_width": round(290.0 * args.car_scale, 1),
            "overall_height": round(160.1 * args.car_scale, 1),
            "chassis_deck_width": round(200.0 * args.car_scale, 1),
            "chassis_deck_top_z": round(80.0 * args.car_scale, 1),
        },
        "pause_prob": args.pause_prob,
        "seed": args.seed,
        "duration_s": round(step_idx * dt, 3),
        "gripper_world_xyz_m": [round(float(v), 4) for v in gripper_xyz],
        "car_start_xy_m": [round(float(start_xy[0]), 4), round(float(start_xy[1]), 4)],
        "bounds_m": {
            "x_min": round(bounds.x_min, 4), "x_max": round(bounds.x_max, 4),
            "y_min": round(bounds.y_min, 4), "y_max": round(bounds.y_max, 4),
        },
        "travel_distance_m": round(travel_dist, 4),
        "x_span_m": round(x_span, 4),
        "y_span_m": round(y_span, 4),
        "out_of_bounds_steps": out_of_bounds,
    }

    if args.output_dir is not None and snap_start is not None:
        save_verification_summary(args.output_dir, snap_start, snap_mid, snap_top, traj, gripper_xyz, bounds, report)

    print(
        f"FRANKA_CAR_ROAM_DONE steps={step_idx} dist={travel_dist:.3f}m "
        f"span=({x_span:.3f}m, {y_span:.3f}m) out_of_bounds={out_of_bounds}",
        flush=True,
    )
    if out_of_bounds > 0:
        raise RuntimeError(f"Car left roaming bounds on {out_of_bounds} steps")
    if total_steps is not None and total_steps >= 60 and travel_dist < 0.2:
        raise RuntimeError(f"Car barely moved: travel_dist={travel_dist:.3f} m")
    print("FRANKA_CAR_ROAM_PASS", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true", help="Run without a GUI window.")
    parser.add_argument("--seconds", type=float, default=0.0,
                        help="Simulation duration in seconds (0 = run continuously in GUI; defaults to 12 s in headless).")
    parser.add_argument("--car-scale", type=float, default=0.30,
                        help="Uniform scale applied to racecar.usda (0.30 -> ~128x87x48 mm, 60 mm deck for 78.7 mm gripper).")
    parser.add_argument("--arena-half-x", type=float, default=0.20, help="Half-width of roaming box along X (m).")
    parser.add_argument("--arena-half-y", type=float, default=0.26, help="Half-width of roaming box along Y (m).")
    parser.add_argument("--min-speed", type=float, default=0.08, help="Minimum roaming speed (m/s).")
    parser.add_argument("--max-speed", type=float, default=0.14, help="Maximum roaming speed (m/s; ~0.12 m/s nominal).")
    parser.add_argument("--pause-prob", type=float, default=0.20,
                        help="Probability of a brief smooth start-stop pause upon reaching a waypoint.")
    parser.add_argument("--seed", type=int, default=None, help="Optional RNG seed for reproducible roaming.")
    parser.add_argument("--robot-usd", type=Path, help="Override assembled dual-tactile Franka USD.")
    parser.add_argument("--vehicle-usd", type=Path, help="Override Racecar USD.")
    parser.add_argument("--output-dir", type=Path, help="Save screenshots, trajectory figure, and result.json.")
    args = parser.parse_args()

    if args.headless and args.seconds <= 0:
        args.seconds = 12.0
    if args.output_dir is not None:
        args.output_dir = args.output_dir.resolve()
        args.output_dir.mkdir(parents=True, exist_ok=True)

    root = Path(__file__).resolve().parents[1]
    assets_root = Path(os.environ.get("NEUROFUSION_ASSETS") or root.parent / "assets").expanduser()
    robot_usd = (args.robot_usd or assets_root / "robots/neurofusion/assemblies/franka_panda_rh_p12_rn_dual_tactile.usd").resolve()
    vehicle_usd = (args.vehicle_usd or assets_root / "objects/vehicles/racecar/racecar.usda").resolve()
    for path in (robot_usd, vehicle_usd):
        if not path.is_file():
            raise FileNotFoundError(path)

    from isaacsim import SimulationApp

    app = SimulationApp({
        "headless": args.headless,
        "extra_args": ["--/app/extensions/registryEnabled=false"],
    })
    try:
        run(app, args, robot_usd, vehicle_usd)
    except Exception:
        traceback.print_exc()
        raise
    finally:
        app.close()


if __name__ == "__main__":
    main()
