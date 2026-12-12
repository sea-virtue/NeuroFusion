"""Dynamic fish tracking & catching with unoccluded dual RealSense RGB-D and multi-view support.

Key upgrades:
  - Fixed front-overhead RealSense D435i (+X looking toward -X) so the Franka arm behind the car
    never occludes the depth camera view of the car or fish.
  - Wrist in-hand RealSense D435i stays active down to 5.5 cm for high-density close alignment.
  - Pure depth-camera perception: ground plane is estimated from depth points (no tray height prior).
  - Smooth roaming car (~0.08 m/s) with alpha-beta constant-velocity tracking and steady-dwell trigger.
  - Live 3D debug marker in the viewport showing the camera-estimated grasp pose in real time.
  - Native multi-viewport GUI display (Main + Fixed RealSense + Wrist In-Hand) plus optional
    HDF5 episode recording (--record-h5) and multi-angle MP4 export (--export-video), off by default.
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

from neurofusion.grasp import (  # noqa: E402
    AnalyticAnyGraspDetector,
    AnalyticDetectorConfig,
    CameraObservation,
    DynamicGraspConfig,
    DynamicGraspPlanner,
    GraspPhase,
    GripperGeometry,
    TemporalGraspTracker,
    TrackerConfig,
    estimate_ground_plane_z,
    fuse_pointclouds,
    rgbd_to_world_pointcloud,
)
from neurofusion.sim.franka_ik import (  # noqa: E402
    FRANKA_Q_MAX,
    FRANKA_Q_MIN,
    FRANKA_REST_Q,
    DifferentialIKConfig,
    FrankaDifferentialIK,
    shift_jacobian_to_tcp,
)
from neurofusion.sim.multiview import (  # noqa: E402
    MultiViewEpisodeRecorder,
    colorize_depth,
    compose_multiview_grid,
    export_h5_to_video,
)
from neurofusion.sim.roaming_vehicle import ArenaBounds, BoundedCarRoamer  # noqa: E402


SPECK_GEL_MESH = "/World/Robot/rh_p12_rn/rh_p12_rn_l2/speck_gelsight_finger/gelsight_mini/gelpad/mesh"
GELSIGHT_GEL_MESH = "/World/Robot/rh_p12_rn/rh_p12_rn_r2/gelsight_finger/gelsight_mini/gelpad/mesh"
SPECK_GELPAD = "/World/Robot/rh_p12_rn/rh_p12_rn_l2/speck_gelsight_finger/gelsight_mini/gelpad"
GELSIGHT_GELPAD = "/World/Robot/rh_p12_rn/rh_p12_rn_r2/gelsight_finger/gelsight_mini/gelpad"
LINK8_PATH = "/World/Robot/panda_link8"

FISH_PALETTE = [
    ("coral", (0.95, 0.34, 0.18)),
    ("cyan", (0.10, 0.72, 0.84)),
    ("gold", (0.95, 0.76, 0.14)),
    ("emerald", (0.18, 0.78, 0.42)),
]


def usd_mat_to_4x4(mat) -> np.ndarray:
    return np.array([[mat[r][c] for c in range(4)] for r in range(4)], dtype=np.float64).T


def apply_high_friction_material(stage, path: str, static_f=1.6, dynamic_f=1.4, restitution=0.02):
    from pxr import UsdPhysics, UsdShade

    mat = UsdShade.Material.Define(stage, path)
    phys_mat = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    phys_mat.CreateStaticFrictionAttr(static_f)
    phys_mat.CreateDynamicFrictionAttr(dynamic_f)
    phys_mat.CreateRestitutionAttr(restitution)
    return mat


def bind_physics_material(prim, physics_material):
    from pxr import UsdShade

    UsdShade.MaterialBindingAPI.Apply(prim).Bind(
        physics_material, UsdShade.Tokens.weakerThanDescendants, "physics"
    )


def enable_gripper_pad_colliders(stage, pad_phys_mat):
    from pxr import PhysxSchema, UsdPhysics

    for mesh_path in (SPECK_GEL_MESH, GELSIGHT_GEL_MESH):
        prim = stage.GetPrimAtPath(mesh_path)
        if not prim:
            raise RuntimeError(f"Missing gelpad mesh at {mesh_path}")
        UsdPhysics.CollisionAPI.Apply(prim)
        mc = UsdPhysics.MeshCollisionAPI.Apply(prim)
        mc.CreateApproximationAttr(UsdPhysics.Tokens.convexHull)
        pc = PhysxSchema.PhysxCollisionAPI.Apply(prim)
        pc.CreateContactOffsetAttr(0.001)
        pc.CreateRestOffsetAttr(0.0)
        bind_physics_material(prim, pad_phys_mat)


def build_arena_and_bin(stage, bounds: ArenaBounds, bin_xy: tuple[float, float]):
    from pxr import Gf, UsdGeom, UsdPhysics

    thickness, height = 0.006, 0.0015
    cx, cy = bounds.center
    sx, sy = bounds.x_max - bounds.x_min, bounds.y_max - bounds.y_min
    cyan = [Gf.Vec3f(0.18, 0.72, 0.88)]
    for name, pos, size in [
        ("North", (bounds.x_max, cy, height * 0.5), (thickness, sy + thickness, height)),
        ("South", (bounds.x_min, cy, height * 0.5), (thickness, sy + thickness, height)),
        ("East",  (cx, bounds.y_max, height * 0.5), (sx + thickness, thickness, height)),
        ("West",  (cx, bounds.y_min, height * 0.5), (sx + thickness, thickness, height)),
    ]:
        c = UsdGeom.Cube.Define(stage, f"/World/RoamingArena/{name}")
        c.CreateSizeAttr(1.0)
        c.AddTranslateOp().Set(Gf.Vec3d(*pos))
        c.AddScaleOp().Set(Gf.Vec3f(*size))
        c.CreateDisplayColorPrimvar().Set(cyan)

    bx, by = bin_xy
    bw, bd, bh, wall = 0.16, 0.16, 0.055, 0.008
    bin_color = [Gf.Vec3f(0.24, 0.28, 0.34)]
    for name, pos, size in [
        ("Floor", (bx, by, 0.004), (bw, bd, 0.008)),
        ("WallN", (bx + bw * 0.5, by, bh * 0.5), (wall, bd, bh)),
        ("WallS", (bx - bw * 0.5, by, bh * 0.5), (wall, bd, bh)),
        ("WallE", (bx, by + bd * 0.5, bh * 0.5), (bw, wall, bh)),
        ("WallW", (bx, by - bd * 0.5, bh * 0.5), (bw, wall, bh)),
    ]:
        c = UsdGeom.Cube.Define(stage, f"/World/DropBin/{name}")
        c.CreateSizeAttr(1.0)
        c.AddTranslateOp().Set(Gf.Vec3d(*pos))
        c.AddScaleOp().Set(Gf.Vec3f(*size))
        c.CreateDisplayColorPrimvar().Set(bin_color)
        UsdPhysics.CollisionAPI.Apply(c.GetPrim())


def build_debug_grasp_marker(stage):
    """Create a lightweight glowing 3D marker showing live RGB-D detected grasp pose in the viewport."""
    from pxr import Gf, Sdf, UsdGeom, UsdShade

    root = UsdGeom.Xform.Define(stage, "/World/DebugGraspMarker")
    t_op = root.AddTranslateOp()
    r_op = root.AddRotateZOp()
    t_op.Set(Gf.Vec3d(0.0, 0.0, -1.0))  # Hidden below floor until target is acquired.
    r_op.Set(0.0)

    mat = UsdShade.Material.Define(stage, "/World/Looks/DebugGraspMat")
    shader = UsdShade.Shader.Define(stage, "/World/Looks/DebugGraspMat/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.10, 0.95, 0.35))
    shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.08, 0.75, 0.25))
    shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(0.75)
    shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")

    # Twin non-occluding jaw-bracket markers hovering at z + 0.044 m (well above detector target_z_max)
    # and y = +/- 0.034 m (outside the fish silhouette so they never block the wrist camera depth).
    for name, offset_y in (("JawBracketL", 0.034), ("JawBracketR", -0.034)):
        bar = UsdGeom.Cube.Define(stage, f"/World/DebugGraspMarker/{name}")
        bar.CreateSizeAttr(1.0)
        bar.AddTranslateOp().Set(Gf.Vec3d(0.0, offset_y, 0.044))
        bar.AddScaleOp().Set(Gf.Vec3f(0.028, 0.004, 0.004))
        UsdShade.MaterialBindingAPI.Apply(bar.GetPrim()).Bind(mat)
    return t_op, r_op


def spawn_car_with_tray(stage, vehicle_usd: Path, scale: float, start_xy, start_yaw, num_fish: int, tray_phys_mat):
    from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics

    car_root = UsdGeom.Xform.Define(stage, "/World/RoamingCar")
    translate_op = car_root.AddTranslateOp()
    rotate_z_op = car_root.AddRotateZOp()
    translate_op.Set(Gf.Vec3d(float(start_xy[0]), float(start_xy[1]), 0.0))
    rotate_z_op.Set(math.degrees(start_yaw))
    UsdPhysics.RigidBodyAPI.Apply(car_root.GetPrim()).CreateKinematicEnabledAttr(True)

    visual = UsdGeom.Xform.Define(stage, "/World/RoamingCar/Racecar")
    visual.GetPrim().GetReferences().AddReference(str(vehicle_usd))
    visual.AddTranslateOp().Set(Gf.Vec3d(-0.1625 * scale, 0.0, 0.0))
    visual.AddScaleOp().Set(Gf.Vec3f(scale, scale, scale))
    lidar = stage.GetPrimAtPath("/World/RoamingCar/Racecar/laser_0")
    if lidar:
        UsdGeom.Imageable(lidar).MakeInvisible()

    deck_z = 0.080 * scale
    tray_len = 0.094
    tray_wid = 0.062 if num_fish == 1 else 0.100
    floor_h = 0.004
    rim_h = 0.0055
    rim_t = 0.004
    tray_color = [Gf.Vec3f(0.16, 0.18, 0.21)]

    parts = [
        ("TrayFloor", (0.0, 0.0, deck_z + floor_h * 0.5), (tray_len, tray_wid, floor_h)),
        ("RimFront",  (tray_len * 0.5 - rim_t * 0.5, 0.0, deck_z + floor_h + rim_h * 0.5), (rim_t, tray_wid, rim_h)),
        ("RimRear",   (-tray_len * 0.5 + rim_t * 0.5, 0.0, deck_z + floor_h + rim_h * 0.5), (rim_t, tray_wid, rim_h)),
        ("RimLeft",   (0.0, tray_wid * 0.5 - rim_t * 0.5, deck_z + floor_h + rim_h * 0.5), (tray_len, rim_t, rim_h)),
        ("RimRight",  (0.0, -tray_wid * 0.5 + rim_t * 0.5, deck_z + floor_h + rim_h * 0.5), (tray_len, rim_t, rim_h)),
    ]
    for name, pos, size in parts:
        c = UsdGeom.Cube.Define(stage, f"/World/RoamingCar/{name}")
        c.CreateSizeAttr(1.0)
        c.AddTranslateOp().Set(Gf.Vec3d(*pos))
        c.AddScaleOp().Set(Gf.Vec3f(*size))
        c.CreateDisplayColorPrimvar().Set(tray_color)
        UsdPhysics.CollisionAPI.Apply(c.GetPrim())
        pc = PhysxSchema.PhysxCollisionAPI.Apply(c.GetPrim())
        pc.CreateContactOffsetAttr(0.001)
        pc.CreateRestOffsetAttr(0.0)
        bind_physics_material(c.GetPrim(), tray_phys_mat)

    tray_top_z = deck_z + floor_h
    return translate_op, rotate_z_op, tray_top_z


def spawn_fish_instances(stage, fish_usd: Path, num_fish: int, car_xy, car_yaw, tray_top_z: float, fish_phys_mat):
    from pxr import Gf, PhysxSchema, Sdf, UsdGeom, UsdShade

    offsets = [(0.0, 0.0)] if num_fish == 1 else [(0.0, -0.027), (0.0, +0.027)]
    c, s = math.cos(car_yaw), math.sin(car_yaw)
    fish_paths = []

    for i in range(num_fish):
        label, rgb = FISH_PALETTE[i % len(FISH_PALETTE)]
        ox, oy = offsets[i] if i < len(offsets) else (0.0, (i - 0.5 * (num_fish - 1)) * 0.028)
        wx = car_xy[0] + c * ox - s * oy
        wy = car_xy[1] + s * ox + c * oy
        wz = tray_top_z + 0.001

        prim_path = f"/World/Fish_{i}_{label}"
        xf = UsdGeom.Xform.Define(stage, prim_path)
        xf.GetPrim().GetReferences().AddReference(str(fish_usd))
        xf.ClearXformOpOrder()
        xf.AddTranslateOp().Set(Gf.Vec3d(float(wx), float(wy), float(wz)))
        xf.AddRotateZOp().Set(math.degrees(car_yaw))

        mat_path = f"/World/Looks/FishMat_{i}_{label}"
        mat = UsdShade.Material.Define(stage, mat_path)
        shader = UsdShade.Shader.Define(stage, f"{mat_path}/Surface")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.35)
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.02)
        shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")

        body_prim = stage.GetPrimAtPath(f"{prim_path}/body")
        UsdShade.MaterialBindingAPI.Apply(body_prim).Bind(mat)
        pc = PhysxSchema.PhysxCollisionAPI.Apply(body_prim)
        pc.CreateContactOffsetAttr(0.001)
        pc.CreateRestOffsetAttr(0.0)
        bind_physics_material(body_prim, fish_phys_mat)
        fish_paths.append((prim_path, label, rgb))

    return fish_paths


def setup_realsense_cameras(stage, arena_center):
    """Mount unoccluded front-overhead RealSense D435i + wrist in-hand RealSense + main overview."""
    from pxr import Gf, UsdGeom

    def make_d435_cam(path, eye, look_at, up=(0, 0, 1), focal=17.5):
        cam = UsdGeom.Camera.Define(stage, path)
        cam.CreateHorizontalApertureAttr(24.0)
        cam.CreateVerticalApertureAttr(18.0)
        cam.CreateFocalLengthAttr(focal)
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.05, 5.0))
        view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*look_at), Gf.Vec3d(*up))
        cam.AddTransformOp().Set(view.GetInverse())
        return cam.GetPath()

    cx, cy = arena_center
    # Front-overhead camera (+X looking back toward -X): robot stands on -X, so ZERO arm occlusion!
    third_person_path = make_d435_cam(
        "/World/ThirdPersonRealSense",
        eye=(cx + 0.56, cy + 0.04, 0.56),
        look_at=(cx - 0.02, cy, 0.04),
        focal=17.5,
    )

    # Wrist-mounted in-hand RealSense D435i parented to panda_link8 (AnyGrasp Fig. 5 layout).
    in_hand = UsdGeom.Camera.Define(stage, f"{LINK8_PATH}/InHandRealSense")
    in_hand.CreateHorizontalApertureAttr(24.0)
    in_hand.CreateVerticalApertureAttr(18.0)
    in_hand.CreateFocalLengthAttr(16.0)
    in_hand.CreateClippingRangeAttr(Gf.Vec2f(0.05, 2.5))
    in_hand_view = Gf.Matrix4d().SetLookAt(
        Gf.Vec3d(0.065, -0.065, 0.025),
        Gf.Vec3d(0.0, 0.0, 0.24),
        Gf.Vec3d(0.7071, 0.7071, 0.0),
    )
    in_hand.AddTransformOp().Set(in_hand_view.GetInverse())

    overview_path = make_d435_cam(
        "/World/OverviewCam",
        eye=(cx + 0.94, cy - 0.78, 0.74),
        look_at=(cx - 0.10, cy - 0.04, 0.22),
        focal=19.0,
    )
    return str(third_person_path), str(in_hand.GetPath()), str(overview_path)


def save_summary_figure(output_dir: Path, multiview_servo, multiview_lift, trace: dict, bounds: ArenaBounds, report: dict):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.patches import Rectangle
    from PIL import Image

    if multiview_servo is not None:
        Image.fromarray(multiview_servo).save(output_dir / "multiview-servo.png")
    if multiview_lift is not None:
        Image.fromarray(multiview_lift).save(output_dir / "multiview-lift.png")

    fig = Figure(figsize=(14.5, 8.6), layout="constrained")
    FigureCanvasAgg(fig)
    gs = fig.add_gridspec(2, 2)

    ax1 = fig.add_subplot(gs[0, 0])
    if multiview_servo is not None:
        ax1.imshow(multiview_servo)
    ax1.set_title("Multi-View · Steady Pre-Grasp Tracking (Main | RS RGB | RS Depth | Wrist)", fontsize=10)
    ax1.set_axis_off()

    ax2 = fig.add_subplot(gs[0, 1])
    if multiview_lift is not None:
        ax2.imshow(multiview_lift)
    ax2.set_title("Multi-View · Catch / Final State (Main | RS RGB | RS Depth | Wrist)", fontsize=10)
    ax2.set_axis_off()

    ax_xy = fig.add_subplot(gs[1, 0])
    ax_xy.add_patch(Rectangle(
        (bounds.x_min, bounds.y_min), bounds.x_max - bounds.x_min, bounds.y_max - bounds.y_min,
        fill=False, edgecolor="#1b9aaa", linewidth=1.6, linestyle="--", label="Car Arena",
    ))
    car_xy = np.asarray(trace["car_xy"])
    tcp_xy = np.asarray(trace["tcp_xy"])
    det_xy = np.asarray(trace["det_xy"]) if trace["det_xy"] else np.empty((0, 2))
    ax_xy.plot(car_xy[:, 0], car_xy[:, 1], color="#6c757d", linewidth=1.6, label="Car Path (~0.08 m/s)")
    ax_xy.plot(tcp_xy[:, 0], tcp_xy[:, 1], color="#1d3557", linewidth=2.0, label="Dual-Tactile TCP")
    if len(det_xy):
        ax_xy.scatter(det_xy[:, 0], det_xy[:, 1], color="#2a9d8f", s=14, alpha=0.75, label="RGB-D Grasp Target")
    ax_xy.set_aspect("equal")
    ax_xy.set_xlabel("World X (m)")
    ax_xy.set_ylabel("World Y (m)")
    ax_xy.set_title(f"XY Tracking Trajectory (Median RGB-D Err={report['median_rgbd_grasp_xy_error_mm']:.1f} mm)")
    ax_xy.grid(True, linestyle=":", alpha=0.5)
    ax_xy.legend(loc="best", fontsize=8)

    ax_z = fig.add_subplot(gs[1, 1])
    t = np.asarray(trace["t"])
    ax_z.plot(t, np.asarray(trace["tcp_z"]) * 100.0, color="#1d3557", linewidth=1.6, label="TCP Z (cm)")
    for label, zs in trace["fish_z"].items():
        ax_z.plot(t, np.asarray(zs) * 100.0, linewidth=2.0, label=f"Fish ({label}) Z (cm)")
    if report["mode"] == "catch":
        ax_z.axhline(12.0, color="#2a9d8f", linestyle="--", linewidth=1.2, label="Lift Pass Threshold (12 cm)")
    ax_z.set_xlabel("Sim Time (s)")
    ax_z.set_ylabel("Height Z (cm)")
    ax_z.set_title(f"Mode={report['mode']} | Caught={report['caught_fish_count']}/{report['num_fish']} | Duration={report['duration_s']:.1f}s")
    ax_z.grid(True, linestyle=":", alpha=0.5)
    ax_z.legend(loc="best", fontsize=8)

    fig.savefig(output_dir / "anygrasp-fish-summary.png", dpi=160)
    (output_dir / "result.json").write_text(json.dumps(report, indent=2) + "\n")


def run(app, args, robot_usd: Path, vehicle_usd: Path, fish_usd: Path):
    from isaacsim.core.api import World
    from isaacsim.core.prims import Articulation, SingleArticulation
    from isaacsim.core.utils.stage import add_reference_to_stage, get_current_stage
    from isaacsim.core.utils.types import ArticulationAction
    from isaacsim.sensors.camera import Camera
    from pxr import Gf, UsdGeom, UsdLux, UsdPhysics

    physics_hz = 60.0
    dt = 1.0 / physics_hz
    perception_stride = 2  # 30 Hz RGB-D perception + multi-view recording for low-latency response

    world = World(stage_units_in_meters=1.0, physics_dt=dt, rendering_dt=dt)
    world.scene.add_ground_plane(z_position=0.0, color=np.array([0.52, 0.56, 0.60]))
    stage = get_current_stage()

    dome = UsdLux.DomeLight.Define(stage, "/World/Lighting/Fill")
    dome.CreateIntensityAttr(360.0)
    key = UsdLux.DistantLight.Define(stage, "/World/Lighting/Key")
    key.CreateIntensityAttr(850.0)
    UsdGeom.Xformable(key).AddRotateXYZOp().Set(Gf.Vec3f(30, -35, -25))

    add_reference_to_stage(usd_path=str(robot_usd), prim_path="/World/Robot")
    robot = world.scene.add(SingleArticulation(prim_path="/World/Robot", name="robot"))
    art_view = Articulation(prim_paths_expr="/World/Robot", name="robot_view")

    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.RevoluteJoint):
            drive = UsdPhysics.DriveAPI.Apply(prim, "angular")
            if prim.GetName().startswith("panda_joint"):
                drive.CreateStiffnessAttr(1.2e5)
                drive.CreateDampingAttr(2.5e3)
            else:
                drive.CreateStiffnessAttr(1500.0)
                drive.CreateDampingAttr(80.0)

    pad_phys_mat = apply_high_friction_material(stage, "/World/PhysMat/GripperPad", 1.8, 1.5, 0.01)
    tray_phys_mat = apply_high_friction_material(stage, "/World/PhysMat/CarTray", 1.2, 1.0, 0.01)
    fish_phys_mat = apply_high_friction_material(stage, "/World/PhysMat/FishBody", 1.6, 1.4, 0.01)
    enable_gripper_pad_colliders(stage, pad_phys_mat)

    cache = UsdGeom.XformCache()
    t_l8_usd = usd_mat_to_4x4(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(LINK8_PATH)))
    t_sp_usd = usd_mat_to_4x4(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(SPECK_GELPAD)))
    t_gs_usd = usd_mat_to_4x4(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(GELSIGHT_GELPAD)))
    p_tcp_usd = 0.5 * (t_sp_usd[:3, 3] + t_gs_usd[:3, 3])
    t_base_usd = usd_mat_to_4x4(cache.GetLocalToWorldTransform(stage.GetPrimAtPath("/World/Robot/rh_p12_rn/rh_p12_rn_base")))
    t_l8_inv = np.linalg.inv(t_l8_usd)
    tcp_offset_in_l8 = (t_l8_inv @ np.append(p_tcp_usd, 1.0))[:3]
    tcp_rot_in_l8 = t_l8_inv[:3, :3] @ t_base_usd[:3, :3]

    bounds = ArenaBounds(x_min=0.32, x_max=0.58, y_min=-0.20, y_max=0.20, margin=0.05)
    bin_xy = (0.24, -0.34)
    start_xy = bounds.center
    roamer = BoundedCarRoamer(
        bounds,
        start_xy=start_xy,
        start_yaw=0.0,
        min_speed=args.min_speed,
        max_speed=args.max_speed,
        max_yaw_rate=1.6,
        max_yaw_accel=3.5,
        pause_prob=args.pause_prob,
        seed=args.seed,
    )

    build_arena_and_bin(stage, bounds, bin_xy)
    marker_t_op, marker_r_op = build_debug_grasp_marker(stage)
    car_t_op, car_r_op, tray_top_z = spawn_car_with_tray(
        stage, vehicle_usd, args.car_scale, start_xy, roamer.yaw, args.num_fish, tray_phys_mat,
    )
    fish_specs = spawn_fish_instances(
        stage, fish_usd, args.num_fish, start_xy, roamer.yaw, tray_top_z, fish_phys_mat,
    )
    tp_cam_path, ih_cam_path, ov_cam_path = setup_realsense_cameras(stage, bounds.center)

    tp_cam = Camera(prim_path=tp_cam_path, resolution=(320, 240))
    ih_cam = Camera(prim_path=ih_cam_path, resolution=(320, 240))
    need_ov_sensor = (args.output_dir is not None) or (args.record_h5 is not None)
    ov_cam = Camera(prim_path=ov_cam_path, resolution=(640, 480)) if need_ov_sensor else None

    if not args.headless:
        from omni.kit.viewport.utility import create_viewport_window, get_active_viewport

        viewport = get_active_viewport()
        if viewport is not None:
            viewport.camera_path = ov_cam_path
        if args.multi_viewport:
            try:
                vp_tp = create_viewport_window("Fixed RealSense D435i", width=420, height=320)
                vp_tp.viewport_api.camera_path = tp_cam_path
                vp_ih = create_viewport_window("Wrist In-Hand RealSense", width=420, height=320)
                vp_ih.viewport_api.camera_path = ih_cam_path
            except Exception as exc:
                print(f"Note: secondary Isaac Sim viewport windows unavailable ({exc})", flush=True)

    world.reset()
    art_view.initialize()
    dof_names = list(robot.dof_names)
    idx_arm = [dof_names.index(f"panda_joint{i}") for i in range(1, 8)]
    idx_grip = [dof_names.index(n) for n in ("rh_l1", "rh_p12_rn", "rh_l2", "rh_r2")]
    jac_body_idx = art_view.body_names.index("panda_link8") - 1

    def build_full_q(q_arm, grip_q):
        q_full = np.zeros(robot.num_dof, dtype=np.float32)
        for j_idx, val in zip(idx_arm, q_arm):
            q_full[j_idx] = float(val)
        for j_idx in idx_grip:
            q_full[j_idx] = float(grip_q)
        return q_full

    def build_full_dq(dq_arm):
        dq_full = np.zeros(robot.num_dof, dtype=np.float32)
        for j_idx, val in zip(idx_arm, dq_arm):
            dq_full[j_idx] = float(val)
        return dq_full

    q_arm_cmd = FRANKA_REST_Q.copy()
    q_init = build_full_q(q_arm_cmd, 0.0)
    robot.set_joints_default_state(positions=q_init)
    robot.set_joint_positions(q_init)
    robot.apply_action(ArticulationAction(joint_positions=q_init))

    tp_cam.initialize()
    tp_cam.add_distance_to_image_plane_to_frame()
    ih_cam.initialize()
    ih_cam.add_distance_to_image_plane_to_frame()
    if ov_cam is not None:
        ov_cam.initialize()

    for _ in range(25):
        robot.apply_action(ArticulationAction(joint_positions=q_init))
        world.step(render=True)

    def read_rgbd_observation(cam: Camera, cam_path: str, name: str, now_s: float) -> CameraObservation | None:
        rgba = cam.get_rgba()
        depth = cam.get_depth()
        if rgba is None or depth is None or rgba.ndim != 3 or depth.ndim != 2:
            return None
        cache.Clear()
        t_wc = usd_mat_to_4x4(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(cam_path)))
        k = np.asarray(cam.get_intrinsics_matrix(), dtype=np.float64)
        return CameraObservation(
            rgb=np.asarray(rgba[:, :, :3], dtype=np.uint8).copy(),
            depth=np.asarray(depth, dtype=np.float32).copy(),
            intrinsics=k,
            extrinsics_world_from_cam=t_wc,
            timestamp_s=now_s,
            name=name,
            convention="usd",
        )

    # Estimate support ground plane purely from the RealSense depth camera (zero hardcoded tray prior).
    init_obs = read_rgbd_observation(tp_cam, tp_cam_path, "third_person", 0.0)
    z_ground = 0.0
    if init_obs is not None:
        init_pts, _ = rgbd_to_world_pointcloud(
            init_obs, min_depth=0.12, max_depth=2.0, stride=4,
            workspace_min=(bounds.x_min - 0.15, bounds.y_min - 0.15, -0.05),
            workspace_max=(bounds.x_max + 0.15, bounds.y_max + 0.15, 0.20),
        )
        z_ground = estimate_ground_plane_z(init_pts)

    gripper_geom = GripperGeometry(finger_tip_below_tcp_z=0.010, collision_clearance=0.001)
    # Detect colored target points above ground+car chassis (strictly from depth plane z_ground).
    detector = AnalyticAnyGraspDetector(AnalyticDetectorConfig(
        target_z_min=z_ground + 0.032,
        target_z_max=z_ground + 0.068,
        min_color_saturation=0.35,
        min_cluster_points=8,
    ))
    tracker = TemporalGraspTracker(TrackerConfig(
        buffer_length=10,
        min_correspondence_score=0.45,
        max_step_translation_m=0.14,
        prediction_horizon_s=0.04,
        alpha_pos=0.55,
        beta_vel=0.08,
        alpha_yaw=0.58,
    ))
    planner = DynamicGraspPlanner(
        tracker=tracker,
        config=DynamicGraspConfig(
            mode=args.mode,
            ready_xyz=(bounds.center[0], bounds.center[1], 0.30),
            bin_xyz=(bin_xy[0], bin_xy[1], 0.24),
            pregrasp_offset_z=args.pregrasp_offset_z,
            clearance_offset_z=max(args.pregrasp_offset_z, 0.036),
            trigger_dist_3d=0.078,
            trigger_dist_xy=0.022,
            trigger_yaw_rad=math.radians(22.0),
            min_dwell_s=args.dwell_s,
            grasp_z_floor=z_ground + 0.044,
            lift_height_z=0.28,
            lift_duration_s=0.95,
            descend_timeout_s=0.60,
            close_duration_s=0.48,
            lost_target_timeout_s=0.55,
            gripper_open_q=0.0,
            gripper_closed_q=0.92,
        ),
    )
    ik = FrankaDifferentialIK(DifferentialIKConfig(
        kp_pos=12.0, kp_rot=10.5, max_linear_vel=0.85, max_angular_vel=3.8, max_joint_vel=2.8,
    ))
    recorder = MultiViewEpisodeRecorder(args.record_h5)

    def get_link8_and_tcp_pose():
        cache.Clear()
        t_l8 = usd_mat_to_4x4(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(LINK8_PATH)))
        p_l8, r_l8 = t_l8[:3, 3], t_l8[:3, :3]
        p_tcp = p_l8 + r_l8 @ tcp_offset_in_l8
        r_tcp = r_l8 @ tcp_rot_in_l8
        return p_l8, p_tcp, r_tcp

    w_min = (bounds.x_min - 0.02, bounds.y_min - 0.02, z_ground + 0.005)
    w_max = (bounds.x_max + 0.02, bounds.y_max + 0.02, z_ground + 0.16)

    total_steps = None if (args.seconds <= 0 and not args.headless) else max(1, int(round(args.seconds * physics_hz)))
    cached_candidates = []
    multiview_servo = None
    multiview_lift = None
    trace = {"t": [], "car_xy": [], "tcp_xy": [], "tcp_z": [], "det_xy": [],
             "fish_z": {label: [] for _, label, _ in fish_specs}}
    fish_max_z = {label: 0.0 for _, label, _ in fish_specs}
    perception_errors_mm = []
    tracking_xy_errors_mm = []
    step_idx = 0

    print(
        f"AnyGrasp ready: mode={args.mode}, num_fish={args.num_fish}, speed=[{args.min_speed:.2f}, {args.max_speed:.2f}] m/s, "
        f"dwell={args.dwell_s:.2f}s, depth_est_ground_z={z_ground*1000:.1f}mm, record_h5={args.record_h5}",
        flush=True,
    )

    while app.is_running():
        if total_steps is not None and step_idx >= total_steps:
            break
        now_s = step_idx * dt

        cx, cy, cyaw, _ = roamer.step(dt)
        car_t_op.Set(Gf.Vec3d(cx, cy, 0.0))
        car_r_op.Set(math.degrees(cyaw))

        p_l8, p_tcp, r_tcp = get_link8_and_tcp_pose()
        obs_tp = obs_ih = None
        new_obs = (step_idx % perception_stride == 0)
        if new_obs:
            clouds = []
            pts_ih = np.empty((0, 3), dtype=np.float64)
            cols_ih = np.empty((0, 3), dtype=np.float32)
            obs_tp = read_rgbd_observation(tp_cam, tp_cam_path, "third_person", now_s)
            if obs_tp is not None:
                clouds.append(rgbd_to_world_pointcloud(
                    obs_tp, min_depth=0.10, max_depth=2.0, stride=2, workspace_min=w_min, workspace_max=w_max,
                ))

            # Keep wrist in-hand RealSense active down to low fish-level tracking height.
            if p_tcp[2] > 0.036 and bounds.contains(p_tcp[0], p_tcp[1], pad=-0.10):
                obs_ih = read_rgbd_observation(ih_cam, ih_cam_path, "in_hand", now_s)
                if obs_ih is not None:
                    pts_ih, cols_ih = rgbd_to_world_pointcloud(
                        obs_ih, min_depth=0.06, max_depth=0.80, stride=2, workspace_min=w_min, workspace_max=w_max,
                    )
                    clouds.append((pts_ih, cols_ih))

            def mask_robot_points(pts_arr, cols_arr):
                if len(pts_arr) == 0:
                    return pts_arr, cols_arr
                rel_tcp = (pts_arr - p_tcp) @ r_tcp
                is_robot = (
                    (rel_tcp[:, 2] < -0.014)
                    | ((rel_tcp[:, 2] < 0.045) & (np.abs(rel_tcp[:, 1]) > 0.028) & (np.abs(rel_tcp[:, 1]) < 0.16)
                       & (np.abs(rel_tcp[:, 0]) < 0.10))
                )
                return pts_arr[~is_robot], cols_arr[~is_robot]

            # Both front-overhead and wrist cameras view the target from above -> fuse directly for dense coverage.
            pts_fused, cols_fused = fuse_pointclouds(clouds, voxel_size=0.004)
            pts_fused, cols_fused = mask_robot_points(pts_fused, cols_fused)
            cached_candidates = detector.detect(pts_fused, cols_fused, gripper_geom)

        q_meas = np.asarray(robot.get_joint_positions(), dtype=np.float64)
        q_arm_meas = np.array([q_meas[i] for i in idx_arm], dtype=np.float64)
        jac_all = art_view.get_jacobians()
        j_l8 = np.asarray(jac_all[0, jac_body_idx, :, :][:, idx_arm], dtype=np.float64)
        j_tcp = shift_jacobian_to_tcp(j_l8, p_tcp - p_l8)
        q7_to_yaw_sign = 1.0 if float(j_tcp[5, 6]) >= 0.0 else -1.0

        cmd = planner.step(
            now_s, p_tcp, r_tcp, cached_candidates,
            new_observation=new_obs,
            q7_rad=float(q_arm_meas[6]),
            q7_to_yaw_sign=q7_to_yaw_sign,
        )

        # Update live 3D visual marker ONLY from depth-camera-estimated grasp pose.
        if cmd.predicted_grasp is not None and cmd.phase in (GraspPhase.PREGRASP_SERVO, GraspPhase.DESCEND_GRASP):
            gp = cmd.predicted_grasp.translation
            marker_t_op.Set(Gf.Vec3d(float(gp[0]), float(gp[1]), float(gp[2])))
            marker_r_op.Set(math.degrees(cmd.predicted_grasp.yaw))
        else:
            marker_t_op.Set(Gf.Vec3d(0.0, 0.0, -1.0))

        ff_vel = 0.75 * cmd.target_vel if cmd.target_vel is not None else None
        target_omega = np.array([0.0, 0.0, 0.65 * cmd.target_yaw_rate], dtype=np.float64) if cmd.target_yaw_rate else None
        dq_arm = ik.compute_joint_velocity(
            q_arm_meas, p_tcp, r_tcp, j_tcp, cmd.target_pos, cmd.target_rot,
            target_vel=ff_vel, target_omega=target_omega,
        )
        q_arm_cmd = np.clip(q_arm_meas + dq_arm * dt, FRANKA_Q_MIN, FRANKA_Q_MAX)
        # Pass damped joint_velocities alongside joint_positions to cancel PhysX PD drag without overshoot.
        robot.apply_action(ArticulationAction(
            joint_positions=build_full_q(q_arm_cmd, cmd.gripper_q),
            joint_velocities=build_full_dq(0.55 * dq_arm),
        ))

        do_render = (not args.headless) or (step_idx % perception_stride == 0) or (planner.phase in (GraspPhase.LIFT, GraspPhase.CLOSE_GRIPPER))
        world.step(render=do_render)

        # Evaluation telemetry (ground-truth fish pose used ONLY for post-step logging, never control).
        cache.Clear()
        trace["t"].append(now_s)
        trace["car_xy"].append((cx, cy))
        trace["tcp_xy"].append((float(p_tcp[0]), float(p_tcp[1])))
        trace["tcp_z"].append(float(p_tcp[2]))
        if cmd.tracked_grasp is not None:
            trace["det_xy"].append((float(cmd.tracked_grasp.translation[0]), float(cmd.tracked_grasp.translation[1])))

        fish_positions = {}
        for prim_path, label, _ in fish_specs:
            fp = np.array(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(prim_path)).ExtractTranslation())
            fish_positions[label] = fp
            trace["fish_z"][label].append(float(fp[2]))
            if float(fp[2]) > fish_max_z[label]:
                fish_max_z[label] = float(fp[2])

        if cmd.tracked_grasp is not None and fish_positions:
            min_err = min(float(np.linalg.norm(cmd.tracked_grasp.translation[:2] - fp[:2]))
                          for fp in fish_positions.values())
            perception_errors_mm.append(min_err * 1000.0)
        if planner.phase == GraspPhase.PREGRASP_SERVO and now_s >= 1.5 and fish_positions:
            min_tcp_err = min(float(np.linalg.norm(p_tcp[:2] - fp[:2])) for fp in fish_positions.values())
            tracking_xy_errors_mm.append(min_tcp_err * 1000.0)

        # Optional multi-view HDF5 recording & snapshot composition at perception rate.
        if step_idx % perception_stride == 0 and (recorder.enabled or args.output_dir is not None):
            ov_rgb = ov_cam.get_rgba()[:, :, :3].copy() if ov_cam is not None else None
            tp_rgb = obs_tp.rgb if obs_tp is not None else None
            tp_depth = obs_tp.depth if obs_tp is not None else None
            ih_rgb = obs_ih.rgb if obs_ih is not None else (
                ih_cam.get_rgba()[:, :, :3].copy() if ih_cam.get_rgba() is not None else None
            )
            if recorder.enabled:
                recorder.append(
                    now_s,
                    rgb_views={"main_overview": ov_rgb, "realsense_rgb": tp_rgb, "wrist_inhand_rgb": ih_rgb},
                    depth_views={"realsense": tp_depth},
                    states={
                        "tcp_pos": p_tcp,
                        "joint_positions": q_meas,
                        "grasp_target": cmd.target_pos,
                    },
                )
            if args.output_dir is not None and ov_rgb is not None and tp_rgb is not None and tp_depth is not None:
                grid = compose_multiview_grid({
                    "Main Overview": ov_rgb,
                    "Fixed RealSense RGB": tp_rgb,
                    "Fixed RealSense Depth": colorize_depth(tp_depth, min_depth=0.25, max_depth=1.35),
                    "Wrist In-Hand RealSense": ih_rgb if ih_rgb is not None else np.zeros_like(tp_rgb),
                }, tile_size=(320, 240))
                if multiview_servo is None and planner.phase == GraspPhase.PREGRASP_SERVO and cmd.dwell_elapsed_s >= min(0.30, args.dwell_s * 0.5):
                    multiview_servo = grid
                if multiview_lift is None and planner.phase == GraspPhase.LIFT and p_tcp[2] > 0.18:
                    multiview_lift = grid

        if step_idx % 30 == 0:
            fp0 = next(iter(fish_positions.values()))
            det_str = np.round(cmd.tracked_grasp.translation, 3).tolist() if cmd.tracked_grasp else None
            unwind_tag = " [UNWIND]" if cmd.is_unwinding else ""
            print(
                f"t={now_s:4.1f}s phase={cmd.phase.value:14s} dwell={cmd.dwell_elapsed_s:.2f}s "
                f"dxy={cmd.delta_xy_m*1000:4.1f}mm dyaw={cmd.delta_yaw_deg:4.1f}deg q7={math.degrees(q_arm_meas[6]):+5.0f}deg{unwind_tag} "
                f"cands={len(cached_candidates):2d} corr={tracker.last_correspondence:.2f} "
                f"tcp={np.round(p_tcp, 3).tolist()} det={det_str} fish={np.round(fp0, 3).tolist()}",
                flush=True,
            )

        if (args.headless and args.mode == "catch" and planner.phase == GraspPhase.READY
                and sum(1 for z in fish_max_z.values() if z >= 0.12) >= args.num_fish):
            break

        step_idx += 1

    if args.output_dir is not None and ov_cam is not None:
        final_tp = read_rgbd_observation(tp_cam, tp_cam_path, "third_person", step_idx * dt)
        final_ih = ih_cam.get_rgba()[:, :, :3].copy()
        final_ov = ov_cam.get_rgba()[:, :, :3].copy()
        final_grid = compose_multiview_grid({
            "Main Overview": final_ov,
            "Fixed RealSense RGB": final_tp.rgb if final_tp is not None else np.zeros((240, 320, 3), dtype=np.uint8),
            "Fixed RealSense Depth": colorize_depth(final_tp.depth, min_depth=0.25, max_depth=1.35) if final_tp is not None else np.zeros((240, 320, 3), dtype=np.uint8),
            "Wrist In-Hand RealSense": final_ih,
        }, tile_size=(320, 240))
        if multiview_servo is None:
            multiview_servo = final_grid
        if multiview_lift is None:
            multiview_lift = final_grid

    saved_h5 = recorder.save()
    saved_video = None
    if saved_h5 is not None and args.export_video is not None:
        saved_video = export_h5_to_video(saved_h5, args.export_video, fps=int(physics_hz // perception_stride))

    caught_count = sum(1 for z in fish_max_z.values() if z >= 0.12)
    median_perc_err = float(np.median(perception_errors_mm)) if perception_errors_mm else 999.0
    median_track_err = float(np.median(tracking_xy_errors_mm)) if tracking_xy_errors_mm else 999.0

    report = {
        "mode": args.mode,
        "num_fish": args.num_fish,
        "caught_fish_count": caught_count,
        "completed_cycles": planner.completed_cycles,
        "duration_s": round(step_idx * dt, 2),
        "fish_max_lift_z_cm": {k: round(v * 100.0, 2) for k, v in fish_max_z.items()},
        "median_rgbd_grasp_xy_error_mm": round(median_perc_err, 2),
        "median_tcp_tracking_xy_error_mm": round(median_track_err, 2),
        "depth_estimated_ground_z_mm": round(z_ground * 1000.0, 2),
        "car_scale": args.car_scale,
        "car_speed_range_mps": [args.min_speed, args.max_speed],
        "dwell_s": args.dwell_s,
        "recorded_h5": str(saved_h5) if saved_h5 else None,
        "exported_video": str(saved_video) if saved_video else None,
    }

    if args.output_dir is not None:
        save_summary_figure(args.output_dir, multiview_servo, multiview_lift, trace, bounds, report)

    print(
        f"ANYGRASP_FISH_DONE mode={args.mode} caught={caught_count}/{args.num_fish} "
        f"max_z_cm={report['fish_max_lift_z_cm']} rgbd_err={median_perc_err:.1f}mm "
        f"track_err={median_track_err:.1f}mm duration={report['duration_s']:.1f}s",
        flush=True,
    )
    if args.headless and args.mode == "catch" and caught_count < 1:
        raise RuntimeError(f"Dynamic fish catching did not lift any fish cleanly: {report}")
    if args.headless and args.mode == "track" and median_track_err > 25.0:
        raise RuntimeError(f"Continuous RGB-D tracking error too high: {median_track_err:.1f} mm")
    print("ANYGRASP_FISH_PASS", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true", help="Run without GUI window.")
    parser.add_argument("--mode", choices=["catch", "track"], default="catch",
                        help="'track' continuously follows the moving fish; 'catch' locks steadily then grasps & drops.")
    parser.add_argument("--seconds", type=float, default=0.0,
                        help="Duration in seconds (0 = continuous in GUI; defaults to 20 s in headless).")
    parser.add_argument("--num-fish", type=int, default=1, choices=[1, 2],
                        help="Number of distinct-colored fish riding on the car tray.")
    parser.add_argument("--car-scale", type=float, default=0.30, help="Uniform scale for Racecar.")
    parser.add_argument("--min-speed", type=float, default=0.06, help="Min roaming speed (m/s).")
    parser.add_argument("--max-speed", type=float, default=0.08, help="Max roaming speed (m/s; ~0.08 m/s nominal).")
    parser.add_argument("--pause-prob", type=float, default=0.15, help="Start-stop pause probability.")
    parser.add_argument("--dwell-s", type=float, default=0.65,
                        help="Seconds of continuous steady lock required before closing to catch.")
    parser.add_argument("--pregrasp-offset-z", type=float, default=0.006,
                        help="Vertical offset (m) above fish grasp height during tracking (default 0.006 m = near fish level).")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed for roaming path.")
    parser.add_argument("--no-multi-viewport", dest="multi_viewport", action="store_false",
                        help="Disable secondary RealSense viewport windows in GUI mode.")
    parser.set_defaults(multi_viewport=True)
    parser.add_argument("--record-h5", type=Path, default=None,
                        help="Optional HDF5 path to record synchronized multi-view RGB/Depth/state episode (off by default).")
    parser.add_argument("--export-video", type=Path, default=None,
                        help="Optional MP4 path to render the recorded --record-h5 episode as a multi-angle video.")
    parser.add_argument("--output-dir", type=Path, help="Save verification multi-view snapshots, plots, and result.json.")
    args = parser.parse_args()

    if args.headless and args.seconds <= 0:
        args.seconds = 20.0
    if args.output_dir is not None:
        args.output_dir = args.output_dir.resolve()
        args.output_dir.mkdir(parents=True, exist_ok=True)

    root = Path(__file__).resolve().parents[1]
    assets_root = Path(os.environ.get("NEUROFUSION_ASSETS") or root.parent / "assets").expanduser()
    robot_usd = (assets_root / "robots/neurofusion/assemblies/franka_panda_rh_p12_rn_dual_tactile.usd").resolve()
    vehicle_usd = (assets_root / "objects/vehicles/racecar/racecar.usda").resolve()
    fish_usd = (assets_root / "objects/neurofusion/fish/spindle_fish.usd").resolve()
    for p in (robot_usd, vehicle_usd, fish_usd):
        if not p.is_file():
            raise FileNotFoundError(p)

    from isaacsim import SimulationApp

    app = SimulationApp({
        "headless": args.headless,
        "extra_args": ["--/app/extensions/registryEnabled=false"],
    })
    try:
        run(app, args, robot_usd, vehicle_usd, fish_usd)
    except Exception:
        traceback.print_exc()
        raise
    finally:
        app.close()


if __name__ == "__main__":
    main()
