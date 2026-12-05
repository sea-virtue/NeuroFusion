"""Isaac Sim 5.1 RGB-only Franka following baseline."""

import argparse
import csv
from math import atan2, cos, pi, sin
import os
from pathlib import Path

import numpy as np


PHYSICS_HZ = 60
CAMERA_HZ = 20
RESOLUTION = (320, 240)
CAMERA_POSITION = np.array([0.92, -0.72, 1.45])
MARKER_SURFACE_Z = 0.115
FOLLOW_Z = 0.36


def target_pose(t):
    # Keep the first course within the forward reach of the stationary Franka.
    phase = 0.72 * t + 0.18 * sin(1.5 * t)
    x = 0.48 + 0.14 * cos(phase)
    y = 0.22 * sin(phase)
    yaw = atan2(0.22 * cos(phase), -0.14 * sin(phase))
    return x, y, yaw


def red_centroid(rgb):
    red, green, blue = rgb.astype(np.int16).transpose(2, 0, 1)
    rows, cols = np.where((red > 100) & (red - green > 50) & (red - blue > 50))
    if rows.size < 30:
        return None
    return np.array([[cols.mean() + 0.5, rows.mean() + 0.5]])


def follow_goal(world_xy):
    x, y = world_xy
    if not (0.28 <= x <= 0.71 and -0.28 <= y <= 0.28):
        return None
    return np.array([x, y, FOLLOW_Z])


def intersect_marker_plane(ray_point):
    direction = ray_point - CAMERA_POSITION
    if direction[2] >= 0:
        raise ValueError("The camera ray does not intersect the marker plane in front of the camera")
    scale = (MARKER_SURFACE_Z - CAMERA_POSITION[2]) / direction[2]
    return (CAMERA_POSITION + scale * direction)[:2]


def setup_visuals(stage, vehicle_path, headless):
    from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade

    def cube(path, pos, size, color):
        prim = UsdGeom.Cube.Define(stage, path)
        prim.CreateSizeAttr(1.0)
        prim.AddTranslateOp().Set(Gf.Vec3d(*pos))
        prim.AddScaleOp().Set(Gf.Vec3f(*size))
        prim.CreateDisplayColorPrimvar().Set([Gf.Vec3f(*color)])
        return prim

    UsdLux.DomeLight.Define(stage, "/World/Fill").CreateIntensityAttr(300.0)
    UsdLux.DistantLight.Define(stage, "/World/Key").CreateIntensityAttr(850.0)

    target = UsdGeom.Xform.Define(stage, "/World/MovingTarget")
    translate = target.AddTranslateOp()
    rotate = target.AddRotateZOp()
    vehicle = UsdGeom.Xform.Define(stage, "/World/MovingTarget/Racecar")
    vehicle.GetPrim().GetReferences().AddReference(str(vehicle_path))
    # The source asset is anchored at the rear axle. Centre the visual under the target.
    vehicle.AddTranslateOp().Set(Gf.Vec3d(-0.066, 0, 0.001))
    vehicle.AddScaleOp().Set(Gf.Vec3f(0.44, 0.44, 0.44))
    cube("/World/MovingTarget/MarkerMount", (0, 0, 0.089), (0.070, 0.061, 0.04), (0.1, 0.1, 0.12))
    marker = cube("/World/MovingTarget/Marker", (0, 0, MARKER_SURFACE_Z - 0.003),
                  (0.076, 0.068, 0.006), (0.65, 0.01, 0.01))
    material = UsdShade.Material.Define(stage, "/World/MarkerMaterial")
    shader = UsdShade.Shader.Define(stage, "/World/MarkerMaterial/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.65, 0.01, 0.01))
    shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.5, 0.005, 0.005))
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(marker.GetPrim()).Bind(material)
    # A visual obstruction above the robot's working plane keeps the task contact-free.
    cube("/World/Occluder", (0.62, -0.08, 0.54), (0.15, 0.13, 0.016), (0.18, 0.20, 0.22))

    def camera_prim(path, eye, look_at, up, focal_length):
        camera = UsdGeom.Camera.Define(stage, path)
        camera.CreateHorizontalApertureAttr(20.0)
        camera.CreateVerticalApertureAttr(15.0)
        camera.CreateFocalLengthAttr(focal_length)
        camera.CreateClippingRangeAttr(Gf.Vec2f(0.01, 20.0))
        view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*look_at), Gf.Vec3d(*up))
        camera.AddTransformOp().Set(view.GetInverse())
        return camera

    rgb_camera = camera_prim("/World/SceneRGB", CAMERA_POSITION, (0.42, 0, 0.12), (0, 0, 1), 25.0)
    if not headless:
        from omni.kit.viewport.utility import get_active_viewport

        view = camera_prim("/World/Overview", (1.25, 1.0, 0.94), (0.34, 0, 0.24), (0, 0, 1), 23.0)
        viewport = get_active_viewport()
        if viewport is not None:
            viewport.camera_path = view.GetPath()
    return str(rgb_camera.GetPath()), translate, rotate


def save_episode(directory, frames, times, rows):
    directory.mkdir(parents=True, exist_ok=True)
    # In this baseline the simulator read time is the capture-time proxy. The trace
    # keeps simulator truth and end effector measurements separate from replay input.
    np.savez_compressed(directory / "rgb_replay.npz", rgb=np.stack(frames),
                        available_ns=np.asarray(times, dtype=np.int64),
                        capture_time_basis="host_receipt_proxy")
    with (directory / "following.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("sim_time_s", "follow_target_valid", "estimated_x_m", "estimated_y_m",
                         "sim_target_x_m_at_read", "sim_target_y_m_at_read", "eef_x_m", "eef_y_m", "eef_z_m"))
        writer.writerows(rows)


def load_rgb_observations(path):
    """Read the simulator's RGB recording in the v3 policy environment."""
    import torch
    from neurofusion.models.hierarchical_policy import HierarchicalObservation

    with np.load(path, allow_pickle=False) as episode:
        frames = episode["rgb"]
        times = episode["available_ns"]
        basis = str(episode["capture_time_basis"].item())
    if frames.ndim != 4 or frames.shape[-1] != 3 or frames.dtype != np.uint8:
        raise ValueError("Expected N x H x W x 3 uint8 RGB frames")
    if not len(frames) or times.dtype != np.int64 or times.shape != (len(frames),):
        raise ValueError("Each frame needs an integer simulator read time")
    if times[0] < 0 or np.any(times[1:] <= times[:-1]) or basis != "host_receipt_proxy":
        raise ValueError("Expected strictly increasing simulator read times with receipt proxy basis")
    for rgb, time_ns in zip(frames, times):
        image = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float().div(255)
        yield HierarchicalObservation("rgb", int(time_ns), image, captured_ns=int(time_ns),
                                      capture_time_basis=basis)


def run(app, args):
    from isaacsim.core.api import World
    from isaacsim.core.utils.stage import get_current_stage
    from isaacsim.core.utils.nucleus import get_assets_root_path
    from isaacsim.robot.manipulators.examples.franka.franka import Franka
    from isaacsim.robot.manipulators.examples.franka.controllers.rmpflow_controller import RMPFlowController
    from isaacsim.sensors.camera import Camera
    from pxr import Gf

    robot_usd = args.franka_usd
    if robot_usd is None:
        assets = get_assets_root_path()
        if not assets:
            raise RuntimeError("Set --franka-usd to a local Franka USD asset")
        robot_usd = f"{assets}/Isaac/Robots/FrankaRobotics/FrankaPanda/franka.usd"

    world = World(stage_units_in_meters=1.0, physics_dt=1 / PHYSICS_HZ, rendering_dt=1 / PHYSICS_HZ)
    world.scene.add_ground_plane(color=np.array([0.55, 0.58, 0.62]))
    robot = world.scene.add(Franka(prim_path="/World/Franka", name="franka", usd_path=str(robot_usd)))
    robot.set_joints_default_state(positions=np.array([0, -0.5, 0, -2.4, 0, 2, 0.8, 0.04, 0.04]))
    camera_path, translate, rotate = setup_visuals(get_current_stage(), args.vehicle_usd, args.headless)
    camera = Camera(prim_path=camera_path, frequency=CAMERA_HZ, resolution=RESOLUTION)
    world.reset()
    camera.initialize()
    controller = RMPFlowController(name="franka_follow", robot_articulation=robot)

    frames, times, rows = [], [], []
    latest_frame = None
    latest_sample_step = None
    goal = robot.end_effector.get_world_pose()[0].copy()
    tracking = False
    for step in range(round(args.seconds * PHYSICS_HZ)):
        if not app.is_running():
            break
        time_s = step / PHYSICS_HZ
        x, y, yaw = target_pose(time_s)
        translate.Set(Gf.Vec3d(x, y, 0))
        rotate.Set(yaw * 180 / pi)
        # Once observations go stale, hold the current simulated end-effector pose.
        if tracking and step - latest_sample_step > PHYSICS_HZ // 5:
            goal = robot.end_effector.get_world_pose()[0].copy()
            tracking = False
        robot.apply_action(controller.forward(target_end_effector_position=goal))
        world.step(render=True)

        frame_info = camera.get_current_frame()
        frame_id = frame_info.get("rendering_frame")
        if frame_id is None or frame_id == latest_frame:
            continue
        rgba = np.asarray(camera.get_rgba(device="cpu"))
        if rgba.shape != (RESOLUTION[1], RESOLUTION[0], 4) or rgba.dtype != np.uint8:
            continue
        latest_frame = frame_id
        latest_sample_step = step
        rgb = rgba[:, :, :3].copy()
        center = red_centroid(rgb)
        estimate = None
        target = None
        if center is not None:
            ray_point = camera.get_world_points_from_image_coords(center, np.array([1.0]))[0]
            estimate = intersect_marker_plane(ray_point)
            target = follow_goal(estimate)
        eef = robot.end_effector.get_world_pose()[0]
        if target is not None:
            goal = target
        elif tracking:
            goal = eef.copy()
        tracking = target is not None
        rows.append((time_s, tracking, *(estimate if estimate is not None else (None, None)), x, y, *eef))
        frames.append(rgb)
        times.append(round((step + 1) * 1e9 / PHYSICS_HZ))

    if not frames:
        raise RuntimeError("The Isaac Sim camera did not provide new uint8 RGBA frames")
    save_episode(args.output, frames, times, rows)
    print(f"Isaac RGB frames: {len(frames)}; valid follow targets: {sum(row[1] for row in rows)}", flush=True)
    tracked = [row for row in rows if row[1]]
    if not tracked:
        raise RuntimeError("The camera did not produce a valid target inside the tracking region")
    error = np.linalg.norm(
        np.array([row[6:8] for row in tracked]) - np.array([row[2:4] for row in tracked]), axis=1
    )
    ee_path = np.array([row[6:9] for row in rows])
    travelled = np.linalg.norm(np.diff(ee_path, axis=0), axis=1).sum()
    print(f"End effector travelled {travelled:.3f} m. "
          f"XY error to visual goal: median {np.median(error):.3f} m, P95 {np.quantile(error, 0.95):.3f} m.",
          flush=True)


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--output", type=Path, default=root / "outputs/isaacsim/dynamic-tracking")
    parser.add_argument("--vehicle-usd", type=Path, help="Override the Racecar USD under NEUROFUSION_ASSETS.")
    parser.add_argument("--franka-usd", type=Path)
    args = parser.parse_args()
    if not np.isfinite(args.seconds) or args.seconds <= 0:
        parser.error("--seconds must be positive and finite")
    asset_root = Path(os.environ.get("NEUROFUSION_ASSETS") or root.parent / "assets").expanduser()
    vehicle = (args.vehicle_usd or asset_root / "objects/vehicles/racecar/racecar.usda").expanduser()
    if not vehicle.is_file():
        parser.error(f"Racecar USD missing at {vehicle}. Install the tracking asset pack or pass --vehicle-usd.")
    args.vehicle_usd = vehicle.resolve()
    if args.franka_usd is None:
        local = asset_root / "robots/tacex/tacex/Franka/GelSight_Mini/Gripper/panda_arm_hand/panda_arm_hand.usd"
        if local.is_file():
            args.franka_usd = local
    if args.franka_usd is not None:
        args.franka_usd = args.franka_usd.resolve(strict=True)

    from isaacsim import SimulationApp

    app = SimulationApp({"headless": args.headless, "extra_args": ["--/app/extensions/registryEnabled=false"]})
    try:
        run(app, args)
    finally:
        app.close()


if __name__ == "__main__":
    main()
