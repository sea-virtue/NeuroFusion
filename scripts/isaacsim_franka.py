import argparse
import asyncio
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from isaacsim import SimulationApp


def capture_frame(app, destination):
    from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport

    viewport = get_active_viewport()
    if viewport is None:
        raise RuntimeError("There is no active Isaac Sim viewport to capture")
    print(f"Capturing {viewport.camera_path} at {viewport.resolution}", flush=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as directory:
        frame = Path(directory) / destination.name
        capture = capture_viewport_to_file(viewport, file_path=str(frame))
        pending = asyncio.ensure_future(capture.wait_for_result())
        for _ in range(180):
            app.update()
            if pending.done():
                pending.result()
                if frame.is_file():
                    frame.replace(destination)
                    return
        pending.cancel()
    raise RuntimeError(f"Isaac Sim did not produce {destination}")


def set_demo_view():
    from isaacsim.core.utils.stage import get_current_stage
    from omni.kit.viewport.utility import get_active_viewport
    from pxr import Gf, UsdGeom, UsdLux

    stage = get_current_stage()
    ambient = UsdLux.DomeLight.Define(stage, "/World/Lighting/Ambient")
    ambient.CreateIntensityAttr(210.0)
    key = UsdLux.DistantLight.Define(stage, "/World/Lighting/Key")
    key.CreateIntensityAttr(800.0)
    key.CreateAngleAttr(3.0)
    UsdGeom.Xformable(key).AddRotateXYZOp().Set(Gf.Vec3f(26, -30, -25))

    camera = UsdGeom.Camera.Define(stage, "/World/DemoCamera")
    camera.CreateFocalLengthAttr(23.0)
    camera.CreateClippingRangeAttr(Gf.Vec2f(0.01, 100.0))
    eye = Gf.Vec3d(1.56, 1.21, 1.04)
    center = Gf.Vec3d(0.23, 0.10, 0.31)
    view = Gf.Matrix4d().SetLookAt(eye, center, Gf.Vec3d(0, 0, 1))
    UsdGeom.Xformable(camera).AddTransformOp().Set(view.GetInverse())
    viewport = get_active_viewport()
    if viewport is None:
        raise RuntimeError("Could not activate the Franka demonstration camera")
    viewport.camera_path = camera.GetPath()


def run_pick_place(app, *, headless, keep_open, robot_path, image_path):
    import numpy as np
    from isaacsim.core.api import World
    from isaacsim.core.api.objects import DynamicCuboid, VisualCuboid
    from isaacsim.robot.manipulators.examples.franka.controllers import PickPlaceController
    from isaacsim.robot.manipulators.examples.franka.franka import Franka

    world = World(stage_units_in_meters=1.0, physics_dt=1 / 60, rendering_dt=1 / 60)
    world.scene.add_ground_plane(restitution=0.0, color=np.array([0.26, 0.30, 0.36]))

    robot = world.scene.add(
        Franka(
            prim_path="/World/Franka",
            name="franka",
            usd_path=str(robot_path),
            gripper_open_position=np.array([0.04, 0.04]),
            deltas=np.array([0.04, 0.04]),
        )
    )
    home_joints = np.array([0.0, -0.5, 0.0, -2.4, 0.0, 2.0, 0.8, 0.04, 0.04])
    robot.set_joints_default_state(positions=home_joints)
    size = 0.045
    start = np.array([0.43, -0.18, size / 2])
    target = np.array([0.43, 0.20, size / 2])
    cube = world.scene.add(
        DynamicCuboid(
            prim_path="/World/Block", name="block", position=start,
            size=size, mass=0.04, color=np.array([0.96, 0.34, 0.12]),
        )
    )
    world.scene.add(
        VisualCuboid(
            prim_path="/World/Target", name="target", position=np.array([*target[:2], 0.001]),
            size=1.0, scale=np.array([0.10, 0.10, 0.002]), color=np.array([0.12, 0.66, 0.55]),
        )
    )
    world.reset()
    if not headless:
        set_demo_view()
    controller = PickPlaceController(name="pick_place", gripper=robot.gripper, robot_articulation=robot)
    render = not headless
    highest = start[2]
    grasp_offset = np.array([0.0, 0.0, 0.02])

    for steps in range(1, 1201):
        if not app.is_running():
            return False
        position = cube.get_world_pose()[0]
        action = controller.forward(
            picking_position=position,
            placing_position=target,
            current_joint_positions=robot.get_joint_positions(),
            end_effector_offset=grasp_offset,
        )
        robot.apply_action(action)
        world.step(render=render)
        highest = max(highest, float(cube.get_world_pose()[0][2]))
        if controller.is_done():
            break
    for _ in range(60):
        if not app.is_running():
            return False
        world.step(render=render)

    final = cube.get_world_pose()[0]
    error = float(np.linalg.norm(final[:2] - target[:2]))
    lift = highest - start[2]
    speed = float(np.linalg.norm(cube.get_linear_velocity()))
    result = (
        f"steps={steps} lift={lift:.3f}m target_error={error:.3f}m "
        f"z={final[2]:.3f}m speed={speed:.3f}m/s"
    )
    block_at_rest = abs(final[2] - target[2]) <= 0.015 and speed <= 0.05
    if not (controller.is_done() and lift >= 0.08 and error <= 0.04 and block_at_rest):
        raise RuntimeError(f"Franka did not complete the physical pick-and-place: {result}")
    print(f"FRANKA_PICK_PLACE_PASS {result}", flush=True)

    if image_path is not None or keep_open:
        world.pause()
    if image_path is not None:
        capture_frame(app, image_path)
    if keep_open:
        while app.is_running():
            app.update()
    return True


def main():
    parser = argparse.ArgumentParser(description="Run the local Franka pick-and-place demonstration.")
    parser.add_argument("--headless", action="store_true", help="Run without a window and exit after the check.")
    parser.add_argument("--exit-on-completion", action="store_true", help="Close the window after the check.")
    parser.add_argument("--capture", type=Path, metavar="PNG", help="Save a viewport image after the task.")
    args = parser.parse_args()
    if args.headless and args.capture:
        parser.error("--capture requires a render window")

    root = Path(os.environ["NEUROFUSION_ASSETS"])
    robot_path = root / "robots/tacex/tacex/Franka/GelSight_Mini/Gripper/panda_arm_hand/panda_arm_hand.usd"
    if not robot_path.is_file():
        raise FileNotFoundError(robot_path)

    app = SimulationApp({"headless": args.headless, "extra_args": ["--/app/extensions/registryEnabled=false"]})
    try:
        completed = run_pick_place(
            app, headless=args.headless,
            keep_open=not args.headless and not args.exit_on_completion, robot_path=robot_path,
            image_path=args.capture.resolve() if args.capture else None,
        )
        if args.headless and not completed:
            raise RuntimeError("Isaac Sim closed before the Franka check finished")
    finally:
        app.close()


if __name__ == "__main__":
    main()
