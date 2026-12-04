import os
from importlib.metadata import version
from math import isclose
from pathlib import Path

from isaaclab.app import AppLauncher


def main():
    asset_root = Path(os.environ["NEUROFUSION_ASSETS"])
    robot_path = asset_root / "robots/labutopia/Franka.usd"
    if not robot_path.is_file():
        raise FileNotFoundError(robot_path)

    launcher = AppLauncher(headless=True, kit_args="--/app/extensions/registryEnabled=false")
    app = launcher.app
    try:
        import numpy as np
        import torch
        from isaacsim.core.api import World
        from isaacsim.core.api.objects import DynamicCuboid
        from pxr import Usd, UsdPhysics

        robot_stage = Usd.Stage.Open(str(robot_path))
        if not robot_stage:
            raise RuntimeError(f"Could not open the migrated robot asset {robot_path}")
        articulations = [prim for prim in robot_stage.Traverse() if prim.HasAPI(UsdPhysics.ArticulationRootAPI)]
        joints = [prim for prim in robot_stage.Traverse() if prim.IsA(UsdPhysics.Joint)]
        if not articulations or len(joints) < 7:
            raise RuntimeError(f"Incomplete robot asset {robot_path}, found {len(joints)} joints")
        print(f"Loaded local Franka asset with {len(joints)} joints", flush=True)

        if torch.tensor([2, 3], device="cuda").sum().item() != 5:
            raise RuntimeError("Unexpected CUDA tensor result")
        print(f"CUDA device: {torch.cuda.get_device_name()}", flush=True)

        world = World(stage_units_in_meters=1.0, physics_dt=1 / 60)
        world.scene.add_ground_plane(restitution=0.0)
        cube = world.scene.add(
            DynamicCuboid(
                prim_path="/World/SmokeCube",
                name="smoke_cube",
                position=np.array([0.0, 0.0, 1.0]),
                size=0.2,
            )
        )
        world.reset()
        initial_height = float(cube.get_world_pose()[0][2])
        for _ in range(120):
            world.step(render=False)
        final_height = float(cube.get_world_pose()[0][2])
        final_speed = float(np.linalg.norm(cube.get_linear_velocity()))
        if initial_height < 0.9 or not isclose(final_height, 0.1, abs_tol=0.03) or final_speed >= 0.05:
            raise RuntimeError(f"Unexpected cube motion, z={initial_height} -> {final_height}, speed={final_speed}")
        print(f"ISAACSIM_CHECK_PASS {version('isaacsim')} steps=120 z={initial_height:.3f}->{final_height:.3f}m", flush=True)
    finally:
        app.close()


if __name__ == "__main__":
    main()
