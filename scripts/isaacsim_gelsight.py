import argparse
import json
import os
import traceback
from pathlib import Path

from isaacsim import SimulationApp


def setup_scene_visuals(stage, asset_dir, gel_path):
    from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade

    dome = UsdLux.DomeLight.Define(stage, "/World/Lighting/Fill")
    dome.CreateIntensityAttr(240.0)
    key = UsdLux.DistantLight.Define(stage, "/World/Lighting/Key")
    key.CreateIntensityAttr(780.0)
    UsdGeom.Xformable(key).AddRotateXYZOp().Set(Gf.Vec3f(25, -32, -25))

    # Internal grazing RGB LEDs plus soft neutral fill inside the GelSight Mini case.
    for name, pos, color, intensity, radius in [
        ("RedLED",   ( 0.012,  0.000, 0.0215), (1.0, 0.15, 0.15), 22000.0, 0.0020),
        ("GreenLED", (-0.007,  0.011, 0.0215), (0.15, 1.0, 0.15), 22000.0, 0.0020),
        ("BlueLED",  (-0.007, -0.011, 0.0215), (0.15, 0.25, 1.0), 22000.0, 0.0020),
        ("FillLED",  ( 0.000,  0.000, 0.0140), (0.85, 0.90, 0.95),  8000.0, 0.0030),
    ]:
        led = UsdLux.SphereLight.Define(stage, f"/World/GelSightMini/{name}")
        led.CreateRadiusAttr(radius)
        led.CreateIntensityAttr(intensity)
        led.CreateColorAttr(Gf.Vec3f(*color))
        UsdGeom.Xformable(led).AddTranslateOp().Set(Gf.Vec3d(*pos))

    gel_mesh = UsdGeom.Mesh.Get(stage, gel_path)
    gel_mesh.CreateDoubleSidedAttr(True)
    # Allow the internal tactile camera depth buffer to hit the deformed gel mesh,
    # while keeping doNotCastShadows=True so the gel base does not block internal LEDs.
    gel_mesh.GetPrim().CreateAttribute("primvars:invisibleToSecondaryRays", Sdf.ValueTypeNames.Bool).Set(False)
    gel_mesh.GetPrim().CreateAttribute("primvars:doNotCastShadows", Sdf.ValueTypeNames.Bool).Set(True)

    tex_path = str(asset_dir / "Textures/extremely_high_res_gel_texture.png")
    material = UsdShade.Material.Define(stage, "/World/GelDisplay")
    shader = UsdShade.Shader.Define(stage, "/World/GelDisplay/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.28)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.05)
    shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)

    st_reader = UsdShade.Shader.Define(stage, "/World/GelDisplay/STReader")
    st_reader.CreateIdAttr("UsdPrimvarReader_float2")
    st_reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    st_reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)

    tex = UsdShade.Shader.Define(stage, "/World/GelDisplay/DiffuseTex")
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(tex_path)
    tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st_reader.ConnectableAPI(), "result")
    tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)

    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(), "rgb")
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(gel_mesh.GetPrim()).Bind(material)

    overview = UsdGeom.Camera.Define(stage, "/World/Overview")
    overview.CreateFocalLengthAttr(28.0)
    overview.CreateClippingRangeAttr(Gf.Vec2f(0.001, 1.0))
    view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(0.077, -0.061, 0.053), Gf.Vec3d(0, 0, 0.020), Gf.Vec3d(0, 0, 1))
    UsdGeom.Xformable(overview).AddTransformOp().Set(view.GetInverse())

    # Near clip at 24.35 mm slices past the gel base (24.0 mm) so the internal camera
    # looks directly at the underside of the top membrane (28.0 mm).
    camera = UsdGeom.Camera.Get(stage, "/World/GelSightMini/Camera")
    camera.CreateClippingRangeAttr(Gf.Vec2f(0.02435, 0.036))
    return overview.GetPath(), camera.GetPath()


def capture_phase(world, tactile_cam, overview_cam, directory, phase, render_frames=20):
    import numpy as np
    from PIL import Image

    for _ in range(render_frames):
        world.step(render=True)
    rgb = tactile_cam.get_rgba()[:, :, :3].copy()
    depth = tactile_cam.get_depth().copy()
    if directory is not None:
        Image.fromarray(rgb).save(directory / f"camera-{phase}.png")
        if phase == "pressed":
            overview_rgb = overview_cam.get_rgba()[:, :, :3].copy()
            Image.fromarray(overview_rgb).save(directory / "press-view.png")
    return rgb.astype(np.float32), depth


def save_outputs(directory, baseline, pressed, size, rgb_u, rgb_p, depth_delta_mm, report):
    import numpy as np
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.patches import Rectangle

    before = baseline.detach().cpu().numpy() * 1000.0
    after = pressed.detach().cpu().numpy() * 1000.0
    ordered = np.argsort(-before[:, 2])
    _, upper = np.unique(np.round(before[ordered, :2], 4), axis=0, return_index=True)
    upper = ordered[upper]
    depth = before[upper, 2] - after[upper, 2]

    figure = Figure(figsize=(6.4, 4.4), layout="constrained")
    FigureCanvasAgg(figure)
    ax = figure.subplots()
    plot = ax.tricontourf(before[upper, 0], before[upper, 1], depth, levels=14, cmap="cividis")
    ax.add_patch(Rectangle((-size * 500, -size * 500), size * 1000, size * 1000,
                           fill=False, edgecolor="white", linewidth=1.3, linestyle="--"))
    ax.set(aspect="equal", xlabel="X (mm)", ylabel="Y (mm)",
           title=f"GelSight Mini FEM · {report['commanded_travel_into_surface_mm']:.1f} mm press")
    figure.colorbar(plot, ax=ax, label="Downward displacement (mm)")
    figure.savefig(directory / "gel-displacement.png", dpi=160)

    cam_fig = Figure(figsize=(8.4, 3.8), layout="constrained")
    FigureCanvasAgg(cam_fig)
    ax1, ax2 = cam_fig.subplots(1, 2)
    vmax = max(1.2, float(np.nanmax(depth_delta_mm)))
    im1 = ax1.imshow(depth_delta_mm, cmap="inferno", vmin=-0.1, vmax=vmax)
    ax1.set_title("Tactile Camera Depth Delta (mm)")
    ax1.set_axis_off()
    cam_fig.colorbar(im1, ax=ax1, shrink=0.82, label="Indentation (mm)")
    rgb_diff = np.clip(np.abs(rgb_p - rgb_u) * 3.0, 0, 255).astype(np.uint8)
    ax2.imshow(rgb_diff)
    ax2.set_title("Tactile RGB |Pressed - Unloaded| x3")
    ax2.set_axis_off()
    cam_fig.savefig(directory / "camera-tactile-analysis.png", dpi=160)

    (directory / "result.json").write_text(json.dumps(report, indent=2) + "\n")


def run(app, args, asset_dir):
    import numpy as np
    import omni.physics.tensors as tensors
    import torch
    from isaacsim.core.api import World
    from isaacsim.core.api.materials import DeformableMaterial
    from isaacsim.core.api.objects import DynamicCuboid, VisualCuboid
    from isaacsim.core.prims import SingleDeformablePrim
    from isaacsim.core.utils.stage import get_current_stage
    from isaacsim.sensors.camera import Camera
    from omni.kit.viewport.utility import get_active_viewport
    from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

    world = World(stage_units_in_meters=1.0, physics_dt=1 / 240, rendering_dt=1 / 240, backend="torch", device="cuda:0")
    physics = world.get_physics_context()
    physics.enable_gpu_dynamics(True)
    physics.set_broadphase_type("GPU")
    physics.set_gravity(0.0)
    world.scene.add(VisualCuboid(
        prim_path="/World/Workbench", name="workbench", position=np.array([0.0, 0.0, -0.01]),
        scale=np.array([0.3, 0.3, 0.02]), size=1.0, color=np.array([0.28, 0.33, 0.40]),
    ))
    stage = get_current_stage()

    case = stage.DefinePrim("/World/GelSightMini", "Xform")
    case.GetReferences().AddReference(str(asset_dir / "Case.usd"), Sdf.Path("/GelsightMiniCase"))
    UsdPhysics.RigidBodyAPI(case).CreateRigidBodyEnabledAttr(False)
    for prim in Usd.PrimRange(case):
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)
    # Hide the glass plate and deactivate its remote S3 Red_Glass shader to avoid network stalls.
    for plate_path in ("/World/GelSightMini/plate", "/World/GelSightMini/plate/mesh"):
        plate_prim = stage.GetPrimAtPath(plate_path)
        if plate_prim:
            UsdGeom.Imageable(plate_prim).MakeInvisible()
            UsdShade.MaterialBindingAPI(plate_prim).UnbindAllBindings()
    plate_mat = stage.GetPrimAtPath("/World/GelSightMini/Looks/Plate")
    if plate_mat:
        plate_mat.SetActive(False)

    gel_root = UsdGeom.Xform.Define(stage, "/World/GelPad")
    gel_root.GetPrim().GetReferences().AddReference(
        str(asset_dir / "Gelpad_extremly_high_res.usd"), Sdf.Path("/Gelpad")
    )
    gel_root.ClearXformOpOrder()
    gel_root.AddTranslateOp().Set(Gf.Vec3d(0, 0, 0.024))
    gel_path = "/World/GelPad/mesh"

    material = DeformableMaterial(
        "/World/GelMaterial", youngs_modulus=40000, poissons_ratio=0.40,
        elasticity_damping=0.05, damping_scale=0.20, dynamic_friction=0.5,
    )
    world.scene.add(SingleDeformablePrim(
        prim_path=gel_path, deformable_material=material, name="gel", self_collision=False,
        solver_position_iteration_count=32, simulation_hexahedral_resolution=12,
    ))
    # Explicit restOffset (< contactOffset) is critical for PhysX 5 soft bodies; leaving restOffset
    # unset (-inf) falls back to a ~20 mm margin that crushes the 4 mm gel pad and produces NaNs.
    gel_collision = PhysxSchema.PhysxCollisionAPI.Apply(stage.GetPrimAtPath(gel_path))
    gel_collision.CreateContactOffsetAttr(0.0006)
    gel_collision.CreateRestOffsetAttr(0.0002)

    size = 0.008
    start_height = 0.046
    block = world.scene.add(DynamicCuboid(
        prim_path="/World/PressBlock", name="block", position=np.array([0.0, 0.0, start_height]),
        size=size, color=np.array([0.96, 0.43, 0.16]),
    ))
    UsdPhysics.RigidBodyAPI(block.prim).CreateKinematicEnabledAttr(True)
    block_collision = PhysxSchema.PhysxCollisionAPI.Apply(block.prim)
    block_collision.CreateContactOffsetAttr(0.0005)
    block_collision.CreateRestOffsetAttr(0.0)

    overview_path, tactile_cam_path = setup_scene_visuals(stage, asset_dir, gel_path)
    tactile_cam = Camera(prim_path=str(tactile_cam_path), resolution=(320, 240))
    overview_cam = Camera(prim_path=str(overview_path), resolution=(640, 480))

    world.reset()
    tactile_cam.initialize()
    tactile_cam.add_distance_to_image_plane_to_frame()
    overview_cam.initialize()
    if not args.headless:
        viewport = get_active_viewport()
        if viewport is not None:
            viewport.camera_path = overview_path

    sim = tensors.create_simulation_view("torch")
    soft = sim.create_soft_body_view(gel_path)
    nodes = soft.get_sim_nodal_positions().clone()
    print(f"Initial gel node Z [{float(nodes[..., 2].amin()):.6f}, {float(nodes[..., 2].amax()):.6f}] m", flush=True)
    targets = soft.get_sim_kinematic_targets().clone()
    targets[..., :3] = nodes
    base = nodes[0, :, 2] <= nodes[0, :, 2].amin() + 0.00065
    targets[..., 3] = (~base).float()
    index = torch.zeros(1, dtype=torch.int32, device=nodes.device)
    soft.set_sim_kinematic_targets(targets, index)
    probe = sim.create_rigid_body_view(str(block.prim.GetPath()))
    probe_target = probe.get_transforms().clone()

    def step(count, heights=None):
        for tick in range(count):
            if not app.is_running():
                raise RuntimeError("Isaac Sim closed before the press test completed")
            if heights is not None:
                probe_target[0, 2] = float(heights[tick])
                # Small pose increments let the GPU soft-body solver resolve each contact step.
                probe.set_transforms(probe_target, index)
            world.step(render=not args.headless and tick % 4 == 0)

    # 1. Rest stabilization + unloaded camera capture
    step(120)
    baseline = soft.get_sim_nodal_positions()[0].clone()
    if not torch.isfinite(baseline).all():
        raise RuntimeError("Gel nodes became non-finite during rest stabilization")
    top = float(baseline[:, 2].amax())
    if not (0.026 < top < 0.030 and 20 <= int(base.sum()) < len(baseline)):
        raise RuntimeError(f"Unexpected gel at rest, top={top:.5f} m, attached nodes={int(base.sum())}")
    rgb_unloaded, depth_unloaded = capture_phase(world, tactile_cam, overview_cam, args.output_dir, "unloaded")

    # 2. Controlled vertical press + hold + pressed camera capture
    press_height = top + size / 2 - args.indent_mm / 1000.0
    descent = np.linspace(start_height, press_height, 300)
    step(len(descent), descent)
    step(240)
    pressed = soft.get_sim_nodal_positions()[0].clone()
    if not torch.isfinite(pressed).all():
        raise RuntimeError("PhysX returned non-finite gel nodal positions after contact")
    block_height = float(probe.get_transforms()[0, 2])
    displacement = float((baseline[:, 2] - pressed[:, 2]).amax())
    print(f"nodes={len(baseline)} anchored={int(base.sum())} gel_top={top:.6f} block_height={block_height:.6f} "
          f"max_displacement_mm={displacement * 1000:.4f}", flush=True)
    if abs(block_height - press_height) > 0.0001 or not (0.0003 < displacement < 0.003):
        raise RuntimeError("The controlled press did not produce a stable indentation")
    rgb_pressed, depth_pressed = capture_phase(world, tactile_cam, overview_cam, args.output_dir, "pressed")

    # 3. Unload + elastic rebound + recovered camera capture
    step(len(descent), descent[::-1])
    step(480)
    recovered = soft.get_sim_nodal_positions()[0].clone()
    if not torch.isfinite(recovered).all():
        raise RuntimeError("PhysX returned non-finite gel nodal positions after unloading")
    residual = float(torch.abs(baseline[:, 2] - recovered[:, 2]).amax())
    if residual > max(0.00004, 0.1 * displacement):
        raise RuntimeError(f"Gel did not recover after unloading, residual={residual * 1000:.3f} mm")
    rgb_recovered, depth_recovered = capture_phase(world, tactile_cam, overview_cam, args.output_dir, "recovered")

    # 4. Tactile camera depth & RGB verification
    valid_u = np.isfinite(depth_unloaded) & (depth_unloaded > 0.024) & (depth_unloaded < 0.032)
    valid_p = np.isfinite(depth_pressed) & (depth_pressed > 0.024) & (depth_pressed < 0.032)
    valid_r = np.isfinite(depth_recovered) & (depth_recovered > 0.024) & (depth_recovered < 0.032)
    valid_coverage = float((valid_u & valid_p & valid_r).mean())
    if valid_coverage < 0.95:
        raise RuntimeError(f"Tactile camera depth coverage too low: {valid_coverage:.3f}")

    depth_delta_mm = np.zeros_like(depth_unloaded, dtype=np.float32)
    valid_up = valid_u & valid_p & (depth_unloaded > 0.025)
    depth_delta_mm[valid_up] = (depth_unloaded[valid_up] - depth_pressed[valid_up]) * 1000.0
    cam_depth_max_mm = float(depth_delta_mm.max())
    cam_depth_p99_mm = float(np.percentile(depth_delta_mm[valid_up], 99))

    valid_ur = valid_u & valid_r & (depth_unloaded > 0.025)
    cam_depth_residual_mm = float(np.abs(depth_unloaded[valid_ur] - depth_recovered[valid_ur]).max() * 1000.0)

    rgb_unloaded_mean = float(rgb_unloaded.mean())
    rgb_pressed_mae = float(np.abs(rgb_pressed - rgb_unloaded).mean())
    rgb_recovered_mae = float(np.abs(rgb_recovered - rgb_unloaded).mean())
    h, w, _ = rgb_unloaded.shape
    roi = (slice(h // 4, 3 * h // 4), slice(w // 4, 3 * w // 4))
    rgb_pressed_roi_mae = float(np.abs(rgb_pressed[roi] - rgb_unloaded[roi]).mean())

    if not (0.3 < cam_depth_p99_mm < 3.0) or cam_depth_residual_mm > 0.05:
        raise RuntimeError(
            f"Tactile camera depth check failed: p99={cam_depth_p99_mm:.3f}mm residual={cam_depth_residual_mm:.4f}mm"
        )
    if rgb_unloaded_mean < 20.0 or rgb_pressed_roi_mae < 3.0 or rgb_recovered_mae >= rgb_pressed_mae:
        raise RuntimeError(
            f"Tactile camera RGB check failed: mean={rgb_unloaded_mean:.1f}, "
            f"pressed_roi_mae={rgb_pressed_roi_mae:.2f}, pressed_mae={rgb_pressed_mae:.2f}, "
            f"recovered_mae={rgb_recovered_mae:.2f}"
        )

    report = {
        "commanded_travel_into_surface_mm": args.indent_mm,
        "gel_youngs_modulus_pa": 40000,
        "gel_hex_resolution": 12,
        "gel_rest_offset_mm": 0.2,
        "gel_contact_offset_mm": 0.6,
        "fem_nodes": int(len(baseline)),
        "fem_anchored_nodes": int(base.sum()),
        "max_indentation_mm": round(displacement * 1000.0, 4),
        "residual_indentation_mm": round(residual * 1000.0, 5),
        "camera_depth_valid_ratio": round(valid_coverage, 4),
        "camera_depth_delta_max_mm": round(cam_depth_max_mm, 4),
        "camera_depth_delta_p99_mm": round(cam_depth_p99_mm, 4),
        "camera_depth_recovery_residual_mm": round(cam_depth_residual_mm, 5),
        "camera_rgb_unloaded_mean": round(rgb_unloaded_mean, 2),
        "camera_rgb_pressed_mae": round(rgb_pressed_mae, 2),
        "camera_rgb_pressed_roi_mae": round(rgb_pressed_roi_mae, 2),
        "camera_rgb_recovered_mae": round(rgb_recovered_mae, 2),
    }
    if args.output_dir:
        save_outputs(args.output_dir, baseline, pressed, size, rgb_unloaded, rgb_pressed, depth_delta_mm, report)

    print(
        f"GELSIGHT_PRESS_PASS travel={args.indent_mm:.3f}mm fem_disp={displacement * 1000:.3f}mm "
        f"fem_residual={residual * 1000:.4f}mm cam_depth_p99={cam_depth_p99_mm:.3f}mm "
        f"cam_depth_residual={cam_depth_residual_mm:.4f}mm cam_rgb_roi_mae={rgb_pressed_roi_mae:.2f}",
        flush=True,
    )

    if not args.headless and not args.exit_on_completion:
        step(len(descent), descent)
        step(120)
        world.pause()
        while app.is_running():
            app.update()


def main():
    parser = argparse.ArgumentParser(description="Press a block on the standalone GelSight Mini model.")
    parser.add_argument("--headless", action="store_true", help="Run without a window.")
    parser.add_argument("--indent-mm", type=float, default=1.0, help="Prescribed press depth in millimeters.")
    parser.add_argument("--output-dir", type=Path, help="Save measurements, plots, and tactile camera images.")
    parser.add_argument("--exit-on-completion", action="store_true", help="Close the window after the check.")
    args = parser.parse_args()
    if not 0.5 <= args.indent_mm <= 1.5:
        parser.error("--indent-mm must be between 0.5 and 1.5 for this setup")
    if args.output_dir:
        args.output_dir = args.output_dir.resolve()
        args.output_dir.mkdir(parents=True, exist_ok=True)
    asset_dir = Path(os.environ["NEUROFUSION_ASSETS"]) / "sensors/tacex/tacex/GelSight_Mini"
    for name in ("Case.usd", "Gelpad_extremly_high_res.usd", "Textures/extremely_high_res_gel_texture.png"):
        if not (asset_dir / name).is_file():
            raise FileNotFoundError(asset_dir / name)
    app = SimulationApp({
        "headless": args.headless,
        "extra_args": ["--/app/extensions/registryEnabled=false"],
    })
    try:
        run(app, args, asset_dir)
    except Exception:
        traceback.print_exc()
        raise
    finally:
        app.close()


if __name__ == "__main__":
    main()
