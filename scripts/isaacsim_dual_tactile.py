"""Verify dual-tactile sensing on the full Franka + RH-P12-RN assembly in Isaac Sim.

Left finger (rh_p12_rn_l2, Speck side):
    Internal 128x128 optical camera -> log-intensity DVS event simulator producing
    Speck2f-compatible int64 [x, y, timestamp_us, polarity] events (0=OFF, 1=ON).
Right finger (rh_p12_rn_r2, GelSight Mini side):
    Internal 320x240 RGB + depth camera measuring gel indentation and RGB delta.
"""

import argparse
import json
import os
import sys
import traceback
from pathlib import Path

from isaacsim import SimulationApp

REPO_SRC = Path(__file__).resolve().parents[1] / "src"
if str(REPO_SRC) not in sys.path:
    sys.path.insert(0, str(REPO_SRC))


READY_ARM_Q = (0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785)
SPECK_MINISIDE = "/World/Robot/rh_p12_rn/rh_p12_rn_l2/speck_gelsight_finger/gelsight_mini"
GELSIGHT_MINISIDE = "/World/Robot/rh_p12_rn/rh_p12_rn_r2/gelsight_finger/gelsight_mini"
SPECK_LINK = "/World/Robot/rh_p12_rn/rh_p12_rn_l2"
GELSIGHT_LINK = "/World/Robot/rh_p12_rn/rh_p12_rn_r2"


def quat_wxyz_to_rotmat(q):
    import torch

    w, x, y, z = q[0], q[1], q[2], q[3]
    return torch.stack([
        torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)]),
        torch.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)]),
        torch.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]),
    ])


def usd_matrix_to_pos_rot(mat):
    import numpy as np

    pos = np.array(mat.ExtractTranslation(), dtype=np.float64)
    rot = np.array([[mat[r][c] for c in range(3)] for r in range(3)], dtype=np.float64).T
    return pos, rot


def configure_finger_optics(stage, mini_root_path, label, gel_material, deformable_gel_path):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

    mini_prim = stage.GetPrimAtPath(mini_root_path)
    if not mini_prim:
        raise RuntimeError(f"Missing gelsight_mini prim at {mini_root_path}")

    # Hide static rigid visual gelpad inside the articulation; deformable FEM gelpad replaces it.
    static_gel = stage.GetPrimAtPath(f"{mini_root_path}/gelpad")
    if static_gel:
        UsdGeom.Imageable(static_gel).MakeInvisible()

    # Disable collision on case mesh so it never interferes with the soft-body FEM mesh.
    for prim in Usd.PrimRange(mini_prim):
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)

    # Mount grazing RGB LEDs + soft fill LED inside each finger housing so lighting moves with the finger.
    for name, pos, color, intensity, radius in [
        ("RedLED",   ( 0.012,  0.000, 0.0215), (1.00, 0.15, 0.15), 24000.0, 0.0020),
        ("GreenLED", (-0.007,  0.011, 0.0215), (0.15, 1.00, 0.15), 24000.0, 0.0020),
        ("BlueLED",  (-0.007, -0.011, 0.0215), (0.15, 0.25, 1.00), 24000.0, 0.0020),
        ("FillLED",  ( 0.000,  0.000, 0.0140), (0.85, 0.90, 0.95),  9000.0, 0.0030),
    ]:
        led = UsdLux.SphereLight.Define(stage, f"{mini_root_path}/{label}_{name}")
        led.CreateRadiusAttr(radius)
        led.CreateIntensityAttr(intensity)
        led.CreateColorAttr(Gf.Vec3f(*color))
        UsdGeom.Xformable(led).AddTranslateOp().Set(Gf.Vec3d(*pos))

    # Configure internal tactile camera near clip past the 24.0 mm gel base.
    cam_path = f"{mini_root_path}/Camera"
    cam = UsdGeom.Camera.Get(stage, cam_path)
    if not cam:
        raise RuntimeError(f"Missing internal camera at {cam_path}")
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.02435, 0.036))

    gel_mesh = UsdGeom.Mesh.Get(stage, deformable_gel_path)
    gel_mesh.CreateDoubleSidedAttr(True)
    gel_mesh.GetPrim().CreateAttribute("primvars:invisibleToSecondaryRays", Sdf.ValueTypeNames.Bool).Set(False)
    gel_mesh.GetPrim().CreateAttribute("primvars:doNotCastShadows", Sdf.ValueTypeNames.Bool).Set(True)
    UsdShade.MaterialBindingAPI.Apply(gel_mesh.GetPrim()).Bind(gel_material)
    return cam_path


def create_gel_display_material(stage, gel_asset_dir):
    from pxr import Sdf, UsdShade

    tex_path = str(gel_asset_dir / "Textures/extremely_high_res_gel_texture.png")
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
    return material


def rotmat_to_quat_wxyz(rot):
    import numpy as np

    tr = float(rot[0, 0] + rot[1, 1] + rot[2, 2])
    if tr > 0.0:
        s = 2.0 * np.sqrt(tr + 1.0)
        w = 0.25 * s
        x = (rot[2, 1] - rot[1, 2]) / s
        y = (rot[0, 2] - rot[2, 0]) / s
        z = (rot[1, 0] - rot[0, 1]) / s
    elif rot[0, 0] > rot[1, 1] and rot[0, 0] > rot[2, 2]:
        s = 2.0 * np.sqrt(1.0 + rot[0, 0] - rot[1, 1] - rot[2, 2])
        w = (rot[2, 1] - rot[1, 2]) / s
        x = 0.25 * s
        y = (rot[0, 1] + rot[1, 0]) / s
        z = (rot[0, 2] + rot[2, 0]) / s
    elif rot[1, 1] > rot[2, 2]:
        s = 2.0 * np.sqrt(1.0 + rot[1, 1] - rot[0, 0] - rot[2, 2])
        w = (rot[0, 2] - rot[2, 0]) / s
        x = (rot[0, 1] + rot[1, 0]) / s
        y = 0.25 * s
        z = (rot[1, 2] + rot[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + rot[2, 2] - rot[0, 0] - rot[1, 1])
        w = (rot[1, 0] - rot[0, 1]) / s
        x = (rot[0, 2] + rot[2, 0]) / s
        y = (rot[1, 2] + rot[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    return q / np.linalg.norm(q)


def spawn_deformable_gelpad(world, stage, prim_root, gel_asset_dir, init_pos, init_rot, deform_mat, name):
    from isaacsim.core.prims import SingleDeformablePrim
    from pxr import Gf, PhysxSchema, Sdf, UsdGeom

    q = rotmat_to_quat_wxyz(init_rot)
    gel_xform = UsdGeom.Xform.Define(stage, prim_root)
    gel_xform.GetPrim().GetReferences().AddReference(
        str(gel_asset_dir / "Gelpad_extremly_high_res.usd"), Sdf.Path("/Gelpad")
    )
    gel_xform.ClearXformOpOrder()
    gel_xform.AddTranslateOp().Set(Gf.Vec3d(float(init_pos[0]), float(init_pos[1]), float(init_pos[2])))
    gel_xform.AddOrientOp().Set(Gf.Quatf(float(q[0]), float(q[1]), float(q[2]), float(q[3])))

    gel_mesh_path = f"{prim_root}/mesh"
    world.scene.add(SingleDeformablePrim(
        prim_path=gel_mesh_path, deformable_material=deform_mat, name=name,
        self_collision=False, solver_position_iteration_count=32, simulation_hexahedral_resolution=12,
    ))
    col = PhysxSchema.PhysxCollisionAPI.Apply(stage.GetPrimAtPath(gel_mesh_path))
    col.CreateContactOffsetAttr(0.0006)
    col.CreateRestOffsetAttr(0.0002)
    return gel_mesh_path


def build_contact_target(stage, center_xyz, body_span_y=0.056, boss_span_y=0.064):
    """Build a fixed kinematic target centered between the jaws with 10x10 mm tactile bosses on +-Y."""
    from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics

    root = UsdGeom.Xform.Define(stage, "/World/TargetObject")
    root.AddTranslateOp().Set(Gf.Vec3d(*center_xyz))
    UsdPhysics.RigidBodyAPI.Apply(root.GetPrim()).CreateKinematicEnabledAttr(True)

    # Central body + protruding 10 mm x 10 mm bosses on both +Y (Speck) and -Y (GelSight) faces.
    parts = [
        ("Core", (0.0, 0.0, 0.0), (0.022, body_span_y, 0.026), (0.28, 0.35, 0.44)),
        ("BossSpeck", (0.0, 0.5 * (body_span_y + (boss_span_y - body_span_y) * 0.5), 0.0),
         (0.010, (boss_span_y - body_span_y) * 0.5, 0.010), (0.94, 0.44, 0.16)),
        ("BossGelSight", (0.0, -0.5 * (body_span_y + (boss_span_y - body_span_y) * 0.5), 0.0),
         (0.010, (boss_span_y - body_span_y) * 0.5, 0.010), (0.94, 0.44, 0.16)),
    ]
    for name, offset, dims, color in parts:
        cube = UsdGeom.Cube.Define(stage, f"/World/TargetObject/{name}")
        cube.CreateSizeAttr(1.0)
        cube.CreateDisplayColorAttr([Gf.Vec3f(*color)])
        xf = UsdGeom.Xformable(cube)
        xf.AddTranslateOp().Set(Gf.Vec3d(*offset))
        xf.AddScaleOp().Set(Gf.Vec3f(*dims))
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        pc = PhysxSchema.PhysxCollisionAPI.Apply(cube.GetPrim())
        pc.CreateContactOffsetAttr(0.0005)
        pc.CreateRestOffsetAttr(0.0)


def save_summary_figure(
    output_dir, overview_rgb, gs_unloaded, gs_pressed, gs_depth_delta_mm,
    speck_raw_pressed, press_events, release_events, counts_10ms, phase_bounds_ms, report,
):
    import numpy as np
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from PIL import Image

    from neurofusion.sim.event_camera import render_event_frame

    Image.fromarray(overview_rgb).save(output_dir / "overview-pressed.png")
    Image.fromarray(gs_unloaded.astype(np.uint8)).save(output_dir / "gelsight-unloaded.png")
    Image.fromarray(gs_pressed.astype(np.uint8)).save(output_dir / "gelsight-pressed.png")
    Image.fromarray(speck_raw_pressed.astype(np.uint8)).save(output_dir / "speck-raw-pressed.png")
    press_ev_img = render_event_frame(press_events)
    release_ev_img = render_event_frame(release_events)
    Image.fromarray(press_ev_img).save(output_dir / "speck-events-press.png")
    Image.fromarray(release_ev_img).save(output_dir / "speck-events-release.png")

    fig = Figure(figsize=(13.5, 8.2), layout="constrained")
    FigureCanvasAgg(fig)
    gs = fig.add_gridspec(2, 4)

    ax_ov = fig.add_subplot(gs[0, 0])
    ax_ov.imshow(overview_rgb)
    ax_ov.set_title("Dual-Tactile Grasp (Pressed)")
    ax_ov.set_axis_off()

    ax_gs_rgb = fig.add_subplot(gs[0, 1])
    rgb_diff = np.clip(np.abs(gs_pressed - gs_unloaded) * 3.0, 0, 255).astype(np.uint8)
    ax_gs_rgb.imshow(rgb_diff)
    ax_gs_rgb.set_title(f"GelSight (r2) |RGB Diff| x3\nROI MAE={report['gelsight_rgb_pressed_roi_mae']:.1f}")
    ax_gs_rgb.set_axis_off()

    ax_gs_d = fig.add_subplot(gs[0, 2])
    vmax = max(1.0, float(np.nanmax(gs_depth_delta_mm)))
    im = ax_gs_d.imshow(gs_depth_delta_mm, cmap="inferno", vmin=-0.1, vmax=vmax)
    ax_gs_d.set_title(f"GelSight (r2) Depth Delta\np99={report['gelsight_depth_delta_p99_mm']:.2f} mm")
    ax_gs_d.set_axis_off()
    fig.colorbar(im, ax=ax_gs_d, shrink=0.78, label="mm")

    ax_sp_raw = fig.add_subplot(gs[0, 3])
    ax_sp_raw.imshow(speck_raw_pressed.astype(np.uint8))
    ax_sp_raw.set_title("Speck (l2) Internal View\n128x128 Pressed")
    ax_sp_raw.set_axis_off()

    ax_sp_p = fig.add_subplot(gs[1, 0])
    ax_sp_p.imshow(press_ev_img)
    ax_sp_p.set_title(
        f"Speck DVS · PRESS\nON={report['speck_press_on']} OFF={report['speck_press_off']}"
    )
    ax_sp_p.set_axis_off()

    ax_sp_r = fig.add_subplot(gs[1, 1])
    ax_sp_r.imshow(release_ev_img)
    ax_sp_r.set_title(
        f"Speck DVS · RELEASE\nON={report['speck_release_on']} OFF={report['speck_release_off']}"
    )
    ax_sp_r.set_axis_off()

    ax_t = fig.add_subplot(gs[1, 2:])
    t_ms = np.arange(len(counts_10ms)) * 10.0 + 5.0
    ax_t.bar(t_ms, counts_10ms[:, 1], width=8.0, color="#25c4a4", label="ON (p=1)", alpha=0.88)
    ax_t.bar(t_ms, -counts_10ms[:, 0], width=8.0, color="#ef5a42", label="OFF (p=0)", alpha=0.88)
    ax_t.axhline(0, color="#555555", linewidth=0.8)
    colors = {"idle": "#e8eef5", "press": "#fde8e4", "hold": "#eef5e8", "release": "#e4f0fd"}
    for phase, (s_ms, e_ms) in phase_bounds_ms.items():
        ax_t.axvspan(s_ms, e_ms, color=colors.get(phase, "#eeeeee"), alpha=0.35, zorder=0)
        ax_t.text(0.5 * (s_ms + e_ms), 0.96, phase.upper(),
                  transform=ax_t.get_xaxis_transform(), ha="center", va="top", fontsize=9, fontweight="bold")
    ax_t.set_xlabel("Simulation Time (ms)")
    ax_t.set_ylabel("Events / 10 ms bin (+ON / -OFF)")
    ax_t.set_title("Speck2f Simulated DVS Event Stream (10 ms bins)")
    ax_t.legend(loc="lower right", fontsize=9)
    ax_t.grid(axis="y", linestyle=":", alpha=0.5)

    fig.savefig(output_dir / "dual-tactile-summary.png", dpi=160)
    (output_dir / "result.json").write_text(json.dumps(report, indent=2) + "\n")


def run(app, args, assets_root):
    import numpy as np
    import omni.physics.tensors as tensors
    import torch
    from isaacsim.core.api import World
    from isaacsim.core.api.materials import DeformableMaterial
    from isaacsim.core.prims import SingleArticulation
    from isaacsim.core.utils.stage import add_reference_to_stage, get_current_stage
    from isaacsim.core.utils.types import ArticulationAction
    from isaacsim.sensors.camera import Camera
    from pxr import Gf, UsdGeom, UsdLux, UsdPhysics

    from neurofusion.models.events import voxelize
    from neurofusion.models.gelneuro_pressure_readout import BIN_US, GelNeuroPressureReadout
    from neurofusion.sim.event_camera import (
        DVSEventConfig,
        DVSEventSimulator,
        events_to_polarity_counts,
    )

    robot_usd = assets_root / "robots/neurofusion/assemblies/franka_panda_rh_p12_rn_dual_tactile.usd"
    gel_asset_dir = assets_root / "sensors/tacex/tacex/GelSight_Mini"
    for p in (robot_usd, gel_asset_dir / "Gelpad_extremly_high_res.usd",
              gel_asset_dir / "Textures/extremely_high_res_gel_texture.png"):
        if not p.is_file():
            raise FileNotFoundError(p)

    physics_dt = 1.0 / 240.0
    world = World(
        stage_units_in_meters=1.0, physics_dt=physics_dt, rendering_dt=physics_dt,
        backend="torch", device="cuda:0",
    )
    physics = world.get_physics_context()
    physics.enable_gpu_dynamics(True)
    physics.set_broadphase_type("GPU")
    physics.set_gravity(0.0)
    stage = get_current_stage()

    # Moderate room lighting so finger-internal LEDs dominate gelpad shading.
    dome = UsdLux.DomeLight.Define(stage, "/World/Lighting/Fill")
    dome.CreateIntensityAttr(160.0)
    key = UsdLux.DistantLight.Define(stage, "/World/Lighting/Key")
    key.CreateIntensityAttr(420.0)
    UsdGeom.Xformable(key).AddRotateXYZOp().Set(Gf.Vec3f(30, -35, -25))

    add_reference_to_stage(usd_path=str(robot_usd), prim_path="/World/Robot")
    robot = world.scene.add(SingleArticulation(prim_path="/World/Robot", name="robot"))

    # Ensure smooth, critically damped position tracking on all 11 DOFs (no high-frequency contact jitter).
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.RevoluteJoint):
            drive = UsdPhysics.DriveAPI.Apply(prim, "angular")
            name = prim.GetName()
            if name.startswith("panda_joint"):
                drive.CreateStiffnessAttr(1e5)
                drive.CreateDampingAttr(1e4)
            else:
                drive.CreateStiffnessAttr(1200.0)
                drive.CreateDampingAttr(80.0)

    # Compute constant local link -> gelpad transforms once from static USD stage.
    cache = UsdGeom.XformCache()
    speck_link_m_usd = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(SPECK_LINK))
    gs_link_m_usd = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(GELSIGHT_LINK))
    speck_gel_m_usd = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(f"{SPECK_MINISIDE}/gelpad"))
    gs_gel_m_usd = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(f"{GELSIGHT_MINISIDE}/gelpad"))
    speck_rel_pos, speck_rel_rot = usd_matrix_to_pos_rot(speck_gel_m_usd * speck_link_m_usd.GetInverse())
    gs_rel_pos, gs_rel_rot = usd_matrix_to_pos_rot(gs_gel_m_usd * gs_link_m_usd.GetInverse())

    # First reset briefly to pose the robot at Ready Pose and probe exact GPU poses at open/press angles.
    world.reset()
    dof_names = list(robot.dof_names)
    idx_arm = [dof_names.index(f"panda_joint{i}") for i in range(1, 8)]
    idx_grip = [dof_names.index(n) for n in ("rh_l1", "rh_p12_rn", "rh_l2", "rh_r2")]

    def make_q(grip_rad):
        q = torch.zeros(robot.num_dof, dtype=torch.float32, device="cuda:0")
        for i, val in zip(idx_arm, READY_ARM_Q):
            q[i] = val
        for i in idx_grip:
            q[i] = grip_rad
        return q

    def command_q(grip_rad):
        robot.apply_action(ArticulationAction(joint_positions=make_q(grip_rad)))

    probe_sim = tensors.create_simulation_view("torch")
    probe_sp_link = probe_sim.create_rigid_body_view(SPECK_LINK)
    probe_gs_link = probe_sim.create_rigid_body_view(GELSIGHT_LINK)

    def probe_gel_pose_np(link_view, rel_p, rel_r):
        tf = link_view.get_transforms()[0].detach().cpu().numpy()
        p_link = tf[:3].astype(np.float64)
        w, x, y, z = float(tf[6]), float(tf[3]), float(tf[4]), float(tf[5])
        r_link = np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ], dtype=np.float64)
        return p_link + r_link @ rel_p, r_link @ rel_r

    def pos_rot_to_usd_matrix(pos, rot):
        # USD Gf.Matrix4d uses row-vector convention: rotation rows are transposed, translation in row 3.
        m = Gf.Matrix4d(1.0)
        for r in range(3):
            for c in range(3):
                m[r][c] = float(rot[c, r])
        m[3][0], m[3][1], m[3][2] = float(pos[0]), float(pos[1]), float(pos[2])
        return m

    q_open_val = 0.20
    q_press_val = 0.30
    robot.set_joint_positions(make_q(q_press_val))
    command_q(q_press_val)
    for _ in range(15):
        world.step(render=False)

    sp_p, sp_r = probe_gel_pose_np(probe_sp_link, speck_rel_pos, speck_rel_rot)
    gs_p, gs_r = probe_gel_pose_np(probe_gs_link, gs_rel_pos, gs_rel_rot)
    sp_surface_press = sp_p + sp_r[:, 2] * 0.004
    gs_surface_press = gs_p + gs_r[:, 2] * 0.004
    press_gap_y = float(sp_surface_press[1] - gs_surface_press[1])
    target_center = 0.5 * (sp_surface_press + gs_surface_press)

    robot.set_joint_positions(make_q(q_open_val))
    command_q(q_open_val)
    for _ in range(15):
        world.step(render=False)

    sp_open_p, sp_open_r = probe_gel_pose_np(probe_sp_link, speck_rel_pos, speck_rel_rot)
    gs_open_p, gs_open_r = probe_gel_pose_np(probe_gs_link, gs_rel_pos, gs_rel_rot)
    open_gap_y = float((sp_open_p + sp_open_r[:, 2] * 0.004)[1] - (gs_open_p + gs_open_r[:, 2] * 0.004)[1])

    # Choose target boss span so press_val indents EACH gelpad cleanly while open_val leaves ~2.5 mm/side clearance.
    desired_indent_each = args.indent_mm / 1000.0
    boss_span_y = press_gap_y + 2.0 * desired_indent_each
    body_span_y = max(0.020, boss_span_y - 0.008)
    print(
        f"Open gel gap={open_gap_y*1000:.2f} mm, press_q gap={press_gap_y*1000:.2f} mm, "
        f"target boss span={boss_span_y*1000:.2f} mm (planned indent={args.indent_mm:.2f} mm/side), "
        f"target center={np.round(target_center, 4).tolist()}",
        flush=True,
    )
    if open_gap_y - boss_span_y < 0.003:
        raise RuntimeError(f"Insufficient open clearance: open_gap={open_gap_y:.4f}, boss={boss_span_y:.4f}")

    # Stop simulation to add soft-body gelpads, target object, and cameras cleanly before full reset.
    world.stop()
    robot.set_joints_default_state(positions=make_q(q_open_val))
    build_contact_target(stage, target_center, body_span_y=body_span_y, boss_span_y=boss_span_y)

    deform_mat = DeformableMaterial(
        "/World/GelMaterial", youngs_modulus=40000, poissons_ratio=0.40,
        elasticity_damping=0.12, damping_scale=0.30, dynamic_friction=0.5,
    )
    gel_display_mat = create_gel_display_material(stage, gel_asset_dir)
    speck_gel_path = spawn_deformable_gelpad(
        world, stage, "/World/SpeckGelPad", gel_asset_dir, sp_open_p, sp_open_r, deform_mat, "speck_gel",
    )
    gs_gel_path = spawn_deformable_gelpad(
        world, stage, "/World/GelSightGelPad", gel_asset_dir, gs_open_p, gs_open_r, deform_mat, "gelsight_gel",
    )

    speck_cam_path = configure_finger_optics(stage, SPECK_MINISIDE, "Speck", gel_display_mat, speck_gel_path)
    gs_cam_path = configure_finger_optics(stage, GELSIGHT_MINISIDE, "GelSight", gel_display_mat, gs_gel_path)

    overview = UsdGeom.Camera.Define(stage, "/World/Overview")
    overview.CreateFocalLengthAttr(35.0)
    overview.CreateClippingRangeAttr(Gf.Vec2f(0.01, 5.0))
    eye = Gf.Vec3d(float(target_center[0] + 0.34), float(target_center[1] - 0.14), float(target_center[2] + 0.14))
    look = Gf.Vec3d(float(target_center[0]), float(target_center[1]), float(target_center[2] + 0.02))
    UsdGeom.Xformable(overview).AddTransformOp().Set(Gf.Matrix4d().SetLookAt(eye, look, Gf.Vec3d(0, 0, 1)).GetInverse())

    # Render Speck internal view at 256x256 (avoiding DLSS sub-300 artifacts) then box-downsample 2x2 to 128x128.
    speck_cam = Camera(prim_path=speck_cam_path, resolution=(256, 256))
    gs_cam = Camera(prim_path=gs_cam_path, resolution=(320, 240))
    overview_cam = Camera(prim_path=str(overview.GetPath()), resolution=(640, 480))

    world.reset()
    robot.set_joint_positions(make_q(q_open_val))
    command_q(q_open_val)
    speck_cam.initialize()
    gs_cam.initialize()
    gs_cam.add_distance_to_image_plane_to_frame()
    overview_cam.initialize()

    # Build GPU tensor views to anchor both FEM gelpad base layers to their moving finger links.
    sim = tensors.create_simulation_view("torch")
    dev = torch.device("cuda:0")
    zero_idx = torch.zeros(1, dtype=torch.int32, device=dev)

    def init_gel_driver(gel_path, link_path, p0_np, r0_np, rel_pos_np, rel_rot_np, label):
        soft = sim.create_soft_body_view(gel_path)
        link = sim.create_rigid_body_view(link_path)
        nodes_w0 = soft.get_sim_nodal_positions()[0].clone()
        p0 = torch.tensor(p0_np, dtype=torch.float32, device=dev)
        r0 = torch.tensor(r0_np, dtype=torch.float32, device=dev)
        nodes_local = (nodes_w0 - p0) @ r0
        z_min, z_max = float(nodes_local[:, 2].min()), float(nodes_local[:, 2].max())
        base_mask = nodes_local[:, 2] <= z_min + 0.00065
        print(
            f"[{label}] FEM nodes={len(nodes_local)}, anchored={int(base_mask.sum())}, "
            f"local Z=[{z_min*1000:.2f}, {z_max*1000:.2f}] mm",
            flush=True,
        )
        if not (z_max - z_min > 0.002 and int(base_mask.sum()) >= 30):
            raise RuntimeError(f"Unexpected FEM gelpad local geometry for {label}: Z=[{z_min:.4f}, {z_max:.4f}]")
        targets = soft.get_sim_kinematic_targets().clone()
        targets[0, :, 3] = (~base_mask).float()
        return {
            "soft": soft,
            "link": link,
            "nodes_local": nodes_local,
            "base_mask": base_mask,
            "targets": targets,
            "rel_pos": torch.tensor(rel_pos_np, dtype=torch.float32, device=dev),
            "rel_rot": torch.tensor(rel_rot_np, dtype=torch.float32, device=dev),
        }

    speck_drv = init_gel_driver(speck_gel_path, SPECK_LINK, sp_open_p, sp_open_r, speck_rel_pos, speck_rel_rot, "Speck")
    gs_drv = init_gel_driver(gs_gel_path, GELSIGHT_LINK, gs_open_p, gs_open_r, gs_rel_pos, gs_rel_rot, "GelSight")

    def current_gel_pose(drv):
        tf = drv["link"].get_transforms()[0]
        p_link = tf[:3]
        # omni.physics.tensors rigid body quat is [x, y, z, w] -> convert to [w, x, y, z].
        q_wxyz = torch.stack([tf[6], tf[3], tf[4], tf[5]])
        r_link = quat_wxyz_to_rotmat(q_wxyz)
        p_gel = p_link + r_link @ drv["rel_pos"]
        r_gel = r_link @ drv["rel_rot"]
        return p_gel, r_gel

    def sync_gel_anchors(drv):
        p_gel, r_gel = current_gel_pose(drv)
        world_nodes = drv["nodes_local"] @ r_gel.T + p_gel
        drv["targets"][0, :, :3] = world_nodes
        drv["soft"].set_sim_kinematic_targets(drv["targets"], zero_idx)

    def measure_gel_indentation_mm(drv, baseline_local_z):
        p_gel, r_gel = current_gel_pose(drv)
        nodes_w = drv["soft"].get_sim_nodal_positions()[0]
        if not torch.isfinite(nodes_w).all():
            raise RuntimeError("Soft-body FEM nodes became non-finite")
        nodes_local = (nodes_w - p_gel) @ r_gel
        return float((baseline_local_z - nodes_local[:, 2]).amax()) * 1000.0

    # Warm up physics + renderer before starting DVS recording.
    for _ in range(90):
        command_q(q_open_val)
        sync_gel_anchors(speck_drv)
        sync_gel_anchors(gs_drv)
        world.step(render=False)
    for _ in range(15):
        command_q(q_open_val)
        sync_gel_anchors(speck_drv)
        sync_gel_anchors(gs_drv)
        world.step(render=True)

    # Record unloaded baselines for both gelpads and cameras.
    def local_z(drv):
        p_gel, r_gel = current_gel_pose(drv)
        return ((drv["soft"].get_sim_nodal_positions()[0] - p_gel) @ r_gel)[:, 2].clone()

    speck_base_z = local_z(speck_drv)
    gs_base_z = local_z(gs_drv)
    gs_rgb_unloaded = gs_cam.get_rgba()[:, :, :3].copy().astype(np.float32)
    gs_depth_unloaded = gs_cam.get_depth().copy()

    # Configure Speck2f DVS simulator (128x128, sampled at 120 Hz -> 8.33 ms per rendered frame).
    render_stride = 2  # 240 Hz physics / 2 = 120 Hz camera sampling
    dvs = DVSEventSimulator(DVSEventConfig(
        sensor_size=(128, 128),
        pos_threshold=args.dvs_threshold,
        neg_threshold=args.dvs_threshold,
        refractory_us=1_000,
        log_eps=0.05,
        spatial_smooth=True,
    ))
    def read_speck_128():
        rgb256 = speck_cam.get_rgba()[:, :, :3].astype(np.float32)
        return rgb256.reshape(128, 2, 128, 2, 3).mean(axis=(1, 3)).astype(np.uint8)

    speck_init_rgb = read_speck_128()
    dvs.step(speck_init_rgb, 0)

    all_events: list[np.ndarray] = []
    phase_events: dict[str, list[np.ndarray]] = {"idle": [], "press": [], "hold": [], "release": []}
    phase_bounds_ms: dict[str, tuple[float, float]] = {}
    sim_step = 0

    def run_phase(phase_name, q_trajectory):
        nonlocal sim_step
        start_ms = sim_step * physics_dt * 1000.0
        for q_val in q_trajectory:
            command_q(float(q_val))
            sync_gel_anchors(speck_drv)
            sync_gel_anchors(gs_drv)
            sim_step += 1
            do_render = (sim_step % render_stride == 0)
            world.step(render=do_render)
            if do_render:
                ts_us = int(round(sim_step * physics_dt * 1_000_000.0))
                frame = read_speck_128()
                ev = dvs.step(frame, ts_us)
                if len(ev):
                    all_events.append(ev)
                    phase_events[phase_name].append(ev)
        end_ms = sim_step * physics_dt * 1000.0
        phase_bounds_ms[phase_name] = (start_ms, end_ms)

    # 1. Idle (open, 0.25 s)
    run_phase("idle", np.full(60, q_open_val))
    # 2. Press (close smoothly over 0.60 s -> contact & indent, plus 0.15 s settle at end of press)
    run_phase("press", np.concatenate([np.linspace(q_open_val, q_press_val, 144), np.full(36, q_press_val)]))
    # 3. Hold (static contact for 0.65 s -> event camera should go nearly silent)
    run_phase("hold", np.full(156, q_press_val))

    # Capture steady-state pressed measurements right at the end of Hold.
    speck_indent_mm = measure_gel_indentation_mm(speck_drv, speck_base_z)
    gs_indent_mm = measure_gel_indentation_mm(gs_drv, gs_base_z)
    gs_rgb_pressed = gs_cam.get_rgba()[:, :, :3].copy().astype(np.float32)
    gs_depth_pressed = gs_cam.get_depth().copy()
    speck_raw_pressed = read_speck_128().astype(np.float32)
    overview_rgb = overview_cam.get_rgba()[:, :, :3].copy()

    # 4. Release (open smoothly over 0.60 s + 0.25 s settle)
    run_phase("release", np.concatenate([np.linspace(q_press_val, q_open_val, 144), np.full(60, q_open_val)]))

    speck_residual_mm = measure_gel_indentation_mm(speck_drv, speck_base_z)
    gs_residual_mm = measure_gel_indentation_mm(gs_drv, gs_base_z)
    gs_rgb_recovered = gs_cam.get_rgba()[:, :, :3].copy().astype(np.float32)
    gs_depth_recovered = gs_cam.get_depth().copy()

    # Aggregate DVS events and test direct compatibility with NeuroFusion models.
    total_us = int(round(sim_step * physics_dt * 1_000_000.0)) + 1
    events_all = np.concatenate(all_events, axis=0) if all_events else np.empty((0, 4), dtype=np.int64)
    per_phase = {
        k: (np.concatenate(v, axis=0) if v else np.empty((0, 4), dtype=np.int64))
        for k, v in phase_events.items()
    }
    counts_10ms = events_to_polarity_counts(events_all, start_us=0, end_us=total_us, bin_us=BIN_US)

    # Verify compatibility with neurofusion.models.events.voxelize & GelNeuroPressureReadout.
    voxels = voxelize([events_all], start_us=0, end_us=total_us, sensor_size=(128, 128))
    readout = GelNeuroPressureReadout().eval()
    with torch.inference_mode():
        readout_logits, _ = readout(torch.from_numpy(counts_10ms).float())
    if not (torch.isfinite(voxels).all() and torch.isfinite(readout_logits).all()):
        raise RuntimeError("Downstream NeuroFusion event encoder/readout produced non-finite output")

    # Verify streaming 80-dim unified SNNPacketEncoder (1 ms native step, 10 ms causal windows).
    from neurofusion.models.snn_adapter import SNNPacketEncoder
    from neurofusion.models.gelneuro_unified_snn import GelNeuroUnifiedSNN
    repo_root = Path(__file__).resolve().parents[1]
    default_80d = repo_root / "outputs" / "gelneuro-unified-80d-20261211" / "all-data.pt"
    fallback_64d = repo_root / "artifacts" / "checkpoints" / "gelneuro-snn-20261111" / "final" / "all-data.pt"
    snn_ckpt = args.snn_checkpoint or (default_80d if default_80d.is_file() else fallback_64d)
    snn_adapter = SNNPacketEncoder(
        str(snn_ckpt), bin_us=1000, frozen=True, include_polarity_traces=True,
    ).eval()
    if snn_adapter.output_dim != 80:
        raise RuntimeError(f"Expected 80-dim unified encoder, got {snn_adapter.output_dim}")

    win_us = 10_000
    n_wins = max(1, (total_us + win_us - 1) // win_us)
    snn_state = None
    snn_feats = []
    ev_ts = events_all[:, 2] if len(events_all) else np.empty((0,), dtype=np.int64)
    with torch.inference_mode():
        for wi in range(n_wins):
            w0, w1 = wi * win_us, (wi + 1) * win_us
            lo = int(np.searchsorted(ev_ts, w0, side="left"))
            hi = int(np.searchsorted(ev_ts, w1, side="left"))
            pkt = events_all[lo:hi]
            feat, snn_state = snn_adapter([pkt], w0, w1, snn_state)
            snn_feats.append(feat[0].cpu().numpy())
    snn_feats_arr = np.stack(snn_feats, axis=0)  # [n_wins, 80]
    if not np.isfinite(snn_feats_arr).all():
        raise RuntimeError("80-dim SNNPacketEncoder produced non-finite features")

    def phase_snn_stats(phase_name):
        s_ms, e_ms = phase_bounds_ms[phase_name]
        i0 = max(0, int(s_ms // 10.0))
        i1 = min(len(snn_feats_arr), max(i0 + 1, int(e_ms // 10.0)))
        seg = snn_feats_arr[i0:i1]
        return {
            "norm80_mean": round(float(np.linalg.norm(seg, axis=-1).mean()), 4),
            "norm80_max": round(float(np.linalg.norm(seg, axis=-1).max()), 4),
            "snn64_max": round(float(np.linalg.norm(seg[:, :64], axis=-1).max()), 4),
            "pol16_max": round(float(np.linalg.norm(seg[:, 64:], axis=-1).max()), 4),
            "bal50ms_mean": round(float(seg[:, 64].mean()), 4),
        }

    snn_phase_stats = {p: phase_snn_stats(p) for p in ("idle", "press", "hold", "release")}

    # Verify GelSight Mini Sparsh encoder if pretrained weights and torchvision are available.
    sparsh_info = {"loaded": False}
    sparsh_weights = repo_root / "checkpoints" / "encoders" / "dino_vitsmall.safetensors"
    if sparsh_weights.is_file():
        try:
            from neurofusion.models.encoders import ImageBackbone, prepare_sparsh
            gs_enc = ImageBackbone(
                "sparsh_dino_small", output_dim=128, pretrained=True, frozen=True,
                checkpoint=sparsh_weights,
            ).eval()
            u_u8 = np.clip(gs_rgb_unloaded, 0, 255).astype(np.uint8)
            p_u8 = np.clip(gs_rgb_pressed, 0, 255).astype(np.uint8)
            r_u8 = np.clip(gs_rgb_recovered, 0, 255).astype(np.uint8)
            x_u = prepare_sparsh(u_u8, u_u8, u_u8).unsqueeze(0)
            x_p = prepare_sparsh(p_u8, u_u8, u_u8).unsqueeze(0)
            x_r = prepare_sparsh(r_u8, u_u8, u_u8).unsqueeze(0)
            with torch.inference_mode():
                f_u = gs_enc(x_u)
                f_p = gs_enc(x_p)
                f_r = gs_enc(x_r)
            if not (torch.isfinite(f_u).all() and torch.isfinite(f_p).all() and torch.isfinite(f_r).all()):
                raise RuntimeError("Sparsh encoder produced non-finite features")
            sparsh_info = {
                "loaded": True,
                "feature_dim": int(f_p.shape[-1]),
                "pressed_vs_unloaded_l2": round(float(torch.linalg.norm(f_p - f_u).item()), 4),
                "recovered_vs_unloaded_l2": round(float(torch.linalg.norm(f_r - f_u).item()), 4),
            }
        except Exception as exc:
            sparsh_info = {"loaded": False, "error": str(exc)}

    # Compute GelSight Mini depth & RGB metrics.
    valid_u = np.isfinite(gs_depth_unloaded) & (gs_depth_unloaded > 0.024) & (gs_depth_unloaded < 0.032)
    valid_p = np.isfinite(gs_depth_pressed) & (gs_depth_pressed > 0.024) & (gs_depth_pressed < 0.032)
    valid_r = np.isfinite(gs_depth_recovered) & (gs_depth_recovered > 0.024) & (gs_depth_recovered < 0.032)
    valid_up = valid_u & valid_p & (gs_depth_unloaded > 0.025)
    valid_ur = valid_u & valid_r & (gs_depth_unloaded > 0.025)
    gs_depth_delta_mm = np.zeros_like(gs_depth_unloaded, dtype=np.float32)
    if np.any(valid_up):
        gs_depth_delta_mm[valid_up] = (gs_depth_unloaded[valid_up] - gs_depth_pressed[valid_up]) * 1000.0
    gs_depth_p99 = float(np.percentile(gs_depth_delta_mm[valid_up], 99)) if np.any(valid_up) else 0.0
    gs_depth_res = float(np.abs(gs_depth_unloaded[valid_ur] - gs_depth_recovered[valid_ur]).max() * 1000.0) if np.any(valid_ur) else 999.0

    h, w, _ = gs_rgb_unloaded.shape
    roi = (slice(h // 4, 3 * h // 4), slice(w // 4, 3 * w // 4))
    gs_rgb_roi_mae = float(np.abs(gs_rgb_pressed[roi] - gs_rgb_unloaded[roi]).mean())
    gs_rgb_rec_mae = float(np.abs(gs_rgb_recovered[roi] - gs_rgb_unloaded[roi]).mean())

    def pol_stats(arr):
        on = int(np.count_nonzero(arr[:, 3] == 1)) if len(arr) else 0
        off = int(np.count_nonzero(arr[:, 3] == 0)) if len(arr) else 0
        return len(arr), on, off

    idle_n, idle_on, idle_off = pol_stats(per_phase["idle"])
    press_n, press_on, press_off = pol_stats(per_phase["press"])
    hold_n, hold_on, hold_off = pol_stats(per_phase["hold"])
    rel_n, rel_on, rel_off = pol_stats(per_phase["release"])

    report = {
        "robot_usd": str(robot_usd),
        "dvs_threshold": args.dvs_threshold,
        "camera_sample_hz": round(1.0 / (physics_dt * render_stride), 2),
        "open_gel_gap_mm": round(open_gap_y * 1000.0, 2),
        "target_boss_span_mm": round(boss_span_y * 1000.0, 2),
        "speck_fem_indent_mm": round(speck_indent_mm, 3),
        "speck_fem_residual_mm": round(speck_residual_mm, 4),
        "gelsight_fem_indent_mm": round(gs_indent_mm, 3),
        "gelsight_fem_residual_mm": round(gs_residual_mm, 4),
        "gelsight_depth_valid_ratio": round(float((valid_u & valid_p & valid_r).mean()), 4),
        "gelsight_depth_delta_p99_mm": round(gs_depth_p99, 3),
        "gelsight_depth_recovery_residual_mm": round(gs_depth_res, 4),
        "gelsight_rgb_pressed_roi_mae": round(gs_rgb_roi_mae, 2),
        "gelsight_rgb_recovered_roi_mae": round(gs_rgb_rec_mae, 2),
        "speck_total_events": int(len(events_all)),
        "speck_idle_events": idle_n,
        "speck_press_events": press_n,
        "speck_press_on": press_on,
        "speck_press_off": press_off,
        "speck_hold_events": hold_n,
        "speck_release_events": rel_n,
        "speck_release_on": rel_on,
        "speck_release_off": rel_off,
        "voxelize_shape": list(voxels.shape),
        "pressure_readout_bins": int(len(counts_10ms)),
        "snn_80d_checkpoint": str(snn_ckpt),
        "snn_80d_feature_dim": int(snn_adapter.output_dim),
        "snn_80d_windows": int(n_wins),
        "snn_80d_phase_stats": snn_phase_stats,
        "gelsight_sparsh": sparsh_info,
    }

    if args.output_dir:
        save_summary_figure(
            args.output_dir, overview_rgb, gs_rgb_unloaded, gs_rgb_pressed, gs_depth_delta_mm,
            speck_raw_pressed, per_phase["press"], per_phase["release"], counts_10ms, phase_bounds_ms, report,
        )

    print(
        f"DUAL_TACTILE_DONE speck_fem={speck_indent_mm:.2f}mm gs_fem={gs_indent_mm:.2f}mm "
        f"gs_cam_p99={gs_depth_p99:.2f}mm gs_rgb_roi={gs_rgb_roi_mae:.1f} "
        f"dvs(idle={idle_n}, press={press_n}[+{press_on}/-{press_off}], "
        f"hold={hold_n}, release={rel_n}[+{rel_on}/-{rel_off}])",
        flush=True,
    )

    if speck_indent_mm < 0.3 or gs_indent_mm < 0.3:
        raise RuntimeError(f"Insufficient FEM indentation: speck={speck_indent_mm:.2f}mm, gs={gs_indent_mm:.2f}mm")
    if gs_depth_p99 < 0.3 or gs_rgb_roi_mae < 2.0:
        raise RuntimeError(f"GelSight Mini camera check failed: p99={gs_depth_p99:.2f}mm, roi_mae={gs_rgb_roi_mae:.2f}")
    if press_n < 100 or rel_n < 100:
        raise RuntimeError(f"Speck DVS did not fire sufficient press/release events: press={press_n}, release={rel_n}")

    print(
        f"ENCODERS_OK snn80d(press_norm={snn_phase_stats['press']['norm80_max']:.2f}, "
        f"press_bal={snn_phase_stats['press']['bal50ms_mean']:+.3f}, "
        f"rel_bal={snn_phase_stats['release']['bal50ms_mean']:+.3f}) "
        f"sparsh={sparsh_info}",
        flush=True,
    )
    print("DUAL_TACTILE_PASS", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true", help="Run without GUI window.")
    parser.add_argument("--indent-mm", type=float, default=1.2, help="Target indentation per finger (mm).")
    parser.add_argument("--dvs-threshold", type=float, default=0.09, help="Log-intensity contrast threshold.")
    parser.add_argument("--output-dir", type=Path, help="Save tactile images, DVS plots, and JSON report.")
    parser.add_argument("--snn-checkpoint", type=Path, default=None, help="Optional 80-dim unified SNN checkpoint.")
    args = parser.parse_args()
    if args.output_dir:
        args.output_dir = args.output_dir.resolve()
        args.output_dir.mkdir(parents=True, exist_ok=True)
    assets_root = Path(os.environ["NEUROFUSION_ASSETS"])
    app = SimulationApp({
        "headless": args.headless,
        "extra_args": ["--/app/extensions/registryEnabled=false"],
    })
    try:
        run(app, args, assets_root)
    except Exception:
        traceback.print_exc()
        raise
    finally:
        app.close()


if __name__ == "__main__":
    main()
