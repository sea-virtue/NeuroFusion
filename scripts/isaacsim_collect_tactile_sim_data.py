"""Collect a standalone Isaac Sim GPU FEM event-tactile dataset (separate from real data).

Generates 18 independent trials (12 train + 6 held-out test) with randomized
indentation depth, motion speed, lateral contact offset, and DVS threshold.
Each trial records physically aligned segments for:
  - Normal: quiet, press (active contact loading), release (active unloading)
  - Tangent: slide (up/down/left/right), rotate (CW/CCW torsion)

Saves each trial into data/sim/tactile_fem_20261211/trial_XX/ with:
  - events.bin (<i8 [N, 4] matching real capture schema: x, y, timestamp_us, polarity)
  - labels.json (exact segment microsecond intervals, ground-truth labels, and sim params)
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np
from isaacsim import SimulationApp


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))


def run(app: SimulationApp, args: argparse.Namespace, assets_root: Path):
    import torch
    from isaacsim.core.api import World
    from isaacsim.core.api.materials import DeformableMaterial
    from isaacsim.core.prims import SingleDeformablePrim
    from isaacsim.core.utils.stage import get_current_stage
    from isaacsim.sensors.camera import Camera
    from omni.physics.tensors import create_simulation_view
    from pxr import Gf, PhysxSchema, Sdf, UsdGeom, UsdLux, UsdPhysics, UsdShade

    from isaacsim_dual_tactile import create_gel_display_material
    from neurofusion.sim.event_camera import DVSEventConfig, DVSEventSimulator

    gel_asset_dir = assets_root / "sensors/tacex/tacex/GelSight_Mini"
    out_root = args.output_dir.resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    # 250 Hz physics (4 ms exact step), 125 Hz camera sampling (8 ms).
    physics_dt = 1.0 / 250.0
    render_stride = 2
    world = World(
        stage_units_in_meters=1.0,
        physics_dt=physics_dt,
        rendering_dt=physics_dt,
        backend="torch",
        device="cuda:0",
    )
    stage = get_current_stage()

    dome = UsdLux.DomeLight.Define(stage, "/World/Light")
    dome.CreateIntensityAttr(120.0)

    # Stationary rigid 8x8x12 mm boss at (0, 0, 0.050) -> bottom at Z = 0.044 m.
    boss_half_z = 0.006
    ind_center = np.array([0.0, 0.0, 0.050], dtype=np.float64)
    ind_root = UsdGeom.Xform.Define(stage, "/World/Indenter")
    ind_root.AddTranslateOp().Set(Gf.Vec3d(*ind_center))
    UsdPhysics.RigidBodyAPI.Apply(ind_root.GetPrim()).CreateKinematicEnabledAttr(True)
    cube = UsdGeom.Cube.Define(stage, "/World/Indenter/Boss")
    cube.CreateSizeAttr(1.0)
    cube.CreateDisplayColorAttr([Gf.Vec3f(0.18, 0.20, 0.22)])
    UsdGeom.Xformable(cube).AddScaleOp().Set(Gf.Vec3f(0.008, 0.008, 2.0 * boss_half_z))
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    pc = PhysxSchema.PhysxCollisionAPI.Apply(cube.GetPrim())
    pc.CreateContactOffsetAttr(0.0003)
    pc.CreateRestOffsetAttr(0.0)

    init_rig_pos = np.array([0.0, 0.0, 0.036], dtype=np.float64)
    rig_xf = UsdGeom.Xform.Define(stage, "/World/SensorRig")
    rig_t_op = rig_xf.AddTranslateOp()
    rig_r_op = rig_xf.AddRotateZOp()
    rig_t_op.Set(Gf.Vec3d(*init_rig_pos))
    rig_r_op.Set(0.0)

    for name, pos, color, intensity, radius in [
        ("RedLED",   ( 0.012,  0.000, -0.003), (1.00, 0.15, 0.15), 24000.0, 0.0020),
        ("GreenLED", (-0.007,  0.011, -0.003), (0.15, 1.00, 0.15), 24000.0, 0.0020),
        ("BlueLED",  (-0.007, -0.011, -0.003), (0.15, 0.25, 1.00), 24000.0, 0.0020),
        ("FillLED",  ( 0.000,  0.000, -0.010), (0.85, 0.90, 0.95),  9000.0, 0.0030),
    ]:
        led = UsdLux.SphereLight.Define(stage, f"/World/SensorRig/{name}")
        led.CreateRadiusAttr(radius)
        led.CreateIntensityAttr(intensity)
        led.CreateColorAttr(Gf.Vec3f(*color))
        UsdGeom.Xformable(led).AddTranslateOp().Set(Gf.Vec3d(*pos))

    cam_path = "/World/SensorRig/SpeckCam"
    cam_u = UsdGeom.Camera.Define(stage, cam_path)
    cam_u.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, -0.024))
    cam_u.AddRotateXOp().Set(180.0)
    cam_u.CreateFocalLengthAttr(2.1)
    cam_u.CreateHorizontalApertureAttr(2.0)
    cam_u.CreateVerticalApertureAttr(2.0)
    cam_u.CreateClippingRangeAttr(Gf.Vec2f(0.02435, 0.036))

    deform_mat = DeformableMaterial(
        prim_path="/World/DeformableMaterial",
        dynamic_friction=1.2,
        youngs_modulus=8.0e5,
        poissons_ratio=0.45,
        damping_scale=0.28,
    )
    gel_display_mat = create_gel_display_material(stage, gel_asset_dir)
    gel_xform = UsdGeom.Xform.Define(stage, "/World/SpeckGelPad")
    gel_xform.GetPrim().GetReferences().AddReference(
        str(gel_asset_dir / "Gelpad_extremly_high_res.usd"), Sdf.Path("/Gelpad")
    )
    gel_xform.ClearXformOpOrder()
    gel_xform.AddTranslateOp().Set(Gf.Vec3d(*init_rig_pos))
    gel_mesh_path = "/World/SpeckGelPad/mesh"
    world.scene.add(SingleDeformablePrim(
        prim_path=gel_mesh_path, deformable_material=deform_mat, name="speck_gel",
        self_collision=False, solver_position_iteration_count=32, simulation_hexahedral_resolution=12,
    ))
    gcol = PhysxSchema.PhysxCollisionAPI.Apply(stage.GetPrimAtPath(gel_mesh_path))
    gcol.CreateContactOffsetAttr(0.0003)
    gcol.CreateRestOffsetAttr(0.0)

    gel_mesh = UsdGeom.Mesh.Get(stage, gel_mesh_path)
    gel_mesh.CreateDoubleSidedAttr(True)
    gel_mesh.GetPrim().CreateAttribute("primvars:invisibleToSecondaryRays", Sdf.ValueTypeNames.Bool).Set(False)
    gel_mesh.GetPrim().CreateAttribute("primvars:doNotCastShadows", Sdf.ValueTypeNames.Bool).Set(True)
    UsdShade.MaterialBindingAPI.Apply(gel_mesh.GetPrim()).Bind(gel_display_mat)

    speck_cam = Camera(prim_path=cam_path, resolution=(256, 256))
    world.reset()
    speck_cam.initialize()

    sim_view = create_simulation_view("torch")
    dev = torch.device("cuda:0")
    zero_idx = torch.zeros(1, dtype=torch.int32, device=dev)
    soft_view = sim_view.create_soft_body_view(gel_mesh_path)
    p0_t = torch.tensor(init_rig_pos, dtype=torch.float32, device=dev)
    nodes_w0 = soft_view.get_sim_nodal_positions()[0]
    nodes_local = nodes_w0 - p0_t
    x_mid = float(0.5 * (nodes_local[:, 0].amin() + nodes_local[:, 0].amax()))
    y_mid = float(0.5 * (nodes_local[:, 1].amin() + nodes_local[:, 1].amax()))
    z_min = float(nodes_local[:, 2].amin())
    z_max = float(nodes_local[:, 2].amax())
    # Center XY around gelpad centroid so rotation around Z twists cleanly in-place.
    center_xy = torch.tensor([x_mid, y_mid, 0.0], dtype=torch.float32, device=dev)
    nodes_centered = nodes_local - center_xy
    base_mask = nodes_local[:, 2] <= (z_min + 0.00045)
    targets = torch.zeros((1, len(nodes_local), 4), dtype=torch.float32, device=dev)
    targets[0, :, 3] = (~base_mask).float()

    boss_bottom_z = ind_center[2] - boss_half_z
    cur_rig_pos = init_rig_pos.copy()

    def move_rig(lx_mm: float, ly_mm: float, gap_mm: float, yaw_deg: float = 0.0):
        nonlocal cur_rig_pos
        rz = boss_bottom_z - z_max - gap_mm * 0.001
        # Keep rig translation aligned so gelpad centroid sits at (lx_mm, ly_mm)
        rad = math.radians(yaw_deg)
        c, s = math.cos(rad), math.sin(rad)
        # World position of gelpad centroid: (lx, ly, rz)
        # Since rig local origin is shifted by (-x_mid, -y_mid) before rotation:
        rx = lx_mm * 0.001 - (c * x_mid - s * y_mid)
        ry = ly_mm * 0.001 - (s * x_mid + c * y_mid)
        cur_rig_pos = np.array([rx, ry, rz], dtype=np.float64)
        rig_t_op.Set(Gf.Vec3d(float(rx), float(ry), float(rz)))
        rig_r_op.Set(float(yaw_deg))

        rot_m = torch.tensor(
            [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float32, device=dev,
        )
        centroid_w = torch.tensor([lx_mm * 0.001, ly_mm * 0.001, rz], dtype=torch.float32, device=dev)
        targets[0, :, :3] = nodes_centered @ rot_m.T + centroid_w
        soft_view.set_sim_kinematic_targets(targets, zero_idx)

    # Initial warmup
    for _ in range(60):
        move_rig(0.0, 0.0, 4.0, 0.0)
        world.step(render=False)
    for _ in range(30):
        move_rig(0.0, 0.0, 4.0, 0.0)
        world.step(render=True)

    p_warm_z = float(cur_rig_pos[2])
    z_unloaded_local = (soft_view.get_sim_nodal_positions()[0][:, 2] - p_warm_z).clone()

    def current_indent_mm() -> float:
        nw = soft_view.get_sim_nodal_positions()[0]
        dz = z_unloaded_local - (nw[:, 2] - float(cur_rig_pos[2]))
        return float(dz.amax()) * 1000.0

    def read_speck_128():
        rgb256 = speck_cam.get_rgba()[:, :, :3].astype(np.float32)
        return rgb256.reshape(128, 2, 128, 2, 3).mean(axis=(1, 3)).astype(np.uint8)

    def lin(a, b, n):
        return np.linspace(a, b, max(2, int(n)))

    rng = np.random.default_rng(args.seed)
    n_trials = args.num_trials
    manifest_trials = []
    t_start = time.perf_counter()

    for ti in range(n_trials):
        split_name = "test" if ti >= (n_trials - args.num_test) else "train"
        # Randomize physical & sensor conditions per trial so test split tests genuine generalization!
        press_gap = float(rng.uniform(-0.95, -0.50))       # ~0.75 to 1.30 mm real FEM indent
        slide_gap = float(rng.uniform(-0.80, -0.45))       # ~0.70 to 1.20 mm real FEM indent
        speed_scale = float(rng.uniform(0.75, 1.40))       # slower or faster motion
        ox = float(rng.uniform(-1.8, 1.8))                 # contact center X offset (mm)
        oy = float(rng.uniform(-1.5, 1.5))                 # contact center Y offset (mm)
        slide_span = float(rng.uniform(4.5, 6.5))          # tangential travel (mm)
        rot_deg = float(rng.uniform(14.0, 22.0)) * (1.0 if (ti % 2 == 0) else -1.0)
        dvs_thresh = float(rng.uniform(0.13, 0.17))

        # Reset rig cleanly between trials (unloaded quiet settle)
        for _ in range(30):
            move_rig(ox, oy, 4.0, 0.0)
            world.step(render=False)
        for _ in range(10):
            move_rig(ox, oy, 4.0, 0.0)
            world.step(render=True)

        dvs = DVSEventSimulator(DVSEventConfig(
            sensor_size=(128, 128),
            pos_threshold=dvs_thresh,
            neg_threshold=dvs_thresh,
            refractory_us=1_000,
            log_eps=0.05,
            spatial_smooth=True,
        ))
        dvs.step(read_speck_128(), 0)

        trial_step = 0
        trial_events: list[np.ndarray] = []
        trial_segments: list[dict] = []

        def seg(name: str, traj: list[tuple[float, float, float, float]],
                *, normal_label: str, tangent_label: str, dir_label: str):
            nonlocal trial_step
            s_us = trial_step * 4000
            ev_list = []
            max_ind = 0.0
            for lx, ly, gap, yaw in traj:
                move_rig(lx, ly, gap, yaw)
                trial_step += 1
                do_render = (trial_step % render_stride == 0)
                world.step(render=do_render)
                if do_render:
                    ts_us = trial_step * 4000
                    ev = dvs.step(read_speck_128(), ts_us)
                    if len(ev):
                        trial_events.append(ev)
                        ev_list.append(ev)
                    ind = current_indent_mm()
                    if ind > max_ind:
                        max_ind = ind
            e_us = trial_step * 4000
            n_ev = int(sum(len(a) for a in ev_list))
            trial_segments.append({
                "name": name,
                "start_us": s_us,
                "end_us": e_us,
                "normal_label": normal_label,
                "tangent_label": tangent_label,
                "dir_label": dir_label,
                "events": n_ev,
                "max_indent_mm": round(max_ind, 3),
            })

        # Step counts scaled by speed_scale
        n_press = int(round(65 / speed_scale))
        n_slide = int(round(90 / speed_scale))
        n_rot = int(round(85 / speed_scale))

        # 1. Quiet unloaded
        seg("quiet_init", [(ox, oy, 3.5, 0.0)] * 55,
            normal_label="quiet", tangent_label="quiet", dir_label="none")
        # 2. Approach in air (unlabeled transition) -> active press loading (labeled press!)
        seg("approach_air", [(ox, oy, float(g), 0.0) for g in lin(3.5, 0.35, 30)],
            normal_label="ignore", tangent_label="ignore", dir_label="none")
        seg("press", [(ox, oy, float(g), 0.0) for g in lin(0.35, press_gap, n_press)],
            normal_label="press", tangent_label="ignore", dir_label="none")
        # 3. Hold settle (unlabeled brief elastic settle -> quiet tail)
        seg("hold_settle", [(ox, oy, press_gap, 0.0)] * 45,
            normal_label="ignore", tangent_label="ignore", dir_label="none")
        seg("hold_quiet", [(ox, oy, press_gap, 0.0)] * 45,
            normal_label="quiet", tangent_label="quiet", dir_label="none")
        # 4. Active release unloading (labeled release!) -> retract in air
        seg("release", [(ox, oy, float(g), 0.0) for g in lin(press_gap, 0.35, n_press)],
            normal_label="release", tangent_label="ignore", dir_label="none")
        seg("retract_air", [(ox, oy, float(g), 0.0) for g in lin(0.35, 3.5, 25)] + [(ox, oy, 3.5, 0.0)] * 35,
            normal_label="ignore", tangent_label="ignore", dir_label="none")

        # 5. Four tangential slides (randomized order per trial!)
        half = 0.5 * slide_span
        slides = [
            ("slide_right", "right", (ox - half, oy), (ox + half, oy)),
            ("slide_left",  "left",  (ox + half, oy), (ox - half, oy)),
            ("slide_up",    "up",    (ox, oy - half), (ox, oy + half)),
            ("slide_down",  "down",  (ox, oy + half), (ox, oy - half)),
        ]
        perm = rng.permutation(len(slides))
        for idx in perm:
            sname, dname, (x0, y0), (x1, y1) = slides[int(idx)]
            seg(f"prep_{sname}",
                [(x0, y0, float(g), 0.0) for g in lin(3.5, slide_gap, 40)] + [(x0, y0, slide_gap, 0.0)] * 40,
                normal_label="ignore", tangent_label="ignore", dir_label="none")
            seg(sname,
                [(float(x), float(y), slide_gap, 0.0) for x, y in zip(lin(x0, x1, n_slide), lin(y0, y1, n_slide))],
                normal_label="ignore", tangent_label="slide", dir_label=dname)
            seg(f"end_{sname}",
                [(x1, y1, float(g), 0.0) for g in lin(slide_gap, 3.5, 30)] + [(ox, oy, 3.5, 0.0)] * 35,
                normal_label="ignore", tangent_label="ignore", dir_label="none")

        # 6. Torsional rotation (CW or CCW while indented)
        seg("prep_rotate",
            [(ox, oy, float(g), 0.0) for g in lin(3.5, slide_gap, 40)] + [(ox, oy, slide_gap, 0.0)] * 40,
            normal_label="ignore", tangent_label="ignore", dir_label="none")
        seg("rotate",
            [(ox, oy, slide_gap, float(a)) for a in lin(0.0, rot_deg, n_rot)],
            normal_label="ignore", tangent_label="rotate", dir_label="none")
        seg("end_rotate",
            [(ox, oy, float(g), rot_deg) for g in lin(slide_gap, 3.5, 30)] + [(ox, oy, 3.5, 0.0)] * 35,
            normal_label="ignore", tangent_label="ignore", dir_label="none")

        # Save trial to disk in real-capture-compatible <i8 format
        t_name = f"trial_{ti:02d}_{split_name}"
        t_dir = out_root / t_name
        t_dir.mkdir(parents=True, exist_ok=True)
        ev_all = np.concatenate(trial_events, axis=0) if trial_events else np.empty((0, 4), dtype=np.int64)
        np.ascontiguousarray(ev_all, dtype="<i8").tofile(t_dir / "events.bin")
        meta = {
            "name": t_name,
            "split": split_name,
            "total_us": trial_step * 4000,
            "total_events": int(len(ev_all)),
            "params": {
                "press_gap_mm": round(press_gap, 3),
                "slide_gap_mm": round(slide_gap, 3),
                "speed_scale": round(speed_scale, 3),
                "offset_xy_mm": [round(ox, 2), round(oy, 2)],
                "slide_span_mm": round(slide_span, 2),
                "rot_deg": round(rot_deg, 2),
                "dvs_threshold": round(dvs_thresh, 4),
            },
            "segments": trial_segments,
        }
        (t_dir / "labels.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
        manifest_trials.append({"name": t_name, "split": split_name, "total_events": len(ev_all)})

        # Log concise progress
        ind_p = next(s["max_indent_mm"] for s in trial_segments if s["name"] == "press")
        ev_p = next(s["events"] for s in trial_segments if s["name"] == "press")
        ev_r = next(s["events"] for s in trial_segments if s["name"] == "release")
        ev_rot = next(s["events"] for s in trial_segments if s["name"] == "rotate")
        print(
            f"[{ti+1:02d}/{n_trials}] {t_name} | press_ind={ind_p:.2f}mm ev(p={ev_p}, r={ev_r}, rot={ev_rot}) "
            f"total={len(ev_all)} elapsed={time.perf_counter()-t_start:.1f}s",
            flush=True,
        )

    manifest = {
        "created_on": "2026-12-11",
        "kind": "isaacsim-fem-gelneuro-sim-dataset",
        "sensor_size": [128, 128],
        "event_dtype": "<i8",
        "event_columns": ["x", "y", "timestamp_us", "polarity"],
        "num_trials": n_trials,
        "num_train": n_trials - args.num_test,
        "num_test": args.num_test,
        "trials": manifest_trials,
    }
    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(f"SIM_DATASET_COLLECT_DONE dir={out_root} trials={n_trials} elapsed={time.perf_counter()-t_start:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true", help="Run without GUI window.")
    parser.add_argument("--num-trials", type=int, default=18, help="Total trials to collect.")
    parser.add_argument("--num-test", type=int, default=6, help="Held-out test trials count.")
    parser.add_argument("--seed", type=int, default=20261211, help="Random seed.")
    parser.add_argument("--output-dir", type=Path, default=Path("data/sim/tactile_fem_20261211"))
    args = parser.parse_args()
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
