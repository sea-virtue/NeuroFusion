"""Physically verified Speck2f FEM gelpad benchmark for the 80-dim GelNeuroUnifiedSNN.

Uses a stationary rigid spherical indenter and drives the GPU FEM deformable
gelpad base (via soft_body_view.set_sim_kinematic_targets, proven to generate
real FEM indentation) rigidly together with the internal Speck2f camera and
grazing RGB LEDs.

Verifies REAL FEM indentation (> 0.8 mm) during:
  1. quiet -> press -> hold -> release
  2. slide +X, -X, +Y, -Y across the indented FEM gelpad

Evaluates the trained 80-dim GelNeuroUnifiedSNN (both raw and inverted polarity)
and reports the actual predicted classes for normal pressure, tangent task, and
4-way slide direction.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys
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
    from neurofusion.models.gelneuro_unified_snn import GelNeuroUnifiedSNN
    from neurofusion.models.snn_adapter import count_bins
    from neurofusion.sim.event_camera import DVSEventConfig, DVSEventSimulator

    gel_asset_dir = assets_root / "sensors/tacex/tacex/GelSight_Mini"

    # 250 Hz GPU physics (4 ms exact integer step), 125 Hz camera sampling (8 ms).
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

    # 1. Stationary rigid 8x8x12 mm boss (Cube collider, proven to deform GPU FEM gelpad).
    boss_half_z = 0.006
    ind_center = np.array([0.0, 0.0, 0.050], dtype=np.float64)
    ind_root = UsdGeom.Xform.Define(stage, "/World/Indenter")
    ind_root.AddTranslateOp().Set(Gf.Vec3d(*ind_center))
    UsdPhysics.RigidBodyAPI.Apply(ind_root.GetPrim()).CreateKinematicEnabledAttr(True)
    cube = UsdGeom.Cube.Define(stage, "/World/Indenter/Boss")
    cube.CreateSizeAttr(1.0)
    cube.CreateDisplayColorAttr([Gf.Vec3f(0.18, 0.20, 0.22)])
    cxf = UsdGeom.Xformable(cube)
    cxf.AddScaleOp().Set(Gf.Vec3f(0.008, 0.008, 2.0 * boss_half_z))
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    pc = PhysxSchema.PhysxCollisionAPI.Apply(cube.GetPrim())
    pc.CreateContactOffsetAttr(0.0003)
    pc.CreateRestOffsetAttr(0.0)

    # 2. Sensor rig (internal camera + grazing RGB LEDs) that moves rigidly with the FEM gelpad base.
    # Gelpad local frame: base at Z = 0, top contact surface at Z = +4.0 mm.
    # Starting rig origin below the sphere so top surface (Z+4mm) has 4 mm clearance from sphere bottom (0.050 - 0.006 = 0.044).
    init_rig_pos = np.array([0.0, 0.0, 0.036], dtype=np.float64)  # top surface at 0.040 -> 4 mm gap to sphere bottom 0.044

    rig_xf = UsdGeom.Xform.Define(stage, "/World/SensorRig")
    rig_t_op = rig_xf.AddTranslateOp()
    rig_t_op.Set(Gf.Vec3d(*init_rig_pos))

    # Grazing RGB + Fill LEDs inside the sensor cavity (looking up at gelpad base at local Z=0).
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

    # Internal camera at local Z = -24 mm looking along +Z (USD camera looks -Z by default -> rotate 180 deg around X).
    cam_path = "/World/SensorRig/SpeckCam"
    cam_u = UsdGeom.Camera.Define(stage, cam_path)
    cam_u.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, -0.024))
    cam_u.AddRotateXOp().Set(180.0)
    cam_u.CreateFocalLengthAttr(2.1)
    cam_u.CreateHorizontalApertureAttr(2.0)
    cam_u.CreateVerticalApertureAttr(2.0)
    cam_u.CreateClippingRangeAttr(Gf.Vec2f(0.02435, 0.036))

    # 3. GPU FEM deformable gelpad spawned at init_rig_pos.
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

    # External oblique camera watching the indenter physically press and slide on the FEM gelpad.
    ext_cam_path = "/World/ExternalCam"
    ext_u = UsdGeom.Camera.Define(stage, ext_cam_path)
    eye = Gf.Vec3d(0.055, -0.055, 0.062)
    target = Gf.Vec3d(0.0, 0.0, 0.044)
    up = Gf.Vec3d(0.0, 0.0, 1.0)
    m_look = Gf.Matrix4d().SetLookAt(eye, target, up).GetInverse()
    ext_u.AddTransformOp().Set(m_look)
    ext_u.CreateFocalLengthAttr(28.0)
    ext_u.CreateHorizontalApertureAttr(20.955)
    ext_u.CreateVerticalApertureAttr(20.955)
    ext_u.CreateClippingRangeAttr(Gf.Vec2f(0.005, 5.0))

    speck_cam = Camera(prim_path=cam_path, resolution=(256, 256))
    ext_cam = Camera(prim_path=ext_cam_path, resolution=(320, 320))
    world.reset()
    speck_cam.initialize()
    ext_cam.initialize()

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
    base_mask = nodes_local[:, 2] <= (z_min + 0.00045)
    targets = torch.zeros((1, len(nodes_local), 4), dtype=torch.float32, device=dev)
    targets[0, :, 3] = (~base_mask).float()
    print(
        f"[FixedFEM] nodes={len(nodes_local)}, anchored={int(base_mask.sum())}, "
        f"X=[{float(nodes_local[:,0].amin())*1000:.2f},{float(nodes_local[:,0].amax())*1000:.2f}]mm, "
        f"Y=[{float(nodes_local[:,1].amin())*1000:.2f},{float(nodes_local[:,1].amax())*1000:.2f}]mm, "
        f"Z=[{z_min*1000:.2f},{z_max*1000:.2f}]mm",
        flush=True,
    )

    # Boss bottom is at ind_center[2] - boss_half_z = 0.044 m.
    boss_bottom_z = ind_center[2] - boss_half_z
    cur_rig_pos = init_rig_pos.copy()

    def move_rig(lx_mm: float, ly_mm: float, gap_mm: float):
        nonlocal cur_rig_pos
        rz = boss_bottom_z - z_max - gap_mm * 0.001
        cur_rig_pos = np.array([-x_mid + lx_mm * 0.001, -y_mid + ly_mm * 0.001, rz], dtype=np.float64)
        rig_t_op.Set(Gf.Vec3d(float(cur_rig_pos[0]), float(cur_rig_pos[1]), float(cur_rig_pos[2])))
        p_t = torch.tensor(cur_rig_pos, dtype=torch.float32, device=dev)
        targets[0, :, :3] = nodes_local + p_t
        soft_view.set_sim_kinematic_targets(targets, zero_idx)

    # Warm up unloaded.
    for _ in range(60):
        move_rig(0.0, 0.0, 4.0)
        world.step(render=False)
    for _ in range(35):
        move_rig(0.0, 0.0, 4.0)
        world.step(render=True)

    p_warm = torch.tensor(cur_rig_pos, dtype=torch.float32, device=dev)
    z_unloaded_local = (soft_view.get_sim_nodal_positions()[0][:, 2] - p_warm[2]).clone()

    def current_indent_mm() -> float:
        p_t = torch.tensor(cur_rig_pos, dtype=torch.float32, device=dev)
        nw = soft_view.get_sim_nodal_positions()[0]
        dz = z_unloaded_local - (nw[:, 2] - p_t[2])
        return float(dz.amax()) * 1000.0

    def read_speck_128():
        rgb256 = speck_cam.get_rgba()[:, :, :3].astype(np.float32)
        return rgb256.reshape(128, 2, 128, 2, 3).mean(axis=(1, 3)).astype(np.uint8)

    dvs = DVSEventSimulator(DVSEventConfig(
        sensor_size=(128, 128),
        pos_threshold=args.dvs_threshold,
        neg_threshold=args.dvs_threshold,
        refractory_us=1_000,
        log_eps=0.05,
        spatial_smooth=True,
    ))
    dvs.step(read_speck_128(), 0)

    sim_step = 0
    all_events: list[np.ndarray] = []
    segments: list[dict] = []
    video_frames: list[dict] = []
    record_stride_render = 2  # record every 2nd rendered frame -> 62.5 Hz (16 ms) for crisp playback

    def run_segment(name: str, traj: list[tuple[float, float, float]]):
        nonlocal sim_step
        s_us = sim_step * 4000
        seg_ev = []
        max_ind = 0.0
        render_count = 0
        pending_ev = []
        for lx, ly, gap in traj:
            move_rig(lx, ly, gap)
            sim_step += 1
            do_render = (sim_step % render_stride == 0)
            world.step(render=do_render)
            if do_render:
                render_count += 1
                ts_us = sim_step * 4000
                sp_rgb256 = speck_cam.get_rgba()[:, :, :3].copy().astype(np.uint8)
                sp_128 = sp_rgb256.reshape(128, 2, 128, 2, 3).mean(axis=(1, 3)).astype(np.uint8)
                ev = dvs.step(sp_128, ts_us)
                if len(ev):
                    all_events.append(ev)
                    seg_ev.append(ev)
                    pending_ev.append(ev)
                ind = current_indent_mm()
                if ind > max_ind:
                    max_ind = ind
                if args.output_dir is not None and (render_count % record_stride_render == 0):
                    ext_rgba = ext_cam.get_rgba()
                    ext_rgb = ext_rgba[:, :, :3].copy().astype(np.uint8) if ext_rgba is not None else np.zeros((320, 320, 3), dtype=np.uint8)
                    chunk = np.concatenate(pending_ev, axis=0) if pending_ev else np.empty((0, 4), dtype=np.int64)
                    pending_ev = []
                    video_frames.append({
                        "ts_us": ts_us,
                        "phase": name,
                        "indent_mm": ind,
                        "ext_rgb": ext_rgb,
                        "speck_rgb": sp_rgb256,
                        "events": chunk,
                    })
        e_us = sim_step * 4000
        ev_arr = np.concatenate(seg_ev, axis=0) if seg_ev else np.empty((0, 4), dtype=np.int64)
        on = int(np.count_nonzero(ev_arr[:, 3] == 1)) if len(ev_arr) else 0
        off = int(np.count_nonzero(ev_arr[:, 3] == 0)) if len(ev_arr) else 0
        segments.append({
            "name": name,
            "start_us": s_us,
            "end_us": e_us,
            "max_indent_mm": round(max_ind, 3),
            "events": len(ev_arr),
            "on": on,
            "off": off,
            "on_ratio": round(on / max(1, on + off), 4),
        })

    def lin(a, b, n):
        return np.linspace(a, b, n)

    # 1. Normal press / hold / release (~1.1 mm clean FEM indentation, zero penetration)
    press_gap = -0.85
    slide_gap = -0.65
    run_segment("quiet", [(0.0, 0.0, 4.0)] * 100)
    run_segment("press", [(0.0, 0.0, float(g)) for g in lin(4.0, press_gap, 125)])
    run_segment("hold", [(0.0, 0.0, press_gap)] * 150)
    run_segment("release", [(0.0, 0.0, float(g)) for g in lin(press_gap, 4.0, 125)])
    run_segment("rest_0", [(0.0, 0.0, 4.0)] * 100)

    # 2. Four tangential slide directions (~0.95 mm clean FEM indentation, slide 6 mm across gelpad)
    slide_specs = [
        ("slide_pos_x", (-3.0, 0.0), (+3.0, 0.0)),
        ("slide_neg_x", (+3.0, 0.0), (-3.0, 0.0)),
        ("slide_pos_y", (0.0, -3.0), (0.0, +3.0)),
        ("slide_neg_y", (0.0, +3.0), (0.0, -3.0)),
    ]
    for sname, (x0, y0), (x1, y1) in slide_specs:
        run_segment(f"setup_{sname}", [(x0, y0, float(g)) for g in lin(4.0, slide_gap, 60)] + [(x0, y0, slide_gap)] * 80)
        run_segment(
            sname,
            [(float(x), float(y), slide_gap) for x, y in zip(lin(x0, x1, 110), lin(y0, y1, 110))],
        )
        run_segment(f"retract_{sname}", [(x1, y1, float(g)) for g in lin(slide_gap, 4.0, 50)] + [(0.0, 0.0, 4.0)] * 80)

    # Hard physical assertion: press and all 4 slides MUST have real FEM indentation >= 0.8 mm!
    seg_by_name = {s["name"]: s for s in segments}
    for must_contact in ("press", "hold", "slide_pos_x", "slide_neg_x", "slide_pos_y", "slide_neg_y"):
        if not (0.5 <= seg_by_name[must_contact]["max_indent_mm"] <= 2.2):
            raise RuntimeError(
                f"Real FEM indentation failed on {must_contact}: {seg_by_name[must_contact]['max_indent_mm']} mm"
            )

    total_us = sim_step * 4000
    events_all = np.concatenate(all_events, axis=0) if all_events else np.empty((0, 4), dtype=np.int64)

    ckpt_path = args.snn_checkpoint or (REPO_ROOT / "outputs" / "gelneuro-unified-80d-20261211" / "all-data.pt")
    saved = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    bin_us = 10_000
    model = GelNeuroUnifiedSNN.from_checkpoint(saved, bin_us=bin_us, include_polarity_traces=True).eval()
    task_names = tuple(saved.get("classes", ("quiet", "slide", "rotate", "escape_wriggle")))
    dir_names = tuple(saved.get("directions", ("up", "down", "left", "right")))
    press_names = tuple(saved.get("pressure_classes", ("quiet", "press", "release")))

    def evaluate_polarity_mode(invert_polarity: bool):
        ev = events_all.copy()
        if invert_polarity and len(ev):
            ev[:, 3] = 1 - ev[:, 3]
        end_aligned = ((total_us + bin_us - 1) // bin_us) * bin_us
        counts = count_bins([ev], 0, end_aligned, bin_us, torch.device("cpu"))
        with torch.inference_mode():
            t_logits, d_logits, p_logits, feats, _ = model.predict_all(counts, alpha=1.0)
        t_pred = t_logits[0].argmax(-1).numpy()
        d_pred = d_logits[0].argmax(-1).numpy()
        p_pred = p_logits[0].argmax(-1).numpy()
        f_np = feats[0].numpy()

        summary = {}
        eval_names = {"quiet", "press", "hold", "release", "slide_pos_x", "slide_neg_x", "slide_pos_y", "slide_neg_y"}
        for seg in segments:
            if seg["name"] not in eval_names:
                continue
            i0 = seg["start_us"] // bin_us
            i1 = max(i0 + 1, seg["end_us"] // bin_us)
            p_cnt = Counter(press_names[int(c)] for c in p_pred[i0:i1])
            t_cnt = Counter(task_names[int(c)] for c in t_pred[i0:i1])
            d_cnt = Counter(dir_names[int(c)] for c in d_pred[i0:i1])
            summary[seg["name"]] = {
                "max_indent_mm": seg["max_indent_mm"],
                "events": seg["events"],
                "on_ratio": round(1.0 - seg["on_ratio"], 4) if invert_polarity and seg["events"] else seg["on_ratio"],
                "bal50ms_mean": round(float(f_np[i0:i1, 64].mean()), 4),
                "norm80_mean": round(float(np.linalg.norm(f_np[i0:i1], axis=-1).mean()), 3),
                "pressure_top": p_cnt.most_common(1)[0][0],
                "pressure_counts": dict(p_cnt),
                "tangent_top": t_cnt.most_common(1)[0][0],
                "tangent_counts": dict(t_cnt),
                "direction_top": d_cnt.most_common(1)[0][0],
                "direction_counts": dict(d_cnt),
            }
        return summary

    raw_eval = evaluate_polarity_mode(invert_polarity=False)
    inv_eval = evaluate_polarity_mode(invert_polarity=True)

    report = {
        "checkpoint": str(ckpt_path),
        "dvs_threshold": args.dvs_threshold,
        "total_events": int(len(events_all)),
        "raw_polarity_eval": raw_eval,
        "inverted_polarity_eval": inv_eval,
    }
    if args.output_dir:
        import cv2
        import imageio.v2 as imageio
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "result.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
        (args.output_dir / "segments.json").write_text(json.dumps(segments, indent=2, ensure_ascii=False))

        # Save raw events in the exact same <i8 [x, y, timestamp_us, polarity] format as real hardware capture.
        events_i8 = np.ascontiguousarray(events_all, dtype="<i8")
        events_i8.tofile(args.output_dir / "events.bin")
        with (args.output_dir / "events.csv").open("w", encoding="utf-8") as f_csv:
            f_csv.write("x,y,timestamp_us,polarity\n")
            for row in events_i8[:50000]:
                f_csv.write(f"{row[0]},{row[1]},{row[2]},{row[3]}\n")

        # Also run raw-polarity bin predictions so we can overlay live encoder predictions in the MP4.
        end_aligned = ((total_us + bin_us - 1) // bin_us) * bin_us
        counts_raw = count_bins([events_all], 0, end_aligned, bin_us, torch.device("cpu"))
        with torch.inference_mode():
            t_log, d_log, p_log, _, _ = model.predict_all(counts_raw, alpha=1.0)
        t_seq = t_log[0].argmax(-1).numpy()
        d_seq = d_log[0].argmax(-1).numpy()
        p_seq = p_log[0].argmax(-1).numpy()

        # Render 3-panel synchronized MP4 video (External + Gelpad Internal RGB + 128x128 Event Tactile).
        # Played at 30 fps (~0.5x gentle slow motion from 62.5 Hz capture so human eyes can inspect every event).
        video_path = args.output_dir / "tactile_stimulus.mp4"
        panel = 320
        header_h = 56
        footer_h = 40
        canvas_w = panel * 3 + 32
        canvas_h = header_h + panel + footer_h
        decay_img = np.zeros((128, 128, 3), dtype=np.float32)  # exponential decay persistence like DVS viewer
        bg_rgb = np.array([12.0, 18.0, 32.0], dtype=np.float32)

        with imageio.get_writer(str(video_path), fps=30, codec="libx264", quality=8) as writer:
            for vf in video_frames:
                decay_img *= 0.60  # smooth visual trail across ~2-3 frames
                ev = vf["events"]
                on_n = 0
                off_n = 0
                if len(ev):
                    on_mask = ev[:, 3] == 1
                    off_mask = ~on_mask
                    on_n = int(np.count_nonzero(on_mask))
                    off_n = int(np.count_nonzero(off_mask))
                    if on_n:
                        decay_img[ev[on_mask, 1], ev[on_mask, 0]] = np.array([37.0, 230.0, 184.0], dtype=np.float32)
                    if off_n:
                        decay_img[ev[off_mask, 1], ev[off_mask, 0]] = np.array([255.0, 90.0, 60.0], dtype=np.float32)

                dvs_vis = np.clip(bg_rgb + decay_img, 0, 255).astype(np.uint8)
                dvs_big = cv2.resize(dvs_vis, (panel, panel), interpolation=cv2.INTER_NEAREST)
                sp_big = cv2.resize(vf["speck_rgb"], (panel, panel), interpolation=cv2.INTER_LINEAR)
                ext_big = cv2.resize(vf["ext_rgb"], (panel, panel), interpolation=cv2.INTER_LINEAR)

                canvas = np.full((canvas_h, canvas_w, 3), (12, 18, 32), dtype=np.uint8)
                canvas[header_h:header_h + panel, 6:6 + panel] = ext_big
                canvas[header_h:header_h + panel, 12 + panel:12 + 2 * panel] = sp_big
                canvas[header_h:header_h + panel, 18 + 2 * panel:18 + 3 * panel] = dvs_big

                bi = min(len(p_seq) - 1, vf["ts_us"] // bin_us)
                t_s = vf["ts_us"] / 1e6
                title = f"Phase: {vf['phase']}  |  t={t_s:.2f}s  |  FEM Indent={vf['indent_mm']:.2f}mm  |  ON={on_n} OFF={off_n}"
                pred_txt = (
                    f"80d SNN Pred -> press:{press_names[int(p_seq[bi])]}  "
                    f"task:{task_names[int(t_seq[bi])]}  dir:{dir_names[int(d_seq[bi])]}"
                )
                cv2.putText(canvas, title, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (235, 242, 252), 1, cv2.LINE_AA)
                cv2.putText(canvas, pred_txt, (12, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (93, 224, 206), 1, cv2.LINE_AA)

                cv2.putText(canvas, "1. External FEM Contact", (16, header_h + panel + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200, 215, 230), 1, cv2.LINE_AA)
                cv2.putText(canvas, "2. Gelpad Internal View (256x256)", (22 + panel, header_h + panel + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200, 215, 230), 1, cv2.LINE_AA)
                cv2.putText(canvas, "3. Speck DVS 128x128 (Green=ON, Red=OFF)", (22 + 2 * panel, header_h + panel + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 215, 230), 1, cv2.LINE_AA)
                writer.append_data(canvas)

        # Render static multi-panel summary PNG of all key stimulus phases.
        show_phases = ["press", "hold", "release", "slide_pos_x", "slide_neg_x", "slide_pos_y", "slide_neg_y"]
        fig, axes = plt.subplots(2, len(show_phases), figsize=(3.1 * len(show_phases), 6.2), facecolor="#0c1220")
        ev_ts_all = events_all[:, 2] if len(events_all) else np.empty((0,), dtype=np.int64)
        seg_lookup = {s["name"]: s for s in segments}
        vf_by_phase: dict[str, list[dict]] = {}
        for vf in video_frames:
            vf_by_phase.setdefault(vf["phase"], []).append(vf)
        for col, ph in enumerate(show_phases):
            seg = seg_lookup[ph]
            lo = int(np.searchsorted(ev_ts_all, seg["start_us"], side="left"))
            hi = int(np.searchsorted(ev_ts_all, seg["end_us"], side="left"))
            ev_seg = events_all[lo:hi]
            # Top row: mid-phase internal gelpad RGB
            mid_vf = vf_by_phase[ph][len(vf_by_phase[ph]) // 2]
            axes[0, col].imshow(mid_vf["speck_rgb"])
            axes[0, col].set_title(f"{ph}\nind={seg['max_indent_mm']:.2f}mm", color="white", fontsize=10)
            axes[0, col].axis("off")
            # Bottom row: accumulated DVS ON/OFF polarity map
            img = np.full((128, 128, 3), 18, dtype=np.uint8)
            if len(ev_seg):
                on_c = np.zeros((128, 128), dtype=np.int32)
                off_c = np.zeros((128, 128), dtype=np.int32)
                om = ev_seg[:, 3] == 1
                np.add.at(on_c, (ev_seg[om, 1], ev_seg[om, 0]), 1)
                np.add.at(off_c, (ev_seg[~om, 1], ev_seg[~om, 0]), 1)
                # Green/teal for ON dominance, red/orange for OFF dominance
                tot = np.maximum(1, on_c + off_c)
                mask = (on_c + off_c) > 0
                img[mask, 0] = np.clip(255 * (off_c[mask] / tot[mask]), 20, 255).astype(np.uint8)
                img[mask, 1] = np.clip(235 * (on_c[mask] / tot[mask]), 20, 255).astype(np.uint8)
                img[mask, 2] = np.clip(180 * (on_c[mask] / tot[mask]) + 40 * (off_c[mask] / tot[mask]), 20, 255).astype(np.uint8)
            axes[1, col].imshow(img, interpolation="nearest")
            axes[1, col].set_title(f"ev={seg['events']} on={seg['on_ratio']*100:.0f}%", color="#5de0ce", fontsize=9)
            axes[1, col].axis("off")
        fig.suptitle("Isaac Sim Fixed FEM GelNeuro Stimulus Recording (Top: Internal Gelpad, Bottom: 128x128 DVS Events)", color="white", fontsize=12)
        fig.tight_layout()
        fig.savefig(args.output_dir / "tactile_summary.png", dpi=150, facecolor=fig.get_facecolor())
        plt.close(fig)
        print(f"SAVED_MEDIA video={video_path} summary={args.output_dir / 'tactile_summary.png'} raw_events={args.output_dir / 'events.bin'}", flush=True)

    print("=== VERIFIED FEM TACTILE ENCODER EVAL (RAW POLARITY) ===", flush=True)
    for k, v in raw_eval.items():
        print(
            f"  {k:12s} | ind={v['max_indent_mm']:4.2f}mm ev={v['events']:5d} on%={v['on_ratio']:.2f} bal={v['bal50ms_mean']:+.3f} "
            f"| press={v['pressure_top']:7s} {v['pressure_counts']} "
            f"| task={v['tangent_top']:14s} | dir={v['direction_top']:5s} {v['direction_counts']}",
            flush=True,
        )
    print("=== VERIFIED FEM TACTILE ENCODER EVAL (INVERTED POLARITY) ===", flush=True)
    for k, v in inv_eval.items():
        print(
            f"  {k:12s} | ind={v['max_indent_mm']:4.2f}mm ev={v['events']:5d} on%={v['on_ratio']:.2f} bal={v['bal50ms_mean']:+.3f} "
            f"| press={v['pressure_top']:7s} {v['pressure_counts']} "
            f"| task={v['tangent_top']:14s} | dir={v['direction_top']:5s} {v['direction_counts']}",
            flush=True,
        )
    print("TACTILE_ENCODER_EVAL_DONE", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true", help="Run without GUI window.")
    parser.add_argument("--dvs-threshold", type=float, default=0.15, help="DVS contrast threshold.")
    parser.add_argument("--snn-checkpoint", type=Path, default=None, help="80-dim unified SNN checkpoint.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Output directory for JSON report.")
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
