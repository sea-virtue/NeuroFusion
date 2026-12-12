"""Closed-loop online dynamic tracking evaluation in Isaac Sim 5.1 for Slow Diffusion Policies.

ZERO ground-truth coordinates, ZERO AnyGrasp detector, ZERO tactile modules!
Runs purely from live Fixed RealSense RGB + Wrist In-Hand RealSense RGB + robot proprioception
-> DualRGBSpatialEncoder -> SlowContactMemory -> DiffusionActionHead (diffusion_unet | diffusion_transformer)
-> FrankaDifferentialIK (with 180-deg symmetric wrist anti-windup).
"""

from __future__ import annotations

import argparse
from collections import deque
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
sys.path.insert(0, str(REPO_ROOT / "src"))


def run(app: SimulationApp, args: argparse.Namespace, assets_root: Path):
    import cv2
    import imageio.v2 as imageio
    import torch
    from isaacsim.core.api import World
    from isaacsim.core.prims import Articulation, SingleArticulation
    from isaacsim.core.utils.stage import add_reference_to_stage, get_current_stage
    from isaacsim.core.utils.types import ArticulationAction
    from isaacsim.sensors.camera import Camera
    from pxr import Gf, UsdGeom, UsdLux, UsdPhysics

    from isaacsim_anygrasp_fish import (
        GELSIGHT_GELPAD,
        LINK8_PATH,
        SPECK_GELPAD,
        apply_high_friction_material,
        build_arena_and_bin,
        enable_gripper_pad_colliders,
        setup_realsense_cameras,
        spawn_car_with_tray,
        spawn_fish_instances,
        usd_mat_to_4x4,
    )
    from neurofusion.grasp.types import symmetric_yaw_error
    from neurofusion.sim.franka_ik import (
        DifferentialIKConfig,
        FRANKA_Q_MAX,
        FRANKA_Q_MIN,
        FRANKA_REST_Q,
        FrankaDifferentialIK,
        shift_jacobian_to_tcp,
    )
    from neurofusion.sim.multiview import compose_multiview_grid
    from neurofusion.sim.roaming_vehicle import ArenaBounds, BoundedCarRoamer
    from neurofusion.sim.wrist_safety import WristSafetyConfig, WristSafetyLayer
    from train_slow_diffusion_tracking import SlowVisionDiffusionPolicy

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    kind = ckpt["kind"]
    seq_len = int(ckpt["seq_len"])
    horizon = int(ckpt["horizon"])
    include_second_moments = bool(ckpt.get("include_second_moments", False))
    policy = SlowVisionDiffusionPolicy(
        kind, horizon=horizon, inference_steps=args.inference_steps,
        include_second_moments=include_second_moments,
    ).to(device)
    missing, unexpected = policy.load_state_dict(ckpt["state_dict"], strict=False)
    bad_missing = [k for k in missing if not k.startswith("aux_pose_head.")]
    if bad_missing or unexpected:
        raise RuntimeError(f"Checkpoint key mismatch: missing={bad_missing}, unexpected={unexpected}")
    policy.eval()

    robot_usd = assets_root / "robots/neurofusion/assemblies/franka_panda_rh_p12_rn_dual_tactile.usd"
    vehicle_usd = assets_root / "objects/vehicles/racecar/racecar.usda"
    fish_usd = assets_root / "objects/neurofusion/fish/spindle_fish.usd"

    physics_hz = 60.0
    dt = 1.0 / physics_hz
    slow_stride = 4   # 15 Hz slow Diffusion inference
    chunk_dt = slow_stride * dt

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
    start_xy = (0.44, -0.02)
    start_yaw = 0.35
    roamer = BoundedCarRoamer(
        bounds, start_xy=start_xy, start_yaw=start_yaw,
        min_speed=0.06, max_speed=0.085, max_yaw_rate=1.6, max_yaw_accel=3.5,
        pause_prob=0.15, seed=args.seed,
    )
    build_arena_and_bin(stage, bounds, bin_xy)
    car_t_op, car_r_op, tray_top_z = spawn_car_with_tray(stage, vehicle_usd, 0.30, start_xy, start_yaw, 1, tray_phys_mat)
    fish_specs = spawn_fish_instances(stage, fish_usd, 1, start_xy, start_yaw, tray_top_z, fish_phys_mat)
    fish_prim = stage.GetPrimAtPath(fish_specs[0][0])

    tp_cam_path, ih_cam_path, ov_cam_path = setup_realsense_cameras(stage, bounds.center)
    tp_cam = Camera(prim_path=tp_cam_path, resolution=(320, 240))
    ih_cam = Camera(prim_path=ih_cam_path, resolution=(320, 240))
    ov_cam = Camera(prim_path=ov_cam_path, resolution=(480, 360))

    world.reset()
    art_view.initialize()
    tp_cam.initialize()
    ih_cam.initialize()
    ov_cam.initialize()

    dof_names = list(robot.dof_names)
    idx_arm = [dof_names.index(f"panda_joint{i}") for i in range(1, 8)]
    idx_grip = [i for i, n in enumerate(dof_names) if n.startswith("rh_")]
    jac_body_idx = art_view.get_link_index("panda_link8") - 1
    q_ready_arm = np.asarray(FRANKA_REST_Q, dtype=np.float64)

    def build_full_q(q_arm, grip_q):
        q = np.zeros(len(dof_names), dtype=np.float64)
        for j, idx in enumerate(idx_arm):
            q[idx] = q_arm[j]
        for idx in idx_grip:
            q[idx] = grip_q
        return q

    def build_full_dq(dq_arm):
        dq = np.zeros(len(dof_names), dtype=np.float64)
        for j, idx in enumerate(idx_arm):
            dq[idx] = dq_arm[j]
        return dq

    def get_link8_and_tcp():
        cache.Clear()
        t_l8 = usd_mat_to_4x4(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(LINK8_PATH)))
        p_l8 = t_l8[:3, 3]
        r_l8 = t_l8[:3, :3]
        p_tcp = p_l8 + r_l8 @ tcp_offset_in_l8
        r_tcp = r_l8 @ tcp_rot_in_l8
        return p_l8, p_tcp, r_tcp

    ik = FrankaDifferentialIK(DifferentialIKConfig(
        kp_pos=12.0, kp_rot=10.5, max_linear_vel=0.85, max_angular_vel=3.8, max_joint_vel=2.8,
    ))
    safety = WristSafetyLayer(WristSafetyConfig(
        pos_min=(0.28, -0.24, args.z_floor),
        pos_max=(0.62, 0.24, 0.36),
        clearance_z_min=max(args.z_floor, 0.084),
    ))

    robot.set_joint_positions(build_full_q(q_ready_arm, 0.0))
    for _ in range(15):
        robot.apply_action(ArticulationAction(joint_positions=build_full_q(q_ready_arm, 0.0)))
        world.step(render=True)

    # Warm up CUDA Diffusion model once so latency stats exclude JIT/CUDA init
    with torch.no_grad():
        _ = policy.sample_chunk(
            torch.zeros(1, seq_len, 3, 96, 128, device=device),
            torch.zeros(1, seq_len, 3, 96, 128, device=device),
            torch.zeros(1, seq_len, 16, device=device),
        )
        if device.type == "cuda":
            torch.cuda.synchronize()

    tp_buf: deque[torch.Tensor] = deque(maxlen=seq_len)
    ih_buf: deque[torch.Tensor] = deque(maxlen=seq_len)
    rob_buf: deque[torch.Tensor] = deque(maxlen=seq_len)

    active_chunk = None
    chunk_origin_step = 0
    prev_tcp = None
    fish_max_z_m = 0.0

    tcp_xy_errs_mm, yaw_errs_deg, pred_yaw_errs_deg, infer_ms_list = [], [], [], []
    video_frames = []
    total_steps = int(round(args.seconds * physics_hz))

    for step_idx in range(total_steps):
        now_s = step_idx * dt
        cx, cy, cyaw = roamer.step(dt)[:3]
        car_t_op.Set(Gf.Vec3d(cx, cy, 0.0))
        car_r_op.Set(math.degrees(cyaw))

        q_meas = np.asarray(robot.get_joint_positions(), dtype=np.float64)
        q_arm_meas = np.array([q_meas[i] for i in idx_arm], dtype=np.float64)
        q_grip_meas = float(q_meas[idx_grip[0]])
        p_l8, p_tcp, r_tcp = get_link8_and_tcp()
        v_tcp = np.zeros(3, dtype=np.float64) if prev_tcp is None else (p_tcp - prev_tcp) / dt
        prev_tcp = p_tcp.copy()
        tcp_yaw = math.atan2(float(r_tcp[1, 0]), float(r_tcp[0, 0]))

        # 15 Hz Slow Vision Diffusion Policy inference (ZERO GT, ZERO tactile!)
        if step_idx % slow_stride == 0:
            tp_raw = tp_cam.get_rgba()[:, :, :3].copy()
            ih_raw = ih_cam.get_rgba()[:, :, :3].copy()
            tp_t = torch.from_numpy(cv2.resize(tp_raw, (128, 96), interpolation=cv2.INTER_AREA)).permute(2, 0, 1).float() / 255.0
            ih_t = torch.from_numpy(cv2.resize(ih_raw, (128, 96), interpolation=cv2.INTER_AREA)).permute(2, 0, 1).float() / 255.0
            tp_buf.append(tp_t)
            ih_buf.append(ih_t)
            while len(tp_buf) < seq_len:
                tp_buf.append(tp_t)
                ih_buf.append(ih_t)

            rob_t = torch.tensor([
                *q_arm_meas.tolist(),
                float(p_tcp[0]), float(p_tcp[1]), float(p_tcp[2]),
                math.cos(2.0 * tcp_yaw), math.sin(2.0 * tcp_yaw),
                float(np.clip(v_tcp[0], -1.0, 1.0)),
                float(np.clip(v_tcp[1], -1.0, 1.0)),
                float(np.clip(v_tcp[2], -1.0, 1.0)),
                q_grip_meas,
            ], dtype=torch.float32)
            rob_buf.append(rob_t)
            while len(rob_buf) < seq_len:
                rob_buf.append(rob_t)
            tp_seq = torch.stack(list(tp_buf), dim=0).unsqueeze(0).to(device)
            ih_seq = torch.stack(list(ih_buf), dim=0).unsqueeze(0).to(device)
            rob_seq = torch.stack(list(rob_buf), dim=0).unsqueeze(0).to(device)

            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            pred_chunk = policy.sample_chunk(tp_seq, ih_seq, rob_seq)[0].cpu().numpy()
            if device.type == "cuda":
                torch.cuda.synchronize()
            infer_ms_list.append((time.perf_counter() - t0) * 1000.0)
            active_chunk = pred_chunk
            chunk_origin_step = step_idx

            if args.output_dir is not None:
                ov_raw = ov_cam.get_rgba()[:, :, :3].copy()
                fp_vis = np.array(cache.GetLocalToWorldTransform(fish_prim).ExtractTranslation())
                err_xy = float(np.linalg.norm(p_tcp[:2] - fp_vis[:2]) * 1000.0)
                tag = " [SAFE-UNWIND]" if safety.is_unwinding else ""
                grid = compose_multiview_grid({
                    f"Main ({kind} | {err_xy:.1f}mm{tag})": ov_raw,
                    "Fixed RealSense RGB (Policy Input)": tp_raw,
                    "Wrist RealSense RGB (Policy Input)": ih_raw,
                }, tile_size=(320, 240), cols=3)
                video_frames.append(grid)

        elapsed_chunks = max(0.0, (step_idx - chunk_origin_step) * dt / chunk_dt)
        look_idx = min(elapsed_chunks + 0.6, horizon - 1.001)
        i0 = int(look_idx)
        frac = look_idx - i0
        a_cmd = (1.0 - frac) * active_chunk[i0] + frac * active_chunk[min(i0 + 1, horizon - 1)]
        v_ff_raw = (active_chunk[min(i0 + 1, horizon - 1), :3] - active_chunk[i0, :3]) / chunk_dt
        yaw_i0 = 0.5 * math.atan2(float(active_chunk[i0, 4]), float(active_chunk[i0, 3]))
        yaw_i1 = 0.5 * math.atan2(float(active_chunk[min(i0 + 1, horizon - 1), 4]), float(active_chunk[min(i0 + 1, horizon - 1), 3]))
        yaw_rate_ff = float(np.clip(symmetric_yaw_error(yaw_i1, yaw_i0) / chunk_dt, -2.5, 2.5))

        jac_all = art_view.get_jacobians()
        j_l8 = np.asarray(jac_all[0, jac_body_idx, :, :][:, idx_arm], dtype=np.float64)
        j_tcp = shift_jacobian_to_tcp(j_l8, p_tcp - p_l8)
        q7_to_yaw_sign = 1.0 if float(j_tcp[5, 6]) >= 0.0 else -1.0
        q7 = float(q_arm_meas[6])

        # Dedicated WristSafetyLayer handles Z-floor, workspace bounds, clearance lift & 180-deg anti-windup
        safe_cmd = safety.filter_cos2_sin2(
            raw_target_pos=a_cmd[:3],
            cos2_yaw=float(a_cmd[3]),
            sin2_yaw=float(a_cmd[4]),
            tcp_pos=p_tcp,
            tcp_yaw=tcp_yaw,
            q7_rad=q7,
            q7_to_yaw_sign=q7_to_yaw_sign,
            raw_target_vel=v_ff_raw,
            dt=dt,
        )

        target_omega = None if safe_cmd.is_unwinding else np.array([0.0, 0.0, 0.65 * yaw_rate_ff], dtype=np.float64)
        dq_arm = ik.compute_joint_velocity(
            q_arm_meas, p_tcp, r_tcp, j_tcp,
            safe_cmd.target_pos, safe_cmd.target_rot,
            target_vel=0.70 * safe_cmd.target_vel,
            target_omega=target_omega,
        )
        q_arm_cmd = np.clip(q_arm_meas + dq_arm * dt, FRANKA_Q_MIN, FRANKA_Q_MAX)
        robot.apply_action(ArticulationAction(
            joint_positions=build_full_q(q_arm_cmd, 0.0),
            joint_velocities=build_full_dq(0.55 * dq_arm),
        ))
        world.step(render=((step_idx + 1) % slow_stride == 0))

        cache.Clear()
        fp = np.array(cache.GetLocalToWorldTransform(fish_prim).ExtractTranslation())
        fish_max_z_m = max(fish_max_z_m, float(fp[2]))
        if now_s >= 1.5 and not safe_cmd.is_unwinding:
            tcp_xy_errs_mm.append(float(np.linalg.norm(p_tcp[:2] - fp[:2]) * 1000.0))
            yaw_errs_deg.append(abs(math.degrees(symmetric_yaw_error(tcp_yaw, cyaw))))
            pred_yaw_cur = 0.5 * math.atan2(float(a_cmd[4]), float(a_cmd[3]))
            pred_yaw_errs_deg.append(abs(math.degrees(symmetric_yaw_error(pred_yaw_cur, cyaw))))

        if step_idx % 90 == 0:
            tag = " [UNWIND]" if safe_cmd.is_unwinding else ""
            pred_yaw_cur = 0.5 * math.atan2(float(a_cmd[4]), float(a_cmd[3]))
            print(
                f"[{kind}] t={now_s:4.1f}s tcp_err={np.linalg.norm(p_tcp[:2]-fp[:2])*1000:5.1f}mm "
                f"tcp_z={p_tcp[2]*1000:4.1f}mm yaw_err={abs(math.degrees(symmetric_yaw_error(tcp_yaw, cyaw))):4.1f}deg "
                f"pred_yaw={abs(math.degrees(symmetric_yaw_error(pred_yaw_cur, cyaw))):4.1f}deg "
                f"ddim_ms={infer_ms_list[-1]:5.1f}ms q7={math.degrees(q7):+5.0f}deg{tag}",
                flush=True,
            )

    result = {
        "kind": kind,
        "checkpoint": str(args.checkpoint),
        "seed": args.seed,
        "seconds": args.seconds,
        "inference_steps": args.inference_steps,
        "closed_loop_tcp_xy_median_mm": round(float(np.median(tcp_xy_errs_mm)), 2),
        "closed_loop_tcp_xy_p90_mm": round(float(np.percentile(tcp_xy_errs_mm, 90)), 2),
        "closed_loop_tcp_xy_mean_mm": round(float(np.mean(tcp_xy_errs_mm)), 2),
        "closed_loop_yaw_abs_median_deg": round(float(np.median(yaw_errs_deg)), 2),
        "policy_pred_yaw_abs_median_deg": round(float(np.median(pred_yaw_errs_deg)), 2),
        "fish_max_z_cm": round(fish_max_z_m * 100.0, 2),
        "safety_unwind_count": safety.unwind_count,
        "ddim_latency_median_ms": round(float(np.median(infer_ms_list)), 2),
        "ddim_latency_p95_ms": round(float(np.percentile(infer_ms_list, 95)), 2),
    }

    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / f"{kind}_eval.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
        vid_path = args.output_dir / f"{kind}_closedloop.mp4"
        with imageio.get_writer(str(vid_path), fps=15, codec="libx264", quality=8) as w:
            for fr in video_frames:
                w.append_data(fr)
        result["video"] = str(vid_path)

    print("CLOSED_LOOP_EVAL_DONE:", json.dumps(result, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--seconds", type=float, default=15.0)
    parser.add_argument("--inference-steps", type=int, default=10)
    parser.add_argument("--z-floor", type=float, default=0.044)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/slow-diffusion-tracking-20261211/eval"))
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
