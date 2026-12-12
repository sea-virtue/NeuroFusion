"""Collect pure-vision dynamic tracking demonstrations in Isaac Sim 5.1.

Runs the proven 11-DoF Franka + BoundedCarRoamer + AnyGrasp RGB-D tracking
expert across N randomized episodes in ONE Isaac Sim session, saving cleanly
into data/sim/tracking_demos_20261211/ (strictly separate from real data and
from FEM tactile data).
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
sys.path.insert(0, str(REPO_ROOT / "src"))


def run(app: SimulationApp, args: argparse.Namespace, assets_root: Path):
    import cv2
    import h5py
    from isaacsim.core.api import World
    from isaacsim.core.prims import Articulation, SingleArticulation, SingleRigidPrim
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
    from neurofusion.grasp import (
        AnalyticAnyGraspDetector,
        AnalyticDetectorConfig,
        CameraObservation,
        DynamicGraspConfig,
        DynamicGraspPlanner,
        GripperGeometry,
        TemporalGraspTracker,
        TrackerConfig,
        estimate_ground_plane_z,
        fuse_pointclouds,
        rgbd_to_world_pointcloud,
    )
    from neurofusion.sim.franka_ik import (
        DifferentialIKConfig,
        FRANKA_Q_MAX,
        FRANKA_Q_MIN,
        FRANKA_REST_Q,
        FrankaDifferentialIK,
        shift_jacobian_to_tcp,
    )
    from neurofusion.sim.roaming_vehicle import ArenaBounds, BoundedCarRoamer

    robot_usd = assets_root / "robots/neurofusion/assemblies/franka_panda_rh_p12_rn_dual_tactile.usd"
    vehicle_usd = assets_root / "objects/vehicles/racecar/racecar.usda"
    fish_usd = assets_root / "objects/neurofusion/fish/spindle_fish.usd"

    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    physics_hz = 60.0
    dt = 1.0 / physics_hz
    perception_stride = 2  # 30 Hz AnyGrasp expert RGB-D perception
    record_stride = 4      # 15 Hz slow policy recording rate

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
    build_arena_and_bin(stage, bounds, bin_xy)
    car_t_op, car_r_op, tray_top_z = spawn_car_with_tray(
        stage, vehicle_usd, 0.30, bounds.center, 0.0, 1, tray_phys_mat,
    )
    fish_specs = spawn_fish_instances(
        stage, fish_usd, 1, bounds.center, 0.0, tray_top_z, fish_phys_mat,
    )
    fish_prim_path = fish_specs[0][0]
    fish_prim = stage.GetPrimAtPath(fish_prim_path)
    tp_cam_path, ih_cam_path, _ = setup_realsense_cameras(stage, bounds.center)
    tp_cam = Camera(prim_path=tp_cam_path, resolution=(320, 240))
    ih_cam = Camera(prim_path=ih_cam_path, resolution=(320, 240))

    world.reset()
    art_view.initialize()
    tp_cam.initialize()
    tp_cam.add_distance_to_image_plane_to_frame()
    ih_cam.initialize()
    ih_cam.add_distance_to_image_plane_to_frame()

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

    def read_rgbd(cam: Camera, cam_path: str, name: str, now_s: float) -> CameraObservation | None:
        rgba = cam.get_rgba()
        depth = cam.get_depth()
        if rgba is None or depth is None:
            return None
        t_cam = usd_mat_to_4x4(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(cam_path)))
        return CameraObservation(
            name=name,
            rgb=np.asarray(rgba[:, :, :3], dtype=np.uint8).copy(),
            depth=np.asarray(depth, dtype=np.float32).copy(),
            intrinsics=np.asarray(cam.get_intrinsics_matrix(), dtype=np.float64),
            extrinsics_world_from_cam=t_cam,
            timestamp_s=now_s,
            convention="usd",
        )

    def get_link8_and_tcp():
        cache.Clear()
        t_l8 = usd_mat_to_4x4(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(LINK8_PATH)))
        p_l8 = t_l8[:3, 3]
        r_l8 = t_l8[:3, :3]
        p_tcp = p_l8 + r_l8 @ tcp_offset_in_l8
        r_tcp = r_l8 @ tcp_rot_in_l8
        return p_l8, p_tcp, r_tcp

    # Estimate ground z once cleanly via fixed RealSense depth
    robot.set_joint_positions(build_full_q(q_ready_arm, 0.08))
    for _ in range(15):
        world.step(render=True)
    cache.Clear()
    init_tp = read_rgbd(tp_cam, tp_cam_path, "third_person", 0.0)
    init_pts, _ = rgbd_to_world_pointcloud(
        init_tp, min_depth=0.12, max_depth=2.0, stride=4,
        workspace_min=(bounds.x_min - 0.15, bounds.y_min - 0.15, -0.05),
        workspace_max=(bounds.x_max + 0.15, bounds.y_max + 0.15, 0.20),
    )
    z_ground = estimate_ground_plane_z(init_pts)
    print(f"Estimated z_ground={z_ground*1000:.2f} mm; collecting {args.num_episodes} episodes...", flush=True)

    gripper_geom = GripperGeometry(finger_tip_below_tcp_z=0.010, collision_clearance=0.001)
    ik = FrankaDifferentialIK(DifferentialIKConfig(
        kp_pos=12.0, kp_rot=10.5, max_linear_vel=0.85, max_angular_vel=3.8, max_joint_vel=2.8,
    ))
    fish_rigid = SingleRigidPrim(prim_path=fish_prim_path)
    fish_rigid.initialize()

    w_min = (bounds.x_min - 0.10, bounds.y_min - 0.10, z_ground + 0.020)
    w_max = (bounds.x_max + 0.10, bounds.y_max + 0.10, z_ground + 0.14)

    master_rng = np.random.default_rng(args.seed)
    manifest_eps = []
    t_all = time.perf_counter()

    for ei in range(args.num_episodes):
        split = "val" if ei >= (args.num_episodes - args.num_val) else "train"
        ep_seed = int(args.seed + 1000 + ei * 17)
        start_x = float(master_rng.uniform(bounds.x_min + 0.06, bounds.x_max - 0.06))
        start_y = float(master_rng.uniform(bounds.y_min + 0.06, bounds.y_max - 0.06))
        start_yaw = float(master_rng.uniform(-math.pi, math.pi))
        min_spd = float(master_rng.uniform(0.05, 0.07))
        max_spd = float(master_rng.uniform(0.075, 0.105))
        pause_p = float(master_rng.uniform(0.10, 0.25))

        roamer = BoundedCarRoamer(
            bounds,
            start_xy=(start_x, start_y),
            start_yaw=start_yaw,
            min_speed=min_spd,
            max_speed=max_spd,
            max_yaw_rate=1.6,
            max_yaw_accel=3.5,
            pause_prob=pause_p,
            seed=ep_seed,
        )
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
                mode="track",
                ready_xyz=(bounds.center[0], bounds.center[1], 0.30),
                bin_xyz=(bin_xy[0], bin_xy[1], 0.24),
                pregrasp_offset_z=0.006,
                clearance_offset_z=0.036,
                grasp_z_floor=z_ground + 0.044,
                gripper_open_q=0.0,
                gripper_closed_q=0.92,
            ),
        )

        # Reset robot (with mild joint jitter so policy sees diverse initial approach poses)
        q_start_arm = np.clip(
            q_ready_arm + master_rng.uniform([-0.12, -0.10, -0.10, -0.10, -0.10, -0.08, -0.35],
                                             [+0.12, +0.10, +0.10, +0.10, +0.10, +0.08, +0.35]),
            FRANKA_Q_MIN, FRANKA_Q_MAX,
        )
        robot.set_joint_positions(build_full_q(q_start_arm, 0.0))
        robot.set_joint_velocities(np.zeros(len(dof_names), dtype=np.float64))
        car_t_op.Set(Gf.Vec3d(start_x, start_y, 0.0))
        car_r_op.Set(math.degrees(start_yaw))
        q_fish = np.array([math.cos(0.5 * start_yaw), 0.0, 0.0, math.sin(0.5 * start_yaw)], dtype=np.float32)
        fish_rigid.set_world_pose(
            position=np.array([start_x, start_y, tray_top_z + 0.015], dtype=np.float32),
            orientation=q_fish,
        )
        fish_rigid.set_linear_velocity(np.zeros(3, dtype=np.float32))
        fish_rigid.set_angular_velocity(np.zeros(3, dtype=np.float32))

        for _ in range(10):
            robot.apply_action(ArticulationAction(joint_positions=build_full_q(q_start_arm, 0.0)))
            world.step(render=True)

        total_steps = int(round(args.episode_seconds * physics_hz))
        warmup_steps = 4  # include initial descent & lock-on so closed-loop t=0..1.5s is in-distribution

        tp_rgbs, ih_rgbs, rob_states, actions_8, valid_tracks, gt_pos_list, gt_yaw_list = [], [], [], [], [], [], []
        prev_tcp = None
        cached_candidates = []
        tcp_errs_mm = []

        for step_idx in range(total_steps + warmup_steps):
            now_s = step_idx * dt
            cx, cy, cyaw = roamer.step(dt)[:3]
            car_t_op.Set(Gf.Vec3d(cx, cy, 0.0))
            car_r_op.Set(math.degrees(cyaw))

            p_l8, p_tcp, r_tcp = get_link8_and_tcp()
            v_tcp = np.zeros(3, dtype=np.float64) if prev_tcp is None else (p_tcp - prev_tcp) / dt
            prev_tcp = p_tcp.copy()

            new_obs = (step_idx % perception_stride == 0)
            obs_tp = None
            obs_ih = None
            if new_obs:
                obs_tp = read_rgbd(tp_cam, tp_cam_path, "third_person", now_s)
                obs_ih = read_rgbd(ih_cam, ih_cam_path, "in_hand", now_s)
                clouds = []
                if obs_tp is not None:
                    clouds.append(rgbd_to_world_pointcloud(
                        obs_tp, min_depth=0.10, max_depth=2.0, stride=2, workspace_min=w_min, workspace_max=w_max,
                    ))
                if obs_ih is not None and p_tcp[2] > 0.036 and bounds.contains(p_tcp[0], p_tcp[1], pad=-0.10):
                    clouds.append(rgbd_to_world_pointcloud(
                        obs_ih, min_depth=0.06, max_depth=0.80, stride=2, workspace_min=w_min, workspace_max=w_max,
                    ))
                if clouds:
                    pts_fused, cols_fused = fuse_pointclouds(clouds, voxel_size=0.004)
                    if len(pts_fused):
                        rel_tcp = (pts_fused - p_tcp) @ r_tcp
                        is_robot = (
                            (rel_tcp[:, 2] < -0.014)
                            | ((rel_tcp[:, 2] < 0.045) & (np.abs(rel_tcp[:, 1]) > 0.028) & (np.abs(rel_tcp[:, 1]) < 0.16)
                               & (np.abs(rel_tcp[:, 0]) < 0.10))
                        )
                        pts_fused, cols_fused = pts_fused[~is_robot], cols_fused[~is_robot]
                    cached_candidates = detector.detect(pts_fused, cols_fused, gripper_geom)

            q_meas = np.asarray(robot.get_joint_positions(), dtype=np.float64)
            q_arm_meas = np.array([q_meas[i] for i in idx_arm], dtype=np.float64)
            q_grip_meas = float(q_meas[idx_grip[0]])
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

            # Record at 15 Hz; Route A clean task-space label (decoupled from q7 wrist unwind & clearance lift!)
            if step_idx >= warmup_steps and (step_idx % record_stride == 0) and obs_tp is not None and obs_ih is not None:
                tp_small = cv2.resize(obs_tp.rgb, (128, 96), interpolation=cv2.INTER_AREA)
                ih_small = cv2.resize(obs_ih.rgb, (128, 96), interpolation=cv2.INTER_AREA)
                tcp_yaw = math.atan2(float(r_tcp[1, 0]), float(r_tcp[0, 0]))

                is_valid = (cmd.predicted_grasp is not None) and (not cmd.is_unwinding)
                if cmd.predicted_grasp is not None:
                    pg = cmd.predicted_grasp
                    clean_x = float(pg.translation[0])
                    clean_y = float(pg.translation[1])
                    clean_z = max(float(pg.translation[2]), float(z_ground + 0.044)) + 0.006
                    clean_yaw = float(pg.yaw)
                else:
                    clean_x = float(cmd.target_pos[0])
                    clean_y = float(cmd.target_pos[1])
                    clean_z = float(cmd.target_pos[2])
                    clean_yaw = math.atan2(float(cmd.target_rot[1, 0]), float(cmd.target_rot[0, 0]))

                rob_vec = np.array([
                    *q_arm_meas.tolist(),
                    float(p_tcp[0]), float(p_tcp[1]), float(p_tcp[2]),
                    math.cos(2.0 * tcp_yaw), math.sin(2.0 * tcp_yaw),
                    float(np.clip(v_tcp[0], -1.0, 1.0)),
                    float(np.clip(v_tcp[1], -1.0, 1.0)),
                    float(np.clip(v_tcp[2], -1.0, 1.0)),
                    q_grip_meas,
                ], dtype=np.float32)

                act_vec = np.array([
                    clean_x,
                    clean_y,
                    clean_z,
                    math.cos(2.0 * clean_yaw),
                    math.sin(2.0 * clean_yaw),
                    0.0,
                    0.0,  # reserved zero
                    0.0,  # maximum open gripper during tracking
                ], dtype=np.float32)

                fp = np.array(cache.GetLocalToWorldTransform(fish_prim).ExtractTranslation(), dtype=np.float32)
                if now_s >= 1.5 and is_valid:
                    tcp_errs_mm.append(float(np.linalg.norm(p_tcp[:2] - fp[:2]) * 1000.0))

                tp_rgbs.append(tp_small)
                ih_rgbs.append(ih_small)
                rob_states.append(rob_vec)
                actions_8.append(act_vec)
                valid_tracks.append(is_valid)
                gt_pos_list.append(fp)
                gt_yaw_list.append(float(cyaw))

            ff_vel = 0.75 * cmd.target_vel if cmd.target_vel is not None else None
            target_omega = np.array([0.0, 0.0, 0.65 * cmd.target_yaw_rate], dtype=np.float64) if cmd.target_yaw_rate else None
            dq_arm = ik.compute_joint_velocity(
                q_arm_meas, p_tcp, r_tcp, j_tcp, cmd.target_pos, cmd.target_rot,
                target_vel=ff_vel, target_omega=target_omega,
            )
            q_arm_cmd = np.clip(q_arm_meas + dq_arm * dt, FRANKA_Q_MIN, FRANKA_Q_MAX)
            robot.apply_action(ArticulationAction(
                joint_positions=build_full_q(q_arm_cmd, cmd.gripper_q),
                joint_velocities=build_full_dq(0.55 * dq_arm),
            ))
            world.step(render=new_obs)

        ep_name = f"ep_{ei:02d}_{split}.h5"
        ep_path = out_dir / ep_name
        with h5py.File(ep_path, "w") as hf:
            hf.create_dataset("tp_rgb", data=np.stack(tp_rgbs, axis=0), compression="gzip", compression_opts=3)
            hf.create_dataset("ih_rgb", data=np.stack(ih_rgbs, axis=0), compression="gzip", compression_opts=3)
            hf.create_dataset("robot_state", data=np.stack(rob_states, axis=0))
            hf.create_dataset("action_8", data=np.stack(actions_8, axis=0))
            hf.create_dataset("valid_track", data=np.array(valid_tracks, dtype=np.bool_))
            hf.create_dataset("gt_fish_pos", data=np.stack(gt_pos_list, axis=0))
            hf.create_dataset("gt_fish_yaw", data=np.array(gt_yaw_list, dtype=np.float32))
            hf.attrs["split"] = split
            hf.attrs["seed"] = ep_seed
            hf.attrs["slow_hz"] = 15.0
            hf.attrs["expert_median_tcp_err_mm"] = float(np.median(tcp_errs_mm))

        med_err = float(np.median(tcp_errs_mm)) if tcp_errs_mm else 999.0
        manifest_eps.append({
            "file": ep_name,
            "split": split,
            "seed": ep_seed,
            "frames": len(tp_rgbs),
            "expert_median_tcp_err_mm": round(med_err, 2),
        })
        print(
            f"[{ei+1:02d}/{args.num_episodes}] {ep_name} frames={len(tp_rgbs)} "
            f"expert_med_err={med_err:.1f}mm elapsed={time.perf_counter()-t_all:.1f}s",
            flush=True,
        )

    manifest = {
        "created_on": "2026-12-11",
        "kind": "isaacsim-pure-vision-lowtrack-routeA",
        "slow_hz": 15.0,
        "pregrasp_offset_z_m": 0.006,
        "gripper_open_q": 0.0,
        "decoupled_wrist_safety": True,
        "image_shape": [96, 128, 3],
        "robot_dim": 16,
        "action_dim": 8,
        "action_semantics": ["target_x", "target_y", "target_z", "cos2yaw", "sin2yaw", "zero_pad", "reserved_zero", "gripper_q"],
        "episodes": manifest_eps,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(f"TRACKING_DEMOS_DONE dir={out_dir} eps={len(manifest_eps)} elapsed={time.perf_counter()-t_all:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--num-episodes", type=int, default=24)
    parser.add_argument("--num-val", type=int, default=4)
    parser.add_argument("--episode-seconds", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=20261211)
    parser.add_argument("--output-dir", type=Path, default=Path("data/sim/tracking_demos_20261211"))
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
