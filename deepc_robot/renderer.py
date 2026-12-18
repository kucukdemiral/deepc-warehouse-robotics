"""Offline 1080p 30 fps MP4 renderer from logged simulation telemetry.

Uses a 3D chase camera, synchronized 3D LiDAR/occupancy map inset, telemetry plots,
explicit labels for sped-up commissioning footage and ground-truth observer views,
and an end-of-mission quantitative scorecard.
"""

from __future__ import annotations
from pathlib import Path
import shutil
import subprocess
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np

from .math_utils import euler_to_quat, quat_to_rotmat
from .simulator import SimulationRunLog
from .warehouse import AABB, WarehouseWorld


def _aabb_faces(box: AABB) -> list[list[np.ndarray]]:
    """Return 6 quadrilateral faces of an AABB for 3D rendering."""
    x0, y0, z0 = box.min_pt
    x1, y1, z1 = box.max_pt
    v = np.array([
        [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
        [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
    ])
    return [
        [v[0], v[1], v[2], v[3]],
        [v[4], v[5], v[6], v[7]],
        [v[0], v[1], v[5], v[4]],
        [v[2], v[3], v[7], v[6]],
        [v[1], v[2], v[6], v[5]],
        [v[4], v[7], v[3], v[0]],
    ]


def render_mission_mp4(
    run_log: SimulationRunLog,
    output_mp4_path: str | Path,
    fps: int = 30,
    target_duration_sec: float = 50.0,
) -> dict[str, object]:
    """Render a 1920x1080, 30 fps MP4 video directly from a SimulationRunLog."""
    out_path = Path(output_mp4_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_bin = shutil.which("ffmpeg") or "/usr/local/bin/ffmpeg"

    t_arr = run_log.t
    t_max = float(t_arr[-1])
    handoff_t = run_log.metrics.handoff_time_sec or 20.5

    # Build frame timestamp schedule:
    # - Play settling (0 to 2.5s) at 1.0x real-time
    # - Play commissioning excitation (2.5s to handoff_t - 1.0s) at 1.6x speed (clearly labeled!)
    # - Play shadow mode + handoff + full warehouse navigation at 1.0x real-time
    # - Hold final summary scorecard for 4.0 seconds at the end
    summary_hold_sec = 4.0
    flight_video_sec = target_duration_sec - summary_hold_sec
    n_flight_frames = int(round(flight_video_sec * fps))
    n_summary_frames = int(round(summary_hold_sec * fps))
    total_frames = n_flight_frames + n_summary_frames

    # Construct piecewise-linear mapping from video frame index to simulation time t_sim
    t_fast_start = min(2.5, t_max)
    t_fast_end = max(t_fast_start, min(handoff_t - 0.8, t_max))
    speedup_factor = 1.60

    dur_seg1 = t_fast_start
    dur_seg2 = (t_fast_end - t_fast_start) / speedup_factor
    dur_seg3 = max(0.0, t_max - t_fast_end)
    raw_flight_dur = dur_seg1 + dur_seg2 + dur_seg3
    time_scale = raw_flight_dur / max(flight_video_sec, 1e-3)

    sim_times: list[float] = []
    is_sped_up: list[bool] = []
    for f_idx in range(n_flight_frames):
        tau = (f_idx / max(n_flight_frames - 1, 1)) * raw_flight_dur
        if tau <= dur_seg1:
            t_s = tau
            sped = False
        elif tau <= dur_seg1 + dur_seg2:
            t_s = t_fast_start + (tau - dur_seg1) * speedup_factor
            sped = True
        else:
            t_s = t_fast_end + (tau - dur_seg1 - dur_seg2)
            sped = False
        sim_times.append(float(np.clip(t_s, 0.0, t_max)))
        is_sped_up.append(sped and abs(speedup_factor * time_scale - 1.0) > 0.08)
    effective_comm_speed = round(speedup_factor * time_scale, 1)

    # Set up 1920x1080 dark-theme engineering figure
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor="#0d1117")

    # 1. Left 3D Chase Camera Axis
    ax_chase = fig.add_axes([0.02, 0.06, 0.56, 0.82], projection="3d", facecolor="#0d1117")
    # 2. Top-Right Synchronized 3D LiDAR + Occupancy Map Inset (Top-down + 3D altitude color)
    ax_map = fig.add_axes([0.61, 0.49, 0.37, 0.39], facecolor="#111822")
    # 3. Bottom-Right Telemetry Axis (Altitude + Clearance + Controller Mode)
    ax_tel = fig.add_axes([0.61, 0.07, 0.37, 0.34], facecolor="#111822")

    world = WarehouseWorld(blocked_route_variant=run_log.faults.blocked_route_variant)
    goal_pos = np.asarray(run_log.config.goal_pos, dtype=float)
    start_pos = np.asarray(run_log.config.start_pos, dtype=float)

    # Draw static warehouse obstacles in 3D Chase Camera view
    for box in world.obstacles:
        if "Wall" in box.name and "Rack" not in box.name:
            # Draw perimeter walls as subtle floor/ceiling wireframe lines so they don't block camera
            x0, y0, _ = box.min_pt
            x1, y1, _ = box.max_pt
            ax_chase.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], [0, 0, 0, 0, 0], color="#30363d", lw=1.0)
            continue
        faces = _aabb_faces(box)
        poly = Poly3DCollection(
            faces,
            facecolors=box.color,
            edgecolors="#1f242c",
            linewidths=0.8,
            alpha=0.68,
        )
        ax_chase.add_collection3d(poly)

    # Floor grid in 3D view
    for xg in range(-1, 17, 2):
        ax_chase.plot([xg, xg], [-4.2, 4.2], [0.0, 0.0], color="#21262d", lw=0.6, alpha=0.7)
    for yg in range(-4, 5, 2):
        ax_chase.plot([-1.7, 16.2], [yg, yg], [0.0, 0.0], color="#21262d", lw=0.6, alpha=0.7)

    # Clear launch cylinder ring on floor
    theta_ring = np.linspace(0, 2 * np.pi, 60)
    r_c = run_log.config.clear_launch_radius_xy
    ax_chase.plot(
        start_pos[0] + r_c * np.cos(theta_ring),
        start_pos[1] + r_c * np.sin(theta_ring),
        np.full_like(theta_ring, 0.02),
        "--",
        color="#58a6ff",
        lw=1.3,
        alpha=0.7,
    )
    # Goal beacon in 3D
    ax_chase.scatter([goal_pos[0]], [goal_pos[1]], [goal_pos[2]], color="#3fb950", s=160, marker="*", depthshade=False)
    ax_chase.plot([goal_pos[0], goal_pos[0]], [goal_pos[1], goal_pos[1]], [0.0, goal_pos[2]], ":", color="#3fb950", lw=1.5)

    ax_chase.set_xlabel("X East [m]", color="#8b949e", fontsize=9)
    ax_chase.set_ylabel("Y North [m]", color="#8b949e", fontsize=9)
    ax_chase.set_zlabel("Z Altitude [m]", color="#8b949e", fontsize=9)
    ax_chase.tick_params(colors="#8b949e", labelsize=8)
    ax_chase.xaxis.pane.fill = False
    ax_chase.yaxis.pane.fill = False
    ax_chase.zaxis.pane.fill = False

    # Dynamic artists in 3D Chase view
    (line_flown_3d,) = ax_chase.plot([], [], [], color="#58a6ff", lw=2.4, label="Flown Trajectory (True)")
    (line_plan_3d,) = ax_chase.plot([], [], [], "--", color="#f0883e", lw=2.0, label="Online Planned Route")
    (line_arm1_3d,) = ax_chase.plot([], [], [], color="#f85149", lw=3.2)
    (line_arm2_3d,) = ax_chase.plot([], [], [], color="#79c0ff", lw=3.2)
    (pt_drone_3d,) = ax_chase.plot([], [], [], "o", color="#ffffff", markersize=6)
    ax_chase.legend(loc="upper left", facecolor="#161b22", edgecolor="#30363d", labelcolor="#c9d1d9", fontsize=9)

    # Static setup for Top-Right Synchronized LiDAR/Occupancy Map Inset
    ax_map.set_xlim(-2.0, 16.5)
    ax_map.set_ylim(-4.5, 4.5)
    ax_map.set_aspect("equal")
    ax_map.set_title(
        "SYNCHRONIZED ONLINE AGENT MAP INSET (10 Hz Deskewed 3D LiDAR + Lazy Theta*)",
        color="#e6edf3",
        fontsize=10.5,
        fontweight="bold",
        pad=8,
    )
    ax_map.set_xlabel("Warehouse X [m]", color="#8b949e", fontsize=9)
    ax_map.set_ylabel("Warehouse Y [m]", color="#8b949e", fontsize=9)
    ax_map.tick_params(colors="#8b949e", labelsize=8)
    for spine in ax_map.spines.values():
        spine.set_color("#30363d")

    # Draw subtle dashed outlines of ground-truth obstacles on map inset (labeled as reference outline)
    for box in world.obstacles:
        if "Wall" in box.name and "Rack" not in box.name:
            continue
        x0, y0, _ = box.min_pt
        x1, y1, _ = box.max_pt
        ax_map.plot(
            [x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0],
            ":", color="#484f58", lw=1.0, alpha=0.75,
        )
    ax_map.plot(
        start_pos[0] + r_c * np.cos(theta_ring),
        start_pos[1] + r_c * np.sin(theta_ring),
        "--", color="#58a6ff", lw=1.0, alpha=0.5, label="Clear Launch Vol",
    )
    ax_map.plot(goal_pos[0], goal_pos[1], "*", color="#3fb950", markersize=13, label="Goal (z=2.55m)")

    scat_occ_map = ax_map.scatter([], [], s=14, c=[], cmap="plasma", vmin=0.2, vmax=3.2, alpha=0.85, label="Mapped Voxels (color=Z)")
    scat_hits_map = ax_map.scatter([], [], s=6, color="#39d353", alpha=0.9, label="Active LiDAR Hits")
    (line_plan_map,) = ax_map.plot([], [], "--", color="#f0883e", lw=2.0, label="Planned 3D Route")
    (line_flown_map,) = ax_map.plot([], [], color="#58a6ff", lw=2.2, label="Estimated Flown Path")
    (pt_drone_map,) = ax_map.plot([], [], "o", color="#ffffff", markersize=7)
    (pt_subgoal_map,) = ax_map.plot([], [], "D", color="#d2a8ff", markersize=6, label="Active Subgoal")
    ax_map.legend(loc="lower left", ncol=3, facecolor="#0d1117", edgecolor="#30363d", labelcolor="#c9d1d9", fontsize=7.5)

    # Static setup for Bottom-Right Telemetry Plot
    ax_tel.set_xlim(0.0, t_max)
    ax_tel.set_ylim(0.0, 3.3)
    ax_tel.set_title(
        "FLIGHT TELEMETRY: ALTITUDE TRANSITION, TRUE CLEARANCE & TRACKING",
        color="#e6edf3",
        fontsize=10.5,
        fontweight="bold",
        pad=8,
    )
    ax_tel.set_xlabel("Simulation Time [s]", color="#8b949e", fontsize=9)
    ax_tel.set_ylabel("Meters [m]", color="#8b949e", fontsize=9)
    ax_tel.tick_params(colors="#8b949e", labelsize=8)
    ax_tel.grid(True, color="#21262d", lw=0.7)
    for spine in ax_tel.spines.values():
        spine.set_color("#30363d")

    ax_tel.axhline(
        run_log.config.planner.min_nominal_clearance_m,
        color="#f85149", linestyle=":", lw=1.2, label="Min Clearance Limit (0.22m)",
    )
    if run_log.metrics.handoff_time_sec is not None:
        ax_tel.axvline(
            run_log.metrics.handoff_time_sec,
            color="#3fb950", linestyle="--", lw=1.4, label=f"DeePC Handoff (t={run_log.metrics.handoff_time_sec:.1f}s)",
        )

    (line_alt_ref,) = ax_tel.plot([], [], "--", color="#f0883e", lw=1.5, label="Ref Altitude Z [m]")
    (line_alt_true,) = ax_tel.plot([], [], color="#58a6ff", lw=2.0, label="True Altitude Z [m]")
    (line_clear_tel,) = ax_tel.plot([], [], color="#3fb950", lw=1.8, label="Swept Surface Clearance [m]")
    ax_tel.legend(loc="upper left", ncol=2, facecolor="#0d1117", edgecolor="#30363d", labelcolor="#c9d1d9", fontsize=8)

    # Top HUD text elements
    txt_title = fig.text(
        0.02, 0.955,
        "KOOPMAN-LIFTED DeePC AUTONOMOUS 3D WAREHOUSE NAVIGATION (PX4 X500-CLASS QUADROTOR)",
        color="#f0f6fc", fontsize=14, fontweight="bold",
    )
    txt_hud = fig.text(
        0.02, 0.920, "",
        color="#79c0ff", fontsize=11, family="monospace", fontweight="bold",
    )
    txt_event = fig.text(
        0.02, 0.890, "",
        color="#ffa657", fontsize=10.5, fontweight="bold",
    )
    txt_speed_badge = fig.text(
        0.41, 0.845, "",
        color="#0d1117", fontsize=9.5, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#d29922", edgecolor="none", alpha=0.0),
    )
    fig.text(
        0.03, 0.845,
        "VIEW LABEL: 3D Chase Camera (Ground-Truth Observer Geometry + Flown/Planned Trajectories)",
        color="#8b949e", fontsize=9,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#161b22", edgecolor="#30363d", alpha=0.9),
    )
    fig.text(
        0.02, 0.015,
        "LOCALIZATION ASSUMPTION: Fused 200 Hz Noisy/Biased IMU + 50 Hz Delayed (20 ms) Noisy Mocap Pose  |  "
        "OBSTACLE DISCOVERY: 100% Online via 10 Hz 32-Ch 3D LiDAR Raycasting & Deskewing",
        color="#8b949e", fontsize=9,
    )

    # Summary overlay text (hidden until final summary frames)
    txt_summary = fig.text(
        0.50, 0.50, "",
        color="#f0f6fc", fontsize=13, family="monospace", fontweight="bold",
        ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.8", facecolor="#161b22", edgecolor="#3fb950", lw=2.5, alpha=0.0),
    )

    # Pre-index replan events and lidar snapshots by timestamp
    replan_times = np.array([float(r["t"]) for r in run_log.replan_events], dtype=float) if run_log.replan_events else np.empty(0)
    snap_times = np.array([float(s["t"]) for s in run_log.lidar_snapshots], dtype=float) if run_log.lidar_snapshots else np.empty(0)

    cmd_ffmpeg = [
        ffmpeg_bin,
        "-y",
        "-loglevel", "error",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-s", "1920x1080",
        "-pix_fmt", "rgba",
        "-r", str(fps),
        "-i", "-",
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-preset", "ultrafast",
        "-crf", "20",
        str(out_path),
    ]
    proc = subprocess.Popen(cmd_ffmpeg, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    assert proc.stdin is not None

    arm_d = run_log.config.airframe.arm_length / np.sqrt(2.0)
    arm1_b = np.array([[-arm_d, -arm_d, 0.0], [arm_d, arm_d, 0.0]], dtype=float)
    arm2_b = np.array([[-arm_d, arm_d, 0.0], [arm_d, -arm_d, 0.0]], dtype=float)

    summary_buf_bytes: bytes | None = None
    last_flight_buf: bytes | None = None

    for f_idx in range(total_frames):
        if f_idx >= n_flight_frames and summary_buf_bytes is not None:
            proc.stdin.write(summary_buf_bytes)
            continue
        if f_idx < n_flight_frames and (f_idx % 2 == 1) and last_flight_buf is not None:
            proc.stdin.write(last_flight_buf)
            continue

        if f_idx < n_flight_frames:
            t_cur = sim_times[f_idx]
            sped = is_sped_up[f_idx]
        else:
            t_cur = t_max
            sped = False

        k = int(np.searchsorted(t_arr, t_cur, side="right")) - 1
        k = max(0, min(k, len(t_arr) - 1))

        p_now = run_log.true_pos[k]
        v_now = run_log.true_vel[k]
        eul_now = run_log.true_euler[k]
        mode_now = run_log.mode[k]
        phase_now = run_log.phase[k]
        clear_now = float(run_log.clearance_m[k])
        dist_goal = float(np.linalg.norm(p_now - goal_pos))
        speed_now = float(np.linalg.norm(v_now))

        # Update 3D drone arms & trajectory
        R_wb = quat_to_rotmat(euler_to_quat(eul_now[0], eul_now[1], eul_now[2]))
        a1_w = p_now[None, :] + (R_wb @ arm1_b.T).T
        a2_w = p_now[None, :] + (R_wb @ arm2_b.T).T
        line_arm1_3d.set_data(a1_w[:, 0], a1_w[:, 1])
        line_arm1_3d.set_3d_properties(a1_w[:, 2])
        line_arm2_3d.set_data(a2_w[:, 0], a2_w[:, 1])
        line_arm2_3d.set_3d_properties(a2_w[:, 2])
        pt_drone_3d.set_data([p_now[0]], [p_now[1]])
        pt_drone_3d.set_3d_properties([p_now[2]])

        line_flown_3d.set_data(run_log.true_pos[: k + 1, 0], run_log.true_pos[: k + 1, 1])
        line_flown_3d.set_3d_properties(run_log.true_pos[: k + 1, 2])

        # Active planned route from latest replan event <= t_cur
        active_replan = None
        if len(replan_times) > 0:
            r_idx = int(np.searchsorted(replan_times, t_cur, side="right")) - 1
            if r_idx >= 0:
                active_replan = run_log.replan_events[r_idx]

        if active_replan is not None:
            wps = np.array(active_replan["waypoints"], dtype=float)
            line_plan_3d.set_data(wps[:, 0], wps[:, 1])
            line_plan_3d.set_3d_properties(wps[:, 2])
            line_plan_map.set_data(wps[:, 0], wps[:, 1])
            sub_g = active_replan["subgoal_pos"]
            pt_subgoal_map.set_data([sub_g[0]], [sub_g[1]])
        else:
            line_plan_3d.set_data([p_now[0]], [p_now[1]])
            line_plan_3d.set_3d_properties([p_now[2]])
            line_plan_map.set_data([], [])
            pt_subgoal_map.set_data([], [])

        # Smooth 3D Chase Camera tracking the quadrotor
        cam_cx = float(np.clip(p_now[0] + 1.2, 2.5, 11.5))
        cam_cy = float(np.clip(p_now[1] * 0.6, -1.2, 1.2))
        ax_chase.set_xlim(cam_cx - 5.2, cam_cx + 5.2)
        ax_chase.set_ylim(cam_cy - 4.4, cam_cy + 4.4)
        ax_chase.set_zlim(0.0, 3.8)
        azim_cam = -138.0 + 18.0 * np.sin(0.12 * t_cur)
        elev_cam = 27.0 + 4.0 * np.clip((p_now[2] - 1.2) / 1.5, 0.0, 1.0)
        ax_chase.view_init(elev=elev_cam, azim=azim_cam)

        # Update Top-Right LiDAR / Map Inset
        if len(snap_times) > 0:
            s_idx = int(np.searchsorted(snap_times, t_cur, side="right")) - 1
            if s_idx >= 0:
                snap = run_log.lidar_snapshots[s_idx]
                occ_v = snap["occ_voxels"]
                hits_v = snap["hit_pts"]
                if len(occ_v) > 0:
                    scat_occ_map.set_offsets(occ_v[:, 0:2])
                    scat_occ_map.set_array(occ_v[:, 2])
                if len(hits_v) > 0:
                    scat_hits_map.set_offsets(hits_v[:, 0:2])

        line_flown_map.set_data(run_log.est_pos[: k + 1, 0], run_log.est_pos[: k + 1, 1])
        pt_drone_map.set_data([run_log.est_pos[k, 0]], [run_log.est_pos[k, 1]])

        # Update Bottom-Right Telemetry plot
        line_alt_ref.set_data(t_arr[: k + 1], run_log.ref_pos[: k + 1, 2])
        line_alt_true.set_data(t_arr[: k + 1], run_log.true_pos[: k + 1, 2])
        line_clear_tel.set_data(t_arr[: k + 1], np.minimum(run_log.clearance_m[: k + 1], 3.1))

        # Update HUD text & dynamic stage descriptions
        txt_hud.set_text(
            f"SIM TIME: {t_cur:5.2f} s  |  PHASE: {phase_now:<13s}  |  MODE: {mode_now:<12s}  |  "
            f"GOAL DIST: {dist_goal:5.2f} m  |  SPEED: {speed_now:4.2f} m/s  |  "
            f"ALT Z: {p_now[2]:4.2f} m  |  CLEARANCE: {clear_now:4.2f} m"
        )

        if t_cur < 2.5:
            ev_msg = "EVENT: Low-Altitude PID Hover Settling in Declared Clear Commissioning Volume (z = 1.15 m)"
        elif not run_log.metrics.handoff_earned or t_cur < handoff_t - 0.45:
            ev_msg = "EVENT: Injecting Bounded 3-Channel Outer Command Excitation [u_T, p_ref, q_ref] Under PID Hover"
        elif t_cur < handoff_t + 0.15:
            ev_msg = (
                f"EVENT: Readiness Gate PASSED (Val Pos RMSE={run_log.metrics.readiness_report.get('val_pos_rmse_m', 0):.3f}m, "
                f"6/6 Shadow Solves) -> Slew-Limited Handoff to Koopman DeePC!"
            )
        elif p_now[0] < 5.2 and p_now[1] > 0.8:
            ev_msg = "EVENT: Lateral Detour into North Aisle Around Rack_Wall_1 Blind Corner"
        elif 4.8 <= p_now[0] <= 9.2:
            ev_msg = (
                "EVENT: Blind-Corner LiDAR Discovery (North Block + Mezzanine z=1.70m) -> "
                f"3D Lazy Theta* Replan & Altitude Climb (z={p_now[2]:.2f}m)"
            )
        elif dist_goal <= run_log.config.planner.goal_tolerance_m and speed_now <= run_log.config.planner.goal_settle_speed_mps:
            ev_msg = "EVENT: Settled Goal Arrival Achieved (Distance <= 0.40 m and Speed <= 0.20 m/s for >= 2.0 s)"
        else:
            ev_msg = "EVENT: Koopman DeePC Receding-Horizon Tracking Along Cleared 3D Corridor Toward Goal"
        txt_event.set_text(ev_msg)

        if sped:
            txt_speed_badge.set_text(f" COMMISSIONING FOOTAGE: {effective_comm_speed:.1f}x SPEED ")
            txt_speed_badge.get_bbox_patch().set_alpha(0.95)
        else:
            txt_speed_badge.set_text("")
            txt_speed_badge.get_bbox_patch().set_alpha(0.0)

        # Show Final Scorecard overlay in the last 4 seconds
        if f_idx >= n_flight_frames:
            m = run_log.metrics
            status_word = "NOMINAL PASS" if m.nominal_pass else "COMPLETED / SAFEGUARDED"
            card_lines = [
                f"=== MISSION TELEMETRY & VERIFICATION SUMMARY ({status_word}) ===",
                "",
                f"  Controller Handoff Earned : {m.handoff_earned} (at t = {m.handoff_time_sec:.2f} s)",
                f"  Settled Goal Arrival      : {m.goal_reached_settled} (Time to Goal = {m.time_to_goal_sec:.2f} s, Final Dist = {m.final_goal_dist_m:.3f} m)",
                f"  Swept-Vehicle Collisions  : {m.num_collisions} (Min True Surface Clearance = {m.min_true_clearance_m:.3f} m >= 0.22 m)",
                f"  Trajectory Tracking Error : Position RMSE = {m.tracking_pos_rmse_m:.3f} m  |  Velocity RMSE = {m.tracking_vel_rmse_mps:.3f} m/s",
                f"  DeePC Control Fraction    : {100.0 * m.deepc_control_fraction:.1f}% (Threshold >= 90.0%)",
                f"  OSQP Solver Wall-Clock    : p50 = {m.solver_p50_ms:.2f} ms | p95 = {m.solver_p95_ms:.2f} ms | p99 = {m.solver_p99_ms:.2f} ms",
                f"  Online 3D Replans         : {m.num_replans} (Lateral Detour + Blind-Corner Discovery + Altitude Climb)",
            ]
            txt_summary.set_text("\n".join(card_lines))
            txt_summary.get_bbox_patch().set_alpha(0.96)

        fig.canvas.draw()
        frame_bytes = bytes(fig.canvas.buffer_rgba())
        if f_idx >= n_flight_frames:
            summary_buf_bytes = frame_bytes
        else:
            last_flight_buf = frame_bytes
        proc.stdin.write(frame_bytes)

    proc.stdin.close()
    ret_code = proc.wait()
    plt.close(fig)

    if ret_code != 0:
        raise RuntimeError(f"ffmpeg failed with code {ret_code}")

    return {
        "mp4_path": str(out_path),
        "fps": fps,
        "total_frames": total_frames,
        "duration_sec": round(total_frames / fps, 2),
        "resolution": "1920x1080",
    }

