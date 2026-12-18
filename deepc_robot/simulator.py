"""Multi-rate simulation harness enforcing the strict simulator boundary between
ground-truth 6-DOF physics/obstacles and the online estimator/planner/DeePC stack.
"""

from __future__ import annotations
from dataclasses import dataclass, field
import copy
import json
from pathlib import Path
import numpy as np

from .config import SimulationScenarioConfig
from .controllers import (
    InnerBodyRateController,
    OuterCommand,
    OuterPIDController,
    apply_outer_command_limits,
)
from .deepc import (
    CommissioningExcitationGenerator,
    KoopmanDeePCController,
    ReadinessReport,
    TransitionSample,
)
from .estimator import EstimatedState, SensorSimulator, StateEstimator
from .lidar import DeskewedLidarScan, LidarSimulator, deskew_lidar_scan
from .mapping_planning import OnlineNavigator, VOXEL_FREE, VOXEL_OCCUPIED
from .plant import QuadrotorPlant
from .warehouse import WarehouseWorld


@dataclass
class FaultInjectionConfig:
    """Optional fault / perturbation injections for benchmark verification."""
    controller_type: str = "koopman_deepc"  # "koopman_deepc", "linear_deepc", or "pid_only"
    cold_start_hover_only: bool = False     # 3-second steady-hover cold-start refusal test
    blocked_route_variant: bool = False     # Unexpected upper barrier blocking primary pass-through
    extra_payload_mass_kg: float = 0.0      # Held-out payload perturbation (+0.28 kg)
    wind_scale: float = 1.0                 # Held-out wind/gust multiplier
    lidar_outage_start_sec: float | None = None   # Start time of LiDAR outage [s]
    lidar_outage_duration_sec: float = 10.0
    deadline_miss_times_sec: tuple[float, ...] = ()  # Timestamps to inject solver deadline misses


@dataclass
class MissionMetrics:
    """Comprehensive mission evaluation metrics."""
    scenario_name: str
    controller_type: str
    seed: int
    handoff_earned: bool
    handoff_time_sec: float | None
    handoff_refusal_reasons: list[str]
    collision_free: bool
    num_collisions: int
    min_true_clearance_m: float
    nearest_obstacle_name: str
    goal_reached_settled: bool
    safe_stop_achieved: bool
    time_to_goal_sec: float | None
    final_goal_dist_m: float
    final_speed_mps: float
    tracking_pos_rmse_m: float
    tracking_vel_rmse_mps: float
    deepc_control_fraction: float
    solver_p50_ms: float
    solver_p95_ms: float
    solver_p99_ms: float
    solver_deadline_misses: int
    num_replans: int
    fallback_count: int
    fallback_reasons: list[str]
    nominal_pass: bool
    readiness_report: dict[str, object]

    def to_dict(self) -> dict[str, object]:
        return {
            "scenario_name": self.scenario_name,
            "controller_type": self.controller_type,
            "seed": self.seed,
            "handoff_earned": self.handoff_earned,
            "handoff_time_sec": self.handoff_time_sec,
            "handoff_refusal_reasons": self.handoff_refusal_reasons,
            "collision_free": self.collision_free,
            "num_collisions": self.num_collisions,
            "min_true_clearance_m": float(self.min_true_clearance_m),
            "nearest_obstacle_name": self.nearest_obstacle_name,
            "goal_reached_settled": self.goal_reached_settled,
            "safe_stop_achieved": self.safe_stop_achieved,
            "time_to_goal_sec": self.time_to_goal_sec,
            "final_goal_dist_m": float(self.final_goal_dist_m),
            "final_speed_mps": float(self.final_speed_mps),
            "tracking_pos_rmse_m": float(self.tracking_pos_rmse_m),
            "tracking_vel_rmse_mps": float(self.tracking_vel_rmse_mps),
            "deepc_control_fraction": float(self.deepc_control_fraction),
            "solver_p50_ms": float(self.solver_p50_ms),
            "solver_p95_ms": float(self.solver_p95_ms),
            "solver_p99_ms": float(self.solver_p99_ms),
            "solver_deadline_misses": int(self.solver_deadline_misses),
            "num_replans": int(self.num_replans),
            "fallback_count": int(self.fallback_count),
            "fallback_reasons": self.fallback_reasons,
            "nominal_pass": bool(self.nominal_pass),
            "readiness_report": self.readiness_report,
        }


@dataclass
class SimulationRunLog:
    """Complete logged telemetry and results from a simulation run."""
    config: SimulationScenarioConfig
    faults: FaultInjectionConfig
    metrics: MissionMetrics
    # Outer-loop 25 Hz time series arrays
    t: np.ndarray
    true_pos: np.ndarray          # (T, 3)
    true_vel: np.ndarray          # (T, 3)
    true_euler: np.ndarray        # (T, 3)
    est_pos: np.ndarray           # (T, 3)
    est_vel: np.ndarray           # (T, 3)
    est_euler: np.ndarray         # (T, 3)
    ref_pos: np.ndarray           # (T, 3)
    ref_vel: np.ndarray           # (T, 3)
    cmd_applied: np.ndarray       # (T, 3) [u_thrust, p_ref, q_ref]
    clearance_m: np.ndarray       # (T,)
    mode: list[str]               # len T
    phase: list[str]              # len T
    fallback_reasons: list[str]   # len T
    solve_time_ms: np.ndarray     # (T,)
    replan_events: list[dict[str, object]] = field(default_factory=list)
    lidar_snapshots: list[dict[str, object]] = field(default_factory=list)
    tube_r10_m: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=float))
    tube_rterm_m: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=float))
    leverage_z: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=float))
    speed_scale_kappa: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=float))

    def save_telemetry(self, out_dir: str | Path, prefix: str = "demo") -> dict[str, str]:
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        npz_file = out_path / f"{prefix}_telemetry.npz"
        json_file = out_path / f"{prefix}_summary.json"

        np.savez_compressed(
            npz_file,
            t=self.t,
            true_pos=self.true_pos,
            true_vel=self.true_vel,
            true_euler=self.true_euler,
            est_pos=self.est_pos,
            est_vel=self.est_vel,
            est_euler=self.est_euler,
            ref_pos=self.ref_pos,
            ref_vel=self.ref_vel,
            cmd_applied=self.cmd_applied,
            clearance_m=self.clearance_m,
            mode=np.array(self.mode, dtype="U32"),
            phase=np.array(self.phase, dtype="U32"),
            fallback_reasons=np.array(self.fallback_reasons, dtype="U64"),
            solve_time_ms=self.solve_time_ms,
        )

        payload = {
            "seed": self.config.seed,
            "localization_assumption": (
                "Fused 200 Hz noisy/biased strapdown IMU and 50 Hz delayed (20 ms) noisy "
                "motion-capture pose updates; obstacle discovery strictly via online 10 Hz 3D LiDAR."
            ),
            "metrics": self.metrics.to_dict(),
            "replan_events": self.replan_events,
        }
        json_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return {"npz": str(npz_file), "json": str(json_file)}


def run_warehouse_mission(
    base_cfg: SimulationScenarioConfig,
    faults: FaultInjectionConfig | None = None,
    scenario_name: str = "nominal_warehouse",
    precollected_samples: list[TransitionSample] | None = None,
    record_lidar_snapshots: bool = False,
) -> SimulationRunLog:
    """Execute a complete multi-rate simulation run (400 Hz physics, 200 Hz inner loop,
    25 Hz outer loop, 10 Hz 3D LiDAR) with strict simulator boundary isolation.
    """
    from .math_utils import quat_to_euler

    if faults is None:
        faults = FaultInjectionConfig()

    cfg = copy.deepcopy(base_cfg)
    cfg.airframe.extra_payload_mass = float(faults.extra_payload_mass_kg)
    if faults.wind_scale != 1.0:
        cfg.wind.steady_wind = tuple(float(x * faults.wind_scale) for x in cfg.wind.steady_wind)
        cfg.wind.gust_amplitude = tuple(float(x * faults.wind_scale) for x in cfg.wind.gust_amplitude)

    cfg.deepc.use_nonlinear_lift = faults.controller_type != "linear_deepc"

    rng_sim = np.random.default_rng(cfg.seed)
    rng_lidar = np.random.default_rng(cfg.seed + 500)

    # --- SIMULATOR BOUNDARY OBJECTS (Private to Simulator) ---
    world = WarehouseWorld(blocked_route_variant=faults.blocked_route_variant)
    plant = QuadrotorPlant(cfg.airframe, cfg.wind)
    sensor_sim = SensorSimulator(cfg.estimator, rng_sim)
    lidar_sim = LidarSimulator(cfg.lidar, rng_lidar)

    start_pos = np.asarray(cfg.start_pos, dtype=float)
    goal_pos = np.asarray(cfg.goal_pos, dtype=float)

    true_state = plant.reset(start_pos, cfg.start_yaw)
    sensor_sim.reset(true_state)
    lidar_sim.reset(0.0, true_state.pos, true_state.quat)

    # --- ONLINE AGENT OBJECTS (Receive only Estimates, Commands, LiDAR packets, Goal) ---
    estimator = StateEstimator(cfg.estimator, cfg.airframe.gravity)
    est = estimator.reset(start_pos, cfg.start_yaw)
    inner_ctrl = InnerBodyRateController(cfg.airframe, yaw_ref=cfg.start_yaw)
    pid_ctrl = OuterPIDController(cfg.airframe, cfg.limits)
    deepc_ctrl = KoopmanDeePCController(
        cfg.airframe, cfg.limits, cfg.deepc, dt_outer=cfg.timing.dt_outer
    )
    exc_gen = CommissioningExcitationGenerator(
        start_pos, cfg.clear_launch_radius_xy, cfg.clear_launch_z_range, cfg.seed
    )
    navigator = OnlineNavigator(cfg.planner, goal_pos)
    navigator.reset(start_pos, cfg.clear_launch_radius_xy, cfg.clear_launch_z_range)

    # If precollected commissioning samples are provided (for paired comparisons on identical data)
    if precollected_samples is not None:
        for s in precollected_samples:
            deepc_ctrl.record_sample(s)

    dt_phys = cfg.timing.dt_physics   # 0.0025 s (400 Hz)
    dt_in = cfg.timing.dt_inner       # 0.0050 s (200 Hz)
    dt_out = cfg.timing.dt_outer      # 0.0400 s (25 Hz)
    inner_per_outer = int(round(dt_out / dt_in))      # 8
    phys_per_inner = int(round(dt_in / dt_phys))      # 2

    t_settle_end = cfg.deepc.settling_duration_sec
    if faults.cold_start_hover_only:
        t_comm_end = 3.0
        max_time = 3.2
    elif precollected_samples is not None:
        # Short 2.5s hover + shadow verification before immediate handoff
        t_comm_end = t_settle_end + 0.60
        max_time = cfg.max_mission_time_sec
    else:
        t_comm_end = t_settle_end + cfg.deepc.initial_excitation_sec
        max_time = cfg.max_mission_time_sec

    max_outer_steps = int(round(max_time / dt_out))
    prev_cmd = OuterCommand(cfg.airframe.hover_normalized_thrust, 0.0, 0.0)

    handoff_earned = False
    handoff_checked_final = False
    handoff_time_sec: float | None = None
    last_lidar_rx_t: float = 0.0
    persistent_braking_latch = False
    persistent_braking_reason = ""
    goal_settle_accum_sec = 0.0
    time_to_goal_sec: float | None = None

    min_true_clearance = float("inf")
    nearest_obs_name = "None"
    num_collisions = 0

    # Telemetry buffers
    t_log: list[float] = []
    true_pos_log: list[np.ndarray] = []
    true_vel_log: list[np.ndarray] = []
    true_euler_log: list[np.ndarray] = []
    est_pos_log: list[np.ndarray] = []
    est_vel_log: list[np.ndarray] = []
    est_euler_log: list[np.ndarray] = []
    ref_pos_log: list[np.ndarray] = []
    ref_vel_log: list[np.ndarray] = []
    cmd_log: list[np.ndarray] = []
    clearance_log: list[float] = []
    mode_log: list[str] = []
    phase_log: list[str] = []
    fb_reason_log: list[str] = []
    solve_ms_log: list[float] = []
    tube_r10_log: list[float] = []
    tube_rterm_log: list[float] = []
    leverage_z_log: list[float] = []
    speed_scale_log: list[float] = []
    nav_samples_buffer: list[TransitionSample] = []
    lidar_snapshots: list[dict[str, object]] = []

    nav_tracking_pos_sq_errs: list[float] = []
    nav_tracking_vel_sq_errs: list[float] = []
    nav_steps_total = 0
    nav_steps_deepc = 0
    fallback_count = 0
    fallback_reasons_unique: list[str] = []

    for k_out in range(max_outer_steps):
        t_now = plant.state.t
        p_est_start = est.pos.copy()
        v_est_start = est.vel.copy()
        yaw_est_start = float(est.euler[2])
        p_true_start = plant.state.pos.copy()

        # Check LiDAR outage fault injection window
        lidar_active = True
        if faults.lidar_outage_start_sec is not None:
            if faults.lidar_outage_start_sec <= t_now <= (
                faults.lidar_outage_start_sec + faults.lidar_outage_duration_sec
            ):
                lidar_active = False

        # --- OUTER-LOOP CONTROL & HANDOFF LOGIC (25 Hz) ---
        solve_ms = 0.0
        fb_reason = ""

        if not handoff_earned and not handoff_checked_final:
            # Commissioning phases
            if faults.cold_start_hover_only or t_now < t_settle_end:
                phase_str = "SETTLING"
                mode_str = "PID_SETTLE"
                p_ref = start_pos.copy()
                v_ref = np.zeros(3, dtype=float)
                a_ref = np.zeros(3, dtype=float)
                base_cmd = pid_ctrl.compute_command(est, p_ref, v_ref, a_ref, dt_out)
                cmd = apply_outer_command_limits(base_cmd, prev_cmd, est, cfg.limits)
            else:
                phase_str = "COMMISSIONING"
                mode_str = "PID_EXCITE"
                if precollected_samples is not None:
                    p_ref = start_pos.copy()
                    v_ref = np.zeros(3, dtype=float)
                    a_ref = np.zeros(3, dtype=float)
                    du = OuterCommand(0.0, 0.0, 0.0)
                else:
                    t_exc = t_now - t_settle_end
                    # In last 0.8s before handoff check, smoothly return reference to start_pos
                    if t_now >= t_comm_end - 0.85:
                        alpha_ret = float(np.clip((t_comm_end - t_now) / 0.85, 0.0, 1.0))
                        pr_e, vr_e, ar_e = exc_gen.reference_at(t_exc)
                        p_ref = (1.0 - alpha_ret) * start_pos + alpha_ret * pr_e
                        v_ref = alpha_ret * vr_e
                        a_ref = alpha_ret * ar_e
                    else:
                        p_ref, v_ref, a_ref = exc_gen.reference_at(t_exc)
                    du = exc_gen.command_perturbation(t_exc)

                base_cmd = pid_ctrl.compute_command(est, p_ref, v_ref, a_ref, dt_out)
                raw_cmd = OuterCommand(
                    base_cmd.u_thrust + du.u_thrust,
                    base_cmd.p_ref + du.p_ref,
                    base_cmd.q_ref + du.q_ref,
                )
                cmd = apply_outer_command_limits(raw_cmd, prev_cmd, est, cfg.limits)

                # Shadow-mode evaluation in the final 0.45 s before t_comm_end
                if t_now >= t_comm_end - 0.45 and not faults.cold_start_hover_only:
                    mode_str = "PID_SHADOW"
                    if not deepc_ctrl.is_fitted:
                        deepc_ctrl.fit_and_evaluate(est, cfg.estimator.freshness_timeout_sec)
                    if deepc_ctrl.is_fitted:
                        ref_p_sh = np.tile(p_ref, (cfg.deepc.N_horizon, 1))
                        ref_v_sh = np.tile(v_ref, (cfg.deepc.N_horizon, 1))
                        sh_sol = deepc_ctrl.solve_receding_horizon(
                            est, prev_cmd, ref_p_sh, ref_v_sh,
                            freshness_timeout_sec=cfg.estimator.freshness_timeout_sec,
                        )
                        solve_ms = sh_sol.solve_time_ms
                        if sh_sol.success:
                            deepc_ctrl.shadow_solves_passed += 1

            # Check readiness gate at end of commissioning window
            if t_now + dt_out >= t_comm_end - 1e-6:
                rep = deepc_ctrl.fit_and_evaluate(est, cfg.estimator.freshness_timeout_sec)
                if rep.passed:
                    handoff_earned = True
                    handoff_time_sec = float(t_now + dt_out)
                    pid_ctrl.reset()
                else:
                    # Check if we can extend commissioning budget within configured limit
                    max_comm_total = t_settle_end + cfg.deepc.max_commissioning_sec
                    if (
                        not faults.cold_start_hover_only
                        and precollected_samples is None
                        and (t_comm_end + cfg.deepc.extension_step_sec) <= max_comm_total + 1e-6
                    ):
                        t_comm_end += cfg.deepc.extension_step_sec
                        deepc_ctrl.is_fitted = False
                    else:
                        handoff_checked_final = True
        else:
            # Post-commissioning navigation phase
            phase_str = "NAVIGATION"

            # Check for LiDAR outage exceeding safety threshold (0.35 s without scan)
            if handoff_earned and (t_now - last_lidar_rx_t) > 0.35:
                if not persistent_braking_latch:
                    persistent_braking_latch = True
                    persistent_braking_reason = "LiDAR sensor outage (>0.35s without scan)"
                    navigator.update_braking_backup(t_now, est.pos, est.vel)

            if persistent_braking_latch:
                mode_str = "PID_FALLBACK"
                fb_reason = persistent_braking_reason
                fallback_count += 1
                if fb_reason not in fallback_reasons_unique:
                    fallback_reasons_unique.append(fb_reason)
                assert navigator.current_braking is not None
                p_ref, v_ref, a_ref = navigator.current_braking.sample(t_now + dt_out)
                raw_cmd = pid_ctrl.compute_command(est, p_ref, v_ref, a_ref, dt_out)
                cmd = apply_outer_command_limits(raw_cmd, prev_cmd, est, cfg.limits)
            else:
                if (
                    handoff_earned
                    and cfg.deepc.enable_uncertainty_tube
                    and cfg.deepc.enable_planner_tube_coupling
                    and deepc_ctrl.is_fitted
                ):
                    t_prof = deepc_ctrl.compute_uncertainty_tube()
                    navigator.set_uncertainty_coupling(
                        extra_inflation_m=t_prof.extra_inflation_m,
                        speed_scale_kappa=t_prof.speed_scale_kappa,
                        r_tube_terminal_m=t_prof.r_tube_terminal_m,
                        current_pos=est.pos,
                    )
                plan, _, _ = navigator.plan_or_replan(t_now, est.pos, est.vel)
                if not handoff_earned or faults.controller_type == "pid_only":
                    mode_str = "PID_NAV" if faults.controller_type == "pid_only" else "PID_HOLD"
                    p_ref, v_ref, _ = plan.sample(t_now + dt_out)
                    raw_cmd = pid_ctrl.compute_command(est, p_ref, v_ref, np.zeros(3), dt_out)
                    cmd = apply_outer_command_limits(raw_cmd, prev_cmd, est, cfg.limits)
                else:
                    # Active Koopman / Linear DeePC receding-horizon control
                    ref_p_h, ref_v_h, hw_h = plan.sample_horizon(t_now, cfg.deepc.N_horizon, dt_out)
                    p_ref = ref_p_h[0].copy()
                    v_ref = ref_v_h[0].copy()

                    inject_miss = any(abs(t_now - tm) < 0.5 * dt_out for tm in faults.deadline_miss_times_sec)
                    sol = deepc_ctrl.solve_receding_horizon(
                        est=est,
                        prev_cmd=prev_cmd,
                        ref_positions=ref_p_h,
                        ref_velocities=ref_v_h,
                        corridor_half_widths=hw_h,
                        inject_deadline_miss=inject_miss,
                        freshness_timeout_sec=cfg.estimator.freshness_timeout_sec,
                    )
                    solve_ms = sol.solve_time_ms
                    if sol.success:
                        mode_str = "DEEPC_ACTIVE"
                        cmd = sol.command
                    else:
                        mode_str = "PID_FALLBACK"
                        fb_reason = sol.fallback_reason
                        fallback_count += 1
                        if fb_reason and fb_reason not in fallback_reasons_unique:
                            fallback_reasons_unique.append(fb_reason)
                        # Follow committed braking segment on fallback
                        brk = navigator.update_braking_backup(t_now, est.pos, est.vel)
                        p_ref, v_ref, a_ref = brk.sample(t_now + dt_out)
                        raw_cmd = pid_ctrl.compute_command(est, p_ref, v_ref, a_ref, dt_out)
                        cmd = apply_outer_command_limits(raw_cmd, prev_cmd, est, cfg.limits)

            # Accumulate navigation tracking and DeePC control fraction statistics
            if time_to_goal_sec is None:
                nav_steps_total += 1
                if mode_str == "DEEPC_ACTIVE":
                    nav_steps_deepc += 1
                nav_tracking_pos_sq_errs.append(float(np.sum((plant.state.pos - p_ref) ** 2)))
                nav_tracking_vel_sq_errs.append(float(np.sum((plant.state.vel - v_ref) ** 2)))

        prev_cmd = cmd

        # --- INNER LOOP (200 Hz) & PHYSICS INTEGRATION (400 Hz) ---
        for _ in range(inner_per_outer):
            T_cmd_N, tau_cmd_Nm = inner_ctrl.step(cmd, est, dt_in)
            w_cmd = plant.wrench_to_motor_speeds_cmd(T_cmd_N, tau_cmd_Nm)
            for _ in range(phys_per_inner):
                true_state = plant.step(dt_phys, w_cmd)
                # Record true pose inside LiDAR simulator for beam raycasting
                delivered_scans = lidar_sim.step(
                    true_state.t, true_state.pos, true_state.quat, world, lidar_enabled=lidar_active
                )
                for raw_scan in delivered_scans:
                    last_lidar_rx_t = true_state.t
                    deskewed = deskew_lidar_scan(raw_scan, estimator, cfg.lidar)
                    navigator.grid.integrate_scan(deskewed, est.pos)
                    if record_lidar_snapshots and len( raw_scan.ranges_m) > 0:
                        # Downsample hit points for compact video rendering
                        pts_hit = deskewed.hit_points_world
                        if len(pts_hit) > 450:
                            idx_sub = np.linspace(0, len(pts_hit) - 1, 450, dtype=int)
                            pts_hit = pts_hit[idx_sub]
                        st_grid = navigator.grid.state_grid
                        occ_idx = np.argwhere(st_grid == VOXEL_OCCUPIED)
                        occ_pts = navigator.grid.grid_to_world(occ_idx) if len(occ_idx) > 0 else np.empty((0, 3))
                        lidar_snapshots.append({
                            "t": float(true_state.t),
                            "hit_pts": pts_hit.astype(np.float32),
                            "occ_voxels": occ_pts.astype(np.float32),
                            "free_count": int(np.sum(st_grid == VOXEL_FREE)),
                            "occ_count": int(len(occ_idx)),
                        })

            imu_pkt, mocap_pkts = sensor_sim.step_sensors(true_state, dt_in)
            est = estimator.update(imu_pkt, mocap_pkts, dt_in)

        # Record completed command-to-measurement sample at end of outer interval
        sample = TransitionSample(
            t_start=t_now,
            t_end=true_state.t,
            u_cmd=cmd.to_array(),
            pos_start=p_est_start,
            vel_start=v_est_start,
            yaw_start=yaw_est_start,
            pos_end=est.pos.copy(),
            vel_end=est.vel.copy(),
            tilt_end=est.euler[0:2].copy(),
            rates_end=est.omega[0:2].copy(),
        )
        if phase_str == "NAVIGATION":
            deepc_ctrl.recent_history.append(sample)
            nav_samples_buffer.append(sample)
            if (
                cfg.deepc.enable_online_adaptation
                and handoff_earned
                and mode_str == "DEEPC_ACTIVE"
                and len(nav_samples_buffer) >= cfg.deepc.T_ini + cfg.deepc.N_horizon
                and (len(nav_samples_buffer) % max(1, cfg.deepc.online_update_stride) == 0)
            ):
                win_len = cfg.deepc.T_ini + cfg.deepc.N_horizon
                deepc_ctrl.incorporate_online_window(
                    nav_samples_buffer[-win_len:],
                    rebuild_osqp=False,
                )
        elif faults.cold_start_hover_only or (t_now >= t_settle_end and precollected_samples is None):
            deepc_ctrl.record_sample(sample)

        # Independent swept-vehicle collision & true clearance check
        step_clearance, step_collided, step_obs_name = world.swept_vehicle_clearance(
            p_true_start,
            true_state.pos,
            body_radius=cfg.airframe.body_radius,
            body_half_height=cfg.airframe.body_half_height,
        )
        if step_clearance < min_true_clearance:
            min_true_clearance = step_clearance
            nearest_obs_name = step_obs_name
        if step_collided:
            num_collisions += 1

        # Log outer-tick telemetry
        t_log.append(float(true_state.t))
        true_pos_log.append(true_state.pos.copy())
        true_vel_log.append(true_state.vel.copy())
        true_euler_log.append(quat_to_euler(true_state.quat))
        est_pos_log.append(est.pos.copy())
        est_vel_log.append(est.vel.copy())
        est_euler_log.append(est.euler.copy())
        ref_pos_log.append(p_ref.copy())
        ref_vel_log.append(v_ref.copy())
        cmd_log.append(cmd.to_array())
        clearance_log.append(float(step_clearance))
        mode_log.append(mode_str)
        phase_log.append(phase_str)
        fb_reason_log.append(fb_reason)
        solve_ms_log.append(float(solve_ms))
        if deepc_ctrl.last_tube_profile is not None:
            tube_r10_log.append(float(deepc_ctrl.last_tube_profile.r_tube_10step_m))
            tube_rterm_log.append(float(deepc_ctrl.last_tube_profile.r_tube_terminal_m))
            leverage_z_log.append(float(deepc_ctrl.last_tube_profile.leverage_z))
            speed_scale_log.append(float(deepc_ctrl.last_tube_profile.speed_scale_kappa))
        else:
            tube_r10_log.append(0.18)
            tube_rterm_log.append(0.25)
            leverage_z_log.append(0.20)
            speed_scale_log.append(1.0)

        # Check settled goal arrival (within 0.4 m and below 0.2 m/s for 2.0 seconds)
        dist_to_goal = float(np.linalg.norm(true_state.pos - goal_pos))
        speed_now = float(np.linalg.norm(true_state.vel))
        if (
            phase_str == "NAVIGATION"
            and dist_to_goal <= cfg.planner.goal_tolerance_m
            and speed_now <= cfg.planner.goal_settle_speed_mps
        ):
            goal_settle_accum_sec += dt_out
            if goal_settle_accum_sec >= cfg.planner.goal_settle_duration_sec and time_to_goal_sec is None:
                time_to_goal_sec = float(true_state.t)
                # Continue 0.8 s after settled arrival for clean video ending, then stop
        else:
            goal_settle_accum_sec = 0.0

        if time_to_goal_sec is not None and (true_state.t - time_to_goal_sec) >= 0.80:
            break

        # If persistent braking latch (e.g. LiDAR outage) has stopped and held for 2.5 s, end run cleanly
        if persistent_braking_latch and speed_now < 0.08 and (
            faults.lidar_outage_start_sec is not None
            and true_state.t >= faults.lidar_outage_start_sec + 3.0
        ):
            break

    # Compute summary metrics
    final_goal_dist = float(np.linalg.norm(true_pos_log[-1] - goal_pos))
    final_speed = float(np.linalg.norm(true_vel_log[-1]))
    goal_reached_settled = time_to_goal_sec is not None
    safe_stop_achieved = bool(num_collisions == 0 and final_speed <= cfg.planner.goal_settle_speed_mps)

    pos_rmse = float(np.sqrt(np.mean(nav_tracking_pos_sq_errs))) if nav_tracking_pos_sq_errs else 0.0
    vel_rmse = float(np.sqrt(np.mean(nav_tracking_vel_sq_errs))) if nav_tracking_vel_sq_errs else 0.0
    deepc_frac = float(nav_steps_deepc / max(nav_steps_total, 1)) if handoff_earned else 0.0

    solves = deepc_ctrl.solve_times_ms
    p50_ms = float(np.percentile(solves, 50)) if solves else 0.0
    p95_ms = float(np.percentile(solves, 95)) if solves else 0.0
    p99_ms = float(np.percentile(solves, 99)) if solves else 0.0

    nominal_pass = bool(
        num_collisions == 0
        and min_true_clearance >= cfg.planner.min_nominal_clearance_m
        and goal_reached_settled
        and deepc_frac >= 0.90
    )

    metrics = MissionMetrics(
        scenario_name=scenario_name,
        controller_type=faults.controller_type,
        seed=cfg.seed,
        handoff_earned=handoff_earned,
        handoff_time_sec=handoff_time_sec,
        handoff_refusal_reasons=list(deepc_ctrl.readiness.reasons),
        collision_free=(num_collisions == 0),
        num_collisions=num_collisions,
        min_true_clearance_m=min_true_clearance,
        nearest_obstacle_name=nearest_obs_name,
        goal_reached_settled=goal_reached_settled,
        safe_stop_achieved=safe_stop_achieved,
        time_to_goal_sec=time_to_goal_sec,
        final_goal_dist_m=final_goal_dist,
        final_speed_mps=final_speed,
        tracking_pos_rmse_m=pos_rmse,
        tracking_vel_rmse_mps=vel_rmse,
        deepc_control_fraction=deepc_frac,
        solver_p50_ms=p50_ms,
        solver_p95_ms=p95_ms,
        solver_p99_ms=p99_ms,
        solver_deadline_misses=deepc_ctrl.deadline_misses,
        num_replans=len(navigator.replan_events),
        fallback_count=fallback_count,
        fallback_reasons=fallback_reasons_unique,
        nominal_pass=nominal_pass,
        readiness_report=deepc_ctrl.readiness.to_dict(),
    )

    return SimulationRunLog(
        config=cfg,
        faults=faults,
        metrics=metrics,
        t=np.array(t_log, dtype=float),
        true_pos=np.array(true_pos_log, dtype=float),
        true_vel=np.array(true_vel_log, dtype=float),
        true_euler=np.array(true_euler_log, dtype=float),
        est_pos=np.array(est_pos_log, dtype=float),
        est_vel=np.array(est_vel_log, dtype=float),
        est_euler=np.array(est_euler_log, dtype=float),
        ref_pos=np.array(ref_pos_log, dtype=float),
        ref_vel=np.array(ref_vel_log, dtype=float),
        cmd_applied=np.array(cmd_log, dtype=float),
        clearance_m=np.array(clearance_log, dtype=float),
        mode=mode_log,
        phase=phase_log,
        fallback_reasons=fb_reason_log,
        solve_time_ms=np.array(solve_ms_log, dtype=float),
        replan_events=navigator.replan_events,
        lidar_snapshots=lidar_snapshots,
        tube_r10_m=np.array(tube_r10_log, dtype=float),
        tube_rterm_m=np.array(tube_rterm_log, dtype=float),
        leverage_z=np.array(leverage_z_log, dtype=float),
        speed_scale_kappa=np.array(speed_scale_log, dtype=float),
    )

