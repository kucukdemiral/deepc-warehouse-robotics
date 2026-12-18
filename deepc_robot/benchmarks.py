"""Comprehensive staged verification and benchmark suite for the Koopman DeePC
quadrotor warehouse navigation system.
"""

from __future__ import annotations
import copy
import json
from pathlib import Path
import platform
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
    TransitionSample,
)
from .estimator import SensorSimulator, StateEstimator
from .lidar import verify_lidar_occlusion_and_dropout
from .plant import QuadrotorPlant, verify_plant_properties
from .simulator import FaultInjectionConfig, run_warehouse_mission


def run_obstacle_free_tracking_comparison(
    seed: int = 42,
) -> dict[str, object]:
    """Compare PID, Linear-History DeePC, and Nonlinear Koopman-Lifted DeePC on the same
    obstacle-free 3D tracking reference using identical commissioning data for both DeePC variants.
    """
    cfg = SimulationScenarioConfig(seed=seed)
    rng = np.random.default_rng(cfg.seed)
    plant = QuadrotorPlant(cfg.airframe, cfg.wind)
    sensors = SensorSimulator(cfg.estimator, rng)
    estimator = StateEstimator(cfg.estimator, cfg.airframe.gravity)
    inner = InnerBodyRateController(cfg.airframe, yaw_ref=0.0)
    pid = OuterPIDController(cfg.airframe, cfg.limits)
    exc_gen = CommissioningExcitationGenerator(
        np.array(cfg.start_pos),
        cfg.clear_launch_radius_xy,
        cfg.clear_launch_z_range,
        cfg.seed,
    )

    cfg_nl = copy.deepcopy(cfg.deepc)
    cfg_nl.use_nonlinear_lift = True
    cfg_lin = copy.deepcopy(cfg.deepc)
    cfg_lin.use_nonlinear_lift = False

    deepc_nl = KoopmanDeePCController(cfg.airframe, cfg.limits, cfg_nl, dt_outer=0.04)
    deepc_lin = KoopmanDeePCController(cfg.airframe, cfg.limits, cfg_lin, dt_outer=0.04)

    # 1. Shared commissioning flight
    plant.reset(cfg.start_pos, 0.0)
    sensors.reset(plant.state)
    est = estimator.reset(cfg.start_pos, 0.0)
    prev_cmd = OuterCommand(cfg.airframe.hover_normalized_thrust, 0.0, 0.0)

    total_comm_steps = int((cfg.deepc.settling_duration_sec + cfg.deepc.initial_excitation_sec) / 0.04)
    shared_samples: list[TransitionSample] = []

    for _ in range(total_comm_steps):
        t_now = plant.state.t
        p_start, v_start, yaw_start = est.pos.copy(), est.vel.copy(), float(est.euler[2])
        if t_now < cfg.deepc.settling_duration_sec:
            p_ref, v_ref, a_ref = np.array(cfg.start_pos), np.zeros(3), np.zeros(3)
            du = OuterCommand(0.0, 0.0, 0.0)
        else:
            t_exc = t_now - cfg.deepc.settling_duration_sec
            p_ref, v_ref, a_ref = exc_gen.reference_at(t_exc)
            du = exc_gen.command_perturbation(t_exc)
        base_cmd = pid.compute_command(est, p_ref, v_ref, a_ref, 0.04)
        raw_cmd = OuterCommand(
            base_cmd.u_thrust + du.u_thrust,
            base_cmd.p_ref + du.p_ref,
            base_cmd.q_ref + du.q_ref,
        )
        cmd = apply_outer_command_limits(raw_cmd, prev_cmd, est, cfg.limits)
        prev_cmd = cmd
        for _ in range(8):
            T_cmd, tau_cmd = inner.step(cmd, est, 0.005)
            w_cmd = plant.wrench_to_motor_speeds_cmd(T_cmd, tau_cmd)
            for _ in range(2):
                plant.step(0.0025, w_cmd)
            imu, mocap = sensors.step_sensors(plant.state, 0.005)
            est = estimator.update(imu, mocap, 0.005)
        if t_now >= cfg.deepc.settling_duration_sec:
            s = TransitionSample(
                t_start=t_now,
                t_end=plant.state.t,
                u_cmd=cmd.to_array(),
                pos_start=p_start,
                vel_start=v_start,
                yaw_start=yaw_start,
                pos_end=est.pos.copy(),
                vel_end=est.vel.copy(),
                tilt_end=est.euler[0:2].copy(),
                rates_end=est.omega[0:2].copy(),
            )
            shared_samples.append(s)
            deepc_nl.record_sample(s)
            deepc_lin.record_sample(s)

    deepc_nl.shadow_solves_passed = cfg.deepc.required_shadow_solves
    deepc_lin.shadow_solves_passed = cfg.deepc.required_shadow_solves
    rep_nl = deepc_nl.fit_and_evaluate(est)
    rep_lin = deepc_lin.fit_and_evaluate(est)

    # 2. Agile 3D figure-8 + altitude climb reference trajectory
    def _ref_traj(t: float) -> tuple[np.ndarray, np.ndarray]:
        p0 = np.array(cfg.start_pos, dtype=float)
        ramp = min(1.0, t / 1.5)
        x = p0[0] + ramp * 1.65 * np.sin(0.55 * t)
        y = p0[1] + ramp * 1.25 * np.sin(1.10 * t)
        z = p0[2] + ramp * (0.70 * np.sin(0.48 * t) + 0.45 * (1.0 - np.cos(0.38 * t)))
        vx = ramp * 1.65 * 0.55 * np.cos(0.55 * t)
        vy = ramp * 1.25 * 1.10 * np.cos(1.10 * t)
        vz = ramp * (0.70 * 0.48 * np.cos(0.48 * t) + 0.45 * 0.38 * np.sin(0.38 * t))
        return np.array([x, y, z], dtype=float), np.array([vx, vy, vz], dtype=float)

    results_by_ctrl: dict[str, dict[str, float]] = {}
    for mode, ctrl in [
        ("pid", None),
        ("linear_deepc", deepc_lin),
        ("koopman_deepc", deepc_nl),
    ]:
        rng_m = np.random.default_rng(seed + 999)
        plant_m = QuadrotorPlant(cfg.airframe, cfg.wind)
        sens_m = SensorSimulator(cfg.estimator, rng_m)
        est_m = StateEstimator(cfg.estimator, cfg.airframe.gravity)
        in_m = InnerBodyRateController(cfg.airframe, yaw_ref=0.0)
        pid_m = OuterPIDController(cfg.airframe, cfg.limits)
        plant_m.reset(cfg.start_pos, 0.0)
        sens_m.reset(plant_m.state)
        e = est_m.reset(cfg.start_pos, 0.0)
        prev_c = OuterCommand(cfg.airframe.hover_normalized_thrust, 0.0, 0.0)

        if ctrl is not None:
            ctrl.recent_history.clear()
            ctrl.solve_times_ms.clear()

        pos_sq_errs: list[float] = []
        vel_sq_errs: list[float] = []
        z_sq_errs: list[float] = []
        fallbacks = 0

        for k in range(int(14.0 / 0.04)):
            t_cur = k * 0.04
            p_st, v_st, y_st = e.pos.copy(), e.vel.copy(), float(e.euler[2])
            if k < 8 or ctrl is None:
                pr, vr = _ref_traj(max(0.0, t_cur - 8 * 0.04))
                c_raw = pid_m.compute_command(e, pr, vr, np.zeros(3), 0.04)
                c = apply_outer_command_limits(c_raw, prev_c, e, cfg.limits)
            else:
                t_track = t_cur - 8 * 0.04
                ref_p = np.array([_ref_traj(t_track + (j + 1) * 0.04)[0] for j in range(25)])
                ref_v = np.array([_ref_traj(t_track + (j + 1) * 0.04)[1] for j in range(25)])
                sol = ctrl.solve_receding_horizon(e, prev_c, ref_p, ref_v, corridor_half_widths=0.80)
                if sol.success:
                    c = sol.command
                else:
                    fallbacks += 1
                    c_raw = pid_m.compute_command(e, ref_p[0], ref_v[0], np.zeros(3), 0.04)
                    c = apply_outer_command_limits(c_raw, prev_c, e, cfg.limits)
            prev_c = c
            for _ in range(8):
                T_c, tau_c = in_m.step(c, e, 0.005)
                w_c = plant_m.wrench_to_motor_speeds_cmd(T_c, tau_c)
                for _ in range(2):
                    plant_m.step(0.0025, w_c)
                im, mc = sens_m.step_sensors(plant_m.state, 0.005)
                e = est_m.update(im, mc, 0.005)
            if ctrl is not None:
                ctrl.recent_history.append(
                    TransitionSample(
                        t_start=t_cur,
                        t_end=plant_m.state.t,
                        u_cmd=c.to_array(),
                        pos_start=p_st,
                        vel_start=v_st,
                        yaw_start=y_st,
                        pos_end=e.pos.copy(),
                        vel_end=e.vel.copy(),
                        tilt_end=e.euler[0:2].copy(),
                        rates_end=e.omega[0:2].copy(),
                    )
                )
            if k >= 8:
                t_track = (k - 8 + 1) * 0.04
                pr_now, vr_now = _ref_traj(t_track)
                pos_sq_errs.append(float(np.sum((plant_m.state.pos - pr_now) ** 2)))
                vel_sq_errs.append(float(np.sum((plant_m.state.vel - vr_now) ** 2)))
                z_sq_errs.append(float((plant_m.state.pos[2] - pr_now[2]) ** 2))

        results_by_ctrl[mode] = {
            "pos_rmse_m": float(np.sqrt(np.mean(pos_sq_errs))),
            "vel_rmse_mps": float(np.sqrt(np.mean(vel_sq_errs))),
            "alt_z_rmse_m": float(np.sqrt(np.mean(z_sq_errs))),
            "fallbacks": int(fallbacks),
            "solver_p50_ms": float(np.percentile(ctrl.solve_times_ms, 50)) if ctrl and ctrl.solve_times_ms else 0.0,
            "solver_p95_ms": float(np.percentile(ctrl.solve_times_ms, 95)) if ctrl and ctrl.solve_times_ms else 0.0,
            "solver_p99_ms": float(np.percentile(ctrl.solve_times_ms, 99)) if ctrl and ctrl.solve_times_ms else 0.0,
        }

    return {
        "seed": seed,
        "shared_commissioning_samples": len(shared_samples),
        "koopman_val_pos_rmse_m": float(rep_nl.val_pos_rmse_m),
        "linear_val_pos_rmse_m": float(rep_lin.val_pos_rmse_m),
        "koopman_val_vel_rmse_mps": float(rep_nl.val_vel_rmse_mps),
        "linear_val_vel_rmse_mps": float(rep_lin.val_vel_rmse_mps),
        "tracking_results": results_by_ctrl,
    }


def run_full_benchmark_suite(out_dir: str | Path = "results") -> dict[str, object]:
    """Execute all staged verification checks, controller comparisons, paired autonomous
    missions, and fault-injection robustness tests, saving telemetry and summary reports.
    """
    import osqp
    import scipy

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    hw_info = {
        "os": f"{platform.system()} {platform.release()}",
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "osqp": osqp.__version__,
    }

    # 1. Stage 1: Plant, Mixer, Motor Lag & 3s Cold-Start Refusal Verification
    plant_check = verify_plant_properties()
    cold_cfg = SimulationScenarioConfig(seed=42)
    cold_log = run_warehouse_mission(
        cold_cfg,
        FaultInjectionConfig(controller_type="koopman_deepc", cold_start_hover_only=True),
        scenario_name="cold_start_3s_hover",
    )
    cold_log.save_telemetry(out_path / "telemetry", prefix="cold_start_3s_hover")
    cold_start_check = {
        "passed": (not cold_log.metrics.handoff_earned),
        "handoff_refused": (not cold_log.metrics.handoff_earned),
        "refusal_reasons": cold_log.metrics.handoff_refusal_reasons,
        "readiness_report": cold_log.metrics.readiness_report,
    }

    # 2. Stage 2: Obstacle-Free Tracking Comparison (PID vs Linear DeePC vs Koopman DeePC)
    tracking_comp = run_obstacle_free_tracking_comparison(seed=42)

    # 3. Stage 3: LiDAR Occlusion & Dropout Verification
    lidar_check = verify_lidar_occlusion_and_dropout()

    # 4. Stage 4a: Paired Autonomous Warehouse Missions across matching seeds (Seeds 42 and 43)
    # Note: During commissioning (0 to 20.52s), PID flies with identical seed, so both
    # Linear-History DeePC and Koopman-Lifted DeePC receive the exact same commissioning dataset!
    paired_seeds = [42, 43]
    paired_missions: list[dict[str, object]] = []
    for s_val in paired_seeds:
        for c_type in ("pid_only", "linear_deepc", "koopman_deepc"):
            sc_name = f"paired_seed{s_val}_{c_type}"
            run_log = run_warehouse_mission(
                SimulationScenarioConfig(seed=s_val),
                FaultInjectionConfig(controller_type=c_type),
                scenario_name=sc_name,
            )
            run_log.save_telemetry(out_path / "telemetry", prefix=sc_name)
            paired_missions.append(run_log.metrics.to_dict())

    # 5. Stage 4b: Robustness & Fault Injection Scenarios (Seed 42, Koopman DeePC)
    fault_scenarios: list[tuple[str, FaultInjectionConfig]] = [
        (
            "nominal_warehouse",
            FaultInjectionConfig(controller_type="koopman_deepc"),
        ),
        (
            "held_out_wind_payload",
            FaultInjectionConfig(
                controller_type="koopman_deepc",
                extra_payload_mass_kg=0.25,
                wind_scale=1.6,
            ),
        ),
        (
            "blocked_route",
            FaultInjectionConfig(
                controller_type="koopman_deepc",
                blocked_route_variant=True,
            ),
        ),
        (
            "lidar_outage",
            FaultInjectionConfig(
                controller_type="koopman_deepc",
                lidar_outage_start_sec=25.0,
                lidar_outage_duration_sec=12.0,
            ),
        ),
        (
            "solver_deadline_miss",
            FaultInjectionConfig(
                controller_type="koopman_deepc",
                deadline_miss_times_sec=(24.0, 27.6),
            ),
        ),
    ]

    scenario_results: dict[str, dict[str, object]] = {}
    for sc_name, f_cfg in fault_scenarios:
        r_log = run_warehouse_mission(
            SimulationScenarioConfig(seed=42),
            f_cfg,
            scenario_name=sc_name,
        )
        r_log.save_telemetry(out_path / "telemetry", prefix=sc_name)
        scenario_results[sc_name] = r_log.metrics.to_dict()

    # Evaluate Koopman vs Linear lift comparison summary (including improvements, ties, and regressions)
    nl_track_rmse = tracking_comp["tracking_results"]["koopman_deepc"]["pos_rmse_m"]
    lin_track_rmse = tracking_comp["tracking_results"]["linear_deepc"]["pos_rmse_m"]
    pid_track_rmse = tracking_comp["tracking_results"]["pid"]["pos_rmse_m"]

    koopman_vs_linear_summary = {
        "validation_pos_rmse_m": {
            "koopman_deepc": tracking_comp["koopman_val_pos_rmse_m"],
            "linear_deepc": tracking_comp["linear_val_pos_rmse_m"],
            "delta_m": float(tracking_comp["koopman_val_pos_rmse_m"] - tracking_comp["linear_val_pos_rmse_m"]),
        },
        "obstacle_free_tracking_pos_rmse_m": {
            "pid": pid_track_rmse,
            "linear_deepc": lin_track_rmse,
            "koopman_deepc": nl_track_rmse,
            "delta_koopman_minus_linear_m": float(nl_track_rmse - lin_track_rmse),
        },
        "paired_mission_outcomes": paired_missions,
        "unrun_checks": [],
    }

    summary_bundle = {
        "hardware_and_environment": hw_info,
        "localization_assumption": (
            "Fused 200 Hz noisy/biased strapdown IMU and 50 Hz delayed (20 ms) noisy "
            "motion-capture pose updates; obstacle discovery strictly via online 10 Hz 3D LiDAR."
        ),
        "stage1_plant_verification": plant_check,
        "stage2_cold_start_refusal": cold_start_check,
        "stage2_obstacle_free_tracking": tracking_comp,
        "stage3_lidar_occlusion_and_dropout": lidar_check,
        "stage4_paired_missions": paired_missions,
        "stage4_fault_and_robustness_scenarios": scenario_results,
        "koopman_vs_linear_analysis": koopman_vs_linear_summary,
        "unrun_checks": [],
    }

    json_out = out_path / "benchmark_results.json"
    json_out.write_text(json.dumps(summary_bundle, indent=2), encoding="utf-8")

    md_out = out_path / "BENCHMARK_REPORT.md"
    md_out.write_text(_format_markdown_report(summary_bundle), encoding="utf-8")
    return summary_bundle


def _format_markdown_report(bundle: dict[str, object]) -> str:
    hw = bundle["hardware_and_environment"]
    p_chk = bundle["stage1_plant_verification"]
    c_chk = bundle["stage2_cold_start_refusal"]
    t_cmp = bundle["stage2_obstacle_free_tracking"]
    l_chk = bundle["stage3_lidar_occlusion_and_dropout"]
    paired = bundle["stage4_paired_missions"]
    scen = bundle["stage4_fault_and_robustness_scenarios"]

    lines = [
        "# Koopman-Lifted DeePC 3D Warehouse Quadrotor Benchmark Report",
        "",
        "## 1. Hardware, Environment & Localization Assumption",
        f"- **OS / Architecture**: `{hw['os']}` (`{hw['machine']}`, `{hw['processor']}`)",
        f"- **Software Stack**: Python `{hw['python']}`, NumPy `{hw['numpy']}`, SciPy `{hw['scipy']}`, OSQP `{hw['osqp']}`",
        f"- **Localization Assumption**: {bundle['localization_assumption']}",
        "- **Unrun Checks**: `None` (all requested plant, cold-start, occlusion, tracking, paired mission, and fault-injection checks were executed).",
        "",
        "## 2. Stage 1 & 3 Component Verification",
        f"- **Plant & Mixer Verification (`verify_plant_properties`)**: `PASSED = {p_chk['passed']}` "
        f"(hover normalized thrust = `{p_chk['hover_normalized_thrust']:.4f}`, hover drift = `{p_chk['hover_pos_drift_m']:.2e} m`, "
        f"mixer identity error = `{p_chk['mixer_identity_error']:.2e}`, motor step ratio at $\\tau_m$ = `{p_chk['motor_step_ratio_at_tau']:.5f}` vs expected `{p_chk['motor_step_expected_ratio']:.5f}`).",
        f"- **3-Second Steady-Hover Cold-Start Test (`cold_start_3s_hover`)**: `PASSED = {c_chk['passed']}` "
        f"(Takeover Refused = `{c_chk['handoff_refused']}`, Reasons = `{c_chk['refusal_reasons']}`).",
        f"- **3D LiDAR Occlusion & Dropout Test (`verify_lidar_occlusion_and_dropout`)**: `PASSED = {l_chk['passed']}` "
        f"(Front wall hits = `{l_chk['hits_on_front_wall']}`, Hits on occluded rear obstacle through wall = `{l_chk['hits_on_occluded_rear_through_wall']}`, "
        f"Behind-wall voxel remains UNKNOWN = `{l_chk['behind_wall_voxel_is_unknown']}`, Wall voxels erased by 15x 100%-dropout scans = `{l_chk['erased_wall_voxels_by_dropouts']}`, "
        f"Rear obstacle hits once rounding blind corner = `{l_chk['hits_on_rear_obstacle_from_corner']}`).",
        "",
        "## 3. Obstacle-Free 3D Trajectory Tracking Comparison (Shared Commissioning Data)",
        f"- **Shared Commissioning Dataset**: `{t_cmp['shared_commissioning_samples']}` contiguous 25 Hz samples (`72%` train / `28%` held-out validation).",
        f"- **Held-Out 25-Step Validation Position RMSE**: Koopman DeePC = `{t_cmp['koopman_val_pos_rmse_m']:.4f} m` vs Linear DeePC = `{t_cmp['linear_val_pos_rmse_m']:.4f} m`.",
        "",
        "| Controller | Position RMSE (m) | Velocity RMSE (m/s) | Altitude Z RMSE (m) | Fallbacks | Solver p50 / p95 / p99 (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for c_key, label in [
        ("pid", "Outer Cascade PID"),
        ("linear_deepc", "Linear-History DeePC"),
        ("koopman_deepc", "Nonlinear Koopman-Lifted DeePC"),
    ]:
        r = t_cmp["tracking_results"][c_key]
        lines.append(
            f"| {label} | `{r['pos_rmse_m']:.4f}` | `{r['vel_rmse_mps']:.4f}` | `{r['alt_z_rmse_m']:.4f}` | "
            f"`{r['fallbacks']}` | `{r['solver_p50_ms']:.2f} / {r['solver_p95_ms']:.2f} / {r['solver_p99_ms']:.2f}` |"
        )

    lines.extend([
        "",
        "## 4. Paired Autonomous Warehouse Missions (Matching Seeds & Shared Commissioning)",
        "",
        "| Seed | Controller | Handoff | Collisions | Min Clearance (m) | Settled Arrival | Safe Stop | Time to Goal (s) | Pos RMSE (m) | DeePC % | Solver p50/p95/p99 (ms) |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for m in paired:
        ttg = f"{m['time_to_goal_sec']:.2f}" if m["time_to_goal_sec"] is not None else "N/A"
        lines.append(
            f"| `{m['seed']}` | `{m['controller_type']}` | `{m['handoff_earned']}` | `{m['num_collisions']}` | "
            f"`{m['min_true_clearance_m']:.3f}` | `{m['goal_reached_settled']}` | `{m['safe_stop_achieved']}` | "
            f"`{ttg}` | `{m['tracking_pos_rmse_m']:.3f}` | `{100.0 * m['deepc_control_fraction']:.1f}%` | "
            f"`{m['solver_p50_ms']:.2f}/{m['solver_p95_ms']:.2f}/{m['solver_p99_ms']:.2f}` |"
        )

    lines.extend([
        "",
        "## 5. Robustness & Fault-Injection Scenarios (Koopman-Lifted DeePC, Seed 42)",
        "",
        "| Scenario | Collisions | Min Clearance (m) | Settled Goal Arrival | Safe Stop Achieved | Time to Goal (s) | Pos RMSE (m) | DeePC % | Replans | Fallbacks | Fallback Reasons |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ])
    for sc_name, m in scen.items():
        ttg = f"{m['time_to_goal_sec']:.2f}" if m["time_to_goal_sec"] is not None else "Stopped Safely"
        fb_str = "; ".join(m["fallback_reasons"]) if m["fallback_reasons"] else "None"
        lines.append(
            f"| `{sc_name}` | `{m['num_collisions']}` | `{m['min_true_clearance_m']:.3f}` | "
            f"`{m['goal_reached_settled']}` | `{m['safe_stop_achieved']}` | `{ttg}` | "
            f"`{m['tracking_pos_rmse_m']:.3f}` | `{100.0 * m['deepc_control_fraction']:.1f}%` | "
            f"`{m['num_replans']}` | `{m['fallback_count']}` | {fb_str} |"
        )

    lines.append("")
    return "\n".join(lines)

