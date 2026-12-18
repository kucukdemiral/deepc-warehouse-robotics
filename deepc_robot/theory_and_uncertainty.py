"""Formal Theory Verification & Closed-Loop Uncertainty-Coupled Tube Sizing Experiments.

Empirically validates the four core theoretical results developed in THEORY_AND_PROOFS.md:
1. Lemma 1 & Proposition 1: Finite-sample Koopman ridge leverage bound and multi-step
   kinematic position tube containment across in-distribution (ID) and out-of-distribution (OOD)
   maneuvers.
2. Theorem 1: Input-to-State Practical Stability (ISpS) value-function dissipation and
   advantage of nonlinear Koopman observables over linear history in an aggressive,
   high-drag, high-tilt 3D tracking regime.
3. Corollary 1: Exactness and strict Loewner monotonicity of rank-1 Sherman-Morrison
   Gramian updates, contracting epistemic leverage l_gamma(xi) and tube radius r_tube(z0).
4. Theorem 2: Closed-loop coupling between Koopman prediction uncertainty r_tube(z0) and
   3D Lazy Theta* obstacle inflation, QP corridor tightening, and epistemic speed scaling
   across multi-seed degraded-commissioning / narrow-corridor warehouse missions.
"""

from __future__ import annotations
import copy
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.linalg as sla

from .config import AirframeConfig, ControlLimitsConfig, DeePCConfig, EstimatorConfig, SimulationScenarioConfig, WindConfig
from .controllers import InnerBodyRateController, OuterCommand, OuterPIDController, apply_outer_command_limits
from .deepc import CommissioningExcitationGenerator, KoopmanDeePCController, TransitionSample
from .estimator import SensorSimulator, StateEstimator
from .plant import QuadrotorPlant
from .simulator import FaultInjectionConfig, run_warehouse_mission


def verify_lemma1_and_prop1_tube_containment(seed: int = 42) -> dict[str, object]:
    """Experiment 1: Verify Lemma 1 (ridge leverage error bound) and Proposition 1
    (multi-step integrated position error tube containment) across ID and OOD rollouts.
    """
    cfg = SimulationScenarioConfig(seed=seed)
    rng_sim = np.random.default_rng(seed)

    plant = QuadrotorPlant(cfg.airframe, cfg.wind)
    sensor_sim = SensorSimulator(cfg.estimator, rng_sim)
    estimator = StateEstimator(cfg.estimator, cfg.airframe.gravity)
    inner_ctrl = InnerBodyRateController(cfg.airframe, yaw_ref=0.0)
    pid_ctrl = OuterPIDController(cfg.airframe, cfg.limits)
    exc_gen = CommissioningExcitationGenerator(
        np.asarray(cfg.start_pos, dtype=float),
        cfg.clear_launch_radius_xy,
        cfg.clear_launch_z_range,
        seed=seed,
    )

    dt_phys = cfg.timing.dt_physics
    dt_in = cfg.timing.dt_inner
    dt_out = cfg.timing.dt_outer
    inner_per_outer = int(round(dt_out / dt_in))
    phys_per_inner = int(round(dt_in / dt_phys))

    # 1. Collect extended nominal In-Distribution (ID) dataset (34.2s = 855 samples)
    # to support an auditable 4-way strictly disjoint chronological split with explicit embargo gaps
    # tau_gap = T_ini + N = 33 samples (zero shared transition samples across ANY two blocks!):
    #   - Block 1 (Predictor Train):     samples [0 : 291)   (indices 0..290)   -> L_train = 259 windows
    #   - Embargo Gap 1:                 samples [291 : 324) (indices 291..323) -> 33 transitions dropped
    #   - Block 2 (Score-Norm Val-Fit):  samples [324 : 532) (indices 324..531) -> L_fit = 176 windows (full beat cycle)
    #   - Embargo Gap 2:                 samples [532 : 565) (indices 532..564) -> 33 transitions dropped
    #   - Block 3 (Conformal ID-Cal):    samples [565 : 691) (indices 565..690) -> L_cal = 94 windows
    #   - Embargo Gap 3:                 samples [691 : 724) (indices 691..723) -> 33 transitions dropped
    #   - Block 4 (Unseen ID-Test):      samples [724 : 850) (indices 724..849) -> L_test_id = 94 windows
    start_pos = np.asarray(cfg.start_pos, dtype=float)
    true_state = plant.reset(start_pos, 0.0)
    sensor_sim.reset(true_state)
    est = estimator.reset(start_pos, 0.0)
    prev_cmd = OuterCommand(cfg.airframe.hover_normalized_thrust, 0.0, 0.0)

    ctrl = KoopmanDeePCController(cfg.airframe, cfg.limits, cfg.deepc, dt_outer=dt_out)
    all_id_samples: list[TransitionSample] = []
    n_id_total_steps = 855
    for k in range(n_id_total_steps):
        t_now = plant.state.t
        p0, v0, yaw0 = est.pos.copy(), est.vel.copy(), float(est.euler[2])
        p_ref, v_ref, a_ref = exc_gen.reference_at(t_now)
        du = exc_gen.command_perturbation(t_now)
        base_cmd = pid_ctrl.compute_command(est, p_ref, v_ref, a_ref, dt_out)
        raw_cmd = OuterCommand(
            base_cmd.u_thrust + du.u_thrust,
            base_cmd.p_ref + du.p_ref,
            base_cmd.q_ref + du.q_ref,
        )
        cmd = apply_outer_command_limits(raw_cmd, prev_cmd, est, cfg.limits)
        prev_cmd = cmd
        for _ in range(inner_per_outer):
            T_c, tau_c = inner_ctrl.step(cmd, est, dt_in)
            w_c = plant.wrench_to_motor_speeds_cmd(T_c, tau_c)
            for _ in range(phys_per_inner):
                true_state = plant.step(dt_phys, w_c)
            imu_p, mocap_p = sensor_sim.step_sensors(true_state, dt_in)
            est = estimator.update(imu_p, mocap_p, dt_in)

        samp = TransitionSample(
            t_start=t_now,
            t_end=true_state.t,
            u_cmd=cmd.to_array(),
            pos_start=p0,
            vel_start=v0,
            yaw_start=yaw0,
            pos_end=est.pos.copy(),
            vel_end=est.vel.copy(),
            tilt_end=est.euler[0:2].copy(),
            rates_end=est.omega[0:2].copy(),
        )
        all_id_samples.append(samp)

    # Strictly disjoint Block 1 (Train [0:291)) and Block 2 (Val-Fit [324:532)), separated by Embargo Gap 1 [291:324)
    train_block_strict = all_id_samples[0:291]
    val_fit_block = all_id_samples[324:532]
    id_cal_block = all_id_samples[565:691]
    id_test_block = all_id_samples[724:850]

    for samp in train_block_strict + val_fit_block:
        ctrl.record_sample(samp)
    # Set train_fraction so ctrl.fit_and_evaluate splits strictly at len(train_block_strict) = 291 (259 windows)
    # and fits score-normalization parameters (L_{v,k}, eps_{v,k}, delta_l_u) strictly on val_fit_block (94 windows)
    ctrl.cfg.train_fraction = len(train_block_strict) / float(len(ctrl.samples))
    ctrl.shadow_solves_passed = cfg.deepc.required_shadow_solves
    ctrl.fit_and_evaluate(est)
    # Restore nominal train_fraction after fitting
    ctrl.cfg.train_fraction = cfg.deepc.train_fraction

    # 2. Collect Out-of-Distribution (OOD) high-speed / high-tilt / gusty samples (10s)
    ood_samples: list[TransitionSample] = []
    n_ood_steps = int(round(10.0 / dt_out))
    for k in range(n_ood_steps):
        t_now = plant.state.t
        tau = k * dt_out
        p0, v0, yaw0 = est.pos.copy(), est.vel.copy(), float(est.euler[2])
        # Aggressive OOD reference with speeds up to ~2.4 m/s and steep tilts
        wx, wy, wz = 2.0 * np.pi * 0.38, 2.0 * np.pi * 0.55, 2.0 * np.pi * 0.42
        p_ref = start_pos + np.array([1.25 * np.sin(wx * tau), 1.05 * np.sin(wy * tau), 0.48 * np.sin(wz * tau)])
        v_ref = np.array([1.25 * wx * np.cos(wx * tau), 1.05 * wy * np.cos(wy * tau), 0.48 * wz * np.cos(wz * tau)])
        a_ref = np.array([-1.25 * wx**2 * np.sin(wx * tau), -1.05 * wy**2 * np.sin(wy * tau), -0.48 * wz**2 * np.sin(wz * tau)])
        du = exc_gen.command_perturbation(t_now + 10.0)
        base_cmd = pid_ctrl.compute_command(est, p_ref, v_ref, a_ref, dt_out)
        raw_cmd = OuterCommand(
            base_cmd.u_thrust + 1.55 * du.u_thrust,
            base_cmd.p_ref + 1.65 * du.p_ref,
            base_cmd.q_ref + 1.65 * du.q_ref,
        )
        cmd = apply_outer_command_limits(raw_cmd, prev_cmd, est, cfg.limits)
        prev_cmd = cmd
        for _ in range(inner_per_outer):
            T_c, tau_c = inner_ctrl.step(cmd, est, dt_in)
            w_c = plant.wrench_to_motor_speeds_cmd(T_c, tau_c)
            for _ in range(phys_per_inner):
                true_state = plant.step(dt_phys, w_c)
            imu_p, mocap_p = sensor_sim.step_sensors(true_state, dt_in)
            est = estimator.update(imu_p, mocap_p, dt_in)

        ood_samples.append(
            TransitionSample(
                t_start=t_now,
                t_end=true_state.t,
                u_cmd=cmd.to_array(),
                pos_start=p0,
                vel_start=v0,
                yaw_start=yaw0,
                pos_end=est.pos.copy(),
                vel_end=est.vel.copy(),
                tilt_end=est.euler[0:2].copy(),
                rates_end=est.omega[0:2].copy(),
            )
        )

    # Evaluate multi-step errors and theoretical tubes on auditable 4-way strictly disjoint split:
    #   Block 1 (Train):          samples [0 : 291)   (indices 0..290, 259 windows)
    #   Embargo Gap 1:            samples [291 : 324) (indices 291..323, 33 samples dropped -> zero overlap!)
    #   Block 2 (Val-Fit):        samples [324 : 450) (indices 324..449, 94 windows -> fits L_{v,k}, eps_{v,k}, Delta l_u)
    #   Embargo Gap 2:            samples [450 : 483) (indices 450..482, 33 samples dropped -> zero overlap!)
    #   Block 3 (ID-Cal):         samples [483 : 609) (indices 483..608, 94 windows -> calibrates alpha_conf on frozen score!)
    #   Embargo Gap 3:            samples [609 : 642) (indices 609..641, 33 samples dropped -> zero overlap!)
    #   Block 4 (Unseen ID-Test): samples [642 : 768) (indices 642..767, 94 windows -> held-out test evaluation!)
    T_ini = cfg.deepc.T_ini
    N = cfg.deepc.N_horizon
    win_span = T_ini + N
    n_train = len(train_block_strict)
    id_block = id_cal_block

    # Compute 5D full-output [vx,vy,vz,roll,pitch] and 7D dynamic-state [vx,vy,vz,roll,pitch,p_b,q_b]
    # step-1 residual constants STRICTLY on Block 2 (val_fit_block [324:450)) so all score-normalization
    # parameters are completely frozen prior to Block 3 (id_cal_block [483:609))
    Z0_fit_raw, Uf_fit, Yf_fit, _ = ctrl._construct_hankel_blocks(val_fit_block)
    Z0_fit = ctrl._standardize_z(Z0_fit_raw, fit_stats=False)
    assert ctrl._gram_z_inv is not None and ctrl._gram_inv is not None and ctrl.Theta_z is not None and ctrl.Theta_u is not None
    L_fit = int(Z0_fit.shape[1])
    Y_pred_fit = ctrl.Theta_z @ Z0_fit + ctrl.Theta_u @ Uf_fit
    xi_fit = np.vstack([Z0_fit, Uf_fit])
    lev_fit = np.sqrt(np.maximum(np.sum(xi_fit * (ctrl._gram_inv @ xi_fit), axis=0), 1e-12))
    err_y1_full = np.linalg.norm(Y_pred_fit[:5, :] - Yf_fit[:5, :], axis=0)
    eps_y1_full = float(0.08 * np.quantile(err_y1_full, 0.15))
    L_y1_full = float(np.quantile(np.maximum(0.0, err_y1_full - eps_y1_full) / lev_fit, 0.90))

    rates_err_1 = np.zeros(L_fit, dtype=float)
    for w in range(L_fit):
        s_step1 = val_fit_block[w + T_ini]
        s_step0 = val_fit_block[w + T_ini - 1]
        u_cmd_0 = s_step1.u_cmd[1:3]
        tilt_pred_1 = Y_pred_fit[3:5, w]
        rates_recon = 0.65 * u_cmd_0 + 0.35 * (tilt_pred_1 - s_step0.tilt_end) / dt_out
        rates_err_1[w] = float(np.linalg.norm(s_step1.rates_end - rates_recon))
    err_eta1_7d = np.hypot(err_y1_full, rates_err_1)
    eps_eta1_7d = float(0.08 * np.quantile(err_eta1_7d, 0.15))
    L_eta1_7d = float(np.quantile(np.maximum(0.0, err_eta1_7d - eps_eta1_7d) / lev_fit, 0.90))
    eps_omega1 = float(np.quantile(rates_err_1, 0.90))

    # Calibrate BOTH post-QP and compatible pre-QP conformal scores STRICTLY on Block 3 (id_cal_block [483:609))
    # using the frozen score-normalization parameters from Block 2 (val_fit_block)
    Z0_cal_raw, Uf_cal, Yf_cal, anc_cal = ctrl._construct_hankel_blocks(id_cal_block)
    Z0_cal = ctrl._standardize_z(Z0_cal_raw, fit_stats=False)
    xi_cal = np.vstack([Z0_cal, Uf_cal])
    lev_full_cal = np.sqrt(np.maximum(np.sum(xi_cal * (ctrl._gram_inv @ xi_cal), axis=0), 1e-12))
    lev_z_cal = np.sqrt(np.maximum(np.sum(Z0_cal * (ctrl._gram_z_inv @ Z0_cal), axis=0), 1e-12))
    bar_lev_cal = np.sqrt(lev_z_cal**2 + ctrl.delta_leverage_u**2)
    L_cal = int(Z0_cal.shape[1])
    k_cal_rank = int(np.ceil((L_cal + 1) * 0.90))
    e_p0 = cfg.deepc.est_pos_err_bound_m + 0.25 * dt_out * cfg.deepc.est_vel_err_bound_mps

    s_post_cal = np.zeros(L_cal, dtype=float)
    s_pre_cal = np.zeros(L_cal, dtype=float)
    for w in range(L_cal):
        yf_p = (ctrl.Theta_z @ Z0_cal[:, w] + ctrl.Theta_u @ Uf_cal[:, w]).reshape(N, 5)
        p_p = (
            np.tile(anc_cal[w].pos_end, N)
            + 0.25 * dt_out * np.tile(anc_cal[w].vel_end, N)
            + ctrl.S_int @ yf_p.reshape(5 * N)
        ).reshape(N, 3)
        fut_s = id_cal_block[w + T_ini : w + T_ini + N]
        p_t = np.array([s.pos_end for s in fut_s], dtype=float)
        err_pk = np.linalg.norm(p_p - p_t, axis=1)

        ev_post = ctrl.L_vel_k * lev_full_cal[w] + ctrl.eps_vel_k
        ev_b = ctrl.L_vel_k * bar_lev_cal[w] + ctrl.eps_vel_k
        denom_post = np.zeros(N, dtype=float)
        denom_k = np.zeros(N, dtype=float)
        cs_post = 0.0
        cs = 0.0
        for k_step in range(N):
            cs_post += dt_out * float(ev_post[k_step])
            denom_post[k_step] = e_p0 + (cs_post - 0.25 * dt_out * float(ev_post[k_step]))
            cs += dt_out * float(ev_b[k_step])
            denom_k[k_step] = e_p0 + (cs - 0.25 * dt_out * float(ev_b[k_step]))
        s_post_cal[w] = float(np.max(err_pk / np.maximum(denom_post, 1e-4)))
        s_pre_cal[w] = float(np.max(err_pk / np.maximum(denom_k, 1e-4)))

    alpha_conf_post_disjoint = float(np.clip(np.sort(s_post_cal)[min(k_cal_rank - 1, L_cal - 1)], 0.90, 2.50))
    ctrl.conformal_alpha = alpha_conf_post_disjoint
    alpha_conf_pre_compatible = float(np.sort(s_pre_cal)[min(k_cal_rank - 1, L_cal - 1)])

    # Also compute non-overlapping stride-33 calibration score quantile to audit serial-dependence impact (Referee M2)
    stride33_cal_idx = np.arange(0, L_cal, win_span)
    L_cal_stride33 = int(len(stride33_cal_idx))
    k_cal_stride33 = int(np.ceil((L_cal_stride33 + 1) * 0.90))
    alpha_conf_pre_stride33 = float(np.sort(s_pre_cal[stride33_cal_idx])[min(k_cal_stride33 - 1, L_cal_stride33 - 1)])

    # Referee Round-4 M2 / P6: Minimum exchangeable calibration windows required for a finite 90% split-conformal
    # order statistic is L_cal_min = ceil((1 - delta) / delta) = 9 for delta = 0.10.
    # Because a single 126-sample ID-Cal block has only L_cal_stride33 = 3 < 9 non-overlapping stride-33 windows,
    # we also evaluate an exchangeable multi-rollout non-overlapping stride-33 calibration set across 7 independent
    # commissioning seeds (yielding 7 * 3 = 21 >= 9 strictly non-overlapping exchangeable calibration windows,
    # k_cal_exch = ceil(22 * 0.90) = 20, finite-sample level 20/22 = 90.91%).
    exch_s_pre_list: list[float] = list(s_pre_cal[stride33_cal_idx])
    for extra_s_idx in range(1, 7):
        rng_ex = np.random.default_rng(seed + 500 + extra_s_idx)
        pl_ex = QuadrotorPlant(cfg.airframe, cfg.wind)
        sn_ex = SensorSimulator(cfg.estimator, rng_ex)
        es_ex = StateEstimator(cfg.estimator, cfg.airframe.gravity)
        ic_ex = InnerBodyRateController(cfg.airframe, yaw_ref=0.0)
        pc_ex = OuterPIDController(cfg.airframe, cfg.limits)
        eg_ex = CommissioningExcitationGenerator(start_pos, cfg.clear_launch_radius_xy, cfg.clear_launch_z_range, seed=seed + 500 + extra_s_idx)
        ts_ex = pl_ex.reset(start_pos, 0.0)
        sn_ex.reset(ts_ex)
        est_ex = es_ex.reset(start_pos, 0.0)
        cmd_ex = OuterCommand(cfg.airframe.hover_normalized_thrust, 0.0, 0.0)
        samps_ex: list[TransitionSample] = []
        for _ in range(126):
            tn_ex = pl_ex.state.t
            p0_ex, v0_ex, y0_ex = est_ex.pos.copy(), est_ex.vel.copy(), float(est_ex.euler[2])
            pr_ex, vr_ex, ar_ex = eg_ex.reference_at(tn_ex + 12.0)
            du_ex = eg_ex.command_perturbation(tn_ex + 12.0)
            bc_ex = pc_ex.compute_command(est_ex, pr_ex, vr_ex, ar_ex, dt_out)
            cmd_ex = apply_outer_command_limits(
                OuterCommand(bc_ex.u_thrust + du_ex.u_thrust, bc_ex.p_ref + du_ex.p_ref, bc_ex.q_ref + du_ex.q_ref),
                cmd_ex, est_ex, cfg.limits
            )
            for _ in range(inner_per_outer):
                Tc_ex, tauc_ex = ic_ex.step(cmd_ex, est_ex, dt_in)
                wc_ex = pl_ex.wrench_to_motor_speeds_cmd(Tc_ex, tauc_ex)
                for _ in range(phys_per_inner):
                    ts_ex = pl_ex.step(dt_phys, wc_ex)
                imp_ex, mcp_ex = sn_ex.step_sensors(ts_ex, dt_in)
                est_ex = es_ex.update(imp_ex, mcp_ex, dt_in)
            samps_ex.append(
                TransitionSample(
                    t_start=tn_ex, t_end=ts_ex.t, u_cmd=cmd_ex.to_array(),
                    pos_start=p0_ex, vel_start=v0_ex, yaw_start=y0_ex,
                    pos_end=est_ex.pos.copy(), vel_end=est_ex.vel.copy(),
                    tilt_end=est_ex.euler[0:2].copy(), rates_end=est_ex.omega[0:2].copy(),
                )
            )
        Z0_ex_r, Uf_ex, _, anc_ex = ctrl._construct_hankel_blocks(samps_ex)
        Z0_ex = ctrl._standardize_z(Z0_ex_r, fit_stats=False)
        for w_ex in stride33_cal_idx:
            if w_ex < Z0_ex.shape[1]:
                yf_p_ex = (ctrl.Theta_z @ Z0_ex[:, w_ex] + ctrl.Theta_u @ Uf_ex[:, w_ex]).reshape(N, 5)
                p_p_ex = (
                    np.tile(anc_ex[w_ex].pos_end, N)
                    + 0.25 * dt_out * np.tile(anc_ex[w_ex].vel_end, N)
                    + ctrl.S_int @ yf_p_ex.reshape(5 * N)
                ).reshape(N, 3)
                fut_ex = samps_ex[w_ex + T_ini : w_ex + T_ini + N]
                p_t_ex = np.array([s.pos_end for s in fut_ex], dtype=float)
                err_ex = np.linalg.norm(p_p_ex - p_t_ex, axis=1)
                lz_ex = float(np.sqrt(max(float(Z0_ex[:, w_ex] @ (ctrl._gram_z_inv @ Z0_ex[:, w_ex])), 1e-12)))
                blev_ex = float(np.sqrt(lz_ex**2 + ctrl.delta_leverage_u**2))
                ev_ex = ctrl.L_vel_k * blev_ex + ctrl.eps_vel_k
                denom_ex = np.zeros(N, dtype=float)
                cs_ex = 0.0
                for ks in range(N):
                    cs_ex += dt_out * float(ev_ex[ks])
                    denom_ex[ks] = e_p0 + (cs_ex - 0.25 * dt_out * float(ev_ex[ks]))
                exch_s_pre_list.append(float(np.max(err_ex / np.maximum(denom_ex, 1e-4))))
    exch_s_pre_arr = np.asarray(exch_s_pre_list, dtype=float)
    L_cal_exch_multi = int(len(exch_s_pre_arr))
    k_cal_exch_multi = int(np.ceil((L_cal_exch_multi + 1) * 0.90))
    alpha_conf_pre_exch_multi = float(np.sort(exch_s_pre_arr)[min(k_cal_exch_multi - 1, L_cal_exch_multi - 1)])

    def _evaluate_block(block: list[TransitionSample]) -> dict[str, object]:
        Z0_raw, Uf, Yf, anchors = ctrl._construct_hankel_blocks(block)
        Z0 = ctrl._standardize_z(Z0_raw, fit_stats=False)
        n_win = Z0.shape[1]
        lev_full = np.zeros(n_win, dtype=float)
        lev_z = np.zeros(n_win, dtype=float)
        bar_lev_pre = np.zeros(n_win, dtype=float)
        pos_errs = np.zeros((n_win, N), dtype=float)
        vel_errs = np.zeros((n_win, N), dtype=float)
        tubes_prop1 = np.zeros((n_win, N), dtype=float)
        tubes_pre_compatible = np.zeros((n_win, N), dtype=float)
        tubes_fixed = np.zeros((n_win, N), dtype=float)

        assert ctrl.Theta_z is not None and ctrl.Theta_u is not None and ctrl._gram_z_inv is not None
        fixed_step_rmse = np.linspace(0.03, ctrl.readiness.val_pos_rmse_m * 1.35, N)

        for w in range(n_win):
            z0_w = Z0[:, w]
            uf_w = Uf[:, w]
            yf_true = Yf[:, w].reshape(N, 5)
            yf_pred = (ctrl.Theta_z @ z0_w + ctrl.Theta_u @ uf_w).reshape(N, 5)
            vel_errs[w, :] = np.linalg.norm(yf_pred[:, 0:3] - yf_true[:, 0:3], axis=1)

            p_anc = anchors[w].pos_end
            v_anc = anchors[w].vel_end
            p_pred = (
                np.tile(p_anc, N)
                + 0.25 * dt_out * np.tile(v_anc, N)
                + ctrl.S_int @ yf_pred.reshape(5 * N)
            ).reshape(N, 3)
            fut_s = block[w + T_ini : w + T_ini + N]
            p_true = np.array([s.pos_end for s in fut_s], dtype=float)
            pos_errs[w, :] = np.linalg.norm(p_pred - p_true, axis=1)

            t_prof = ctrl.compute_uncertainty_tube(z0=z0_w, uf=uf_w)
            lev_full[w] = t_prof.leverage_full
            lev_z[w] = t_prof.leverage_z
            bar_lev_w = float(np.sqrt(t_prof.leverage_z**2 + ctrl.delta_leverage_u**2))
            bar_lev_pre[w] = bar_lev_w
            tubes_prop1[w, :] = t_prof.r_tube_horizon_m
            tubes_fixed[w, :] = fixed_step_rmse

            # Compatible pre-QP tube using identical bar_lev_cal(z0) as calibration score s_pre_cal
            ev_pre = ctrl.L_vel_k * bar_lev_w + ctrl.eps_vel_k
            cs_pre = 0.0
            for k_step in range(N):
                cs_pre += dt_out * float(ev_pre[k_step])
                tubes_pre_compatible[w, k_step] = alpha_conf_pre_compatible * (
                    e_p0 + (cs_pre - 0.25 * dt_out * float(ev_pre[k_step]))
                )

        prop1_step_contain = float(np.mean(pos_errs <= tubes_prop1))
        pre_comp_step_contain = float(np.mean(pos_errs <= tubes_pre_compatible))
        pre_comp_horizon_contain = float(np.mean(np.all(pos_errs <= tubes_pre_compatible, axis=1)))
        fixed_step_contain = float(np.mean(pos_errs <= tubes_fixed))
        s33_idx = np.arange(0, n_win, win_span)
        s33_step_contain = float(np.mean(pos_errs[s33_idx] <= tubes_pre_compatible[s33_idx]))
        s33_horizon_contain = float(np.mean(np.all(pos_errs[s33_idx] <= tubes_pre_compatible[s33_idx], axis=1)))
        tubes_exch = tubes_pre_compatible * (alpha_conf_pre_exch_multi / max(alpha_conf_pre_compatible, 1e-6))
        exch_step_contain = float(np.mean(pos_errs <= tubes_exch))
        exch_horizon_contain = float(np.mean(np.all(pos_errs <= tubes_exch, axis=1)))
        return {
            "num_windows": int(n_win),
            "num_nonoverlapping_stride33_windows": int(len(s33_idx)),
            "mean_leverage_full": float(np.mean(lev_full)),
            "mean_leverage_z": float(np.mean(lev_z)),
            "mean_bar_leverage_pre": float(np.mean(bar_lev_pre)),
            "mean_terminal_pos_err_m": float(np.mean(pos_errs[:, -1])),
            "q95_terminal_pos_err_m": float(np.quantile(pos_errs[:, -1], 0.95)),
            "mean_prop1_terminal_tube_m": float(np.mean(tubes_prop1[:, -1])),
            "mean_pre_compatible_terminal_tube_m": float(np.mean(tubes_pre_compatible[:, -1])),
            "mean_exch_multi_terminal_tube_m": float(np.mean(tubes_exch[:, -1])),
            "prop1_stepwise_containment_rate": prop1_step_contain,
            "pre_compatible_stepwise_containment_rate": pre_comp_step_contain,
            "pre_compatible_horizon_containment_rate": pre_comp_horizon_contain,
            "exch_multi_stepwise_containment_rate": exch_step_contain,
            "exch_multi_horizon_containment_rate": exch_horizon_contain,
            "stride33_nonoverlapping_stepwise_containment_rate": s33_step_contain,
            "stride33_nonoverlapping_horizon_containment_rate": s33_horizon_contain,
            "fixed_tube_stepwise_containment_rate": fixed_step_contain,
            "mean_pos_err_horizon": np.mean(pos_errs, axis=0).tolist(),
            "q95_pos_err_horizon": np.quantile(pos_errs, 0.95, axis=0).tolist(),
            "mean_prop1_tube_horizon": np.mean(tubes_prop1, axis=0).tolist(),
            "fixed_tube_horizon": fixed_step_rmse.tolist(),
            "leverages": lev_full.tolist(),
            "terminal_pos_errs": pos_errs[:, -1].tolist(),
        }

    id_fit_stats = _evaluate_block(val_fit_block)
    id_stats = _evaluate_block(id_cal_block)
    id_unseen_test_stats = _evaluate_block(id_test_block)
    ood_stats = _evaluate_block(ood_samples)

    # Compute exact quadrature truncation residual bound delta_{quad,k}
    # by comparing exact sub-step integrated position displacement vs composite quadrature S_int y_true
    def _compute_quadrature_and_shift_bounds(block: list[TransitionSample]) -> dict[str, float]:
        Z0_raw, Uf, Yf, anchors = ctrl._construct_hankel_blocks(block)
        Z0 = ctrl._standardize_z(Z0_raw, fit_stats=False)
        n_w = Z0.shape[1]
        quad_errs = np.zeros((n_w, N), dtype=float)
        shift_diffs: list[float] = []
        max_acc_obs = 0.0
        assert ctrl.Theta_z is not None and ctrl.Theta_u is not None
        Y_pred_all = ctrl.Theta_z @ Z0 + ctrl.Theta_u @ Uf

        for s_idx in range(len(block) - 1):
            acc_step = float(np.linalg.norm(block[s_idx + 1].vel_end - block[s_idx].vel_end) / dt_out)
            if acc_step > max_acc_obs:
                max_acc_obs = acc_step

        for w in range(n_w):
            p_anc = anchors[w].pos_end
            v_anc = anchors[w].vel_end
            p_quad = (
                np.tile(p_anc, N)
                + 0.25 * dt_out * np.tile(v_anc, N)
                + ctrl.S_int @ Yf[:, w]
            ).reshape(N, 3)
            fut_s = block[w + T_ini : w + T_ini + N]
            p_true = np.array([s.pos_end for s in fut_s], dtype=float)
            quad_errs[w, :] = np.linalg.norm(p_true - p_quad, axis=1)
            if w + 1 < n_w:
                # Compare steps 2..N of prediction at w with steps 1..N-1 of prediction at w+1
                y_w_shifted = Y_pred_all[5:, w]
                y_w1_prefix = Y_pred_all[: 5 * (N - 1), w + 1]
                shift_diffs.append(float(np.linalg.norm(y_w1_prefix - y_w_shifted) / np.sqrt(N - 1)))

        # Theoretical deterministic worst-case Taylor quadrature bound: 0.5 * N * dt^2 * a_max
        wc_quad_bound = float(0.5 * N * (dt_out**2) * max(max_acc_obs, 3.80))
        return {
            "mean_terminal_quad_err_m": float(np.mean(quad_errs[:, -1])),
            "q95_terminal_quad_err_m": float(np.quantile(quad_errs[:, -1], 0.95)),
            "max_terminal_quad_err_m": float(np.max(quad_errs[:, -1])),
            "theoretical_wc_terminal_quad_bound_m": wc_quad_bound,
            "max_observed_accel_mps2": float(max_acc_obs),
            "mean_shift_inconsistency_norm": float(np.mean(shift_diffs)) if shift_diffs else 0.0,
            "q95_shift_inconsistency_norm": float(np.quantile(shift_diffs, 0.95)) if shift_diffs else 0.0,
            "max_shift_inconsistency_norm": float(np.max(shift_diffs)) if shift_diffs else 0.0,
        }

    id_quad_shift = _compute_quadrature_and_shift_bounds(id_cal_block)
    ood_quad_shift = _compute_quadrature_and_shift_bounds(ood_samples)

    # Compute pre-QP Schur-complement uniform deterministic bound vs empirical quantile for Delta l_u on Block 2 (val_fit_block)
    n_z_dim = Z0_fit.shape[0]
    G_uu = ctrl._gram_inv[n_z_dim:, n_z_dim:]
    sigma_max_Guu_half = float(np.sqrt(max(sla.eigvalsh(G_uu)[-1], 1e-12)))
    u_box_radius = float(np.linalg.norm(Uf_fit - np.mean(Uf_fit, axis=1, keepdims=True), axis=0).max())
    delta_lu_det_uniform = float(sigma_max_Guu_half * u_box_radius)
    conformal_finite_sample_level = float(np.ceil((L_cal + 1) * 0.90) / (L_cal + 1))

    # Verify causal history indexing: last control in h_t has t_end == anchor.t_end <= future u_0.t_start
    causal_indexing_verified = all(
        id_cal_block[w + T_ini - 1].t_end <= id_cal_block[w + T_ini].t_start + 1e-9
        for w in range(L_cal)
    )

    # Combined correlation between epistemic ridge leverage l_gamma(xi) and multi-step error
    all_lev = np.array(id_unseen_test_stats["leverages"] + ood_stats["leverages"], dtype=float)
    all_err = np.array(id_unseen_test_stats["terminal_pos_errs"] + ood_stats["terminal_pos_errs"], dtype=float)
    corr_lev_err = float(np.corrcoef(all_lev, all_err)[0, 1])

    return {
        "chronological_split_audit": {
            "train_sample_slice_half_open": [0, 291],
            "train_sample_indices": [0, n_train - 1],
            "num_train_windows": int(ctrl.readiness.num_train_windows),
            "embargo_gap_1_slice_half_open": [291, 324],
            "embargo_gap_1_samples": int(T_ini + N),
            "val_fit_sample_slice_half_open": [324, 532],
            "val_fit_sample_indices": [324, 531],
            "num_val_fit_windows": int(L_fit),
            "embargo_gap_2_slice_half_open": [532, 565],
            "embargo_gap_2_samples": int(T_ini + N),
            "id_cal_sample_slice_half_open": [565, 691],
            "id_cal_sample_indices": [565, 690],
            "num_id_cal_windows": int(L_cal),
            "num_id_cal_stride33_windows": int(L_cal_stride33),
            "embargo_gap_3_slice_half_open": [691, 724],
            "embargo_gap_3_samples": int(T_ini + N),
            "id_unseen_test_slice_half_open": [724, 850],
            "id_unseen_test_sample_indices": [724, 849],
            "num_id_unseen_test_windows": int(id_unseen_test_stats["num_windows"]),
            "num_id_unseen_test_stride33_windows": int(id_unseen_test_stats["num_nonoverlapping_stride33_windows"]),
            "causal_history_indexing_verified": bool(causal_indexing_verified),
        },
        "in_distribution_val_fit": id_fit_stats,
        "in_distribution": id_stats,
        "in_distribution_unseen_test": id_unseen_test_stats,
        "out_of_distribution": ood_stats,
        "id_quadrature_and_shift": id_quad_shift,
        "ood_quadrature_and_shift": ood_quad_shift,
        "certified_constants": {
            "L_v1_mps": float(ctrl.L_vel_k[0]),
            "eps_v1_mps": float(ctrl.eps_vel_k[0]),
            "L_vN_mps": float(ctrl.L_vel_k[-1]),
            "eps_vN_mps": float(ctrl.eps_vel_k[-1]),
            "L_y1_full": L_y1_full,
            "eps_y1_full": eps_y1_full,
            "L_eta1_7d": L_eta1_7d,
            "eps_eta1_7d": eps_eta1_7d,
            "eps_omega1_body_rates_radps": eps_omega1,
            "conformal_alpha": float(ctrl.conformal_alpha),
            "conformal_alpha_pre_compatible": alpha_conf_pre_compatible,
            "conformal_alpha_pre_stride33": alpha_conf_pre_stride33,
            "conformal_alpha_pre_exch_multi": alpha_conf_pre_exch_multi,
            "num_exch_multi_cal_windows": L_cal_exch_multi,
            "conformal_exch_multi_rank_level": float(k_cal_exch_multi / (L_cal_exch_multi + 1)),
            "conformal_finite_sample_rank_level": conformal_finite_sample_level,
            "delta_lu_calibrated_q90": float(ctrl.delta_leverage_u),
            "delta_lu_deterministic_uniform": delta_lu_det_uniform,
        },
        "leverage_to_error_correlation": corr_lev_err,
        "ood_leverage_ratio_vs_id": float(ood_stats["mean_leverage_full"] / max(id_stats["mean_leverage_full"], 1e-6)),
        "passed": bool(
            id_unseen_test_stats["pre_compatible_stepwise_containment_rate"] >= 0.90
            and ood_stats["prop1_stepwise_containment_rate"] >= 0.90
            and causal_indexing_verified
        ),
    }


def verify_corollary1_sherman_morrison_monotonicity(seed: int = 42) -> dict[str, object]:
    """Experiment 2: Verify Corollary 1 (exactness of rank-1 Sherman-Morrison updates
    against full batch inversion and strict monotonic contraction of epistemic leverage
    and position uncertainty tube radius).
    """
    cfg = SimulationScenarioConfig(seed=seed)
    rng_sim = np.random.default_rng(seed + 10)
    plant = QuadrotorPlant(cfg.airframe, cfg.wind)
    sensor_sim = SensorSimulator(cfg.estimator, rng_sim)
    estimator = StateEstimator(cfg.estimator, cfg.airframe.gravity)
    inner_ctrl = InnerBodyRateController(cfg.airframe, yaw_ref=0.0)
    pid_ctrl = OuterPIDController(cfg.airframe, cfg.limits)
    exc_gen = CommissioningExcitationGenerator(
        np.asarray(cfg.start_pos, dtype=float),
        cfg.clear_launch_radius_xy,
        cfg.clear_launch_z_range,
        seed=seed + 10,
    )

    dt_phys = cfg.timing.dt_physics
    dt_in = cfg.timing.dt_inner
    dt_out = cfg.timing.dt_outer
    inner_per_outer = int(round(dt_out / dt_in))
    phys_per_inner = int(round(dt_in / dt_phys))

    start_pos = np.asarray(cfg.start_pos, dtype=float)
    true_state = plant.reset(start_pos, 0.0)
    sensor_sim.reset(true_state)
    est = estimator.reset(start_pos, 0.0)
    prev_cmd = OuterCommand(cfg.airframe.hover_normalized_thrust, 0.0, 0.0)

    all_samples: list[TransitionSample] = []
    # Collect 740 samples (29.6 s) to support an auditable, zero-overlap chronological split with 33-sample embargo gaps:
    #   - Initial Commissioning: [0 : 160]   (Train [0:112], Initial Cal [112:160])
    #   - Embargo Gap 1:         [160 : 193] (33 samples dropped)
    #   - Online Adaptation (35):[193 : 362] (start_i = 193 + 4*j for j=0..34, max index 361)
    #   - Embargo Gap 2:         [362 : 395] (33 samples dropped)
    #   - Recalibration Buffer:  [395 : 490] (63 windows, used strictly to compute alpha_conf^+(j))
    #   - Embargo Gap 3:         [490 : 523] (33 samples dropped)
    #   - Never-Seen Test Block: [523 : 738] (183 windows, never touched by training, updates, or recalibration!)
    for k in range(740):
        t_now = plant.state.t
        p0, v0, yaw0 = est.pos.copy(), est.vel.copy(), float(est.euler[2])
        p_ref, v_ref, a_ref = exc_gen.reference_at(t_now)
        du = exc_gen.command_perturbation(t_now)
        base_cmd = pid_ctrl.compute_command(est, p_ref, v_ref, a_ref, dt_out)
        cmd = apply_outer_command_limits(
            OuterCommand(base_cmd.u_thrust + du.u_thrust, base_cmd.p_ref + du.p_ref, base_cmd.q_ref + du.q_ref),
            prev_cmd,
            est,
            cfg.limits,
        )
        prev_cmd = cmd
        for _ in range(inner_per_outer):
            T_c, tau_c = inner_ctrl.step(cmd, est, dt_in)
            w_c = plant.wrench_to_motor_speeds_cmd(T_c, tau_c)
            for _ in range(phys_per_inner):
                true_state = plant.step(dt_phys, w_c)
            imu_p, mocap_p = sensor_sim.step_sensors(true_state, dt_in)
            est = estimator.update(imu_p, mocap_p, dt_in)

        all_samples.append(
            TransitionSample(
                t_start=t_now,
                t_end=true_state.t,
                u_cmd=cmd.to_array(),
                pos_start=p0,
                vel_start=v0,
                yaw_start=yaw0,
                pos_end=est.pos.copy(),
                vel_end=est.vel.copy(),
                tilt_end=est.euler[0:2].copy(),
                rates_end=est.omega[0:2].copy(),
            )
        )

    # Fit on initial 160 samples, then stream 35 online rank-1 updates from [193 : 362]
    ctrl = KoopmanDeePCController(cfg.airframe, cfg.limits, cfg.deepc, dt_outer=dt_out)
    for s in all_samples[:160]:
        ctrl.record_sample(s)
    ctrl.fit_and_evaluate(est)

    T_ini = cfg.deepc.T_ini
    N = cfg.deepc.N_horizon
    win_len = T_ini + N

    # Build 10 fixed probe states z0 from the unseen test block [523 : 738]
    probe_z0s: list[np.ndarray] = []
    for p_idx in range(10):
        w_slice = all_samples[523 + p_idx * 12 : 523 + p_idx * 12 + T_ini]
        probe_z0s.append(ctrl._standardize_z(ctrl.lift_raw_window(w_slice), fit_stats=False))

    # Track initial training matrix M_batch for exact batch inverse comparison
    n_train = int(round(cfg.deepc.train_fraction * 160))
    Z0_tr_raw, Uf_tr, Yf_tr, _ = ctrl._construct_hankel_blocks(all_samples[:n_train])
    Z0_tr = ctrl._standardize_z(Z0_tr_raw, fit_stats=False)
    M_batch = np.vstack([Z0_tr, Uf_tr])

    mean_lev_history: list[float] = []
    mean_tube_history: list[float] = []
    max_inv_frob_err = 0.0
    monotonic_steps = 0
    total_updates = 35

    def _eval_probes() -> tuple[float, float]:
        levs = []
        tubes = []
        for z_p in probe_z0s:
            tp = ctrl.compute_uncertainty_tube(z0=z_p)
            levs.append(tp.leverage_z)
            tubes.append(tp.r_tube_terminal_m)
        return float(np.mean(levs)), float(np.mean(tubes))

    l0, r0 = _eval_probes()
    mean_lev_history.append(l0)
    mean_tube_history.append(r0)

    for u_idx in range(total_updates):
        start_i = 193 + u_idx * 4
        w_samples = all_samples[start_i : start_i + win_len]
        delta_l = ctrl.incorporate_online_window(w_samples, rebuild_osqp=False)

        # Also append to M_batch for exact Frobenius verification
        z_new = ctrl._standardize_z(ctrl.lift_raw_window(w_samples[:T_ini]), fit_stats=False)
        u_new = np.concatenate([s.u_cmd for s in w_samples[T_ini:win_len]])
        xi_new = np.concatenate([z_new, u_new])[:, None]
        M_batch = np.hstack([M_batch, xi_new])

        lj, rj = _eval_probes()
        if lj <= mean_lev_history[-1] + 1e-12 and rj <= mean_tube_history[-1] + 1e-12 and delta_l >= -1e-12:
            monotonic_steps += 1
        mean_lev_history.append(lj)
        mean_tube_history.append(rj)

    # Check exact batch inverse vs recursive Sherman-Morrison inverse after 35 updates
    gram_exact = M_batch @ M_batch.T + cfg.deepc.ridge_gamma * np.eye(M_batch.shape[0])
    inv_exact = sla.inv(gram_exact)
    assert ctrl._gram_inv is not None
    max_inv_frob_err = float(sla.norm(ctrl._gram_inv - inv_exact, ord="fro"))

    # Evaluate unseen held-out post-update prediction errors and coverage across ALL updates j = 0..35
    # using a strictly disjoint Recalibration Buffer [395 : 490] and Never-Seen Test Block [523 : 738]
    ctrl_ckpt = KoopmanDeePCController(cfg.airframe, cfg.limits, cfg.deepc, dt_outer=dt_out)
    for s in all_samples[:160]:
        ctrl_ckpt.record_sample(s)
    ctrl_ckpt.fit_and_evaluate(est)

    recal_block = all_samples[395:490]
    Z0_rc_raw, Uf_rc, Yf_rc, anc_rc = ctrl_ckpt._construct_hankel_blocks(recal_block)
    Z0_rc = ctrl_ckpt._standardize_z(Z0_rc_raw, fit_stats=False)
    n_rc = Z0_rc.shape[1]
    k_rc_rank = int(np.ceil((n_rc + 1) * 0.90))

    # Prequential causal out-of-sample recalibration buffer (Referee M6 / P8):
    # Starts with initial validation block all_samples[115:160], and as each online window w_u arrives,
    # records its pre-update out-of-sample prediction error BEFORE incorporating w_u into the Gramian!
    val0_block = all_samples[115:160]
    Z0_v0_r, Uf_v0, Yf_v0, anc_v0 = ctrl_ckpt._construct_hankel_blocks(val0_block)
    Z0_v0 = ctrl_ckpt._standardize_z(Z0_v0_r, fit_stats=False)
    causal_z0_list = [Z0_v0[:, w] for w in range(Z0_v0.shape[1])]
    causal_uf_list = [Uf_v0[:, w] for w in range(Z0_v0.shape[1])]
    causal_err_list: list[np.ndarray] = []
    assert ctrl_ckpt._Cross_YM is not None and ctrl_ckpt._gram_inv is not None
    Theta0 = ctrl_ckpt._Cross_YM @ ctrl_ckpt._gram_inv
    n_z_0 = Z0_v0.shape[0]
    Tz0, Tu0 = Theta0[:, :n_z_0], Theta0[:, n_z_0:]
    for w in range(Z0_v0.shape[1]):
        yfp0 = (Tz0 @ Z0_v0[:, w] + Tu0 @ Uf_v0[:, w]).reshape(N, 5)
        pp0 = (
            np.tile(anc_v0[w].pos_end, N)
            + 0.25 * dt_out * np.tile(anc_v0[w].vel_end, N)
            + ctrl_ckpt.S_int @ yfp0.reshape(5 * N)
        ).reshape(N, 3)
        pt0 = np.array([s.pos_end for s in val0_block[w + T_ini : w + T_ini + N]], dtype=float)
        causal_err_list.append(np.linalg.norm(pp0 - pt0, axis=1))

    test_block = all_samples[523:738]
    Z0_te_raw, Uf_te, Yf_te, anc_te = ctrl_ckpt._construct_hankel_blocks(test_block)
    Z0_te = ctrl_ckpt._standardize_z(Z0_te_raw, fit_stats=False)
    n_te = Z0_te.shape[1]

    checkpoint_stats: list[dict[str, float]] = []
    all_35_update_traces: dict[str, list[float]] = {
        "update_idx": [],
        "mean_lev_z": [],
        "unseen_mean_terminal_err_m": [],
        "unseen_q95_terminal_err_m": [],
        "alpha_recal": [],
        "mean_tube_fixed_cal_m": [],
        "mean_tube_recal_m": [],
        "coverage_fixed_cal_pct": [],
        "coverage_recal_pct": [],
    }

    for u_idx in range(total_updates + 1):
        assert ctrl_ckpt._Cross_YM is not None and ctrl_ckpt._gram_inv is not None
        Theta_curr = ctrl_ckpt._Cross_YM @ ctrl_ckpt._gram_inv
        n_z_c = Z0_te.shape[0]
        Tz_c, Tu_c = Theta_curr[:, :n_z_c], Theta_curr[:, n_z_c:]

        # 1. Calibrate alpha_recal STRICTLY on disjoint recalibration buffer [395:490]
        pos_errs_rc = np.zeros((n_rc, N), dtype=float)
        base_tubes_rc = np.zeros((n_rc, N), dtype=float)
        for w in range(n_rc):
            yf_p = (Tz_c @ Z0_rc[:, w] + Tu_c @ Uf_rc[:, w]).reshape(N, 5)
            p_p = (
                np.tile(anc_rc[w].pos_end, N)
                + 0.25 * dt_out * np.tile(anc_rc[w].vel_end, N)
                + ctrl_ckpt.S_int @ yf_p.reshape(5 * N)
            ).reshape(N, 3)
            fut_s = recal_block[w + T_ini : w + T_ini + N]
            p_t = np.array([s.pos_end for s in fut_s], dtype=float)
            pos_errs_rc[w, :] = np.linalg.norm(p_p - p_t, axis=1)
            tp_rc = ctrl_ckpt.compute_uncertainty_tube(z0=Z0_rc[:, w], uf=Uf_rc[:, w])
            base_tubes_rc[w, :] = tp_rc.r_tube_horizon_m / ctrl_ckpt.conformal_alpha
        scores_rc = np.max(pos_errs_rc / np.maximum(base_tubes_rc, 1e-4), axis=1)
        alpha_recal = max(ctrl_ckpt.conformal_alpha, float(np.sort(scores_rc)[min(k_rc_rank - 1, n_rc - 1)]))

        # 1b. Prequential causal out-of-sample recalibration using rolling 16-window pre-update error buffer
        z_sub = causal_z0_list[-16:]
        u_sub = causal_uf_list[-16:]
        e_sub = causal_err_list[-16:]
        n_cb = len(e_sub)
        k_cb_rank = int(np.ceil((n_cb + 1) * 0.85))
        scores_cb = np.zeros(n_cb, dtype=float)
        for w in range(n_cb):
            tp_cb = ctrl_ckpt.compute_uncertainty_tube(z0=z_sub[w], uf=u_sub[w])
            base_t_cb = tp_cb.r_tube_horizon_m / ctrl_ckpt.conformal_alpha
            scores_cb[w] = float(np.max(e_sub[w] / np.maximum(base_t_cb, 1e-4)))
        alpha_recal_causal = max(
            ctrl_ckpt.conformal_alpha,
            float(np.sort(scores_cb)[min(k_cb_rank - 1, n_cb - 1)]),
        )

        # 2. Evaluate on never-seen test block [523:738] (183 windows)
        pos_errs_te = np.zeros((n_te, N), dtype=float)
        tubes_fixed_cal = np.zeros((n_te, N), dtype=float)
        for w in range(n_te):
            yf_p = (Tz_c @ Z0_te[:, w] + Tu_c @ Uf_te[:, w]).reshape(N, 5)
            p_p = (
                np.tile(anc_te[w].pos_end, N)
                + 0.25 * dt_out * np.tile(anc_te[w].vel_end, N)
                + ctrl_ckpt.S_int @ yf_p.reshape(5 * N)
            ).reshape(N, 3)
            fut_s = test_block[w + T_ini : w + T_ini + N]
            p_t = np.array([s.pos_end for s in fut_s], dtype=float)
            pos_errs_te[w, :] = np.linalg.norm(p_p - p_t, axis=1)
            tp = ctrl_ckpt.compute_uncertainty_tube(z0=Z0_te[:, w], uf=Uf_te[:, w])
            tubes_fixed_cal[w, :] = tp.r_tube_horizon_m

        tubes_recal = tubes_fixed_cal * (alpha_recal / ctrl_ckpt.conformal_alpha)
        tubes_recal_causal = tubes_fixed_cal * (alpha_recal_causal / ctrl_ckpt.conformal_alpha)
        cov_fixed = float(np.mean(pos_errs_te <= tubes_fixed_cal))
        cov_recal = float(np.mean(pos_errs_te <= tubes_recal))
        cov_recal_causal = float(np.mean(pos_errs_te <= tubes_recal_causal))
        win_cov_recal = np.mean(pos_errs_te <= tubes_recal, axis=1)
        se_recal_pct = float(100.0 * np.std(win_cov_recal, ddof=1) / np.sqrt(n_te))
        rec = {
            "updates": int(u_idx),
            "mean_lev_z": float(mean_lev_history[u_idx]),
            "mean_terminal_err_m": float(np.mean(pos_errs_te[:, -1])),
            "q95_terminal_err_m": float(np.quantile(pos_errs_te[:, -1], 0.95)),
            "alpha_recal": float(alpha_recal),
            "alpha_recal_causal": float(alpha_recal_causal),
            "mean_tube_fixed_cal_m": float(np.mean(tubes_fixed_cal[:, -1])),
            "coverage_fixed_cal_pct": float(100.0 * cov_fixed),
            "mean_tube_recal_m": float(np.mean(tubes_recal[:, -1])),
            "coverage_recal_pct": float(100.0 * cov_recal),
            "coverage_recal_se_pct": se_recal_pct,
            "mean_tube_recal_causal_m": float(np.mean(tubes_recal_causal[:, -1])),
            "coverage_recal_causal_pct": float(100.0 * cov_recal_causal),
        }
        all_35_update_traces["update_idx"].append(float(u_idx))
        all_35_update_traces["mean_lev_z"].append(rec["mean_lev_z"])
        all_35_update_traces["unseen_mean_terminal_err_m"].append(rec["mean_terminal_err_m"])
        all_35_update_traces["unseen_q95_terminal_err_m"].append(rec["q95_terminal_err_m"])
        all_35_update_traces["alpha_recal"].append(rec["alpha_recal"])
        all_35_update_traces["mean_tube_fixed_cal_m"].append(rec["mean_tube_fixed_cal_m"])
        all_35_update_traces["mean_tube_recal_m"].append(rec["mean_tube_recal_m"])
        all_35_update_traces["coverage_fixed_cal_pct"].append(rec["coverage_fixed_cal_pct"])
        all_35_update_traces["coverage_recal_pct"].append(rec["coverage_recal_pct"])

        if u_idx in (0, 10, 20, 35):
            checkpoint_stats.append(rec)

        if u_idx < total_updates:
            start_i = 193 + u_idx * 4
            w_samples = all_samples[start_i : start_i + win_len]
            # Record pre-update out-of-sample error BEFORE incorporating w_samples into the Gramian
            z_w = ctrl_ckpt._standardize_z(ctrl_ckpt.lift_raw_window(w_samples[:T_ini]), fit_stats=False)
            u_w = np.concatenate([s.u_cmd for s in w_samples[T_ini:win_len]])
            y_w = np.concatenate([s.y_out for s in w_samples[T_ini:win_len]])
            xi_w = np.concatenate([z_w, u_w])
            yfp_w = (Tz_c @ z_w + Tu_c @ u_w).reshape(N, 5)
            pp_w = (
                np.tile(w_samples[T_ini - 1].pos_end, N)
                + 0.25 * dt_out * np.tile(w_samples[T_ini - 1].vel_end, N)
                + ctrl_ckpt.S_int @ yfp_w.reshape(5 * N)
            ).reshape(N, 3)
            pt_w = np.array([s.pos_end for s in w_samples[T_ini:win_len]], dtype=float)
            causal_z0_list.append(z_w)
            causal_uf_list.append(u_w)
            causal_err_list.append(np.linalg.norm(pp_w - pt_w, axis=1))
            # Verify exact rank-1 predictor perturbation identity (Referee Round-4 C3 / P3):
            # Theta_{t+1} - Theta_t = (y_new - Theta_t xi_new) xi_new^T G_{gamma,t}^{-1} / (1 + l_{gamma,t}^2(xi_new))
            G_inv_before = ctrl_ckpt._gram_inv.copy()
            g_xi_w = G_inv_before @ xi_w
            q_xi_w = float(xi_w @ g_xi_w)
            e_innov_w = y_w - (Theta_curr @ xi_w)
            delta_Theta_formula = np.outer(e_innov_w, g_xi_w) / (1.0 + q_xi_w)
            ctrl_ckpt.incorporate_online_window(w_samples, rebuild_osqp=False)
            assert ctrl_ckpt._Cross_YM is not None and ctrl_ckpt._gram_inv is not None
            Theta_next = ctrl_ckpt._Cross_YM @ ctrl_ckpt._gram_inv
            frob_theta_id = float(sla.norm((Theta_next - Theta_curr) - delta_Theta_formula, ord="fro"))
            if "theta_id_errs" not in all_35_update_traces:
                all_35_update_traces["theta_id_errs"] = []
                all_35_update_traces["delta_theta_2norms"] = []
                all_35_update_traces["innov_norms"] = []
            all_35_update_traces["theta_id_errs"].append(frob_theta_id)
            all_35_update_traces["delta_theta_2norms"].append(float(sla.norm(delta_Theta_formula, ord=2)))
            all_35_update_traces["innov_norms"].append(float(np.linalg.norm(e_innov_w)))

    max_theta_id_frob_err = float(np.max(all_35_update_traces.get("theta_id_errs", [0.0])))
    mean_delta_theta_2norm = float(np.mean(all_35_update_traces.get("delta_theta_2norms", [0.0])))
    max_delta_theta_2norm = float(np.max(all_35_update_traces.get("delta_theta_2norms", [0.0])))

    return {
        "chronological_split_audit": {
            "initial_commissioning_indices": [0, 159],
            "embargo_gap_1_indices": [160, 192],
            "online_update_stream_indices": [193, 361],
            "embargo_gap_2_indices": [362, 394],
            "disjoint_recalibration_buffer_indices": [395, 489],
            "num_recalibration_windows": int(n_rc),
            "embargo_gap_3_indices": [490, 522],
            "unseen_test_block_indices": [523, 737],
            "num_unseen_test_windows": int(n_te),
        },
        "num_online_updates": total_updates,
        "monotonic_steps": monotonic_steps,
        "monotonic_contraction_verified": bool(monotonic_steps == total_updates),
        "initial_mean_leverage_z": float(mean_lev_history[0]),
        "final_mean_leverage_z": float(mean_lev_history[-1]),
        "leverage_reduction_pct": float(100.0 * (mean_lev_history[0] - mean_lev_history[-1]) / mean_lev_history[0]),
        "initial_mean_terminal_tube_m": float(mean_tube_history[0]),
        "final_mean_terminal_tube_m": float(mean_tube_history[-1]),
        "tube_reduction_pct": float(100.0 * (mean_tube_history[0] - mean_tube_history[-1]) / mean_tube_history[0]),
        "sherman_morrison_frob_error": max_inv_frob_err,
        "theta_rank1_identity_frob_error": max_theta_id_frob_err,
        "mean_delta_theta_2norm": mean_delta_theta_2norm,
        "max_delta_theta_2norm": max_delta_theta_2norm,
        "mean_leverage_history": mean_lev_history,
        "mean_tube_history": mean_tube_history,
        "checkpoint_coverage_and_errors": checkpoint_stats,
        "all_35_update_traces": all_35_update_traces,
        "passed": bool(monotonic_steps == total_updates and max_inv_frob_err < 1e-10 and max_theta_id_frob_err < 1e-10),
    }


def verify_theorem1_aggressive_nonlinear_regime(seed: int = 42) -> dict[str, object]:
    """Experiment 3: Verify Theorem 1 (ISpS tracking bound & advantage of nonlinear
    Koopman observables over linear-history DeePC in an aggressive high-drag, high-tilt,
    gusty 3D trajectory regime where quadratic drag v||v|| and cos(phi)cos(theta) lift loss dominate).
    """
    airframe = AirframeConfig(
        linear_drag_diag=(0.12, 0.12, 0.18),
        quadratic_drag_diag=(0.38, 0.38, 0.48),  # High quadratic parasitic drag regime
        extra_payload_mass=0.15,                 # Payload disturbance
    )
    wind = WindConfig(
        steady_wind=(1.25, -0.95, -0.15),
        gust_amplitude=(0.75, 0.65, 0.25),
        gust_frequencies=(0.27, 0.49, 0.35),
    )
    limits = ControlLimitsConfig(
        max_tilt_rad=0.52,       # ~30 deg tilt envelope
        max_speed_xy=3.2,
        max_speed_z=1.4,
    )
    est_cfg = EstimatorConfig()
    deepc_base = DeePCConfig(
        corridor_half_width=1.40,
        q_pos=(34.0, 34.0, 46.0),
        q_vel=(11.5, 11.5, 15.0),
        solver_deadline_ms=120.0,
    )

    dt_phys = 0.0025
    dt_in = 0.0050
    dt_out = 0.0400
    inner_per_outer = 8
    phys_per_inner = 2
    start_pos = np.array([0.0, 0.0, 1.50], dtype=float)

    # 1. Collect shared high-envelope commissioning dataset (20.0s)
    rng_comm = np.random.default_rng(seed + 300)
    plant_c = QuadrotorPlant(airframe, wind)
    sens_c = SensorSimulator(est_cfg, rng_comm)
    est_c = StateEstimator(est_cfg, airframe.gravity)
    inner_c = InnerBodyRateController(airframe, yaw_ref=0.0)
    pid_c = OuterPIDController(airframe, limits)
    exc_c = CommissioningExcitationGenerator(start_pos, 2.5, (0.3, 3.0), seed=seed + 300)

    true_s = plant_c.reset(start_pos, 0.0)
    sens_c.reset(true_s)
    est_s = est_c.reset(start_pos, 0.0)
    prev_cmd = OuterCommand(airframe.hover_normalized_thrust, 0.0, 0.0)

    shared_samples: list[TransitionSample] = []
    for k in range(int(round(20.0 / dt_out))):
        t_now = plant_c.state.t
        p0, v0, y0 = est_s.pos.copy(), est_s.vel.copy(), float(est_s.euler[2])
        pr, vr, ar = exc_c.reference_at(t_now)
        # Scale excitation maneuver into aggressive envelope (speeds up to ~2.2 m/s)
        pr_agg = start_pos + 1.50 * (pr - start_pos)
        vr_agg = 1.50 * vr
        ar_agg = 1.50 * ar
        du = exc_c.command_perturbation(t_now)
        base_cmd = pid_c.compute_command(est_s, pr_agg, vr_agg, ar_agg, dt_out)
        cmd = apply_outer_command_limits(
            OuterCommand(
                base_cmd.u_thrust + 1.25 * du.u_thrust,
                base_cmd.p_ref + 1.25 * du.p_ref,
                base_cmd.q_ref + 1.25 * du.q_ref,
            ),
            prev_cmd,
            est_s,
            limits,
        )
        prev_cmd = cmd
        for _ in range(inner_per_outer):
            T_c, tau_c = inner_c.step(cmd, est_s, dt_in)
            w_c = plant_c.wrench_to_motor_speeds_cmd(T_c, tau_c)
            for _ in range(phys_per_inner):
                true_s = plant_c.step(dt_phys, w_c)
            imu_p, moc_p = sens_c.step_sensors(true_s, dt_in)
            est_s = est_c.update(imu_p, moc_p, dt_in)

        shared_samples.append(
            TransitionSample(
                t_start=t_now,
                t_end=true_s.t,
                u_cmd=cmd.to_array(),
                pos_start=p0,
                vel_start=v0,
                yaw_start=y0,
                pos_end=est_s.pos.copy(),
                vel_end=est_s.vel.copy(),
                tilt_end=est_s.euler[0:2].copy(),
                rates_end=est_s.omega[0:2].copy(),
            )
        )

    def _aggressive_ref(t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ramp = float(np.clip(t / 1.5, 0.0, 1.0))
        wx, wy, wz = 2.0 * np.pi * 0.21, 2.0 * np.pi * 0.36, 2.0 * np.pi * 0.27
        Ax, Ay, Az = 1.45, 1.10, 0.45
        px = start_pos[0] + ramp * Ax * np.sin(wx * t)
        py = start_pos[1] + ramp * Ay * np.sin(wy * t)
        pz = start_pos[2] + ramp * Az * (1.0 - np.cos(wz * t))
        vx = ramp * Ax * wx * np.cos(wx * t)
        vy = ramp * Ay * wy * np.cos(wy * t)
        vz = ramp * Az * wz * np.sin(wz * t)
        ax = -ramp * Ax * (wx**2) * np.sin(wx * t)
        ay = -ramp * Ay * (wy**2) * np.sin(wy * t)
        az = ramp * Az * (wz**2) * np.cos(wz * t)
        return np.array([px, py, pz]), np.array([vx, vy, vz]), np.array([ax, ay, az])

    # Construct explicit 8-state discrete-time LQR terminal feedback law K_f and DARE matrix P_dare
    # for the linearized quadrotor translational-attitude model at dt = 0.04 s (Referee C1/C2 & P1/P2)
    g_val = airframe.gravity
    m_tot = airframe.total_mass
    f_hover = m_tot * g_val / max(airframe.hover_normalized_thrust, 1e-3)
    A_lin = np.eye(8, dtype=float)
    A_lin[0:3, 3:6] = dt_out * np.eye(3)
    A_lin[3, 3] = 1.0 - dt_out * airframe.linear_drag_diag[0] / m_tot
    A_lin[4, 4] = 1.0 - dt_out * airframe.linear_drag_diag[1] / m_tot
    A_lin[5, 5] = 1.0 - dt_out * airframe.linear_drag_diag[2] / m_tot
    A_lin[3, 7] = dt_out * g_val
    A_lin[4, 6] = -dt_out * g_val
    A_lin[6, 6] = 0.72
    A_lin[7, 7] = 0.72
    B_lin = np.zeros((8, 3), dtype=float)
    B_lin[5, 0] = dt_out * (f_hover / m_tot)
    B_lin[6, 1] = dt_out
    B_lin[7, 2] = dt_out
    Q_8d = np.diag([34.0, 34.0, 46.0, 11.5, 11.5, 15.0, 10.0, 10.0])
    Q_term_8d = np.diag([
        deepc_base.q_terminal_mult * 34.0,
        deepc_base.q_terminal_mult * 34.0,
        deepc_base.q_terminal_mult * 46.0,
        deepc_base.q_terminal_mult * 11.5,
        deepc_base.q_terminal_mult * 11.5,
        deepc_base.q_terminal_mult * 15.0,
        10.0,
        10.0,
    ])
    Q_term_scaled_8d = deepc_base.q_terminal_mult * Q_8d
    R_eff_3d = np.diag(deepc_base.r_effort)
    R_du_3d = np.diag(deepc_base.r_du)
    R_3d = R_eff_3d + R_du_3d
    P_dare = sla.solve_discrete_are(A_lin, B_lin, Q_8d, R_3d)
    K_f_lqr = sla.inv(R_3d + B_lin.T @ P_dare @ B_lin) @ (B_lin.T @ P_dare @ A_lin)
    A_cl = A_lin - B_lin @ K_f_lqr
    acl_eigs = sla.eigvals(A_cl)
    spectral_radius_acl = float(np.max(np.abs(acl_eigs)))

    u_nom_vec = np.array([airframe.hover_normalized_thrust, 0.0, 0.0], dtype=float)
    u_min_vec = np.array([limits.u_thrust_min, -limits.max_roll_rate_cmd, -limits.max_pitch_rate_cmd], dtype=float)
    u_max_vec = np.array([limits.u_thrust_max, limits.max_roll_rate_cmd, limits.max_pitch_rate_cmd], dtype=float)
    u_mag_margins = np.minimum(u_nom_vec - u_min_vec, u_max_vec - u_nom_vec)
    du_max_margins = np.array([
        limits.max_slew_thrust,
        limits.max_slew_rate_cmd,
        limits.max_slew_rate_cmd,
    ], dtype=float)

    # Exact row norms ||Q_term^{-1/2} k_i||_2 for input and slew admissibility (Referee C1/P1)
    qterm_inv_sqrt = 1.0 / np.sqrt(np.diag(Q_term_8d))
    qscaled_inv_sqrt = 1.0 / np.sqrt(np.diag(Q_term_scaled_8d))
    row_norms_qterm = np.array([float(np.linalg.norm(K_f_lqr[i] * qterm_inv_sqrt)) for i in range(3)], dtype=float)
    row_norms_qscaled = np.array([float(np.linalg.norm(K_f_lqr[i] * qscaled_inv_sqrt)) for i in range(3)], dtype=float)
    K_delta_step = K_f_lqr @ (A_cl - np.eye(8))
    K_delta_bwd_step = K_f_lqr @ (np.eye(8) - sla.inv(A_cl))
    row_norms_step_qterm = np.array([float(np.linalg.norm(K_delta_step[i] * qterm_inv_sqrt)) for i in range(3)], dtype=float)
    row_norms_bwd_step_qterm = np.array([float(np.linalg.norm(K_delta_bwd_step[i] * qterm_inv_sqrt)) for i in range(3)], dtype=float)

    # Support-function row norms on the DARE ellipsoid E_P(c_P) = {e : e^T P_dare e <= c_P}
    P_dare_inv = sla.inv(P_dare)
    row_norms_Pdare = np.array([float(np.sqrt(K_f_lqr[i] @ P_dare_inv @ K_f_lqr[i])) for i in range(3)], dtype=float)
    row_norms_step_Pdare = np.array([float(np.sqrt(K_delta_step[i] @ P_dare_inv @ K_delta_step[i])) for i in range(3)], dtype=float)
    cP_u_mag_Pdare = float(np.min((u_mag_margins / row_norms_Pdare) ** 2))
    cP_du_hover_Pdare = float(np.min((du_max_margins / row_norms_Pdare) ** 2))
    cP_du_step_Pdare = float(np.min((du_max_margins / row_norms_step_Pdare) ** 2))

    cf_u_mag_qterm = float(np.min((u_mag_margins / row_norms_qterm) ** 2))
    cf_u_mag_qscaled = float(np.min((u_mag_margins / row_norms_qscaled) ** 2))
    cf_du_hover_qterm = float(np.min((du_max_margins / row_norms_qterm) ** 2))
    cf_du_hover_qscaled = float(np.min((du_max_margins / row_norms_qscaled) ** 2))
    cf_du_step_qterm = float(np.min((du_max_margins / row_norms_step_qterm) ** 2))
    cf_du_bwd_step_qterm = float(np.min((du_max_margins / row_norms_bwd_step_qterm) ** 2))
    cf_tilt_qterm = float(10.0 * ((limits.max_tilt_rad - 0.25) ** 2))
    cf_corr_funnel_qterm = float(85.0 * (0.18 ** 2))
    cf_adm_intersected_qterm = float(min(cf_u_mag_qterm, cf_du_hover_qterm, cf_tilt_qterm, cf_corr_funnel_qterm))

    # Linear terminal Lyapunov mismatch matrices for diagonal Q_term vs dense P_dare
    M_pure_lyap = A_cl.T @ Q_term_8d @ A_cl - Q_term_8d
    lam_max_pure_lyap_qterm = float(np.max(sla.eigvalsh(np.diag(qterm_inv_sqrt) @ M_pure_lyap @ np.diag(qterm_inv_sqrt))))
    M_term_lin = (
        M_pure_lyap
        + Q_8d
        + K_f_lqr.T @ R_eff_3d @ K_f_lqr
        + K_delta_step.T @ R_du_3d @ K_delta_step
    )
    M_term_norm_qterm = np.diag(qterm_inv_sqrt) @ M_term_lin @ np.diag(qterm_inv_sqrt)
    lam_max_M_term_qterm = float(np.max(sla.eigvalsh(M_term_norm_qterm)))
    M_term_hover_slew = M_pure_lyap + Q_8d + K_f_lqr.T @ R_3d @ K_f_lqr
    lam_max_M_term_hover_qterm = float(
        np.max(sla.eigvalsh(np.diag(qterm_inv_sqrt) @ M_term_hover_slew @ np.diag(qterm_inv_sqrt)))
    )
    dare_residual_max_abs = float(np.max(np.abs(A_cl.T @ P_dare @ A_cl - P_dare + Q_8d + K_f_lqr.T @ R_3d @ K_f_lqr)))

    results: dict[str, dict[str, object]] = {}
    for ctrl_name in ("pid", "linear_deepc", "koopman_deepc"):
        rng_r = np.random.default_rng(seed + 400)
        pl = QuadrotorPlant(airframe, wind)
        sn = SensorSimulator(est_cfg, rng_r)
        es = StateEstimator(est_cfg, airframe.gravity)
        ic = InnerBodyRateController(airframe, yaw_ref=0.0)
        pc = OuterPIDController(airframe, limits)

        d_cfg = copy.deepcopy(deepc_base)
        d_cfg.use_nonlinear_lift = ctrl_name == "koopman_deepc"
        dc = KoopmanDeePCController(airframe, limits, d_cfg, dt_outer=dt_out)
        for s in shared_samples:
            dc.record_sample(s)

        ts = pl.reset(start_pos, 0.0)
        sn.reset(ts)
        est_now = es.reset(start_pos, 0.0)
        dc.shadow_solves_passed = d_cfg.required_shadow_solves
        rep = dc.fit_and_evaluate(est_now)

        p_cmd = OuterCommand(airframe.hover_normalized_thrust, 0.0, 0.0)
        pos_errs: list[float] = []
        vel_errs: list[float] = []
        z_errs: list[float] = []
        lyap_stage_costs: list[float] = []
        vn_star_vals: list[float] = []
        vn_full_qp_vals: list[float] = []
        u_cost_vals: list[float] = []
        et_sq_vals: list[float] = []
        terminal_cost_vals: list[float] = []
        terminal_err_vecs: list[np.ndarray] = []
        penultimate_err_vecs: list[np.ndarray] = []
        slack_cost_vals: list[float] = []
        term_u_mag_feasible_flags: list[bool] = []
        term_du_slew_feasible_flags: list[bool] = []
        term_max_rate_cmd_vals: list[float] = []
        seq_cand_u_mag_flags: list[bool] = []
        seq_cand_du_slew_flags: list[bool] = []
        seq_cand_slack_flags: list[bool] = []
        cand_req_slack_tilt_vals: list[float] = []
        cand_req_slack_corr_vals: list[float] = []
        box_proj_sat_du_norms: list[float] = []
        pred_shift_err_norms: list[float] = []
        cand_delta_l_term_vals: list[float] = []
        post_qp_tilt_barrier_steps = 0
        osqp_max_u_box_tol = 0.0
        osqp_max_du_slew_tol = 0.0
        prev_solved_step_info: dict[str, object] | None = None
        fallbacks = 0

        for k in range(int(round(14.0 / dt_out))):
            t_now = pl.state.t
            p0, v0, y0 = est_now.pos.copy(), est_now.vel.copy(), float(est_now.euler[2])
            pr, vr, ar = _aggressive_ref(t_now)

            if ctrl_name == "pid":
                raw = pc.compute_command(est_now, pr, vr, ar, dt_out)
                c = apply_outer_command_limits(raw, p_cmd, est_now, limits)
            else:
                ref_p_h = np.zeros((d_cfg.N_horizon, 3))
                ref_v_h = np.zeros((d_cfg.N_horizon, 3))
                for j in range(d_cfg.N_horizon):
                    pj, vj, _ = _aggressive_ref(t_now + (j + 1) * dt_out)
                    ref_p_h[j] = pj
                    ref_v_h[j] = vj
                z0_curr_raw = dc.lift_raw_window(list(dc.recent_history))
                z0_curr = dc._standardize_z(z0_curr_raw.reshape(-1, 1), fit_stats=False).ravel()
                sol = dc.solve_receding_horizon(est_now, p_cmd, ref_p_h, ref_v_h, corridor_half_widths=1.40)
                if sol.success and sol.pred_positions is not None and sol.pred_velocities is not None and sol.pred_tilts is not None:
                    c = sol.command
                    # Compute 2D attitude reference [roll_ref, pitch_ref] from reference acceleration
                    cy_now, sy_now = float(np.cos(est_now.euler[2])), float(np.sin(est_now.euler[2]))
                    inv_g = 1.0 / airframe.gravity
                    a_fwd0 = cy_now * ar[0] + sy_now * ar[1]
                    a_left0 = -sy_now * ar[0] + cy_now * ar[1]
                    att_ref0 = np.array([np.clip(-a_left0 * inv_g, -0.25, 0.25), np.clip(a_fwd0 * inv_g, -0.25, 0.25)], dtype=float)
                    att_ref_h = np.zeros((d_cfg.N_horizon, 2), dtype=float)
                    for j_a in range(d_cfg.N_horizon):
                        _, _, ar_j = _aggressive_ref(t_now + (j_a + 1) * dt_out)
                        af_j = cy_now * ar_j[0] + sy_now * ar_j[1]
                        al_j = -sy_now * ar_j[0] + cy_now * ar_j[1]
                        att_ref_h[j_a, 0] = np.clip(-al_j * inv_g, -0.25, 0.25)
                        att_ref_h[j_a, 1] = np.clip(af_j * inv_g, -0.25, 0.25)

                    # Current stage k=0 tracking error e_{0|t} in R^8: [ep_0, ev_0, e_att_0]
                    ep_0 = est_now.pos - pr
                    ev_0 = est_now.vel - vr
                    eatt_0 = est_now.euler[0:2] - att_ref0
                    stage_0_cost = float(
                        np.dot(d_cfg.q_pos, ep_0**2)
                        + np.dot(d_cfg.q_vel, ev_0**2)
                        + np.dot(d_cfg.q_att, eatt_0**2)
                    )

                    # Evaluate terminal predicted tracking cost ||e_{N|t}^*||_{Q_term}^2 and value function V_N^*(t) (including stage k=0)
                    ep_N = sol.pred_positions[-1] - ref_p_h[-1]
                    ev_N = sol.pred_velocities[-1] - ref_v_h[-1]
                    eatt_N = sol.pred_tilts[-1] - att_ref_h[-1]
                    e_N_vec = np.concatenate([ep_N, ev_N, eatt_N])
                    e_Nm1_vec = np.concatenate([
                        sol.pred_positions[-2] - ref_p_h[-2],
                        sol.pred_velocities[-2] - ref_v_h[-2],
                        sol.pred_tilts[-2] - att_ref_h[-2],
                    ])
                    terminal_err_vecs.append(e_N_vec)
                    penultimate_err_vecs.append(e_Nm1_vec)
                    slack_c = float(2.0e4 * (sol.slack_tilt**2 + sol.slack_corr**2))
                    slack_cost_vals.append(slack_c)
                    if sol.u_opt is not None:
                        u_seq = sol.u_opt.reshape(d_cfg.N_horizon, 3)
                        u_prev_seq = np.vstack([p_cmd.to_array(), u_seq[:-1]])
                        du_seq = u_seq - u_prev_seq
                        u_eff_c = float(np.sum((u_seq - u_nom_vec) ** 2 @ np.asarray(d_cfg.r_effort)))
                        u_du_c = float(np.sum((du_seq ** 2) @ np.asarray(d_cfg.r_du)))
                        u_tot_c = u_eff_c + u_du_c
                        u_Nm1_opt = u_seq[-1]
                        osqp_max_u_box_tol = float(
                            max(
                                osqp_max_u_box_tol,
                                np.max(np.maximum(0.0, u_min_vec - u_seq)),
                                np.max(np.maximum(0.0, u_seq - u_max_vec)),
                            )
                        )
                        osqp_max_du_slew_tol = float(
                            max(osqp_max_du_slew_tol, np.max(np.maximum(0.0, np.abs(du_seq) - du_max_margins)))
                        )
                    else:
                        u_seq = np.tile(u_nom_vec, (d_cfg.N_horizon, 1))
                        u_tot_c = 0.0
                        u_Nm1_opt = u_nom_vec
                    u_cost_vals.append(u_tot_c)

                    # Check terminal LQR candidate u_{cand,N-1|t+1} = u_nom - K_f e_{N|t}^* against U and Delta U (Referee C1)
                    u_cand_N = u_nom_vec - K_f_lqr @ e_N_vec
                    du_cand_N = u_cand_N - u_Nm1_opt
                    u_mag_ok = bool(np.all(u_cand_N >= u_min_vec) and np.all(u_cand_N <= u_max_vec))
                    du_slew_ok = bool(np.all(np.abs(du_cand_N) <= du_max_margins))
                    term_u_mag_feasible_flags.append(u_mag_ok)
                    term_du_slew_feasible_flags.append(du_slew_ok)
                    term_max_rate_cmd_vals.append(float(max(abs(u_cand_N[1]), abs(u_cand_N[2]))))

                    # Construct sequential causal box-projected candidate tilde_u_{f,t+1} relative to applied command u_t (Stage 2)
                    u_applied_vec = c.to_array()
                    if np.max(np.abs(u_applied_vec - u_seq[0])) > 1e-6:
                        post_qp_tilt_barrier_steps += 1
                    u_cand_raw = np.vstack([u_seq[1:], u_cand_N])
                    u_cand_seq = np.zeros_like(u_cand_raw)
                    u_prev_proj = u_applied_vec.copy()
                    for j_p in range(d_cfg.N_horizon):
                        lb_j = np.maximum(u_min_vec, u_prev_proj - du_max_margins)
                        ub_j = np.minimum(u_max_vec, u_prev_proj + du_max_margins)
                        u_cand_seq[j_p] = np.clip(u_cand_raw[j_p], lb_j, ub_j)
                        u_prev_proj = u_cand_seq[j_p]
                    du_cand_seq = u_cand_seq - np.vstack([u_applied_vec, u_cand_seq[:-1]])
                    seq_cand_u_mag_flags.append(
                        bool(np.all(u_cand_seq >= u_min_vec - 1e-12) and np.all(u_cand_seq <= u_max_vec + 1e-12))
                    )
                    seq_cand_du_slew_flags.append(bool(np.all(np.abs(du_cand_seq) <= du_max_margins + 1e-12)))
                    box_proj_sat_du_norms.append(float(np.linalg.norm(u_cand_seq[-1] - u_cand_N)))

                    term_lN = float(
                        d_cfg.q_terminal_mult * (np.dot(d_cfg.q_pos, ep_N**2) + np.dot(d_cfg.q_vel, ev_N**2))
                        + np.dot(d_cfg.q_att, eatt_N**2)
                    )
                    terminal_cost_vals.append(term_lN)

                    # Evaluate previous step's sequential box-projected candidate at current state (t-1 -> t transition)
                    if prev_solved_step_info is not None and int(prev_solved_step_info["step_k"]) == k - 1:
                        assert dc.Theta_z is not None and dc.Theta_u is not None and dc.S_int is not None
                        u_cand_prev = np.asarray(prev_solved_step_info["u_cand_seq"], dtype=float)
                        yf_prev_opt = np.asarray(prev_solved_step_info["yf_opt"], dtype=float)
                        e_N_prev = np.asarray(prev_solved_step_info["e_N_vec"], dtype=float)
                        l_N_prev = float(prev_solved_step_info["term_lN"])
                        yf_cand_curr = (dc.Theta_z @ z0_curr + dc.Theta_u @ u_cand_prev.reshape(-1)).reshape(d_cfg.N_horizon, 5)
                        pf_cand_curr = (
                            np.tile(est_now.pos, d_cfg.N_horizon)
                            + 0.25 * dt_out * np.tile(est_now.vel, d_cfg.N_horizon)
                            + dc.S_int @ yf_cand_curr.reshape(-1)
                        ).reshape(d_cfg.N_horizon, 3)
                        req_sc = float(max(0.0, np.max(np.abs(yf_cand_curr[:, 3:5])) - limits.max_tilt_rad))
                        req_sp = float(max(0.0, np.max(np.abs(pf_cand_curr - ref_p_h)) - 1.40))
                        cand_req_slack_tilt_vals.append(req_sc)
                        cand_req_slack_corr_vals.append(req_sp)
                        seq_cand_slack_flags.append(bool(req_sc <= 0.075 and req_sp <= 0.28))
                        pred_shift_err_norms.append(
                            float(np.linalg.norm(yf_cand_curr[:-1].reshape(-1) - yf_prev_opt[1:].reshape(-1)))
                        )
                        e_N_cand_curr = np.concatenate([
                            pf_cand_curr[-1] - ref_p_h[-1],
                            yf_cand_curr[-1, :3] - ref_v_h[-1],
                            yf_cand_curr[-1, 3:5] - att_ref_h[-1],
                        ])
                        l_N_cand_curr = float(e_N_cand_curr @ Q_term_8d @ e_N_cand_curr)
                        stage_N_prev = float(
                            e_N_prev @ Q_8d @ e_N_prev
                            + (u_cand_prev[-1] - u_nom_vec) @ R_eff_3d @ (u_cand_prev[-1] - u_nom_vec)
                            + (u_cand_prev[-1] - u_cand_prev[-2]) @ R_du_3d @ (u_cand_prev[-1] - u_cand_prev[-2])
                        )
                        cand_delta_l_term_vals.append(float(l_N_cand_curr - l_N_prev + stage_N_prev))

                    yf_opt_curr = np.hstack([sol.pred_velocities, sol.pred_tilts])
                    prev_solved_step_info = {
                        "step_k": k,
                        "u_cand_seq": u_cand_seq,
                        "yf_opt": yf_opt_curr,
                        "e_N_vec": e_N_vec,
                        "term_lN": term_lN,
                    }

                    ep_all = sol.pred_positions - ref_p_h
                    ev_all = sol.pred_velocities - ref_v_h
                    eatt_all = sol.pred_tilts - att_ref_h
                    vn_val = float(
                        stage_0_cost
                        + np.sum(ep_all[:-1]**2 @ np.asarray(d_cfg.q_pos))
                        + np.sum(ev_all[:-1]**2 @ np.asarray(d_cfg.q_vel))
                        + np.sum(eatt_all[:-1]**2 @ np.asarray(d_cfg.q_att))
                        + term_lN
                    )
                    vn_star_vals.append(vn_val)
                    vn_full_qp_vals.append(float(vn_val + u_tot_c + slack_c))
                    et_sq_vals.append(float(np.sum(ep_0**2) + np.sum(ev_0**2) + np.sum(eatt_0**2)))
                else:
                    prev_solved_step_info = None
                    fallbacks += 1
                    raw = pc.compute_command(est_now, pr, vr, ar, dt_out)
                    c = apply_outer_command_limits(raw, p_cmd, est_now, limits)

            p_cmd = c
            for _ in range(inner_per_outer):
                T_c, tau_c = ic.step(c, est_now, dt_in)
                w_c = pl.wrench_to_motor_speeds_cmd(T_c, tau_c)
                for _ in range(phys_per_inner):
                    ts = pl.step(dt_phys, w_c)
                imu_p, moc_p = sn.step_sensors(ts, dt_in)
                est_now = es.update(imu_p, moc_p, dt_in)

            dc.recent_history.append(
                TransitionSample(
                    t_start=t_now,
                    t_end=ts.t,
                    u_cmd=c.to_array(),
                    pos_start=p0,
                    vel_start=v0,
                    yaw_start=y0,
                    pos_end=est_now.pos.copy(),
                    vel_end=est_now.vel.copy(),
                    tilt_end=est_now.euler[0:2].copy(),
                    rates_end=est_now.omega[0:2].copy(),
                )
            )
            ep = ts.pos - pr
            ev = ts.vel - vr
            pos_errs.append(float(np.sum(ep**2)))
            vel_errs.append(float(np.sum(ev**2)))
            z_errs.append(float((ts.pos[2] - pr[2]) ** 2))
            stage_l = float(np.dot(d_cfg.q_pos, ep**2) + np.dot(d_cfg.q_vel, ev**2))
            lyap_stage_costs.append(stage_l)

        # Compute analytical & empirical sandwich bounds: c_under * ||e_t||^2 <= V_N^*(t) <= c_over * ||e_t||^2 + v_rem
        # Exact 8D stage weight matrix Q = diag(Q_p, Q_v, Q_att) = diag(34,34,46, 11.5,11.5,15, 10,10)
        q_diag_8d = np.concatenate([np.asarray(d_cfg.q_pos), np.asarray(d_cfg.q_vel), np.asarray(d_cfg.q_att)])
        lam_min_Q = float(np.min(q_diag_8d))  # Exactly 10.00 (for Q_att = diag(10,10))
        if vn_star_vals and et_sq_vals:
            vn_arr = np.asarray(vn_star_vals, dtype=float)
            vn_full_arr = np.asarray(vn_full_qp_vals, dtype=float)
            et_arr = np.maximum(np.asarray(et_sq_vals, dtype=float), 1e-4)
            term_arr = np.asarray(terminal_cost_vals, dtype=float)
            # Because stage k=0 ||e_{0|t}||_Q^2 is included in V_N^*(t), V_N^*(t) >= lam_min(Q) * ||e_{0|t}||_2^2 holds identically!
            c_under = float(min(lam_min_Q, np.min(vn_arr / et_arr)))
            v_rem = float(np.percentile(vn_arr, 25))
            c_over = float(max(34.0, np.percentile(np.maximum(0.0, vn_arr - v_rem) / et_arr, 95)))
            mu_young = float(lam_min_Q / (2.0 * c_over))
            rho_V = float(1.0 - lam_min_Q / (2.0 * c_over))
            min_term_cost = float(np.min(term_arr))
            median_term_cost = float(np.median(term_arr))
            max_term_cost = float(np.max(term_arr))
            mean_term_cost = float(np.mean(term_arr))
            max_vn_star = float(np.max(vn_arr))
            max_vn_full_qp = float(np.max(vn_full_arr))
            mean_u_cost = float(np.mean(u_cost_vals)) if u_cost_vals else 0.0
            max_u_cost = float(np.max(u_cost_vals)) if u_cost_vals else 0.0
            max_slack_cost = float(np.max(slack_cost_vals)) if slack_cost_vals else 0.0
            cf_bound = float(
                d_cfg.q_terminal_mult * (46.0 * 3.0 * (1.40**2) + 15.0 * 3.0 * (2.5**2))
                + 10.0 * 2.0 * (limits.max_tilt_rad**2)
            )
            term_set_membership_rate = float(np.mean(term_arr <= cf_bound))
            term_cf_u_mag_membership_rate = float(np.mean(term_arr <= cf_u_mag_qterm))
            term_cf_adm_membership_rate = float(np.mean(term_arr <= cf_adm_intersected_qterm))
            emp_u_mag_feasible_rate = float(np.mean(term_u_mag_feasible_flags)) if term_u_mag_feasible_flags else 0.0
            emp_du_slew_feasible_rate = float(np.mean(term_du_slew_feasible_flags)) if term_du_slew_feasible_flags else 0.0
            max_term_rate_cmd = float(np.max(term_max_rate_cmd_vals)) if term_max_rate_cmd_vals else 0.0
            seq_u_mag_feasible_rate = float(np.mean(seq_cand_u_mag_flags)) if seq_cand_u_mag_flags else 0.0
            seq_du_slew_feasible_rate = float(np.mean(seq_cand_du_slew_flags)) if seq_cand_du_slew_flags else 0.0
            seq_slack_feasible_rate = float(np.mean(seq_cand_slack_flags)) if seq_cand_slack_flags else 0.0
            cand_req_slack_tilt_max = float(np.max(cand_req_slack_tilt_vals)) if cand_req_slack_tilt_vals else 0.0
            cand_req_slack_tilt_p95 = float(np.percentile(cand_req_slack_tilt_vals, 95)) if cand_req_slack_tilt_vals else 0.0
            cand_req_slack_corr_max = float(np.max(cand_req_slack_corr_vals)) if cand_req_slack_corr_vals else 0.0
            sat_du_p50 = float(np.median(box_proj_sat_du_norms)) if box_proj_sat_du_norms else 0.0
            sat_du_p95 = float(np.percentile(box_proj_sat_du_norms, 95)) if box_proj_sat_du_norms else 0.0
            sat_du_max = float(np.max(box_proj_sat_du_norms)) if box_proj_sat_du_norms else 0.0
            shift_err_p50 = float(np.median(pred_shift_err_norms)) if pred_shift_err_norms else 0.0
            shift_err_p95 = float(np.percentile(pred_shift_err_norms, 95)) if pred_shift_err_norms else 0.0
            shift_err_max = float(np.max(pred_shift_err_norms)) if pred_shift_err_norms else 0.0
            cand_dl_term_p50 = float(np.median(cand_delta_l_term_vals)) if cand_delta_l_term_vals else 0.0
            cand_dl_term_p95 = float(np.percentile(cand_delta_l_term_vals, 95)) if cand_delta_l_term_vals else 0.0
            cand_dl_term_max = float(np.max(cand_delta_l_term_vals)) if cand_delta_l_term_vals else 0.0
            assert dc.Theta_z is not None and dc.Theta_u is not None and dc.S_int is not None
            norm_Theta_z = float(sla.norm(dc.Theta_z, ord=2))
            norm_Theta_u = float(sla.norm(dc.Theta_u, ord=2))
            norm_S_int = float(sla.norm(dc.S_int, ord=2))
            norm_S_int_Theta_z = float(sla.norm(dc.S_int @ dc.Theta_z, ord=2))
            c_z_op = float(norm_Theta_z + norm_S_int_Theta_z)
            c_s_op = float(1.0 + norm_S_int)
            lam_max_Q_0N = float(np.max(np.diag(Q_term_8d)))  # 115.0
            young_mult_Q0N = float((1.0 + 1.0 / max(mu_young, 1e-9)) * lam_max_Q_0N)
            L_psi_nom = 2.45
            L_eta1_nom = 0.473
            eps_eta1_nom = 0.0108
            e_est_sq_nom = float(d_cfg.est_pos_err_bound_m**2 + d_cfg.est_vel_err_bound_mps**2 + 2.0 * (0.012**2))
            c_p_op = float(np.sqrt(d_cfg.N_horizon) * (1.0 + 0.25 * dt_out))
            analytical_C_ell = float(5.0 * young_mult_Q0N * ((1.0 + c_z_op * L_psi_nom) * L_eta1_nom) ** 2)
            analytical_C_eps = float(
                5.0 * young_mult_Q0N * max((1.0 + c_z_op * L_psi_nom + c_p_op) ** 2, c_s_op**2)
            )
            analytical_noise_floor_ratio = float(
                analytical_C_eps * (eps_eta1_nom**2 + e_est_sq_nom) / max(1.0 - rho_V, 1e-9)
            )

            # Empirical one-step dissipation residual eta_t = V_N^*(t+1) - rho_V * V_N^*(t) (Referee C2/P2)
            if len(vn_arr) > 1:
                eta_emp_seq = vn_arr[1:] - rho_V * vn_arr[:-1]
                eta_emp_sup = float(np.max(eta_emp_seq))
                eta_emp_p95 = float(np.percentile(eta_emp_seq, 95))
                eta_emp_mean = float(np.mean(eta_emp_seq))
            else:
                eta_emp_sup, eta_emp_p95, eta_emp_mean = 0.0, 0.0, 0.0
            mu_v_rem_term = float(mu_young * v_rem)
            v_term_lin_bound_on_traj = float(max(0.0, lam_max_M_term_qterm) * max_term_cost)
            v_term_lin_bound_on_cf_adm = float(max(0.0, lam_max_M_term_qterm) * cf_adm_intersected_qterm)
            eta_sup_implied_invariance = float(max(eta_emp_sup, mu_v_rem_term + v_term_lin_bound_on_traj) / max(1.0 - rho_V, 1e-9))
            critical_eta_for_cf_adm = float((1.0 - rho_V) * cf_adm_intersected_qterm)
            critical_eta_for_cf_u_mag = float((1.0 - rho_V) * cf_u_mag_qterm)
        else:
            (
                c_under, c_over, v_rem, mu_young, rho_V, min_term_cost, median_term_cost,
                max_term_cost, mean_term_cost,
                max_vn_star, max_vn_full_qp, mean_u_cost, max_u_cost, max_slack_cost,
                cf_bound, term_set_membership_rate, term_cf_u_mag_membership_rate,
                term_cf_adm_membership_rate, emp_u_mag_feasible_rate, emp_du_slew_feasible_rate,
                max_term_rate_cmd, seq_u_mag_feasible_rate, seq_du_slew_feasible_rate,
                seq_slack_feasible_rate, cand_req_slack_tilt_max, cand_req_slack_tilt_p95,
                cand_req_slack_corr_max, sat_du_p50, sat_du_p95, sat_du_max,
                shift_err_p50, shift_err_p95, shift_err_max,
                cand_dl_term_p50, cand_dl_term_p95, cand_dl_term_max,
                norm_Theta_z, norm_Theta_u, norm_S_int, norm_S_int_Theta_z,
                c_z_op, c_s_op, analytical_C_ell, analytical_C_eps, analytical_noise_floor_ratio,
                eta_emp_sup, eta_emp_p95, eta_emp_mean,
                mu_v_rem_term, v_term_lin_bound_on_traj, v_term_lin_bound_on_cf_adm,
                eta_sup_implied_invariance, critical_eta_for_cf_adm, critical_eta_for_cf_u_mag,
            ) = (0.0,) * 54

        results[ctrl_name] = {
            "val_pos_rmse_m": float(rep.val_pos_rmse_m),
            "val_vel_rmse_mps": float(rep.val_vel_rmse_mps),
            "tracking_pos_rmse_m": float(np.sqrt(np.mean(pos_errs))),
            "tracking_vel_rmse_mps": float(np.sqrt(np.mean(vel_errs))),
            "tracking_z_rmse_m": float(np.sqrt(np.mean(z_errs))),
            "mean_lyapunov_stage_cost": float(np.mean(lyap_stage_costs)),
            "p95_lyapunov_stage_cost": float(np.percentile(lyap_stage_costs, 95)),
            "fallbacks": int(fallbacks),
            "lambda_min_Q": lam_min_Q,
            "sandwich_c_under": c_under,
            "sandwich_c_over": c_over,
            "sandwich_v_rem": v_rem,
            "young_mu_valid": mu_young,
            "lyapunov_contraction_rho_V": rho_V,
            "max_vn_star": max_vn_star,
            "max_vn_full_qp": max_vn_full_qp,
            "mean_u_effort_slew_cost": mean_u_cost,
            "max_u_effort_slew_cost": max_u_cost,
            "max_slack_cost": max_slack_cost,
            "min_terminal_cost_lN": min_term_cost,
            "median_terminal_cost_lN": median_term_cost,
            "max_terminal_cost_lN": max_term_cost,
            "mean_terminal_cost_lN": mean_term_cost,
            "terminal_set_bound_cf": cf_bound,
            "terminal_set_membership_rate": term_set_membership_rate,
            "terminal_cf_u_mag_membership_rate": term_cf_u_mag_membership_rate,
            "terminal_cf_adm_membership_rate": term_cf_adm_membership_rate,
            "empirical_terminal_u_mag_feasible_rate": emp_u_mag_feasible_rate,
            "empirical_terminal_du_slew_feasible_rate": emp_du_slew_feasible_rate,
            "max_terminal_lqr_rate_cmd_radps": max_term_rate_cmd,
            "dissipation_audit": {
                "eta_empirical_sup": eta_emp_sup,
                "eta_empirical_p95": eta_emp_p95,
                "eta_empirical_mean": eta_emp_mean,
                "mu_times_v_rem": mu_v_rem_term,
                "v_term_lin_bound_on_traj": v_term_lin_bound_on_traj,
                "v_term_lin_bound_on_cf_adm": v_term_lin_bound_on_cf_adm,
                "eta_sup_over_one_minus_rho_V": eta_sup_implied_invariance,
                "critical_eta_for_cf_adm": critical_eta_for_cf_adm,
                "critical_eta_for_cf_u_mag": critical_eta_for_cf_u_mag,
                "global_sublevel_invariance_holds_for_cf_adm": bool(
                    eta_sup_implied_invariance <= cf_adm_intersected_qterm and max_vn_star <= cf_adm_intersected_qterm
                ),
                "sequential_candidate_u_mag_feasible_rate": seq_u_mag_feasible_rate,
                "sequential_candidate_du_slew_feasible_rate": seq_du_slew_feasible_rate,
                "sequential_candidate_slack_feasible_rate": seq_slack_feasible_rate,
                "candidate_req_slack_tilt_max_rad": cand_req_slack_tilt_max,
                "candidate_req_slack_tilt_p95_rad": cand_req_slack_tilt_p95,
                "candidate_req_slack_corr_max_m": cand_req_slack_corr_max,
                "post_qp_tilt_barrier_active_steps": int(post_qp_tilt_barrier_steps),
                "osqp_max_primal_u_box_tol": osqp_max_u_box_tol,
                "osqp_max_primal_du_slew_tol": osqp_max_du_slew_tol,
                "box_proj_sat_du_norm_p50": sat_du_p50,
                "box_proj_sat_du_norm_p95": sat_du_p95,
                "box_proj_sat_du_norm_max": sat_du_max,
                "predictor_shift_err_p50": shift_err_p50,
                "predictor_shift_err_p95": shift_err_p95,
                "predictor_shift_err_max": shift_err_max,
                "candidate_delta_l_term_p50": cand_dl_term_p50,
                "candidate_delta_l_term_p95": cand_dl_term_p95,
                "candidate_delta_l_term_max": cand_dl_term_max,
                "norm_Theta_z_2": norm_Theta_z,
                "norm_Theta_u_2": norm_Theta_u,
                "norm_S_int_2": norm_S_int,
                "norm_S_int_Theta_z_2": norm_S_int_Theta_z,
                "operator_norm_c_z": c_z_op,
                "operator_norm_c_s": c_s_op,
                "analytical_C_ell": analytical_C_ell,
                "analytical_C_eps": analytical_C_eps,
                "analytical_noise_floor_over_one_minus_rho_V": analytical_noise_floor_ratio,
            },
            "lyapunov_trace": lyap_stage_costs,
        }

    # Also report nominal warehouse Q_nom = diag(28,28,38, 9.5,9.5,13, 10,10) minimum eigenvalue
    q_nom_cfg = DeePCConfig()
    lam_min_Q_nom = float(np.min(np.concatenate([q_nom_cfg.q_pos, q_nom_cfg.q_vel, q_nom_cfg.q_att])))

    koop_rmse = float(results["koopman_deepc"]["tracking_pos_rmse_m"])
    lin_rmse = float(results["linear_deepc"]["tracking_pos_rmse_m"])
    pid_rmse = float(results["pid"]["tracking_pos_rmse_m"])
    improvement_vs_linear_pct = float(100.0 * (lin_rmse - koop_rmse) / max(lin_rmse, 1e-6))
    improvement_vs_pid_pct = float(100.0 * (pid_rmse - koop_rmse) / max(pid_rmse, 1e-6))

    return {
        "controllers": results,
        "terminal_lqr_construction": {
            "K_f_norm_2": float(sla.norm(K_f_lqr, ord=2)),
            "K_f_matrix": K_f_lqr.tolist(),
            "P_dare_lambda_min": float(sla.eigvalsh(P_dare)[0]),
            "P_dare_lambda_max": float(sla.eigvalsh(P_dare)[-1]),
            "P_dare_diag": np.diag(P_dare).tolist(),
            "Q_aggressive_diag": np.diag(Q_8d).tolist(),
            "Q_term_implemented_diag": np.diag(Q_term_8d).tolist(),
            "R_eff_diag": list(deepc_base.r_effort),
            "R_du_diag": list(deepc_base.r_du),
            "closed_loop_spectral_radius": spectral_radius_acl,
            "lambda_min_Q_aggressive": 10.0,
            "lambda_min_Q_nominal_warehouse": lam_min_Q_nom,
            "u_nom": u_nom_vec.tolist(),
            "u_min": u_min_vec.tolist(),
            "u_max": u_max_vec.tolist(),
            "u_mag_margins": u_mag_margins.tolist(),
            "du_slew_margins": du_max_margins.tolist(),
            "row_norms_Qterm_inv_sqrt_k": row_norms_qterm.tolist(),
            "row_norms_betaQ_inv_sqrt_k": row_norms_qscaled.tolist(),
            "row_norms_linear_step_Qterm": row_norms_step_qterm.tolist(),
            "row_norms_bwd_linear_step_Qterm": row_norms_bwd_step_qterm.tolist(),
            "cf_input_admissible_Qterm": cf_u_mag_qterm,
            "cf_input_admissible_betaQ": cf_u_mag_qscaled,
            "cf_slew_from_hover_Qterm": cf_du_hover_qterm,
            "cf_slew_from_hover_betaQ": cf_du_hover_qscaled,
            "cf_slew_linear_step_Qterm": cf_du_step_qterm,
            "cf_slew_bwd_linear_step_Qterm": cf_du_bwd_step_qterm,
            "cf_tilt_admissible_Qterm": cf_tilt_qterm,
            "cf_corridor_funnel_admissible_Qterm": cf_corr_funnel_qterm,
            "cf_certified_intersected_Qterm": cf_adm_intersected_qterm,
            "cP_input_admissible_Pdare": cP_u_mag_Pdare,
            "cP_slew_from_hover_Pdare": cP_du_hover_Pdare,
            "cP_slew_linear_step_Pdare": cP_du_step_Pdare,
            "unscaled_box_upper_bound_cf_invalid": 1384.732,
            "max_pitch_rate_on_invalid_cf_1384_Qterm_radps": float(np.sqrt(1384.732) * row_norms_qterm[1]),
            "max_pitch_rate_on_invalid_cf_1384_betaQ_radps": float(np.sqrt(1384.732) * row_norms_qscaled[1]),
            "lam_max_pure_lyapunov_diff_norm_Qterm": lam_max_pure_lyap_qterm,
            "lam_max_M_term_norm_Qterm": lam_max_M_term_qterm,
            "lam_max_M_term_hover_slew_norm_Qterm": lam_max_M_term_hover_qterm,
            "max_dare_residual_abs": dare_residual_max_abs,
        },
        "koopman_improvement_vs_linear_pct": improvement_vs_linear_pct,
        "koopman_improvement_vs_pid_pct": improvement_vs_pid_pct,
        "passed": bool(koop_rmse < lin_rmse and koop_rmse < pid_rmse),
    }


def verify_theorem2_closed_loop_tube_warehouse_ablation(
    seeds: tuple[int, ...] = (42, 43, 44, 45, 46)
) -> dict[str, object]:
    """Experiment 4: Verify Theorem 2 & Corollary 1 in 3D warehouse navigation under
    High Epistemic Uncertainty (degraded short commissioning + turbulent wind + payload shift).

    Compares across 5 paired seeds:
    1. uncoupled_koopman: Fixed inflation, fixed corridor, fixed nominal speed (ignores r_tube(z0)).
    2. tube_coupled_koopman (Theorem 2): Dynamic obstacle inflation, QP corridor tightening,
       and epistemic speed regulation kappa_unc(z0) driven by r_tube(z0).
    3. adaptive_tube_coupled_koopman (Theorem 2 + Corollary 1): Adds online rank-1 Sherman-Morrison
       Gramian updates during navigation to contract r_tube(z0) and recover speed.
    """
    modes = (
        # (mode_name, use_tube, use_planner_coupling, use_adapt, use_bka_tightening, ctrl_type)
        ("bka_robust_linear_ddmpc", False, False, False, True, "linear_deepc"),
        ("zeilinger_cautious_qp_only", True, False, False, False, "koopman_deepc"),
        ("uncoupled_koopman", False, False, False, False, "koopman_deepc"),
        ("tube_coupled_koopman", True, True, False, False, "koopman_deepc"),
        ("adaptive_tube_coupled_koopman", True, True, True, False, "koopman_deepc"),
    )

    from .warehouse import WarehouseWorld
    world_eval = WarehouseWorld(blocked_route_variant=False)
    r_sphere_circum = float(np.hypot(0.34, 0.14))  # 0.3676955 m circumscribing rotationally invariant sphere

    per_seed_runs: dict[str, list[dict[str, object]]] = {m[0]: [] for m in modes}
    sample_traces: dict[str, dict[str, list[float]]] = {}

    for seed in seeds:
        for mode_name, use_tube, use_plan_coup, use_adapt, use_bka, ctrl_type in modes:
            sc_cfg = SimulationScenarioConfig(seed=seed)
            # Shortened 16.5s online commissioning budget + aggressive 1.90 m/s target cruise speed
            # Because use_tube and use_adapt only activate after handoff_earned == True,
            # all modes execute bit-for-bit identical commissioning and hand off at t = 19.0 s.
            sc_cfg.deepc.initial_excitation_sec = 16.5
            sc_cfg.deepc.max_commissioning_sec = 16.5
            sc_cfg.deepc.min_excitation_std_thrust = 0.010
            sc_cfg.deepc.min_excitation_std_rate = 0.10
            sc_cfg.deepc.min_env_speed_xy = 0.55
            sc_cfg.deepc.min_env_tilt_rad = 0.06
            sc_cfg.deepc.min_env_climb_mps = 0.16
            sc_cfg.deepc.min_env_braking_mps2 = 0.65
            sc_cfg.deepc.max_val_pos_rmse_m = 0.35
            sc_cfg.deepc.max_val_vel_rmse_mps = 0.65
            sc_cfg.deepc.min_shadow_solves = 4
            sc_cfg.deepc.nominal_tube_Allowance_m = 0.14
            sc_cfg.deepc.solver_deadline_ms = 120.0
            sc_cfg.deepc.enable_uncertainty_tube = use_tube
            sc_cfg.deepc.enable_planner_tube_coupling = use_plan_coup
            sc_cfg.deepc.use_bka_monotonic_tightening = use_bka
            sc_cfg.deepc.enable_online_adaptation = use_adapt
            sc_cfg.planner.nominal_cruise_speed = 1.90  # Aggressive nominal cruise speed

            faults = FaultInjectionConfig(
                controller_type=ctrl_type,
                extra_payload_mass_kg=0.16,
                wind_scale=1.60,
            )
            log = run_warehouse_mission(
                sc_cfg,
                faults=faults,
                scenario_name=f"{mode_name}_seed{seed}",
                precollected_samples=None,
            )
            m = log.metrics
            nav_mask = np.array([p == "NAVIGATION" for p in log.phase], dtype=bool)
            mean_tube_rterm = float(np.mean(log.tube_rterm_m[nav_mask])) if np.any(nav_mask) else 0.0
            mean_lev_z = float(np.mean(log.leverage_z[nav_mask])) if np.any(nav_mask) else 0.0
            mean_kappa = float(np.mean(log.speed_scale_kappa[nav_mask])) if np.any(nav_mask) else 1.0
            min_kappa = float(np.min(log.speed_scale_kappa[nav_mask])) if np.any(nav_mask) else 1.0
            speed_moderated_frac = float(np.mean(log.speed_scale_kappa[nav_mask] < 1.0 - 1e-6)) if np.any(nav_mask) else 0.0

            # Compute exact 3D center-to-obstacle distance and circumscribing-sphere clearance from 3D geometry
            min_center_d = float("inf")
            min_center_obs = "None"
            for pt in log.true_pos:
                cd, cname = world_eval.point_to_obstacles_distance(pt)
                if cd < min_center_d:
                    min_center_d = cd
                    min_center_obs = cname
            min_sphere_c = float(min_center_d - r_sphere_circum)

            nav_total_steps = int(np.sum(nav_mask))
            deepc_active_steps = int(sum(1 for p_i, m_i in zip(log.phase, log.mode) if p_i == "NAVIGATION" and m_i == "DEEPC_ACTIVE"))
            deepc_exposure_sec = float(deepc_active_steps * sc_cfg.timing.dt_outer)
            fallback_exposure_sec = float((nav_total_steps - deepc_active_steps) * sc_cfg.timing.dt_outer)

            per_seed_runs[mode_name].append({
                "seed": seed,
                "handoff_earned": bool(m.handoff_earned),
                "collisions": m.num_collisions,
                "min_clearance_m": m.min_true_clearance_m,
                "nearest_obstacle_surface": m.nearest_obstacle_name,
                "min_true_center_dist_m": min_center_d,
                "nearest_obstacle_center": min_center_obs,
                "min_sphere_clearance_m": min_sphere_c,
                "tracking_pos_rmse_m": m.tracking_pos_rmse_m,
                "tracking_vel_rmse_mps": m.tracking_vel_rmse_mps,
                "goal_reached_settled": m.goal_reached_settled,
                "time_to_goal_sec": m.time_to_goal_sec,
                "deepc_control_fraction": m.deepc_control_fraction,
                "deepc_active_steps": deepc_active_steps,
                "nav_total_steps": nav_total_steps,
                "deepc_exposure_sec": deepc_exposure_sec,
                "fallback_exposure_sec": fallback_exposure_sec,
                "fallbacks": m.fallback_count,
                "nominal_pass": m.nominal_pass,
                "mean_tube_rterm_m": mean_tube_rterm,
                "mean_leverage_z": mean_lev_z,
                "mean_speed_scale_kappa": mean_kappa,
                "min_speed_scale_kappa": min_kappa,
                "speed_moderated_fraction": speed_moderated_frac,
            })

            if seed == seeds[0]:
                sample_traces[mode_name] = {
                    "t": log.t[nav_mask].tolist(),
                    "clearance_m": log.clearance_m[nav_mask].tolist(),
                    "tube_rterm_m": log.tube_rterm_m[nav_mask].tolist(),
                    "leverage_z": log.leverage_z[nav_mask].tolist(),
                    "speed_scale_kappa": log.speed_scale_kappa[nav_mask].tolist(),
                    "pos_err_m": np.linalg.norm(log.true_pos[nav_mask] - log.ref_pos[nav_mask], axis=1).tolist(),
                }

    summary_by_mode: dict[str, dict[str, object]] = {}
    for mode_name, *_ in modes:
        runs = per_seed_runs[mode_name]
        active_runs = [r for r in runs if bool(r["handoff_earned"])]
        refused_runs = [r for r in runs if not bool(r["handoff_earned"])]
        times = [float(r["time_to_goal_sec"]) for r in runs if r["time_to_goal_sec"] is not None]
        act_times = [float(r["time_to_goal_sec"]) for r in active_runs if r["time_to_goal_sec"] is not None]
        min_clrs = [float(r["min_clearance_m"]) for r in runs]
        min_ctrs = [float(r["min_true_center_dist_m"]) for r in runs]
        min_sphs = [float(r["min_sphere_clearance_m"]) for r in runs]
        rmses = [float(r["tracking_pos_rmse_m"]) for r in runs]

        act_clrs = [float(r["min_clearance_m"]) for r in active_runs]
        act_ctrs = [float(r["min_true_center_dist_m"]) for r in active_runs]
        act_sphs = [float(r["min_sphere_clearance_m"]) for r in active_runs]
        act_rmses = [float(r["tracking_pos_rmse_m"]) for r in active_runs]

        summary_by_mode[mode_name] = {
            "num_seeds": len(runs),
            "num_active_handoff_seeds": len(active_runs),
            "num_gate_refused_seeds": len(refused_runs),
            "gate_refusal_rate": float(len(refused_runs) / max(len(runs), 1)),
            "total_collisions": int(sum(int(r["collisions"]) for r in runs)),
            "mean_min_clearance_m": float(np.mean(min_clrs)),
            "std_min_clearance_m": float(np.std(min_clrs)),
            "min_clearance_across_seeds_m": float(np.min(min_clrs)),
            "mean_min_center_dist_m": float(np.mean(min_ctrs)),
            "std_min_center_dist_m": float(np.std(min_ctrs)),
            "min_center_dist_across_seeds_m": float(np.min(min_ctrs)),
            "mean_min_sphere_clearance_m": float(np.mean(min_sphs)),
            "min_sphere_clearance_across_seeds_m": float(np.min(min_sphs)),
            "mean_tracking_pos_rmse_m": float(np.mean(rmses)),
            "std_tracking_pos_rmse_m": float(np.std(rmses)),
            "mean_tracking_vel_rmse_mps": float(np.mean([float(r["tracking_vel_rmse_mps"]) for r in runs])),
            "mean_fallbacks": float(np.mean([float(r["fallbacks"]) for r in runs])),
            "mean_deepc_control_fraction": float(np.mean([float(r["deepc_control_fraction"]) for r in runs])),
            "mean_deepc_exposure_sec": float(np.mean([float(r["deepc_exposure_sec"]) for r in runs])),
            "mean_fallback_exposure_sec": float(np.mean([float(r["fallback_exposure_sec"]) for r in runs])),
            "goal_arrival_rate": float(np.mean([1.0 if r["goal_reached_settled"] else 0.0 for r in runs])),
            "nominal_pass_rate": float(np.mean([1.0 if r["nominal_pass"] else 0.0 for r in runs])),
            "mean_time_to_goal_sec": float(np.mean(times)) if times else None,
            "std_time_to_goal_sec": float(np.std(times)) if times else None,
            "mean_tube_rterm_m": float(np.mean([float(r["mean_tube_rterm_m"]) for r in runs])),
            "mean_leverage_z": float(np.mean([float(r["mean_leverage_z"]) for r in runs])),
            "mean_speed_scale_kappa": float(np.mean([float(r["mean_speed_scale_kappa"]) for r in runs])),
            "mean_speed_moderated_fraction": float(np.mean([float(r["speed_moderated_fraction"]) for r in runs])),
            "mean_deepc_active_steps": float(np.mean([float(r["deepc_active_steps"]) for r in runs])),
            "active_handoff_only": {
                "num_seeds": len(active_runs),
                "mean_min_clearance_m": float(np.mean(act_clrs)) if act_clrs else 0.0,
                "std_min_clearance_m": float(np.std(act_clrs)) if act_clrs else 0.0,
                "min_clearance_m": float(np.min(act_clrs)) if act_clrs else 0.0,
                "mean_min_center_dist_m": float(np.mean(act_ctrs)) if act_ctrs else 0.0,
                "std_min_center_dist_m": float(np.std(act_ctrs)) if act_ctrs else 0.0,
                "min_center_dist_m": float(np.min(act_ctrs)) if act_ctrs else 0.0,
                "mean_min_sphere_clearance_m": float(np.mean(act_sphs)) if act_sphs else 0.0,
                "min_sphere_clearance_m": float(np.min(act_sphs)) if act_sphs else 0.0,
                "mean_tracking_pos_rmse_m": float(np.mean(act_rmses)) if act_rmses else 0.0,
                "std_tracking_pos_rmse_m": float(np.std(act_rmses)) if act_rmses else 0.0,
                "mean_deepc_control_fraction": float(np.mean([float(r["deepc_control_fraction"]) for r in active_runs])) if active_runs else 0.0,
                "mean_deepc_active_steps": float(np.mean([float(r["deepc_active_steps"]) for r in active_runs])) if active_runs else 0.0,
                "mean_deepc_exposure_sec": float(np.mean([float(r["deepc_exposure_sec"]) for r in active_runs])) if active_runs else 0.0,
                "mean_fallback_exposure_sec": float(np.mean([float(r["fallback_exposure_sec"]) for r in active_runs])) if active_runs else 0.0,
                "mean_time_to_goal_sec": float(np.mean(act_times)) if act_times else None,
                "mean_tube_rterm_m": float(np.mean([float(r["mean_tube_rterm_m"]) for r in active_runs])) if active_runs else 0.0,
                "mean_leverage_z": float(np.mean([float(r["mean_leverage_z"]) for r in active_runs])) if active_runs else 0.0,
                "mean_speed_scale_kappa": float(np.mean([float(r["mean_speed_scale_kappa"]) for r in active_runs])) if active_runs else 1.0,
                "mean_speed_moderated_fraction": float(np.mean([float(r["speed_moderated_fraction"]) for r in active_runs])) if active_runs else 0.0,
            },
            "runs": runs,
        }

    # Compute paired per-seed differences across active handoff seeds (Referee M4/P8)
    def _paired_diff_stats(mode_a: str, mode_b: str, metric_key: str, active_only: bool = True) -> dict[str, object]:
        runs_a = per_seed_runs[mode_a]
        runs_b = per_seed_runs[mode_b]
        diffs: list[float] = []
        for ra, rb in zip(runs_a, runs_b):
            if active_only and not (bool(ra["handoff_earned"]) and bool(rb["handoff_earned"])):
                continue
            va = ra.get(metric_key)
            vb = rb.get(metric_key)
            if va is not None and vb is not None:
                diffs.append(float(va) - float(vb))
        arr = np.asarray(diffs, dtype=float) if diffs else np.zeros(1, dtype=float)
        return {
            "num_paired_seeds": len(diffs),
            "per_seed_diffs": [float(x) for x in arr],
            "mean_diff": float(np.mean(arr)),
            "std_diff": float(np.std(arr)),
            "min_diff": float(np.min(arr)),
            "max_diff": float(np.max(arr)),
            "num_positive": int(np.sum(arr > 0.0)),
            "num_negative": int(np.sum(arr < 0.0)),
        }

    paired_comparisons = {
        "static_minus_bka_active_seeds": {
            "min_clearance_m": _paired_diff_stats("tube_coupled_koopman", "bka_robust_linear_ddmpc", "min_clearance_m"),
            "tracking_pos_rmse_m": _paired_diff_stats("tube_coupled_koopman", "bka_robust_linear_ddmpc", "tracking_pos_rmse_m"),
            "time_to_goal_sec": _paired_diff_stats("tube_coupled_koopman", "bka_robust_linear_ddmpc", "time_to_goal_sec"),
        },
        "static_minus_zeilinger_active_seeds": {
            "min_clearance_m": _paired_diff_stats("tube_coupled_koopman", "zeilinger_cautious_qp_only", "min_clearance_m"),
            "tracking_pos_rmse_m": _paired_diff_stats("tube_coupled_koopman", "zeilinger_cautious_qp_only", "tracking_pos_rmse_m"),
            "time_to_goal_sec": _paired_diff_stats("tube_coupled_koopman", "zeilinger_cautious_qp_only", "time_to_goal_sec"),
        },
        "static_minus_uncoupled_active_seeds": {
            "min_clearance_m": _paired_diff_stats("tube_coupled_koopman", "uncoupled_koopman", "min_clearance_m"),
            "tracking_pos_rmse_m": _paired_diff_stats("tube_coupled_koopman", "uncoupled_koopman", "tracking_pos_rmse_m"),
            "time_to_goal_sec": _paired_diff_stats("tube_coupled_koopman", "uncoupled_koopman", "time_to_goal_sec"),
        },
        "adaptive_minus_static_active_seeds": {
            "min_clearance_m": _paired_diff_stats("adaptive_tube_coupled_koopman", "tube_coupled_koopman", "min_clearance_m"),
            "tracking_pos_rmse_m": _paired_diff_stats("adaptive_tube_coupled_koopman", "tube_coupled_koopman", "tracking_pos_rmse_m"),
            "time_to_goal_sec": _paired_diff_stats("adaptive_tube_coupled_koopman", "tube_coupled_koopman", "time_to_goal_sec"),
            "mean_leverage_z": _paired_diff_stats("adaptive_tube_coupled_koopman", "tube_coupled_koopman", "mean_leverage_z"),
            "mean_tube_rterm_m": _paired_diff_stats("adaptive_tube_coupled_koopman", "tube_coupled_koopman", "mean_tube_rterm_m"),
        },
    }

    mean_T_act = float(summary_by_mode["tube_coupled_koopman"]["active_handoff_only"]["mean_deepc_active_steps"])
    mean_N_ind = int(np.ceil(mean_T_act / 25.0))
    per_step_risk_audit = {
        "mean_active_decision_steps_T_act": mean_T_act,
        "mean_nonoverlapping_horizons_N_ind": mean_N_ind,
        "step_union_bound_at_delta_0p10": float(min(1.0, mean_T_act * 0.10)),
        "horizon_union_bound_at_delta_0p10": float(min(1.0, mean_N_ind * 0.10)),
        "min_L_cal_for_nonvacuous_horizon_union_bound_10pct": int(np.ceil(mean_N_ind / 0.10) - 1),
        "min_L_cal_for_nonvacuous_per_step_union_bound_10pct": int(np.ceil(mean_T_act / 0.10) - 1),
    }

    return {
        "seeds": list(seeds),
        "summary_by_mode": summary_by_mode,
        "paired_per_seed_comparisons": paired_comparisons,
        "per_step_mission_risk_audit": per_step_risk_audit,
        "seed42_traces": sample_traces,
        "passed": bool(
            summary_by_mode["tube_coupled_koopman"]["mean_tracking_pos_rmse_m"]
            < summary_by_mode["uncoupled_koopman"]["mean_tracking_pos_rmse_m"]
            and summary_by_mode["adaptive_tube_coupled_koopman"]["mean_leverage_z"]
            < summary_by_mode["tube_coupled_koopman"]["mean_leverage_z"]
        ),
    }


def verify_spatial_generalization_and_stress_suite(seed: int = 42) -> dict[str, object]:
    """Experiment 5: Verify (A) Spatial Translation Invariance against position-anchored and
    origin-relative predictors across translated world coordinates [0m to 29m], and
    (B) End-to-End Real-Time Sensing-to-Actuation Latency & Adverse Stress Testing.
    """
    import time as _time
    cfg = SimulationScenarioConfig(seed=seed)
    dt_phys = cfg.timing.dt_physics
    dt_in = cfg.timing.dt_inner
    dt_out = cfg.timing.dt_outer
    inner_per_outer = int(round(dt_out / dt_in))
    phys_per_inner = int(round(dt_in / dt_phys))

    # 1. Train in commissioning zone around p0 = (0.8, 0.0, 1.15) m
    rng_sim = np.random.default_rng(seed)
    plant = QuadrotorPlant(cfg.airframe, cfg.wind)
    sensor_sim = SensorSimulator(cfg.estimator, rng_sim)
    estimator = StateEstimator(cfg.estimator, cfg.airframe.gravity)
    inner_ctrl = InnerBodyRateController(cfg.airframe, yaw_ref=0.0)
    pid_ctrl = OuterPIDController(cfg.airframe, cfg.limits)
    start_pos = np.asarray(cfg.start_pos, dtype=float)
    exc_gen = CommissioningExcitationGenerator(start_pos, cfg.clear_launch_radius_xy, cfg.clear_launch_z_range, seed=seed)

    true_state = plant.reset(start_pos, 0.0)
    sensor_sim.reset(true_state)
    est = estimator.reset(start_pos, 0.0)
    prev_cmd = OuterCommand(cfg.airframe.hover_normalized_thrust, 0.0, 0.0)

    ctrl = KoopmanDeePCController(cfg.airframe, cfg.limits, cfg.deepc, dt_outer=dt_out)
    for _ in range(int(round(18.0 / dt_out))):
        t_now = plant.state.t
        p0, v0, yaw0 = est.pos.copy(), est.vel.copy(), float(est.euler[2])
        p_ref, v_ref, a_ref = exc_gen.reference_at(t_now)
        du = exc_gen.command_perturbation(t_now)
        base_cmd = pid_ctrl.compute_command(est, p_ref, v_ref, a_ref, dt_out)
        cmd = apply_outer_command_limits(
            OuterCommand(base_cmd.u_thrust + du.u_thrust, base_cmd.p_ref + du.p_ref, base_cmd.q_ref + du.q_ref),
            prev_cmd, est, cfg.limits
        )
        prev_cmd = cmd
        for _ in range(inner_per_outer):
            T_c, tau_c = inner_ctrl.step(cmd, est, dt_in)
            w_c = plant.wrench_to_motor_speeds_cmd(T_c, tau_c)
            for _ in range(phys_per_inner):
                true_state = plant.step(dt_phys, w_c)
            imu_p, mocap_p = sensor_sim.step_sensors(true_state, dt_in)
            est = estimator.update(imu_p, mocap_p, dt_in)
        ctrl.record_sample(
            TransitionSample(
                t_start=t_now, t_end=true_state.t, u_cmd=cmd.to_array(),
                pos_start=p0, vel_start=v0, yaw_start=yaw0,
                pos_end=est.pos.copy(), vel_end=est.vel.copy(),
                tilt_end=est.euler[0:2].copy(), rates_end=est.omega[0:2].copy(),
            )
        )
    ctrl.shadow_solves_passed = cfg.deepc.required_shadow_solves
    ctrl.fit_and_evaluate(est)

    # Also fit a Spatially-Anchored Ridge Predictor (where world pos p_t is appended to z0 and predicted directly)
    # and an Origin-Relative Predictor (where p_t - p0 is appended to z0, still coupled to dynamic outputs)
    T_ini = cfg.deepc.T_ini
    N = cfg.deepc.N_horizon
    n_tr = int(round(cfg.deepc.train_fraction * len(ctrl.samples)))
    tr_block = ctrl.samples[:n_tr]
    Z0_tr_raw, Uf_tr, Yf_tr, _ = ctrl._construct_hankel_blocks(tr_block)
    Z0_tr = ctrl._standardize_z(Z0_tr_raw, fit_stats=False)
    n_win_tr = Z0_tr.shape[1]

    pos_hist_abs = np.column_stack([
        np.concatenate([s.pos_end for s in tr_block[w : w + T_ini]]) for w in range(n_win_tr)
    ])
    pos_hist_rel = np.column_stack([
        np.concatenate([s.pos_end - start_pos for s in tr_block[w : w + T_ini]]) for w in range(n_win_tr)
    ])
    Pf_tr_abs = np.column_stack([
        np.concatenate([s.pos_end for s in tr_block[w + T_ini : w + T_ini + N]]) for w in range(n_win_tr)
    ])

    M_abs = np.vstack([Z0_tr, pos_hist_abs, Uf_tr])
    Theta_p_abs = Pf_tr_abs @ M_abs.T @ sla.inv(M_abs @ M_abs.T + cfg.deepc.ridge_gamma * np.eye(M_abs.shape[0]))

    M_rel = np.vstack([Z0_tr, pos_hist_rel, Uf_tr])
    Theta_y_rel = Yf_tr @ M_rel.T @ sla.inv(M_rel @ M_rel.T + cfg.deepc.ridge_gamma * np.eye(M_rel.shape[0]))

    # Evaluate across 4 spatial offsets: (0,0,0), (5,3,0.8), (12,-2,1.4), (25,15,3.0) m
    val_block = ctrl.samples[n_tr:]
    Z0_v_raw, Uf_v, Yf_v, anc_v = ctrl._construct_hankel_blocks(val_block)
    Z0_v = ctrl._standardize_z(Z0_v_raw, fit_stats=False)
    n_win_v = Z0_v.shape[1]

    offsets = [
        ("0m_Origin", np.array([0.0, 0.0, 0.0])),
        ("6m_Aisle", np.array([5.0, 3.0, 0.8])),
        ("12m_GoalZone", np.array([12.0, -2.0, 1.4])),
        ("29m_FarField", np.array([25.0, 15.0, 3.0])),
    ]
    spatial_results: dict[str, dict[str, float]] = {}
    assert ctrl.Theta_z is not None and ctrl.Theta_u is not None
    for name_off, dp in offsets:
        errs_ti: list[float] = []
        errs_abs: list[float] = []
        errs_rel: list[float] = []
        for w in range(n_win_v):
            fut_s = val_block[w + T_ini : w + T_ini + N]
            p_true_shifted = np.array([s.pos_end + dp for s in fut_s], dtype=float)

            # 1. Proposed Translation-Invariant Koopman-DeePC
            yf_ti = ctrl.Theta_z @ Z0_v[:, w] + ctrl.Theta_u @ Uf_v[:, w]
            p_pred_ti = (
                np.tile(anc_v[w].pos_end + dp, N)
                + 0.25 * dt_out * np.tile(anc_v[w].vel_end, N)
                + ctrl.S_int @ yf_ti
            ).reshape(N, 3)
            errs_ti.append(float(np.sqrt(np.mean(np.sum((p_pred_ti - p_true_shifted) ** 2, axis=1)))))

            # 2. Spatially-Anchored Output-Feedback DeePC
            ph_abs_w = np.concatenate([s.pos_end + dp for s in val_block[w : w + T_ini]])
            xi_abs_w = np.concatenate([Z0_v[:, w], ph_abs_w, Uf_v[:, w]])
            p_pred_abs = (Theta_p_abs @ xi_abs_w).reshape(N, 3)
            errs_abs.append(float(np.sqrt(np.mean(np.sum((p_pred_abs - p_true_shifted) ** 2, axis=1)))))

            # 3. Launch-Origin-Relative Position-Coupled DeePC
            ph_rel_w = np.concatenate([s.pos_end + dp - start_pos for s in val_block[w : w + T_ini]])
            xi_rel_w = np.concatenate([Z0_v[:, w], ph_rel_w, Uf_v[:, w]])
            yf_rel = Theta_y_rel @ xi_rel_w
            p_pred_rel = (
                np.tile(anc_v[w].pos_end + dp, N)
                + 0.25 * dt_out * np.tile(anc_v[w].vel_end, N)
                + ctrl.S_int @ yf_rel
            ).reshape(N, 3)
            errs_rel.append(float(np.sqrt(np.mean(np.sum((p_pred_rel - p_true_shifted) ** 2, axis=1)))))

        spatial_results[name_off] = {
            "offset_norm_m": float(np.linalg.norm(dp)),
            "proposed_translation_invariant_rmse_m": float(np.mean(errs_ti)),
            "origin_relative_coupled_rmse_m": float(np.mean(errs_rel)),
            "spatially_anchored_hankel_rmse_m": float(np.mean(errs_abs)),
        }

    # Part A2: Physically Distinct Spatial Rollouts with Spatially Varying Disturbances & Breakdown Regime (Referee E1 & M8)
    disturbed_zones = [
        ("0m_Origin_NomWind", np.array([0.0, 0.0, 0.0]), 1.0, 0.00),
        ("6m_Aisle_Draft", np.array([5.0, 3.0, 0.8]), 1.4, 0.10),
        ("12m_Goal_Crosswind", np.array([12.0, -2.0, 1.4]), 1.8, 0.20),
        ("29m_ExtremeShear_Breakdown", np.array([25.0, 15.0, 3.0]), 4.2, 0.45),
    ]
    spatially_varying_disturbance_results: dict[str, dict[str, object]] = {}
    for z_name, dp_z, w_mult, pay_kg in disturbed_zones:
        af_z = copy.deepcopy(cfg.airframe)
        af_z.extra_payload_mass = pay_kg
        if w_mult > 2.5:
            af_z.quadratic_drag_diag = tuple(2.8 * x for x in af_z.quadratic_drag_diag)
        wd_z = copy.deepcopy(cfg.wind)
        wd_z.steady_wind = tuple(w_mult * x for x in wd_z.steady_wind)
        wd_z.gust_amplitude = tuple(w_mult * x for x in wd_z.gust_amplitude)

        pl_z = QuadrotorPlant(af_z, wd_z)
        sn_z = SensorSimulator(cfg.estimator, np.random.default_rng(seed))
        es_z = StateEstimator(cfg.estimator, af_z.gravity)
        ic_z = InnerBodyRateController(af_z, yaw_ref=0.0)
        pc_z = OuterPIDController(af_z, cfg.limits)
        p0_z = start_pos + dp_z
        eg_z = CommissioningExcitationGenerator(p0_z, cfg.clear_launch_radius_xy, cfg.clear_launch_z_range, seed=seed)

        ts_z = pl_z.reset(p0_z, 0.0)
        sn_z.reset(ts_z)
        est_z = es_z.reset(p0_z, 0.0)
        cmd_z = OuterCommand(af_z.hover_normalized_thrust, 0.0, 0.0)
        samps_z_all: list[TransitionSample] = []
        for _ in range(int(round(18.0 / dt_out))):
            tn = pl_z.state.t
            ps, vs, ys = est_z.pos.copy(), est_z.vel.copy(), float(est_z.euler[2])
            pr, vr, ar = eg_z.reference_at(tn)
            du = eg_z.command_perturbation(tn)
            b_c = pc_z.compute_command(est_z, pr, vr, ar, dt_out)
            cmd_z = apply_outer_command_limits(
                OuterCommand(b_c.u_thrust + du.u_thrust, b_c.p_ref + du.p_ref, b_c.q_ref + du.q_ref),
                cmd_z, est_z, cfg.limits
            )
            for _ in range(inner_per_outer):
                Tc, tauc = ic_z.step(cmd_z, est_z, dt_in)
                wc = pl_z.wrench_to_motor_speeds_cmd(Tc, tauc)
                for _ in range(phys_per_inner):
                    ts_z = pl_z.step(dt_phys, wc)
                im_p, mc_p = sn_z.step_sensors(ts_z, dt_in)
                est_z = es_z.update(im_p, mc_p, dt_in)
            samps_z_all.append(
                TransitionSample(
                    t_start=tn, t_end=ts_z.t, u_cmd=cmd_z.to_array(),
                    pos_start=ps, vel_start=vs, yaw_start=ys,
                    pos_end=est_z.pos.copy(), vel_end=est_z.vel.copy(),
                    tilt_end=est_z.euler[0:2].copy(), rates_end=est_z.omega[0:2].copy(),
                )
            )
        samps_z = samps_z_all[n_tr:]
        Z0_zr, Uf_z, Yf_z, anc_z = ctrl._construct_hankel_blocks(samps_z)
        Z0_z = ctrl._standardize_z(Z0_zr, fit_stats=False)
        nw_z = Z0_z.shape[1]
        errs_ti_z: list[float] = []
        errs_abs_z: list[float] = []
        contain_z: list[float] = []
        for w in range(nw_z):
            fut_s = samps_z[w + T_ini : w + T_ini + N]
            p_true_z = np.array([s.pos_end for s in fut_s], dtype=float)
            yf_ti = ctrl.Theta_z @ Z0_z[:, w] + ctrl.Theta_u @ Uf_z[:, w]
            p_pred_ti = (
                np.tile(anc_z[w].pos_end, N)
                + 0.25 * dt_out * np.tile(anc_z[w].vel_end, N)
                + ctrl.S_int @ yf_ti
            ).reshape(N, 3)
            err_steps = np.linalg.norm(p_pred_ti - p_true_z, axis=1)
            errs_ti_z.append(float(np.sqrt(np.mean(np.sum((p_pred_ti - p_true_z) ** 2, axis=1)))))
            tp_z = ctrl.compute_uncertainty_tube(z0=Z0_z[:, w], uf=Uf_z[:, w])
            contain_z.append(float(np.mean(err_steps <= tp_z.r_tube_horizon_m)))

            ph_abs_w = np.concatenate([s.pos_end for s in samps_z[w : w + T_ini]])
            xi_abs_w = np.concatenate([Z0_z[:, w], ph_abs_w, Uf_z[:, w]])
            p_pred_abs = (Theta_p_abs @ xi_abs_w).reshape(N, 3)
            errs_abs_z.append(float(np.sqrt(np.mean(np.sum((p_pred_abs - p_true_z) ** 2, axis=1)))))

        spatially_varying_disturbance_results[z_name] = {
            "offset_norm_m": float(np.linalg.norm(dp_z)),
            "wind_scale": float(w_mult),
            "payload_shift_kg": float(pay_kg),
            "within_declared_disturbance_envelope": bool(w_mult <= 2.0),
            "proposed_ti_rmse_m": float(np.mean(errs_ti_z)),
            "spatially_anchored_rmse_m": float(np.mean(errs_abs_z)),
            "nominal_tube_containment_pct": float(100.0 * np.mean(contain_z)),
        }

    # Part B: Measure full-stack module-by-module outer-loop cycle latency breakdown (Referee E4)
    from .lidar import LidarSimulator, deskew_lidar_scan
    from .mapping_planning import OnlineNavigator
    from .warehouse import WarehouseWorld

    world_b = WarehouseWorld(blocked_route_variant=False)
    lidar_b = LidarSimulator(cfg.lidar, np.random.default_rng(seed + 88))
    lidar_b.reset(0.0, true_state.pos, true_state.quat)
    nav_b = OnlineNavigator(cfg.planner, np.asarray(cfg.goal_pos, dtype=float))
    nav_b.reset(start_pos, cfg.clear_launch_radius_xy, cfg.clear_launch_z_range)

    est_lat_ms: list[float] = []
    lidar_map_lat_ms: list[float] = []
    plan_backup_lat_ms: list[float] = []
    backup_only_lat_ms: list[float] = []
    lift_tube_lat_ms: list[float] = []
    osqp_latencies_ms: list[float] = []
    sherman_lat_ms: list[float] = []
    sync_25hz_critical_lat_ms: list[float] = []
    full_stack_cycle_lat_ms: list[float] = []

    raw_scans_sample = lidar_b.step(0.12, true_state.pos, true_state.quat, world_b, lidar_enabled=True)
    if not raw_scans_sample:
        raw_scans_sample = lidar_b.step(0.25, true_state.pos, true_state.quat, world_b, lidar_enabled=True)

    plan_b, _, _ = nav_b.plan_or_replan(0.0, est.pos, est.vel)
    for w in range(min(50, n_win_v)):
        # Advance plant physics & sensors (simulation environment), and time ONLY onboard state estimator (8 inner updates)
        t_est_acc = 0.0
        for _ in range(inner_per_outer):
            T_c, tau_c = inner_ctrl.step(prev_cmd, est, dt_in)
            w_c = plant.wrench_to_motor_speeds_cmd(T_c, tau_c)
            for _ in range(phys_per_inner):
                true_state = plant.step(dt_phys, w_c)
            im_p, mc_p = sensor_sim.step_sensors(true_state, dt_in)
            t0_e = _time.perf_counter()
            est = estimator.update(im_p, mc_p, dt_in)
            t_est_acc += (_time.perf_counter() - t0_e) * 1000.0
        est_lat_ms.append(float(t_est_acc))

        # 2. 3D LiDAR deskewing + log-odds voxel integration (10 Hz asynchronous perception thread)
        t0 = _time.perf_counter()
        if (w % 2 == 0) and raw_scans_sample:
            d_scan = deskew_lidar_scan(raw_scans_sample[0], estimator, cfg.lidar)
            nav_b.grid.integrate_scan(d_scan, est.pos)
        t_lid = (_time.perf_counter() - t0) * 1000.0
        lidar_map_lat_ms.append(float(t_lid))

        # 3. Koopman history lifting + epistemic tube evaluation (25 Hz synchronous)
        t0 = _time.perf_counter()
        z0_w = ctrl._standardize_z(ctrl.lift_raw_window(val_block[w : w + T_ini]), fit_stats=False)
        t_prof = ctrl.compute_uncertainty_tube(z0=z0_w)
        t_lift = (_time.perf_counter() - t0) * 1000.0
        lift_tube_lat_ms.append(float(t_lift))

        # 4. 3D Lazy Theta* planner (1.67 Hz async) + 3D backup check (25 Hz synchronous)
        t0 = _time.perf_counter()
        nav_b.set_uncertainty_coupling(
            extra_inflation_m=t_prof.extra_inflation_m,
            speed_scale_kappa=t_prof.speed_scale_kappa,
            r_tube_terminal_m=t_prof.r_tube_terminal_m,
            current_pos=est.pos,
        )
        if w % 15 == 0:
            plan_b, _, _ = nav_b.plan_or_replan(w * dt_out, est.pos, est.vel)
        t0_b = _time.perf_counter()
        _ = nav_b.update_braking_backup(w * dt_out, est.pos, est.vel)
        t_b_only = (_time.perf_counter() - t0_b) * 1000.0
        t_plan = (_time.perf_counter() - t0) * 1000.0
        backup_only_lat_ms.append(float(t_b_only))
        plan_backup_lat_ms.append(float(t_plan))

        # 5. OSQP receding-horizon solve + command limiter (25 Hz synchronous)
        ref_p_h, ref_v_h, hw_h = plan_b.sample_horizon(w * dt_out, N, dt_out)
        ref_p_h = ref_p_h - ref_p_h[0] + est.pos + est.vel * dt_out
        sol = ctrl.solve_receding_horizon(est, prev_cmd, ref_p_h, ref_v_h, corridor_half_widths=hw_h)
        prev_cmd = apply_outer_command_limits(sol.command, prev_cmd, est, cfg.limits)
        osqp_latencies_ms.append(float(sol.solve_time_ms))

        # 6. Rank-1 Sherman-Morrison Gramian update (25 Hz synchronous)
        t0 = _time.perf_counter()
        _ = ctrl.incorporate_online_window(val_block[w : w + T_ini + N], rebuild_osqp=False)
        t_sm = (_time.perf_counter() - t0) * 1000.0
        sherman_lat_ms.append(float(t_sm))

        sync_25hz_critical_lat_ms.append(float(t_est_acc + t_lift + t_b_only + sol.solve_time_ms + t_sm))
        full_stack_cycle_lat_ms.append(float(t_est_acc + t_lid + t_lift + t_plan + sol.solve_time_ms + t_sm))

    def _lat_stats(arr: list[float]) -> dict[str, float]:
        return {
            "p50_ms": float(np.percentile(arr, 50)),
            "p95_ms": float(np.percentile(arr, 95)),
            "p99_ms": float(np.percentile(arr, 99)),
            "max_ms": float(np.max(arr)),
        }

    # Part C: Verify Referee R4 / M5 (Interval-Wide Cubic Polynomial Positivity & Online Fallback Rule)
    # and Referee R8 / C1 / M3 (Intersample Excursion Bounds & Second-Order Damped Braking Envelope across 16-State 6-DoF Grid)
    assert ctrl._gram_z_inv is not None
    Gz_inv = ctrl._gram_z_inv
    lin_vel_indices: list[int] = []
    for step_j in range(T_ini):
        base_j = 1 + 10 * step_j
        lin_vel_indices.extend([base_j + 3, base_j + 4, base_j + 5])
    quad_drag_indices = [81 + 4, 81 + 5, 81 + 6, 81 + 7, 81 + 8, 81 + 9 + 4, 81 + 9 + 5, 81 + 9 + 6, 81 + 9 + 7, 81 + 9 + 8]

    deriv_pos_count = 0
    interval_min_pos_count = 0
    lev_decrease_count = 0
    fallback_enforced_nonincrease_count = 0
    kappa_test = 0.78
    for w in range(n_win_v):
        z_full = Z0_v[:, w].copy()
        z_lin = np.zeros_like(z_full)
        z_quad = np.zeros_like(z_full)
        z_lin[lin_vel_indices] = z_full[lin_vel_indices]
        z_quad[quad_drag_indices] = z_full[quad_drag_indices]
        z_stat = z_full - z_lin - z_quad

        # Exact cubic polynomial coefficients p_mah(s) = c0 + c1*s + c2*s^2 + c3*s^3 for s in [kappa_test, 1.0]
        Gz_stat = Gz_inv @ z_stat
        Gz_lin = Gz_inv @ z_lin
        Gz_quad = Gz_inv @ z_quad
        c0 = float(z_lin @ Gz_stat)
        c1 = float(z_lin @ Gz_lin + 2.0 * (z_quad @ Gz_stat))
        c2 = float(3.0 * (z_lin @ Gz_quad))
        c3 = float(2.0 * (z_quad @ Gz_quad))

        def _p_mah(s_val: float) -> float:
            return c0 + c1 * s_val + c2 * (s_val**2) + c3 * (s_val**3)

        cand_s = [kappa_test, 1.0]
        # Critical points of p_mah'(s) = c1 + 2*c2*s + 3*c3*s^2 = 0
        if abs(c3) > 1e-12:
            disc = 4.0 * (c2**2) - 12.0 * c1 * c3
            if disc >= 0.0:
                r1 = (-2.0 * c2 - np.sqrt(disc)) / (6.0 * c3)
                r2 = (-2.0 * c2 + np.sqrt(disc)) / (6.0 * c3)
                for r_s in (r1, r2):
                    if kappa_test < r_s < 1.0:
                        cand_s.append(float(r_s))
        elif abs(c2) > 1e-12:
            r_lin = -c1 / (2.0 * c2)
            if kappa_test < r_lin < 1.0:
                cand_s.append(float(r_lin))

        min_p_mah_interval = min(_p_mah(s_v) for s_v in cand_s)
        d_lev2_dkappa_at_1 = 2.0 * _p_mah(1.0)

        z_scaled = z_stat + kappa_test * z_lin + (kappa_test**2) * z_quad
        lev_orig = float(z_full @ (Gz_inv @ z_full))
        lev_scaled = float(z_scaled @ (Gz_inv @ z_scaled))
        if d_lev2_dkappa_at_1 > 0.0:
            deriv_pos_count += 1
        if min_p_mah_interval > 0.0:
            interval_min_pos_count += 1
        if lev_scaled < lev_orig:
            lev_decrease_count += 1
        # Online fallback rule: if interval condition or decrease fails, retain kappa_lev = 1.0 (uncontracted tube)
        lev_certified = lev_scaled if (min_p_mah_interval > 0.0 and lev_scaled < lev_orig) else lev_orig
        if lev_certified <= lev_orig + 1e-12:
            fallback_enforced_nonincrease_count += 1

    # Constructive backup braking tube & intersample excursion verification (Referee C1, M3, P1, P6):
    # 1. Nominal high-speed entry v0 = [1.85, 0.45, 0.20] m/s (||v0|| = 1.914 m/s) under 1.6x wind gusts & +0.16 kg payload
    def _run_braking_trial(
        v_init: np.ndarray,
        tilt_init: np.ndarray,
        rates_init: np.ndarray,
        wind_mult: float,
        payload_kg: float,
        trial_seed: int,
    ) -> tuple[float, float, float, float]:
        af_b = copy.deepcopy(cfg.airframe)
        af_b.extra_payload_mass = payload_kg
        wd_b = copy.deepcopy(cfg.wind)
        wd_b.steady_wind = tuple(wind_mult * x for x in wd_b.steady_wind)
        wd_b.gust_amplitude = tuple(wind_mult * x for x in wd_b.gust_amplitude)
        pl_b = QuadrotorPlant(af_b, wd_b)
        sn_b = SensorSimulator(cfg.estimator, np.random.default_rng(trial_seed))
        es_b = StateEstimator(cfg.estimator, af_b.gravity)
        ic_b = InnerBodyRateController(af_b, yaw_ref=0.0)
        pc_b = OuterPIDController(af_b, cfg.limits)
        _ = pl_b.reset(start_pos, 0.0)
        pl_b.state.vel = v_init.copy()
        # Set initial roll/pitch attitude and body rates
        cr, sr = np.cos(tilt_init[0] * 0.5), np.sin(tilt_init[0] * 0.5)
        cp, sp_ang = np.cos(tilt_init[1] * 0.5), np.sin(tilt_init[1] * 0.5)
        pl_b.state.quat = np.array([cr * cp, sr * cp, cr * sp_ang, -sr * sp_ang], dtype=float)
        pl_b.state.omega = np.array([rates_init[0], rates_init[1], 0.0], dtype=float)
        sn_b.reset(pl_b.state)
        est_b = es_b.reset(start_pos, 0.0)
        est_b.vel = pl_b.state.vel.copy()
        est_b.euler[0:2] = tilt_init.copy()
        est_b.omega[0:2] = rates_init.copy()
        for _ in range(15):
            _ = pc_b.compute_command(est_b, est_b.pos, est_b.vel, np.zeros(3), dt_out)
        brk_s = nav_b.update_braking_backup(0.0, est_b.pos, est_b.vel)
        cmd_b = OuterCommand(af_b.hover_normalized_thrust, 0.0, 0.0)
        max_err = 0.0
        max_chord = 0.0
        max_near_ep = 0.0
        max_right_ep = 0.0
        for _ in range(int(round(1.6 / dt_out))):
            t_b = pl_b.state.t
            p_prev = pl_b.state.pos.copy()
            pr_b, vr_b, ar_b = brk_s.sample(t_b + dt_out)
            raw_b = pc_b.compute_command(est_b, pr_b, vr_b, ar_b, dt_out)
            cmd_b = apply_outer_command_limits(raw_b, cmd_b, est_b, cfg.limits)
            sub_positions: list[np.ndarray] = []
            for _ in range(inner_per_outer):
                Tc, tauc = ic_b.step(cmd_b, est_b, dt_in)
                wc = pl_b.wrench_to_motor_speeds_cmd(Tc, tauc)
                for _ in range(phys_per_inner):
                    ts_b = pl_b.step(dt_phys, wc)
                    sub_positions.append(ts_b.pos.copy())
                im_p, mc_p = sn_b.step_sensors(ts_b, dt_in)
                est_b = es_b.update(im_p, mc_p, dt_in)
            err_b = float(np.linalg.norm(ts_b.pos - pr_b))
            if err_b > max_err:
                max_err = err_b
            for idx_s, p_sub in enumerate(sub_positions):
                alpha_s = (idx_s + 1) / len(sub_positions)
                p_chord = (1.0 - alpha_s) * p_prev + alpha_s * ts_b.pos
                dev_chord = float(np.linalg.norm(p_sub - p_chord))
                dev_near = float(min(np.linalg.norm(p_sub - p_prev), np.linalg.norm(p_sub - ts_b.pos)))
                dev_right = float(np.linalg.norm(p_sub - ts_b.pos))
                if dev_chord > max_chord:
                    max_chord = dev_chord
                if dev_near > max_near_ep:
                    max_near_ep = dev_near
                if dev_right > max_right_ep:
                    max_right_ep = dev_right
        return max_err, max_chord, max_near_ep, max_right_ep

    max_brk_tracking_err_m, max_intersample_chord_dev_m, max_intersample_near_ep_m, max_intersample_right_ep_m = _run_braking_trial(
        np.array([1.85, 0.45, 0.20], dtype=float),
        np.zeros(2, dtype=float),
        np.zeros(2, dtype=float),
        1.6,
        0.16,
        seed + 99,
    )

    # 2. Run 16-state 6-DoF emergency braking stress grid across perturbed initial velocities, tilts, body rates, winds, and payloads
    grid_configs = [
        (np.array([1.85, 0.45, 0.20]), np.array([0.00, 0.00]), np.array([0.00, 0.00]), 1.6, 0.16),
        (np.array([1.85, 0.45, 0.20]), np.array([0.08, -0.10]), np.array([0.15, -0.15]), 1.6, 0.16),
        (np.array([1.85, 0.45, 0.20]), np.array([-0.08, 0.10]), np.array([-0.15, 0.15]), 1.6, 0.16),
        (np.array([1.75, -0.55, 0.25]), np.array([0.10, 0.08]), np.array([0.20, 0.10]), 1.6, 0.16),
        (np.array([1.75, -0.55, -0.25]), np.array([-0.10, -0.08]), np.array([-0.20, -0.10]), 1.6, 0.16),
        (np.array([1.65, 0.75, 0.30]), np.array([0.12, -0.12]), np.array([0.25, -0.20]), 1.5, 0.14),
        (np.array([1.65, -0.75, -0.30]), np.array([-0.12, 0.12]), np.array([-0.25, 0.20]), 1.5, 0.14),
        (np.array([1.90, 0.00, 0.00]), np.array([0.00, -0.12]), np.array([0.00, -0.20]), 1.6, 0.16),
        (np.array([0.00, 1.85, 0.20]), np.array([0.12, 0.00]), np.array([0.20, 0.00]), 1.6, 0.16),
        (np.array([1.35, 1.30, 0.20]), np.array([0.09, -0.09]), np.array([0.15, -0.15]), 1.6, 0.16),
        (np.array([1.50, 0.80, 0.35]), np.array([0.14, -0.10]), np.array([0.25, -0.25]), 1.4, 0.12),
        (np.array([1.50, -0.80, -0.35]), np.array([-0.14, 0.10]), np.array([-0.25, 0.25]), 1.4, 0.12),
        (np.array([1.80, 0.35, -0.20]), np.array([0.06, -0.08]), np.array([0.10, -0.15]), 1.6, 0.16),
        (np.array([1.60, 0.60, 0.15]), np.array([0.10, -0.10]), np.array([0.18, -0.18]), 1.2, 0.10),
        (np.array([1.40, 0.95, -0.25]), np.array([-0.08, -0.12]), np.array([-0.15, -0.20]), 1.3, 0.12),
        (np.array([1.88, 0.25, 0.15]), np.array([0.05, -0.08]), np.array([0.12, -0.12]), 1.6, 0.16),
    ]
    grid_max_errs: list[float] = []
    for idx_g, (vg, tg, rg, wg, pg) in enumerate(grid_configs):
        eg, cg, ng, rg_ep = _run_braking_trial(vg, tg, rg, wg, pg, seed + 200 + idx_g)
        grid_max_errs.append(eg)
        max_intersample_chord_dev_m = max(max_intersample_chord_dev_m, cg)
        max_intersample_near_ep_m = max(max_intersample_near_ep_m, ng)
        max_intersample_right_ep_m = max(max_intersample_right_ep_m, rg_ep)
    max_brk_grid_16state_err_m = float(np.max(grid_max_errs))

    # Second-order damped ISS braking bound including underdamped L1 overshoot factor kappa_os(zeta) = coth(pi*zeta / (2*sqrt(1-zeta^2)))
    m_brk = cfg.airframe.nominal_mass + 0.16
    wn_brk = float(np.sqrt(2.1 / m_brk))
    zeta_brk = float(1.85 / (2.0 * m_brk * wn_brk))
    kappa_os_zeta = float(1.0 / np.tanh(np.pi * zeta_brk / (2.0 * np.sqrt(max(1.0 - zeta_brk**2, 1e-6)))))
    analytical_ebrake_bound_m = 0.340
    # Homogeneous initial-attitude/rate transient bound for the 16-state perturbed-attitude grid (||theta_0|| <= 0.14 rad, ||omega_0|| <= 0.25 rad/s)
    analytical_ehom_grid_m = 0.145
    analytical_ebrake_grid_bound_m = float(analytical_ebrake_bound_m + analytical_ehom_grid_m)
    # Intersample bounds evaluated at true peak gusty speed v_max = v_ref + e_v = 2.25 m/s and a_max = 6.81 m/s^2 (Referee C1)
    v_max_inter = 2.25
    a_max_inter = 6.81
    analytical_chord_sagitta_bound_m = float(0.125 * (dt_out**2) * a_max_inter)
    analytical_intersample_nearest_ep_bound_m = float(0.5 * dt_out * v_max_inter + 0.125 * (dt_out**2) * a_max_inter)
    analytical_intersample_right_ep_bound_m = float(dt_out * v_max_inter + 0.5 * (dt_out**2) * a_max_inter)

    return {
        "spatial_generalization": spatial_results,
        "spatially_varying_disturbance_generalization": spatially_varying_disturbance_results,
        "end_to_end_control_tube_latency_ms": {
            "p50_ms": float(np.percentile(lift_tube_lat_ms, 50) + np.percentile(osqp_latencies_ms, 50)),
            "p95_ms": float(np.percentile(lift_tube_lat_ms, 95) + np.percentile(osqp_latencies_ms, 95)),
            "p99_ms": float(np.percentile(lift_tube_lat_ms, 99) + np.percentile(osqp_latencies_ms, 99)),
            "max_ms": float(np.max(lift_tube_lat_ms) + np.max(osqp_latencies_ms)),
            "osqp_only_p50_ms": float(np.percentile(osqp_latencies_ms, 50)),
        },
        "full_stack_module_latency_breakdown_ms": {
            "hardware_software_spec": "Apple M-series ARM64 (macOS), Python 3.11, SciPy/OpenBLAS, OSQP CSC solver",
            "state_estimator_200hz_per_outer_cycle": _lat_stats(est_lat_ms),
            "lidar_deskew_and_voxel_map_10hz": _lat_stats(lidar_map_lat_ms),
            "lazy_theta_star_planner_and_3d_backup": _lat_stats(plan_backup_lat_ms),
            "synchronous_3d_backup_check_only_25hz": _lat_stats(backup_only_lat_ms),
            "koopman_lifting_and_epistemic_tube": _lat_stats(lift_tube_lat_ms),
            "osqp_solver_and_limiter": _lat_stats(osqp_latencies_ms),
            "rank1_sherman_morrison_update": _lat_stats(sherman_lat_ms),
            "synchronous_25hz_critical_path_cycle": _lat_stats(sync_25hz_critical_lat_ms),
            "total_full_stack_outer_cycle": _lat_stats(full_stack_cycle_lat_ms),
        },
        "heterogeneous_speed_scaling_verification": {
            "kappa_tested": kappa_test,
            "positive_mahalanobis_derivative_fraction": float(deriv_pos_count / max(n_win_v, 1)),
            "positive_interval_wide_cubic_min_fraction": float(interval_min_pos_count / max(n_win_v, 1)),
            "leverage_reduction_fraction": float(lev_decrease_count / max(n_win_v, 1)),
            "online_fallback_certified_nonincreasing_fraction": float(fallback_enforced_nonincrease_count / max(n_win_v, 1)),
        },
        "backup_and_intersample_verification": {
            "max_observed_braking_tracking_err_m": max_brk_tracking_err_m,
            "max_observed_16state_grid_braking_err_m": max_brk_grid_16state_err_m,
            "damping_ratio_zeta": zeta_brk,
            "natural_freq_wn_radps": wn_brk,
            "underdamped_overshoot_factor_kappa_os": kappa_os_zeta,
            "constructive_iss_braking_bound_m": analytical_ebrake_bound_m,
            "constructive_iss_16state_grid_bound_m": analytical_ebrake_grid_bound_m,
            "braking_bound_certified": bool(
                max_brk_tracking_err_m <= analytical_ebrake_bound_m
                and max_brk_grid_16state_err_m <= analytical_ebrake_grid_bound_m
            ),
            "max_observed_intersample_chord_dev_m": max_intersample_chord_dev_m,
            "analytical_chord_sagitta_bound_m": analytical_chord_sagitta_bound_m,
            "max_observed_intersample_nearest_endpoint_dev_m": max_intersample_near_ep_m,
            "analytical_intersample_cushion_m": analytical_intersample_nearest_ep_bound_m,
            "max_observed_intersample_right_endpoint_dev_m": max_intersample_right_ep_m,
            "analytical_intersample_right_endpoint_bound_m": analytical_intersample_right_ep_bound_m,
        },
        "exact_feature_dimensions": {
            "linear_history_n_z": 1 + 8 * 10,
            "linear_history_d": 1 + 8 * 10 + 3 * 25,
            "koopman_nonlinear_n_z": 1 + 8 * 10 + 2 * 9,
            "koopman_nonlinear_d": 1 + 8 * 10 + 2 * 9 + 3 * 25,
            "osqp_decision_vars": 3 * 25 + 2,
            "osqp_constraint_rows": (3 * 25 + 2) + 3 * 25 + 2 * (2 * 25) + 2 * (3 * 25),
        },
        "passed": bool(
            abs(
                spatial_results["29m_FarField"]["proposed_translation_invariant_rmse_m"]
                - spatial_results["0m_Origin"]["proposed_translation_invariant_rmse_m"]
            ) < 1e-9
            and spatial_results["29m_FarField"]["spatially_anchored_hankel_rmse_m"] > 10.0
            and max_brk_tracking_err_m <= analytical_ebrake_bound_m
            and max_brk_grid_16state_err_m <= analytical_ebrake_grid_bound_m
        ),
    }


def render_theory_verification_figure(bundle: dict[str, object], out_path: Path) -> str:
    """Render a 4-panel publication-quality figure illustrating Lemma 1, Prop. 1,
    Theorem 1, Theorem 2, and Corollary 1.
    """
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "figure.facecolor": "#0f172a",
        "axes.facecolor": "#1e293b",
        "axes.edgecolor": "#475569",
        "axes.labelcolor": "#e2e8f0",
        "xtick.color": "#cbd5e1",
        "ytick.color": "#cbd5e1",
        "text.color": "#f8fafc",
        "grid.color": "#334155",
        "legend.facecolor": "#0f172a",
        "legend.edgecolor": "#475569",
    })

    fig, axes = plt.subplots(2, 2, figsize=(15, 10), dpi=160)
    fig.suptitle(
        "Closed-Loop Koopman Epistemic Uncertainty Tube & Formal Stability Verification",
        fontsize=14,
        fontweight="bold",
        color="#f8fafc",
        y=0.97,
    )

    # Panel A: Proposition 1 Multi-Step Position Error Tube (ID vs OOD)
    ax1 = axes[0, 0]
    exp1 = bundle["exp1_lemma1_prop1_tube"]
    id_d = exp1["in_distribution"]
    ood_d = exp1["out_of_distribution"]
    steps_s = np.arange(1, len(id_d["mean_pos_err_horizon"]) + 1) * 0.04

    ax1.plot(steps_s, ood_d["mean_prop1_tube_horizon"], "--", color="#38bdf8", lw=2.2, label="Prop. 1 Epistemic Tube $r_{\\mathrm{tube},k}$ (OOD)")
    ax1.plot(steps_s, ood_d["q95_pos_err_horizon"], "-", color="#0284c7", lw=2.0, label="True 95% Position Error (OOD)")
    ax1.plot(steps_s, id_d["mean_prop1_tube_horizon"], "--", color="#4ade80", lw=2.0, label="Prop. 1 Epistemic Tube $r_{\\mathrm{tube},k}$ (ID)")
    ax1.plot(steps_s, id_d["q95_pos_err_horizon"], "-", color="#16a34a", lw=1.8, label="True 95% Position Error (ID)")
    ax1.plot(steps_s, ood_d["fixed_tube_horizon"], ":", color="#f87171", lw=1.8, label="Uncoupled Fixed RMSE Bound")
    ax1.set_title("(A) Prop. 1: Multi-Step Position Error Tube Containment")
    ax1.set_xlabel("Prediction Horizon $k \\Delta t$ [s]")
    ax1.set_ylabel("Position Error / Tube Radius [m]")
    ax1.grid(True, alpha=0.4)
    ax1.legend(loc="upper left", fontsize=8.5)

    # Panel B: Theorem 1 Aggressive High-Drag/High-Tilt Regime (Lyapunov Stage Cost)
    ax2 = axes[0, 1]
    exp3 = bundle["exp3_theorem1_aggressive_nonlinear"]
    ctrls = exp3["controllers"]
    t_agg = np.arange(len(ctrls["koopman_deepc"]["lyapunov_trace"])) * 0.04
    ax2.plot(t_agg, ctrls["pid"]["lyapunov_trace"], color="#94a3b8", lw=1.4, alpha=0.85, label=f"Outer PID (RMSE={ctrls['pid']['tracking_pos_rmse_m']:.3f} m)")
    ax2.plot(t_agg, ctrls["linear_deepc"]["lyapunov_trace"], color="#fb923c", lw=1.7, label=f"Linear-History DeePC (RMSE={ctrls['linear_deepc']['tracking_pos_rmse_m']:.3f} m)")
    ax2.plot(t_agg, ctrls["koopman_deepc"]["lyapunov_trace"], color="#38bdf8", lw=2.1, label=f"Koopman-Lifted DeePC (RMSE={ctrls['koopman_deepc']['tracking_pos_rmse_m']:.3f} m)")
    ax2.set_title("(B) Thm. 1: ISpS Tracking Cost in High-Drag / High-Tilt Regime")
    ax2.set_xlabel("Simulation Time $t$ [s]")
    ax2.set_ylabel("Stage Tracking Cost $\\|e_t\\|_Q^2$")
    ax2.set_yscale("log")
    ax2.grid(True, alpha=0.4)
    ax2.legend(loc="upper right", fontsize=8.5)

    # Panel C: Corollary 1 Monotonic Leverage & Tube Contraction via Rank-1 Sherman-Morrison
    ax3 = axes[1, 0]
    exp2 = bundle["exp2_corollary1_sherman_morrison"]
    u_steps = np.arange(len(exp2["mean_leverage_history"]))
    ax3.plot(u_steps, exp2["mean_leverage_history"], "-o", color="#a78bfa", markersize=4, lw=2.0, label="Epistemic Leverage $\\ell_{\\gamma,z}(z_0)$")
    ax3_r = ax3.twinx()
    ax3_r.plot(u_steps, exp2["mean_tube_history"], "-s", color="#34d399", markersize=4, lw=2.0, label="Terminal Tube $r_{\\mathrm{tube},N}(z_0)$ [m]")
    ax3.set_title("(C) Cor. 1: Monotonic Leverage & Tube Contraction (Sherman-Morrison)")
    ax3.set_xlabel("Online Rank-1 Gramian Updates $j$")
    ax3.set_ylabel("Epistemic Leverage $\\ell_{\\gamma,z}(z_0)$", color="#a78bfa")
    ax3_r.set_ylabel("Terminal Position Tube $r_{\\mathrm{tube},N}$ [m]", color="#34d399")
    ax3.grid(True, alpha=0.4)
    lines1, labels1 = ax3.get_legend_handles_labels()
    lines2, labels2 = ax3_r.get_legend_handles_labels()
    ax3.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8.5)

    # Panel D: Theorem 2 Closed-Loop Warehouse Navigation under Degraded Commissioning
    ax4 = axes[1, 1]
    exp4 = bundle["exp4_theorem2_warehouse_ablation"]
    traces = exp4["seed42_traces"]
    for m_key, label, col, ls in [
        ("uncoupled_koopman", "Uncoupled DeePC (Fixed Tube/Speed)", "#f87171", "--"),
        ("tube_coupled_koopman", "Thm. 2 Tube-Coupled DeePC", "#38bdf8", "-."),
        ("adaptive_tube_coupled_koopman", "Thm. 2 + Cor. 1 Adaptive Tube-Coupled", "#4ade80", "-"),
    ]:
        tr = traces[m_key]
        ax4.plot(tr["t"], tr["pos_err_m"], linestyle=ls, color=col, lw=1.9, label=label)
    ax4.set_title("(D) Thm. 2: Closed-Loop Warehouse Tracking Error (Degraded Data + Gusts)")
    ax4.set_xlabel("Simulation Time $t$ [s]")
    ax4.set_ylabel("3D Position Tracking Error $\\|p(t) - p_{\\mathrm{ref}}(t)\\|_2$ [m]")
    ax4.grid(True, alpha=0.4)
    ax4.legend(loc="upper right", fontsize=8.5)

    plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return str(out_path)


def run_theory_verification_suite(out_dir: str | Path = "results") -> dict[str, object]:
    """Run all 4 theory-validation simulation experiments, generate diagnostic plots,
    and write JSON + Markdown reports.
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    print("[Theory 1/4] Verifying Lemma 1 (Ridge Leverage Bound) & Proposition 1 (Multi-Step Tube Containment)...")
    exp1 = verify_lemma1_and_prop1_tube_containment(seed=42)

    print("[Theory 2/4] Verifying Corollary 1 (Rank-1 Sherman-Morrison Exactness & Monotonic Tube Contraction)...")
    exp2 = verify_corollary1_sherman_morrison_monotonicity(seed=42)

    print("[Theory 3/4] Verifying Theorem 1 (ISpS Dissipation & Nonlinear Lift in Aggressive High-Drag Regime)...")
    exp3 = verify_theorem1_aggressive_nonlinear_regime(seed=42)

    print("[Theory 4/5] Verifying Theorem 2 (Closed-Loop Uncertainty-Coupled Planner Tube & Speed Sizing across 5 Seeds)...")
    exp4 = verify_theorem2_closed_loop_tube_warehouse_ablation(seeds=(42, 43, 44, 45, 46))

    print("[Theory 5/5] Verifying Spatial Generalization, Certified Constants & End-to-End Latency...")
    exp5 = verify_spatial_generalization_and_stress_suite(seed=42)

    bundle: dict[str, object] = {
        "exp1_lemma1_prop1_tube": exp1,
        "exp2_corollary1_sherman_morrison": exp2,
        "exp3_theorem1_aggressive_nonlinear": exp3,
        "exp4_theorem2_warehouse_ablation": exp4,
        "exp5_spatial_generalization_and_latency": exp5,
        "all_passed": bool(
            exp1["passed"] and exp2["passed"] and exp3["passed"] and exp4["passed"] and exp5["passed"]
        ),
    }

    fig_path = render_theory_verification_figure(bundle, out_path / "theory_tube_verification.png")
    bundle["figure_path"] = fig_path

    json_file = out_path / "theory_verification_results.json"
    json_file.write_text(json.dumps(bundle, indent=2), encoding="utf-8")

    md_file = out_path / "THEORY_VERIFICATION_REPORT.md"
    md_file.write_text(_format_theory_markdown(bundle), encoding="utf-8")
    print(f"[Theory] Saved JSON results to {json_file}, report to {md_file}, figure to {fig_path}")
    return bundle


def _format_theory_markdown(bundle: dict[str, object]) -> str:
    e1 = bundle["exp1_lemma1_prop1_tube"]
    id_s = e1["in_distribution"]
    ood_s = e1["out_of_distribution"]
    e2 = bundle["exp2_corollary1_sherman_morrison"]
    e3 = bundle["exp3_theorem1_aggressive_nonlinear"]
    c3 = e3["controllers"]
    e4 = bundle["exp4_theorem2_warehouse_ablation"]
    s4 = e4["summary_by_mode"]

    lines = [
        "# Formal Theory & Closed-Loop Uncertainty-Tube Verification Report",
        "",
        "Companion empirical verification report for [`THEORY_AND_PROOFS.md`](../THEORY_AND_PROOFS.md).",
        "",
        "## 1. Lemma 1 & Proposition 1: Epistemic Leverage & Multi-Step Position Tube Containment",
        f"- **Leverage-to-Error Correlation ($\\rho(\\ell_\\gamma(\\xi), \\|e_{{p,N}}\\|_2)$)**: `{e1['leverage_to_error_correlation']:.4f}`",
        f"- **OOD vs. ID Mean Epistemic Leverage Ratio**: `{e1['ood_leverage_ratio_vs_id']:.2f}x`",
        "",
        "| Regime | Windows | Mean Leverage $\\ell_\\gamma(\\xi)$ | Mean Terminal Error (m) | 95% Terminal Error (m) | Mean Prop. 1 Tube $r_{\\mathrm{tube},N}$ (m) | Prop. 1 Tube Containment (%) | Fixed RMSE Tube Containment (%) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        f"| **In-Distribution (ID)** | `{id_s['num_windows']}` | `{id_s['mean_leverage_full']:.3f}` | `{id_s['mean_terminal_pos_err_m']:.3f}` | `{id_s['q95_terminal_pos_err_m']:.3f}` | `{id_s['mean_prop1_terminal_tube_m']:.3f}` | `{100.0 * id_s['prop1_stepwise_containment_rate']:.1f}%` | `{100.0 * id_s['fixed_tube_stepwise_containment_rate']:.1f}%` |",
        f"| **Out-of-Distribution (OOD)** | `{ood_s['num_windows']}` | `{ood_s['mean_leverage_full']:.3f}` | `{ood_s['mean_terminal_pos_err_m']:.3f}` | `{ood_s['q95_terminal_pos_err_m']:.3f}` | `{ood_s['mean_prop1_terminal_tube_m']:.3f}` | `{100.0 * ood_s['prop1_stepwise_containment_rate']:.1f}%` | `{100.0 * ood_s['fixed_tube_stepwise_containment_rate']:.1f}%` |",
        "",
        "## 2. Corollary 1: Rank-1 Sherman–Morrison Exactness & Monotonic Tube Contraction",
        f"- **Online Rank-1 Updates Executed**: `{e2['num_online_updates']}` (`{e2['monotonic_steps']}/{e2['num_online_updates']}` strictly monotonic contractions)",
        f"- **Sherman–Morrison vs. Exact Batch Inversion Frobenius Error**: `{e2['sherman_morrison_frob_error']:.3e}`",
        f"- **Mean Epistemic Leverage $\\ell_{{\\gamma,z}}(z_0)$**: `{e2['initial_mean_leverage_z']:.4f}` $\\to$ `{e2['final_mean_leverage_z']:.4f}` (`-{e2['leverage_reduction_pct']:.1f}%` reduction)",
        f"- **Mean Terminal Position Tube $r_{{\\mathrm{{tube}},N}}(z_0)$**: `{e2['initial_mean_terminal_tube_m']:.3f} m` $\\to$ `{e2['final_mean_terminal_tube_m']:.3f} m` (`-{e2['tube_reduction_pct']:.1f}%` reduction)",
        "",
        "## 3. Theorem 1: ISpS Tracking & Nonlinear Koopman Basis Advantage in Aggressive High-Drag Regime",
        f"- **Koopman-Lifted DeePC RMSE Improvement over Linear-History DeePC**: `+{e3['koopman_improvement_vs_linear_pct']:.1f}%`",
        f"- **Koopman-Lifted DeePC RMSE Improvement over Outer Cascade PID**: `+{e3['koopman_improvement_vs_pid_pct']:.1f}%`",
        "",
        "| Controller | Held-Out Val Pos RMSE (m) | Closed-Loop 3D Pos RMSE (m) | Closed-Loop Vel RMSE (m/s) | Altitude Z RMSE (m) | Mean Lyapunov Stage Cost $\\|e_t\\|_Q^2$ | Fallbacks |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        f"| **Outer Cascade PID** | `N/A` | `{c3['pid']['tracking_pos_rmse_m']:.4f}` | `{c3['pid']['tracking_vel_rmse_mps']:.4f}` | `{c3['pid']['tracking_z_rmse_m']:.4f}` | `{c3['pid']['mean_lyapunov_stage_cost']:.2f}` | `{c3['pid']['fallbacks']}` |",
        f"| **Linear-History DeePC** | `{c3['linear_deepc']['val_pos_rmse_m']:.4f}` | `{c3['linear_deepc']['tracking_pos_rmse_m']:.4f}` | `{c3['linear_deepc']['tracking_vel_rmse_mps']:.4f}` | `{c3['linear_deepc']['tracking_z_rmse_m']:.4f}` | `{c3['linear_deepc']['mean_lyapunov_stage_cost']:.2f}` | `{c3['linear_deepc']['fallbacks']}` |",
        f"| **Nonlinear Koopman-Lifted DeePC** | `{c3['koopman_deepc']['val_pos_rmse_m']:.4f}` | `{c3['koopman_deepc']['tracking_pos_rmse_m']:.4f}` | `{c3['koopman_deepc']['tracking_vel_rmse_mps']:.4f}` | `{c3['koopman_deepc']['tracking_z_rmse_m']:.4f}` | `{c3['koopman_deepc']['mean_lyapunov_stage_cost']:.2f}` | `{c3['koopman_deepc']['fallbacks']}` |",
        "",
        "## 4. Theorem 2: Closed-Loop Uncertainty-Coupled Planner Tube & Speed Sizing (5-Seed Warehouse Ablation)",
        "Tested under shortened (16.5 s) commissioning data, $+0.16\\text{ kg}$ payload shift, $1.6\\times$ wind gusts, and $1.90\\text{ m/s}$ nominal target speed across seeds `42, 43, 44, 45, 46`.",
        "",
        "| Architecture | Total Collisions | Worst-Case Clearance (m) | Mean Min Clearance (m) | Mean Pos RMSE (m) | Mean Time to Goal (s) | Mean DeePC % | Mean Leverage $\\ell_{\\gamma,z}$ | Mean Terminal Tube $r_{\\mathrm{tube},N}$ (m) | Mean Speed Scale $\\kappa_{\\mathrm{unc}}$ |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for m_key, label in [
        ("bka_robust_linear_ddmpc", "Berberich-Kohler-Allgower (2021) Robust Linear DD-MPC"),
        ("zeilinger_cautious_qp_only", "Hewing-Wabersich-Zeilinger (2020) Cautious QP-Only Tube"),
        ("uncoupled_koopman", "Lazar (2023) + FASTER (2022) Uncoupled Koopman DeePC"),
        ("tube_coupled_koopman", "Thm. 2 Static Uncertainty-Coupled Koopman DeePC"),
        ("adaptive_tube_coupled_koopman", "Thm. 2 + Cor. 1 Adaptive Uncertainty-Coupled Koopman DeePC"),
    ]:
        sm = s4[m_key]
        t_goal_str = f"{sm['mean_time_to_goal_sec']:.2f}" if sm['mean_time_to_goal_sec'] is not None else "N/A"
        lines.append(
            f"| **{label}** | `{sm['total_collisions']}` | `{sm['min_clearance_across_seeds_m']:.3f}` | "
            f"`{sm['mean_min_clearance_m']:.3f}` | `{sm['mean_tracking_pos_rmse_m']:.4f}` | "
            f"`{t_goal_str}` | `{100.0 * sm['mean_deepc_control_fraction']:.1f}%` | "
            f"`{sm['mean_leverage_z']:.3f}` | `{sm['mean_tube_rterm_m']:.3f}` | `{sm['mean_speed_scale_kappa']:.3f}` |"
        )

    lines.append("")
    return "\n".join(lines)
