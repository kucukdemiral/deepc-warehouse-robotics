"""Ridge basis-function Koopman Data-Enabled Predictive Control (DeePC),
online excitation generator, contiguous train/validation block splitter,
readiness gate, shadow-mode verifier, and OSQP receding-horizon solver.

Reference:
- M. Lazar, "Basis-Functions Nonlinear Data-Enabled Predictive Control:
  Consistent and Computationally Efficient Formulations," Sections III-A & III-B,
  arXiv:2311.05360.
"""

from __future__ import annotations
from collections import deque
from dataclasses import dataclass, field
import time
import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
import osqp

from .config import AirframeConfig, ControlLimitsConfig, DeePCConfig
from .controllers import OuterCommand, OuterPIDController, apply_outer_command_limits
from .estimator import EstimatedState


@dataclass
class TransitionSample:
    """Single 25 Hz outer-loop command-to-measurement sample.

    Pairs command u_k applied on [t_k, t_{k+1}] with the measurement taken at t_{k+1}.
    """
    t_start: float
    t_end: float
    u_cmd: np.ndarray        # [u_thrust, p_ref, q_ref] applied on [t_k, t_{k+1}]
    pos_start: np.ndarray    # [x, y, z] estimated position at t_k [m]
    vel_start: np.ndarray    # [vx, vy, vz] estimated velocity at t_k [m/s]
    yaw_start: float         # estimated yaw at t_k [rad]
    pos_end: np.ndarray      # [x, y, z] estimated position at t_{k+1} [m]
    vel_end: np.ndarray      # [vx, vy, vz] estimated velocity at t_{k+1} [m/s]
    tilt_end: np.ndarray     # [roll, pitch] estimated attitude at t_{k+1} [rad]
    rates_end: np.ndarray    # [p, q] estimated body roll/pitch rates at t_{k+1} [rad/s]

    @property
    def y_out(self) -> np.ndarray:
        """5D output vector [vx, vy, vz, roll, pitch] at end of interval."""
        return np.concatenate([self.vel_end, self.tilt_end])


@dataclass
class ReadinessReport:
    """Detailed readiness gate evaluation record."""
    passed: bool = False
    reasons: list[str] = field(default_factory=list)
    num_train_samples: int = 0
    num_val_samples: int = 0
    num_train_windows: int = 0
    num_val_windows: int = 0
    excitation_std: tuple[float, float, float] = (0.0, 0.0, 0.0)
    condition_number: float = float("inf")
    val_pos_rmse_m: float = float("inf")
    val_vel_rmse_mps: float = float("inf")
    val_tilt_rmse_rad: float = float("inf")
    env_max_speed_xy: float = 0.0
    env_max_tilt_rad: float = 0.0
    env_max_climb_mps: float = 0.0
    env_max_braking_mps2: float = 0.0
    estimates_fresh: bool = False
    shadow_solves_passed: int = 0
    required_shadow_solves: int = 0

    def to_dict(self) -> dict[str, object]:
        return {
            "passed": self.passed,
            "reasons": list(self.reasons),
            "num_train_samples": self.num_train_samples,
            "num_val_samples": self.num_val_samples,
            "num_train_windows": self.num_train_windows,
            "num_val_windows": self.num_val_windows,
            "excitation_std": list(self.excitation_std),
            "condition_number": float(self.condition_number),
            "val_pos_rmse_m": float(self.val_pos_rmse_m),
            "val_vel_rmse_mps": float(self.val_vel_rmse_mps),
            "val_tilt_rmse_rad": float(self.val_tilt_rmse_rad),
            "env_max_speed_xy": float(self.env_max_speed_xy),
            "env_max_tilt_rad": float(self.env_max_tilt_rad),
            "env_max_climb_mps": float(self.env_max_climb_mps),
            "env_max_braking_mps2": float(self.env_max_braking_mps2),
            "estimates_fresh": self.estimates_fresh,
            "shadow_solves_passed": self.shadow_solves_passed,
            "required_shadow_solves": self.required_shadow_solves,
        }


@dataclass
class UncertaintyTubeProfile:
    """Analytical & conformally-calibrated Koopman epistemic uncertainty tube (Lemma 1, Prop. 1, Thm. 2)."""
    leverage_z: float                        # History-only ridge leverage l_{gamma,z}(z0)
    leverage_full: float                     # Full state-action ridge leverage l_gamma(xi)
    r_tube_horizon_m: np.ndarray             # (N,) step-k position error tube radius r_{tube,k} [m]
    r_tube_10step_m: float                   # Short-horizon (0.4s, k=10) tube radius [m]
    r_tube_terminal_m: float                 # Terminal (1.0s, k=N) tube radius [m]
    extra_inflation_m: float                 # Dynamic obstacle inflation increment Delta R_inflate [m]
    speed_scale_kappa: float                 # Epistemic reference speed scaling factor kappa_unc in [kappa_min, 1]


@dataclass
class DeePCSolveResult:
    """Output of a single 25 Hz receding-horizon DeePC solve."""
    success: bool
    command: OuterCommand
    solve_time_ms: float
    status: str
    fallback_reason: str = ""
    pred_positions: np.ndarray | None = None   # (N, 3)
    pred_velocities: np.ndarray | None = None  # (N, 3)
    pred_tilts: np.ndarray | None = None       # (N, 2)
    tube_profile: UncertaintyTubeProfile | None = None
    u_opt: np.ndarray | None = None            # (3*N,)
    slack_tilt: float = 0.0
    slack_corr: float = 0.0


class CommissioningExcitationGenerator:
    """Generates bounded reference maneuvers inside the clear launch volume plus
    independent, bounded pseudorandom excitation on all 3 outer command channels.
    """

    def __init__(
        self,
        start_pos: np.ndarray,
        clear_radius_xy: float,
        z_range: tuple[float, float],
        seed: int = 42,
    ) -> None:
        self.center = np.asarray(start_pos, dtype=float).copy()
        self.clear_radius_xy = float(clear_radius_xy)
        self.z_range = z_range
        self.rng = np.random.default_rng(seed + 101)

        # Independent multisine frequencies (Hz) and random phases for [u_T, p_ref, q_ref]
        self.freqs_u = np.array([0.41, 0.87, 1.43, 2.15, 3.05], dtype=float)
        self.freqs_p = np.array([0.37, 0.79, 1.31, 1.97, 2.83, 3.71], dtype=float)
        self.freqs_q = np.array([0.43, 0.83, 1.39, 2.09, 2.93, 3.89], dtype=float)
        self.phases_u = self.rng.uniform(0.0, 2.0 * np.pi, size=len(self.freqs_u))
        self.phases_p = self.rng.uniform(0.0, 2.0 * np.pi, size=len(self.freqs_p))
        self.phases_q = self.rng.uniform(0.0, 2.0 * np.pi, size=len(self.freqs_q))

    def reference_at(self, t_exc: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute bounded commissioning trajectory (pos_ref, vel_ref, acc_ref) inside clear volume.

        Covers horizontal speeds up to ~1.35 m/s, climbs/descents up to ~0.48 m/s,
        tilts up to ~0.20 rad, and explicit braking reversals while staying within 1.15 m
        of the launch center (well inside the 2.2 m clear launch radius).
        """
        if t_exc <= 0.0:
            return self.center.copy(), np.zeros(3), np.zeros(3)

        # Smooth envelope ramp-in over 1.0 s
        env = float(np.clip(t_exc / 1.0, 0.0, 1.0))
        d_env = 1.0 if t_exc < 1.0 else 0.0

        wx1, wx2 = 2.0 * np.pi * 0.24, 2.0 * np.pi * 0.42
        wy1, wy2 = 2.0 * np.pi * 0.31, 2.0 * np.pi * 0.48
        wz1, wz2 = 2.0 * np.pi * 0.22, 2.0 * np.pi * 0.39

        ax1, ax2 = 0.62, 0.30
        ay1, ay2 = 0.58, 0.28
        az1, az2 = 0.28, 0.14

        dx = ax1 * np.sin(wx1 * t_exc) + ax2 * np.sin(wx2 * t_exc)
        dy = ay1 * np.sin(wy1 * t_exc) + ay2 * np.cos(wy2 * t_exc) - ay2
        dz = az1 * np.sin(wz1 * t_exc) + az2 * np.sin(wz2 * t_exc)

        vx = ax1 * wx1 * np.cos(wx1 * t_exc) + ax2 * wx2 * np.cos(wx2 * t_exc)
        vy = ay1 * wy1 * np.cos(wy1 * t_exc) - ay2 * wy2 * np.sin(wy2 * t_exc)
        vz = az1 * wz1 * np.cos(wz1 * t_exc) + az2 * wz2 * np.cos(wz2 * t_exc)

        acc_x = -ax1 * (wx1 ** 2) * np.sin(wx1 * t_exc) - ax2 * (wx2 ** 2) * np.sin(wx2 * t_exc)
        acc_y = -ay1 * (wy1 ** 2) * np.sin(wy1 * t_exc) - ay2 * (wy2 ** 2) * np.cos(wy2 * t_exc)
        acc_z = -az1 * (wz1 ** 2) * np.sin(wz1 * t_exc) - az2 * (wz2 ** 2) * np.sin(wz2 * t_exc)

        pos_ref = self.center + env * np.array([dx, dy, dz], dtype=float)
        vel_ref = env * np.array([vx, vy, vz], dtype=float) + d_env * np.array([dx, dy, dz], dtype=float)
        acc_ref = env * np.array([acc_x, acc_y, acc_z], dtype=float)
        return pos_ref, vel_ref, acc_ref

    def command_perturbation(self, t_exc: float) -> OuterCommand:
        """Compute independent bounded pseudorandom excitation [du_T, dp_ref, dq_ref]."""
        if t_exc <= 0.0:
            return OuterCommand(0.0, 0.0, 0.0)

        du_multi = np.sum(np.sin(2.0 * np.pi * self.freqs_u * t_exc + self.phases_u)) / np.sqrt(len(self.freqs_u))
        dp_multi = np.sum(np.sin(2.0 * np.pi * self.freqs_p * t_exc + self.phases_p)) / np.sqrt(len(self.freqs_p))
        dq_multi = np.sum(np.sin(2.0 * np.pi * self.freqs_q * t_exc + self.phases_q)) / np.sqrt(len(self.freqs_q))

        du_prbs = self.rng.uniform(-1.0, 1.0)
        dp_prbs = self.rng.uniform(-1.0, 1.0)
        dq_prbs = self.rng.uniform(-1.0, 1.0)

        du_t = float(np.clip(0.022 * du_multi + 0.014 * du_prbs, -0.045, 0.045))
        dp_r = float(np.clip(0.28 * dp_multi + 0.16 * dp_prbs, -0.55, 0.55))
        dq_r = float(np.clip(0.28 * dq_multi + 0.16 * dq_prbs, -0.55, 0.55))
        return OuterCommand(u_thrust=du_t, p_ref=dp_r, q_ref=dq_r)


class KoopmanDeePCController:
    """Ridge basis-function Koopman Data-Enabled Predictive Controller (Lazar 2023)."""

    def __init__(
        self,
        airframe: AirframeConfig,
        limits: ControlLimitsConfig,
        cfg: DeePCConfig,
        dt_outer: float = 0.04,
    ) -> None:
        self.airframe = airframe
        self.limits = limits
        self.cfg = cfg
        self.dt = float(dt_outer)
        self.u_hover = float(airframe.hover_normalized_thrust)

        # Logged contiguous transition samples during flight
        self.samples: list[TransitionSample] = []
        self.recent_history: deque[TransitionSample] = deque(maxlen=cfg.T_ini)

        # Learned basis-function DeePC matrices
        self.is_fitted: bool = False
        self.z_mean: np.ndarray | None = None
        self.z_std: np.ndarray | None = None
        self.Theta_z: np.ndarray | None = None   # (5*N, n_z)
        self.Theta_u: np.ndarray | None = None   # (5*N, 3*N)
        self.S_int: np.ndarray = self._build_velocity_integrator()
        self.condition_number: float = float("inf")

        # Readiness & shadow mode tracking
        self.readiness: ReadinessReport = ReadinessReport(
            required_shadow_solves=cfg.required_shadow_solves
        )
        self.shadow_solves_passed: int = 0
        self.solve_times_ms: list[float] = []
        self.deadline_misses: int = 0

        # Pre-factored OSQP solver cache (populated in _setup_osqp_solver)
        self._osqp_prob: osqp.OSQP | None = None
        self._Theta_p: np.ndarray | None = None
        self._D_u: np.ndarray | None = None
        self._tilt_idx: np.ndarray | None = None
        self._w_y: np.ndarray | None = None
        self._w_p: np.ndarray | None = None
        self._r_eff: np.ndarray | None = None
        self._r_du: np.ndarray | None = None
        self._u_nom: np.ndarray | None = None
        self._l_var: np.ndarray | None = None
        self._u_var: np.ndarray | None = None
        self._du_max_vec: np.ndarray | None = None

        # Epistemic leverage & multi-step uncertainty tube state (Lemma 1, Prop. 1, Thm. 2, Cor. 1)
        self._gram_inv: np.ndarray | None = None        # (n_z + 3N, n_z + 3N) inverse of (M M^T + gamma I)
        self._gram_z_inv: np.ndarray | None = None      # (n_z, n_z) inverse of (Z0 Z0^T + gamma I)
        self._Cross_YM: np.ndarray | None = None        # (5N, n_z + 3N) cross-covariance Y_f M^T
        self.L_vel_k: np.ndarray = np.full(cfg.N_horizon, 0.35, dtype=float)
        self.eps_vel_k: np.ndarray = np.full(cfg.N_horizon, 0.08, dtype=float)
        self.conformal_alpha: float = 1.0
        self.val_leverage_z_median: float = 0.20
        self.val_leverage_full_median: float = 0.25
        self.delta_leverage_u: float = 0.12
        self.online_updates_count: int = 0
        self.last_tube_profile: UncertaintyTubeProfile | None = None

    def _build_velocity_integrator(self) -> np.ndarray:
        """Build matrix S_int (3N x 5N) that integrates predicted velocities [vx, vy, vz]
        over the N-step horizon using trapezoidal/Euler integration.
        """
        N = self.cfg.N_horizon
        S = np.zeros((3 * N, 5 * N), dtype=float)
        for j in range(N):
            for i in range(j + 1):
                weight = self.dt if i < j else 0.75 * self.dt
                S[3 * j : 3 * (j + 1), 5 * i : 5 * i + 3] = weight * np.eye(3)
        return S

    def reset(self) -> None:
        self.samples.clear()
        self.recent_history.clear()
        self.is_fitted = False
        self.z_mean = None
        self.z_std = None
        self.Theta_z = None
        self.Theta_u = None
        self.condition_number = float("inf")
        self.shadow_solves_passed = 0
        self.readiness = ReadinessReport(required_shadow_solves=self.cfg.required_shadow_solves)
        self.solve_times_ms.clear()
        self.deadline_misses = 0
        self._gram_inv = None
        self._gram_z_inv = None
        self._Cross_YM = None
        self.online_updates_count = 0
        self.last_tube_profile = None

    def record_sample(self, sample: TransitionSample) -> None:
        """Append synchronized outer-loop command-to-measurement sample."""
        self.samples.append(sample)
        self.recent_history.append(sample)

    def lift_raw_window(self, window: list[TransitionSample]) -> np.ndarray:
        """Lift T_ini history samples into Koopman observable vector z_0 (without world position).

        Includes:
        - Constant 1.0
        - Recent commands [u_T - u_T*, p_ref, q_ref] for each of the T_ini steps
        - Estimated world-frame velocities [vx, vy, vz], tilt [roll, pitch], and body rates [p, q]
        - If use_nonlinear_lift is True:
          - Nonlinear tilt-thrust coupling projections in world frame:
            u_T * (cos(psi)*sin(theta)*cos(phi) + sin(psi)*sin(phi)),
            u_T * (sin(psi)*sin(theta)*cos(phi) - cos(psi)*sin(phi)),
            u_T * cos(phi)*cos(theta) - u_T*
          - Geometric tangent observables: tan(phi), tan(theta)
          - Quadratic aerodynamic drag observables:
            |vx|*vx, |vy|*vy, |vz|*vz, ||v||*vx, ||v||*vy
          - Attitude-rate coupling: phi*p, theta*q
        """
        assert len(window) == self.cfg.T_ini
        lin_parts: list[float] = []
        nl_parts: list[float] = []

        for s in window:
            u_t, p_r, q_r = s.u_cmd
            vx, vy, vz = s.vel_end
            phi, theta = s.tilt_end
            p_b, q_b = s.rates_end

            lin_parts.extend([
                (u_t - self.u_hover) / 0.12,
                p_r / 1.0,
                q_r / 1.0,
                vx / 1.5,
                vy / 1.5,
                vz / 1.0,
                phi / 0.25,
                theta / 0.25,
                p_b / 1.0,
                q_b / 1.0,
            ])

        if self.cfg.use_nonlinear_lift:
            def _nl_obs(s: TransitionSample) -> list[float]:
                u_t, _, _ = s.u_cmd
                vx, vy, vz = s.vel_end
                phi, theta = s.tilt_end
                c_phi, s_phi = np.cos(phi), np.sin(phi)
                c_th, s_th = np.cos(theta), np.sin(theta)
                c_psi, s_psi = np.cos(s.yaw_start), np.sin(s.yaw_start)

                # Tilt coupling & vertical cosine lift loss observables
                tx_exact = c_psi * s_th * c_phi + s_psi * s_phi
                ty_exact = s_psi * s_th * c_phi - c_psi * s_phi
                cos_loss = 1.0 - c_phi * c_th
                fz_tilt_cpl = u_t * c_phi * c_th - self.u_hover

                # Quadratic aerodynamic drag observables
                speed = float(np.hypot(np.hypot(vx, vy), vz))
                drag_x = abs(vx) * vx
                drag_y = abs(vy) * vy
                drag_z = abs(vz) * vz
                drag_sx = speed * vx
                drag_sy = speed * vy
                return [tx_exact, ty_exact, cos_loss, fz_tilt_cpl, drag_x, drag_y, drag_z, drag_sx, drag_sy]

            nl_last = _nl_obs(window[-1])
            nl_mean = np.mean([_nl_obs(s) for s in window[-4:]], axis=0).tolist()
            nl_parts.extend(nl_last)
            nl_parts.extend(nl_mean)

        features = np.array(lin_parts + nl_parts, dtype=float)
        return np.concatenate([[1.0], features])

    def _standardize_z(self, Z_raw: np.ndarray, fit_stats: bool = False) -> np.ndarray:
        """Center non-constant rows of Z_0 using strictly training-block mean and bounded scale."""
        n_lin = 10 * self.cfg.T_ini
        if Z_raw.ndim == 1:
            z_out = Z_raw.copy()
            assert self.z_mean is not None and self.z_std is not None
            z_out[1:] = (z_out[1:] - self.z_mean) / self.z_std
            if self.cfg.use_nonlinear_lift and z_out.shape[0] > 1 + n_lin:
                z_out[1 + n_lin :] *= 0.28
            return z_out

        Z_out = Z_raw.copy()
        if fit_stats:
            self.z_mean = np.mean(Z_out[1:, :], axis=1)
            std = np.std(Z_out[1:, :], axis=1)
            self.z_std = np.maximum(std, 0.20)
        assert self.z_mean is not None and self.z_std is not None
        Z_out[1:, :] = (Z_out[1:, :] - self.z_mean[:, None]) / self.z_std[:, None]
        if self.cfg.use_nonlinear_lift and Z_out.shape[0] > 1 + n_lin:
            Z_out[1 + n_lin :, :] *= 0.28
        return Z_out

    def _construct_hankel_blocks(
        self, block: list[TransitionSample]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[TransitionSample]]:
        """Construct (Z0_raw, Uf, Yf, start_samples) from a contiguous block of samples."""
        T_ini = self.cfg.T_ini
        N = self.cfg.N_horizon
        total_len = len(block)
        num_win = total_len - (T_ini + N) + 1
        if num_win <= 0:
            return np.empty((0, 0)), np.empty((0, 0)), np.empty((0, 0)), []

        z_list: list[np.ndarray] = []
        uf_list: list[np.ndarray] = []
        yf_list: list[np.ndarray] = []
        anchor_list: list[TransitionSample] = []

        for w in range(num_win):
            hist_slice = block[w : w + T_ini]
            fut_slice = block[w + T_ini : w + T_ini + N]
            z0 = self.lift_raw_window(hist_slice)
            uf = np.concatenate([s.u_cmd for s in fut_slice])
            yf = np.concatenate([s.y_out for s in fut_slice])
            z_list.append(z0)
            uf_list.append(uf)
            yf_list.append(yf)
            anchor_list.append(hist_slice[-1])

        Z0_raw = np.column_stack(z_list)
        Uf = np.column_stack(uf_list)
        Yf = np.column_stack(yf_list)
        return Z0_raw, Uf, Yf, anchor_list

    def fit_and_evaluate(
        self,
        current_est: EstimatedState,
        freshness_timeout_sec: float = 0.12,
    ) -> ReadinessReport:
        """Split collected data into contiguous training and validation blocks,
        fit ridge basis-function Koopman DeePC via stable Cholesky factorization,
        and evaluate multi-step validation error and readiness gate criteria.
        """
        T_ini = self.cfg.T_ini
        N = self.cfg.N_horizon
        min_block_samples = T_ini + N + 5

        report = ReadinessReport(required_shadow_solves=self.cfg.required_shadow_solves)
        total_samples = len(self.samples)
        report.estimates_fresh = current_est.is_fresh(freshness_timeout_sec)
        report.shadow_solves_passed = self.shadow_solves_passed

        if total_samples > 1:
            u_all = np.array([s.u_cmd for s in self.samples], dtype=float)
            u_std = tuple(float(x) for x in np.std(u_all, axis=0))
            report.excitation_std = (u_std[0], u_std[1], u_std[2])

            vels = np.array([s.vel_end for s in self.samples], dtype=float)
            tilts = np.array([s.tilt_end for s in self.samples], dtype=float)
            speeds_xy = np.hypot(vels[:, 0], vels[:, 1])
            dv_xy = np.diff(speeds_xy) / self.dt
            braking_rates = -dv_xy[dv_xy < 0.0] if np.any(dv_xy < 0.0) else np.array([0.0])

            report.env_max_speed_xy = float(np.max(speeds_xy))
            report.env_max_tilt_rad = float(np.max(np.abs(tilts)))
            report.env_max_climb_mps = float(np.max(np.abs(vels[:, 2])))
            report.env_max_braking_mps2 = float(np.max(braking_rates))

        if total_samples < 2 * min_block_samples:
            if total_samples > 1:
                if report.excitation_std[0] < self.cfg.min_excitation_std_thrust:
                    report.reasons.append(
                        f"Low thrust excitation std ({report.excitation_std[0]:.4f} < {self.cfg.min_excitation_std_thrust:.4f})"
                    )
                if report.excitation_std[1] < self.cfg.min_excitation_std_rate or report.excitation_std[2] < self.cfg.min_excitation_std_rate:
                    report.reasons.append(
                        f"Low roll/pitch rate excitation std (({report.excitation_std[1]:.3f}, {report.excitation_std[2]:.3f}) < {self.cfg.min_excitation_std_rate:.3f})"
                    )
                if report.env_max_speed_xy < self.cfg.min_env_speed_xy:
                    report.reasons.append(
                        f"Insufficient horizontal speed envelope ({report.env_max_speed_xy:.2f} < {self.cfg.min_env_speed_xy:.2f} m/s)"
                    )
                if report.env_max_tilt_rad < self.cfg.min_env_tilt_rad:
                    report.reasons.append(
                        f"Insufficient tilt envelope ({report.env_max_tilt_rad:.3f} < {self.cfg.min_env_tilt_rad:.3f} rad)"
                    )
            report.reasons.append(
                f"Insufficient commissioning samples ({total_samples} < {2 * min_block_samples})"
            )
            self.readiness = report
            return report

        # 1. Contiguous split BEFORE constructing overlapping windows
        n_train = int(round(self.cfg.train_fraction * total_samples))
        n_train = max(min_block_samples, min(n_train, total_samples - min_block_samples))
        train_block = self.samples[:n_train]
        val_block = self.samples[n_train:]

        report.num_train_samples = len(train_block)
        report.num_val_samples = len(val_block)

        Z0_train_raw, Uf_train, Yf_train, _ = self._construct_hankel_blocks(train_block)
        Z0_val_raw, Uf_val, Yf_val, val_anchors = self._construct_hankel_blocks(val_block)

        report.num_train_windows = Z0_train_raw.shape[1]
        report.num_val_windows = Z0_val_raw.shape[1]

        if report.num_train_windows < 20 or report.num_val_windows < 5:
            report.reasons.append("Insufficient contiguous training or validation windows")
            self.readiness = report
            return report

        # 2. Fit standardization strictly on training block
        Z0_train = self._standardize_z(Z0_train_raw, fit_stats=True)
        Z0_val = self._standardize_z(Z0_val_raw, fit_stats=False)

        # 3. Form M = [Z0; Uf] and solve (M M^T + gamma I) G = I via stable Cholesky factorization
        M = np.vstack([Z0_train, Uf_train])
        n_m = M.shape[0]
        gram = M @ M.T + self.cfg.ridge_gamma * np.eye(n_m)

        # Condition number of regularized Gram matrix
        svals = sla.svdvals(gram)
        cond_num = float(svals[0] / max(svals[-1], 1e-15))
        report.condition_number = cond_num
        self.condition_number = cond_num

        try:
            c_fac, lower = sla.cho_factor(gram, lower=True, check_finite=True)
            # Predictor: (M M^T + gamma I) g = [z0; uf], y_pred = Yf M^T g
            # Therefore Theta = Yf M^T (M M^T + gamma I)^{-1}
            rhs_T = M @ Yf_train.T  # ((n_z + 3N), 5N)
            Theta_T = sla.cho_solve((c_fac, lower), rhs_T, check_finite=True)
            Theta = Theta_T.T       # (5N, n_z + 3N)

            # Store Gram inverses and cross-covariance for epistemic leverage & Sherman-Morrison updates
            self._gram_inv = sla.cho_solve((c_fac, lower), np.eye(n_m, dtype=float), check_finite=True)
            self._Cross_YM = rhs_T.T.copy()  # (5N, n_z + 3N)
            n_z = Z0_train.shape[0]
            gram_z = Z0_train @ Z0_train.T + self.cfg.ridge_gamma * np.eye(n_z)
            cz_fac, cz_lower = sla.cho_factor(gram_z, lower=True, check_finite=True)
            self._gram_z_inv = sla.cho_solve((cz_fac, cz_lower), np.eye(n_z, dtype=float), check_finite=True)
        except Exception as exc:
            report.reasons.append(f"Cholesky factorization failed: {exc}")
            self.readiness = report
            return report

        self.Theta_z = Theta[:, :n_z]
        self.Theta_u = Theta[:, n_z:]
        self._setup_osqp_solver()
        self.is_fitted = True

        # 4. Evaluate held-out multi-step prediction error on validation block
        # Using exact formula: solve (M M^T + gamma I) g = [z0_val; uf_val], y_hat = Yf M^T g
        val_inputs = np.vstack([Z0_val, Uf_val])
        g_val = sla.cho_solve((c_fac, lower), val_inputs, check_finite=True)
        Y_pred_val = (Yf_train @ (M.T @ g_val))  # (5N, num_val_windows)

        # Compute validation ridge leverage scores l_gamma(xi_w) and history leverage l_{gamma,z}(z0_w)
        gz_val = self._gram_z_inv @ Z0_val
        lev_full_val = np.sqrt(np.maximum(np.sum(val_inputs * g_val, axis=0), 1e-12))
        lev_z_val = np.sqrt(np.maximum(np.sum(Z0_val * gz_val, axis=0), 1e-12))
        self.val_leverage_full_median = float(np.median(lev_full_val))
        self.val_leverage_z_median = float(np.median(lev_z_val))
        diff_sq = np.maximum(lev_full_val ** 2 - lev_z_val ** 2, 1e-8)
        self.delta_leverage_u = float(np.quantile(np.sqrt(diff_sq), self.cfg.tube_confidence_quantile))

        vel_errs: list[float] = []
        tilt_errs: list[float] = []
        pos_errs: list[float] = []
        step_vel_err_mat = np.zeros((report.num_val_windows, N), dtype=float)
        step_pos_err_mat = np.zeros((report.num_val_windows, N), dtype=float)

        for w_idx in range(report.num_val_windows):
            y_true_w = Yf_val[:, w_idx].reshape(N, 5)
            y_pred_w = Y_pred_val[:, w_idx].reshape(N, 5)
            vel_errs.append(float(np.mean((y_pred_w[:, 0:3] - y_true_w[:, 0:3]) ** 2)))
            tilt_errs.append(float(np.mean((y_pred_w[:, 3:5] - y_true_w[:, 3:5]) ** 2)))
            step_vel_err_mat[w_idx, :] = np.linalg.norm(y_pred_w[:, 0:3] - y_true_w[:, 0:3], axis=1)

            # Integrate predicted velocities from anchor position at start of horizon
            p_anchor = val_anchors[w_idx].pos_end
            v_anchor = val_anchors[w_idx].vel_end
            p_pred_traj = (
                np.tile(p_anchor, N)
                + 0.25 * self.dt * np.tile(v_anchor, N)
                + self.S_int @ Y_pred_val[:, w_idx]
            ).reshape(N, 3)

            # True estimated positions across validation horizon
            fut_samples = val_block[w_idx + T_ini : w_idx + T_ini + N]
            p_true_traj = np.array([s.pos_end for s in fut_samples], dtype=float)
            pos_errs.append(float(np.mean((p_pred_traj - p_true_traj) ** 2)))
            step_pos_err_mat[w_idx, :] = np.linalg.norm(p_pred_traj - p_true_traj, axis=1)

        report.val_vel_rmse_mps = float(np.sqrt(np.mean(vel_errs)))
        report.val_tilt_rmse_rad = float(np.sqrt(np.mean(tilt_errs)))
        report.val_pos_rmse_m = float(np.sqrt(np.mean(pos_errs)))

        # Calibrate Lemma 1 & Proposition 1 horizon tube parameters (L_{v,k}, eps_{v,k}, conformal_alpha)
        q_lvl = float(np.clip(self.cfg.tube_confidence_quantile, 0.50, 0.995))
        for k_step in range(N):
            e_vk = step_vel_err_mat[:, k_step]
            eps_base = float(0.08 * np.quantile(e_vk, 0.15))
            slopes = np.maximum(0.0, e_vk - eps_base) / np.maximum(lev_full_val, 1e-4)
            L_k = float(np.quantile(slopes, q_lvl))
            self.eps_vel_k[k_step] = max(0.005, eps_base)
            self.L_vel_k[k_step] = max(0.14, L_k)

        # Conformal scaling factor so Proposition 1 position tube upper-bounds q_lvl of validation trajectories
        base_pos_tubes = np.zeros((report.num_val_windows, N), dtype=float)
        e_p0 = self.cfg.est_pos_err_bound_m + 0.25 * self.dt * self.cfg.est_vel_err_bound_mps
        for w_idx in range(report.num_val_windows):
            lev_w = lev_full_val[w_idx]
            ev_bound = self.L_vel_k * lev_w + self.eps_vel_k
            for j in range(N):
                weights = np.full(j + 1, self.dt, dtype=float)
                weights[-1] = 0.75 * self.dt
                base_pos_tubes[w_idx, j] = e_p0 + float(np.dot(weights, ev_bound[: j + 1]))
        ratios = np.max(step_pos_err_mat / np.maximum(base_pos_tubes, 1e-4), axis=1)
        self.conformal_alpha = float(np.clip(np.quantile(ratios, q_lvl), 0.90, 2.50))
        self.compute_uncertainty_tube()

        # 5. Check input excitation across all 3 outer command channels
        u_all = np.array([s.u_cmd for s in self.samples], dtype=float)
        u_std = tuple(float(x) for x in np.std(u_all, axis=0))
        report.excitation_std = (u_std[0], u_std[1], u_std[2])

        # 6. Check coverage of mission envelope (speed, tilt, climb, braking deceleration)
        vels = np.array([s.vel_end for s in self.samples], dtype=float)
        tilts = np.array([s.tilt_end for s in self.samples], dtype=float)
        speeds_xy = np.hypot(vels[:, 0], vels[:, 1])
        dv_xy = np.diff(speeds_xy) / self.dt
        braking_rates = -dv_xy[dv_xy < 0.0] if np.any(dv_xy < 0.0) else np.array([0.0])

        report.env_max_speed_xy = float(np.max(speeds_xy))
        report.env_max_tilt_rad = float(np.max(np.abs(tilts)))
        report.env_max_climb_mps = float(np.max(np.abs(vels[:, 2])))
        report.env_max_braking_mps2 = float(np.max(braking_rates))

        # 7. Check estimate freshness
        report.estimates_fresh = current_est.is_fresh(freshness_timeout_sec)
        report.shadow_solves_passed = self.shadow_solves_passed

        # Evaluate all gate criteria
        if u_std[0] < self.cfg.min_excitation_std_thrust:
            report.reasons.append(
                f"Low thrust excitation std ({u_std[0]:.4f} < {self.cfg.min_excitation_std_thrust:.4f})"
            )
        if u_std[1] < self.cfg.min_excitation_std_rate or u_std[2] < self.cfg.min_excitation_std_rate:
            report.reasons.append(
                f"Low roll/pitch rate excitation std (({u_std[1]:.3f}, {u_std[2]:.3f}) < {self.cfg.min_excitation_std_rate:.3f})"
            )
        if cond_num > self.cfg.max_condition_number:
            report.reasons.append(
                f"Poor Gram conditioning ({cond_num:.2e} > {self.cfg.max_condition_number:.2e})"
            )
        if report.val_pos_rmse_m > self.cfg.max_val_pos_rmse_m:
            report.reasons.append(
                f"Validation position RMSE too high ({report.val_pos_rmse_m:.3f} m > {self.cfg.max_val_pos_rmse_m:.3f} m)"
            )
        if report.val_vel_rmse_mps > self.cfg.max_val_vel_rmse_mps:
            report.reasons.append(
                f"Validation velocity RMSE too high ({report.val_vel_rmse_mps:.3f} m/s > {self.cfg.max_val_vel_rmse_mps:.3f} m/s)"
            )
        if report.env_max_speed_xy < self.cfg.min_env_speed_xy:
            report.reasons.append(
                f"Insufficient horizontal speed envelope ({report.env_max_speed_xy:.2f} < {self.cfg.min_env_speed_xy:.2f} m/s)"
            )
        if report.env_max_tilt_rad < self.cfg.min_env_tilt_rad:
            report.reasons.append(
                f"Insufficient tilt envelope ({report.env_max_tilt_rad:.3f} < {self.cfg.min_env_tilt_rad:.3f} rad)"
            )
        if report.env_max_climb_mps < self.cfg.min_env_climb_mps:
            report.reasons.append(
                f"Insufficient climb envelope ({report.env_max_climb_mps:.2f} < {self.cfg.min_env_climb_mps:.2f} m/s)"
            )
        if report.env_max_braking_mps2 < self.cfg.min_env_braking_mps2:
            report.reasons.append(
                f"Insufficient braking envelope ({report.env_max_braking_mps2:.2f} < {self.cfg.min_env_braking_mps2:.2f} m/s^2)"
            )
        if not report.estimates_fresh:
            report.reasons.append("State estimates are stale")
        if self.shadow_solves_passed < self.cfg.required_shadow_solves:
            report.reasons.append(
                f"Shadow solves incomplete ({self.shadow_solves_passed}/{self.cfg.required_shadow_solves})"
            )

        report.passed = len(report.reasons) == 0
        self.readiness = report
        return report

    def _setup_osqp_solver(self) -> None:
        """Pre-factor the constant OSQP matrices P_aug and A_mat once after learning Theta_u."""
        assert self.Theta_u is not None
        N = self.cfg.N_horizon
        n_u = 3 * N
        Theta_p = self.S_int @ self.Theta_u
        self._Theta_p = Theta_p

        q_vel_vec = np.array(self.cfg.q_vel, dtype=float)
        q_att_vec = np.array(self.cfg.q_att, dtype=float)
        q_pos_vec = np.array(self.cfg.q_pos, dtype=float)

        w_y = np.zeros(5 * N, dtype=float)
        w_p = np.zeros(3 * N, dtype=float)
        for j in range(N):
            mult = self.cfg.q_terminal_mult if j == N - 1 else 1.0
            w_p[3 * j : 3 * (j + 1)] = mult * q_pos_vec
            w_y[5 * j : 5 * j + 3] = mult * q_vel_vec
            w_y[5 * j + 3 : 5 * j + 5] = q_att_vec
        self._w_y = w_y
        self._w_p = w_p

        D_u = np.zeros((n_u, n_u), dtype=float)
        for j in range(N):
            D_u[3 * j : 3 * (j + 1), 3 * j : 3 * (j + 1)] = np.eye(3)
            if j > 0:
                D_u[3 * j : 3 * (j + 1), 3 * (j - 1) : 3 * j] = -np.eye(3)
        self._D_u = D_u

        r_eff = np.tile(np.array(self.cfg.r_effort, dtype=float), N)
        r_du = np.tile(np.array(self.cfg.r_du, dtype=float), N)
        u_nom = np.tile(np.array([self.u_hover, 0.0, 0.0], dtype=float), N)
        self._r_eff = r_eff
        self._r_du = r_du
        self._u_nom = u_nom

        Wy_Tu = w_y[:, None] * self.Theta_u
        Wp_Tp = w_p[:, None] * Theta_p
        Wdu_Du = r_du[:, None] * D_u
        P_dense = (
            self.Theta_u.T @ Wy_Tu
            + Theta_p.T @ Wp_Tp
            + np.diag(r_eff)
            + D_u.T @ Wdu_Du
        )
        P_dense = 0.5 * (P_dense + P_dense.T) + 1e-6 * np.eye(n_u)

        P_aug = np.zeros((n_u + 2, n_u + 2), dtype=float)
        P_aug[:n_u, :n_u] = P_dense
        P_aug[n_u, n_u] = 2.0e4
        P_aug[n_u + 1, n_u + 1] = 2.0e4

        u_min_step = np.array([self.limits.u_thrust_min, -self.limits.max_roll_rate_cmd, -self.limits.max_pitch_rate_cmd])
        u_max_step = np.array([self.limits.u_thrust_max, self.limits.max_roll_rate_cmd, self.limits.max_pitch_rate_cmd])
        l_u = np.tile(u_min_step, N)
        u_u = np.tile(u_max_step, N)
        self._l_var = np.concatenate([l_u, [0.0, 0.0]])
        self._u_var = np.concatenate([u_u, [0.08, 0.30]])

        du_max_step = np.array([self.limits.max_slew_thrust, self.limits.max_slew_rate_cmd, self.limits.max_slew_rate_cmd])
        self._du_max_vec = np.tile(du_max_step, N)

        tilt_idx = np.array([5 * j + k for j in range(N) for k in (3, 4)], dtype=int)
        self._tilt_idx = tilt_idx
        Theta_tilt = self.Theta_u[tilt_idx, :]

        I_var = sp.eye(n_u + 2, format="csc")
        A_du = sp.hstack([sp.csc_matrix(D_u), sp.csc_matrix((n_u, 2))], format="csc")
        ones_2n = np.ones((2 * N, 1), dtype=float)
        zeros_2n = np.zeros((2 * N, 1), dtype=float)
        A_tilt_up = sp.csc_matrix(np.hstack([Theta_tilt, -ones_2n, zeros_2n]))
        A_tilt_lo = sp.csc_matrix(np.hstack([Theta_tilt, ones_2n, zeros_2n]))

        ones_3n = np.ones((3 * N, 1), dtype=float)
        zeros_3n = np.zeros((3 * N, 1), dtype=float)
        A_corr_up = sp.csc_matrix(np.hstack([Theta_p, zeros_3n, -ones_3n]))
        A_corr_lo = sp.csc_matrix(np.hstack([Theta_p, zeros_3n, ones_3n]))

        A_mat = sp.vstack(
            [I_var, A_du, A_tilt_up, A_tilt_lo, A_corr_up, A_corr_lo],
            format="csc",
        )
        m_rows = A_mat.shape[0]
        prob = osqp.OSQP()
        prob.setup(
            P=sp.csc_matrix(P_aug),
            q=np.zeros(n_u + 2, dtype=float),
            A=A_mat,
            l=-np.ones(m_rows, dtype=float),
            u=np.ones(m_rows, dtype=float),
            verbose=False,
            warm_starting=True,
            eps_abs=2e-4,
            eps_rel=2e-4,
            max_iter=300,
            polishing=False,
        )
        self._osqp_prob = prob

    def compute_uncertainty_tube(
        self,
        z0: np.ndarray | None = None,
        uf: np.ndarray | None = None,
    ) -> UncertaintyTubeProfile:
        """Evaluate Lemma 1 ridge leverage score and Proposition 1 multi-step position tube r_{tube,k}(z0).

        Also computes Theorem 2 planner obstacle inflation increment Delta R_inflate and
        epistemic speed scaling factor kappa_unc in [kappa_min, 1.0].
        """
        N = self.cfg.N_horizon
        if z0 is None:
            if len(self.recent_history) >= self.cfg.T_ini and self.z_mean is not None:
                z0_raw = self.lift_raw_window(list(self.recent_history))
                z0 = self._standardize_z(z0_raw, fit_stats=False)
            else:
                r_def = np.linspace(0.04, 0.18, N)
                return UncertaintyTubeProfile(
                    leverage_z=0.20,
                    leverage_full=0.25,
                    r_tube_horizon_m=r_def,
                    r_tube_10step_m=float(r_def[min(9, N - 1)]),
                    r_tube_terminal_m=float(r_def[-1]),
                    extra_inflation_m=0.0,
                    speed_scale_kappa=1.0,
                )

        if self._gram_z_inv is not None:
            lev_z = float(np.sqrt(max(float(z0 @ (self._gram_z_inv @ z0)), 1e-12)))
        else:
            lev_z = 0.20

        if uf is not None and self._gram_inv is not None:
            xi = np.concatenate([z0, uf])
            lev_full = float(np.sqrt(max(float(xi @ (self._gram_inv @ xi)), 1e-12)))
        else:
            ratio_uz = max(1.05, self.val_leverage_full_median / max(self.val_leverage_z_median, 1e-4))
            lev_full = float(ratio_uz * lev_z)

        # Lemma 1 step-k velocity error bound: ||e_{v,k}||_2 <= L_{v,k} * l_gamma(xi) + eps_{v,k}
        ev_bound = self.L_vel_k * lev_full + self.eps_vel_k

        # Proposition 1 integrated position error tube:
        # r_{tube,k} = alpha_conf * (e_{p,est} + 0.25*dt*e_{v,est} + sum_{j=1}^k w_{k,j} * ||e_{v,j}||_2)
        e_p0 = self.cfg.est_pos_err_bound_m + 0.25 * self.dt * self.cfg.est_vel_err_bound_mps
        r_tube = np.zeros(N, dtype=float)
        c_sum = 0.0
        for k in range(N):
            c_sum += self.dt * float(ev_bound[k])
            trap_integral = c_sum - 0.25 * self.dt * float(ev_bound[k])
            r_tube[k] = self.conformal_alpha * (e_p0 + trap_integral)

        r_10 = float(r_tube[min(9, N - 1)])
        r_term = float(r_tube[-1])

        # Theorem 2 planner coupling:
        # 1. Dynamic obstacle inflation increment beyond baseline nominal allowance (capped to preserve aisle connectivity)
        tube_ref = max(0.14, self.cfg.nominal_tube_Allowance_m)
        extra_inf = float(np.clip(0.60 * (r_10 - tube_ref), 0.0, 0.09))

        # 2. Epistemic confidence speed scaling factor kappa_unc in [kappa_min, 1.0]
        # Anchored to the absolute well-commissioned leverage baseline l_ref = 0.34
        lev_ref = 0.34
        lev_ratio = np.sqrt(lev_ref / max(lev_ref, lev_z))
        tube_ratio = np.sqrt(tube_ref / max(tube_ref, r_10))
        kappa = float(np.clip(lev_ratio * tube_ratio, max(0.68, self.cfg.min_speed_scale_unc), 0.95))

        prof = UncertaintyTubeProfile(
            leverage_z=lev_z,
            leverage_full=lev_full,
            r_tube_horizon_m=r_tube,
            r_tube_10step_m=r_10,
            r_tube_terminal_m=r_term,
            extra_inflation_m=extra_inf,
            speed_scale_kappa=kappa,
        )
        self.last_tube_profile = prof
        return prof

    def incorporate_online_window(
        self,
        window_samples: list[TransitionSample],
        rebuild_osqp: bool = False,
    ) -> float:
        """Corollary 1: Rank-1 Sherman-Morrison update of (M M^T + gamma I)^{-1},
        (Z0 Z0^T + gamma I)^{-1}, and predictor Theta = Yf M^T (M M^T + gamma I)^{-1}.

        Returns the strictly positive epistemic leverage reduction Delta l_{gamma,z}(z0) >= 0.
        """
        T_ini = self.cfg.T_ini
        N = self.cfg.N_horizon
        if (
            not self.is_fitted
            or len(window_samples) < T_ini + N
            or self._gram_inv is None
            or self._gram_z_inv is None
            or self._Cross_YM is None
        ):
            return 0.0

        hist_slice = window_samples[:T_ini]
        fut_slice = window_samples[T_ini : T_ini + N]
        z0_raw = self.lift_raw_window(hist_slice)
        z0 = self._standardize_z(z0_raw, fit_stats=False)
        uf = np.concatenate([s.u_cmd for s in fut_slice])
        yf = np.concatenate([s.y_out for s in fut_slice])
        xi = np.concatenate([z0, uf])

        # Leverage before rank-1 update
        gz_before = self._gram_z_inv @ z0
        q_z = float(z0 @ gz_before)
        lev_z_before = float(np.sqrt(max(q_z, 1e-12)))

        # Sherman-Morrison rank-1 update on G_{gamma,z}^{-1}
        denom_z = 1.0 + q_z
        self._gram_z_inv = self._gram_z_inv - np.outer(gz_before, gz_before) / denom_z
        lev_z_after = float(np.sqrt(max(float(z0 @ (self._gram_z_inv @ z0)), 1e-12)))

        # Sherman-Morrison rank-1 update on full G_gamma^{-1}
        g_xi = self._gram_inv @ xi
        q_xi = float(xi @ g_xi)
        denom_xi = 1.0 + q_xi
        self._gram_inv = self._gram_inv - np.outer(g_xi, g_xi) / denom_xi

        # Update cross-covariance (Yf M^T)_{new} = Yf M^T + yf xi^T
        self._Cross_YM = self._Cross_YM + np.outer(yf, xi)
        self.online_updates_count += 1

        if rebuild_osqp:
            Theta = self._Cross_YM @ self._gram_inv
            n_z = z0.shape[0]
            self.Theta_z = Theta[:, :n_z]
            self.Theta_u = Theta[:, n_z:]
            self._Theta_p = self.S_int @ self.Theta_u
            self._setup_osqp_solver()

        return max(0.0, lev_z_before - lev_z_after)

    def solve_receding_horizon(
        self,
        est: EstimatedState,
        prev_cmd: OuterCommand,
        ref_positions: np.ndarray,   # (N, 3)
        ref_velocities: np.ndarray,  # (N, 3)
        corridor_half_widths: np.ndarray | float | None = None,
        inject_deadline_miss: bool = False,
        freshness_timeout_sec: float = 0.12,
    ) -> DeePCSolveResult:
        """Solve the 25-step receding-horizon Koopman DeePC QP using pre-factored OSQP."""
        t0_wall = time.perf_counter()
        N = self.cfg.N_horizon
        n_u = 3 * N

        if (
            not self.is_fitted
            or self.Theta_z is None
            or self.Theta_u is None
            or self._osqp_prob is None
            or self._Theta_p is None
            or self._D_u is None
            or self._tilt_idx is None
            or self._w_y is None
            or self._w_p is None
            or self._r_eff is None
            or self._r_du is None
            or self._u_nom is None
            or self._l_var is None
            or self._u_var is None
            or self._du_max_vec is None
        ):
            return DeePCSolveResult(
                success=False,
                command=prev_cmd,
                solve_time_ms=0.0,
                status="not_fitted",
                fallback_reason="DeePC predictor not fitted",
            )

        if len(self.recent_history) < self.cfg.T_ini:
            return DeePCSolveResult(
                success=False,
                command=prev_cmd,
                solve_time_ms=0.0,
                status="insufficient_history",
                fallback_reason="Insufficient recent history samples",
            )

        if not est.is_fresh(freshness_timeout_sec):
            return DeePCSolveResult(
                success=False,
                command=prev_cmd,
                solve_time_ms=0.0,
                status="stale_estimate",
                fallback_reason="State estimate exceeded freshness timeout",
            )

        # Operating envelope check on current state
        speed_xy = float(np.hypot(est.vel[0], est.vel[1]))
        max_curr_tilt = float(max(abs(est.euler[0]), abs(est.euler[1])))
        if speed_xy > 1.35 * self.limits.max_speed_xy or max_curr_tilt > 1.25 * self.limits.max_tilt_rad:
            return DeePCSolveResult(
                success=False,
                command=prev_cmd,
                solve_time_ms=0.0,
                status="outside_envelope",
                fallback_reason=f"Outside validated flight envelope (speed={speed_xy:.2f} m/s, tilt={max_curr_tilt:.2f} rad)",
            )

        # 1. Lift and standardize current T_ini history window
        z0_raw = self.lift_raw_window(list(self.recent_history))
        z0 = self._standardize_z(z0_raw, fit_stats=False)
        tube_profile = self.compute_uncertainty_tube(z0=z0)

        # 2. Free response over N-step horizon: y_f = y_free + Theta_u * u_f
        y_free = self.Theta_z @ z0  # (5N,)
        p_free = (
            np.tile(est.pos, N)
            + 0.25 * self.dt * np.tile(est.vel, N)
            + self.S_int @ y_free
        )  # (3N,)
        Theta_p = self._Theta_p

        # 3. Build linear cost vector q_aug
        y_ref_flat = np.zeros(5 * N, dtype=float)
        p_ref_flat = ref_positions.reshape(3 * N)
        cy, sy = np.cos(est.euler[2]), np.sin(est.euler[2])
        inv_g = 1.0 / self.airframe.gravity

        for j in range(N):
            y_ref_flat[5 * j : 5 * j + 3] = ref_velocities[j]
            if j < N - 1:
                acc_ff = (ref_velocities[j + 1] - ref_velocities[j]) / self.dt
            else:
                acc_ff = np.zeros(3)
            a_fwd = cy * acc_ff[0] + sy * acc_ff[1]
            a_left = -sy * acc_ff[0] + cy * acc_ff[1]
            y_ref_flat[5 * j + 3] = np.clip(-a_left * inv_g, -0.25, 0.25)
            y_ref_flat[5 * j + 4] = np.clip(a_fwd * inv_g, -0.25, 0.25)

        d0 = np.zeros(n_u, dtype=float)
        d0[0:3] = prev_cmd.to_array()

        err_y_free = y_free - y_ref_flat
        err_p_free = p_free - p_ref_flat
        q_vec = (
            self.Theta_u.T @ (self._w_y * err_y_free)
            + Theta_p.T @ (self._w_p * err_p_free)
            - self._r_eff * self._u_nom
            - self._D_u.T @ (self._r_du * d0)
        )
        q_aug = np.concatenate([q_vec, [0.0, 0.0]])

        # 4. Update constraint bounds l_vec, u_vec
        l_du = -self._du_max_vec + d0
        u_du = self._du_max_vec + d0

        y_tilt_free = y_free[self._tilt_idx]
        l_tilt_up = np.full(2 * N, -np.inf)
        u_tilt_up = self.limits.max_tilt_rad - y_tilt_free
        l_tilt_lo = -self.limits.max_tilt_rad - y_tilt_free
        u_tilt_lo = np.full(2 * N, np.inf)

        if corridor_half_widths is None:
            hw_vec = np.full(n_u, self.cfg.corridor_half_width, dtype=float)
        elif np.ndim(corridor_half_widths) == 0:
            hw_vec = np.full(n_u, float(corridor_half_widths), dtype=float)
        else:
            hw_arr = np.asarray(corridor_half_widths, dtype=float)
            if hw_arr.ndim == 1 and hw_arr.shape[0] == N:
                hw_vec = np.repeat(hw_arr, 3)
            else:
                hw_vec = np.broadcast_to(hw_arr, (N, 3)).reshape(n_u).copy()

        # Theorem 2 Closed-Loop Corridor Tightening with Exponential Initial-State Funnel:
        # Subtract excess step-k Koopman uncertainty tube r_{tube,k}(z0) from corridor half-widths
        # while guaranteeing recursive feasibility at k=0..3 via decaying funnel phi_k = 0.65^k * (|e_0| + 0.08)
        if self.cfg.enable_uncertainty_tube and corridor_half_widths is not None:
            nom_step_allowance = np.linspace(0.04, self.cfg.nominal_tube_Allowance_m, N)
            excess_tube_k = np.maximum(0.0, tube_profile.r_tube_horizon_m - nom_step_allowance)
            k_idx = np.arange(N, dtype=float)
            ramp_k = np.minimum(1.0, k_idx / 3.0)
            tightening_vec = np.repeat(0.45 * ramp_k * excess_tube_k, 3)
            e0_inf = float(np.max(np.abs(est.pos - ref_positions[0])))
            phi_k = (0.65 ** k_idx) * (e0_inf + 0.08)
            funnel_vec = np.repeat(np.maximum(0.18, phi_k), 3)
            hw_vec = np.maximum(funnel_vec, hw_vec - tightening_vec)
        elif self.cfg.use_bka_monotonic_tightening and corridor_half_widths is not None:
            # Berberich-Kohler-Allgower (IEEE TAC 2021 / Kohler et al., Automatica 2020)
            # Offline state-independent monotonic constraint tightening along horizon k=1..N
            k_idx = np.arange(N, dtype=float)
            ramp_k = np.minimum(1.0, k_idx / 3.0)
            bka_wc_tube = np.cumsum(0.011 * (1.035 ** k_idx))
            tightening_vec = np.repeat(ramp_k * bka_wc_tube, 3)
            e0_inf = float(np.max(np.abs(est.pos - ref_positions[0])))
            phi_k = (0.65 ** k_idx) * (e0_inf + 0.08)
            funnel_vec = np.repeat(np.maximum(0.18, phi_k), 3)
            hw_vec = np.maximum(funnel_vec, hw_vec - tightening_vec)

        l_corr_up = np.full(n_u, -np.inf)
        u_corr_up = (p_ref_flat + hw_vec) - p_free
        l_corr_lo = (p_ref_flat - hw_vec) - p_free
        u_corr_lo = np.full(n_u, np.inf)

        l_vec = np.concatenate([self._l_var, l_du, l_tilt_up, l_tilt_lo, l_corr_up, l_corr_lo])
        u_vec = np.concatenate([self._u_var, u_du, u_tilt_up, u_tilt_lo, u_corr_up, u_corr_lo])

        self._osqp_prob.update(q=q_aug, l=l_vec, u=u_vec)
        res = self._osqp_prob.solve(raise_error=False)

        solve_ms = (time.perf_counter() - t0_wall) * 1000.0
        if inject_deadline_miss:
            solve_ms += self.cfg.solver_deadline_ms + 5.0

        self.solve_times_ms.append(float(solve_ms))

        if solve_ms > self.cfg.solver_deadline_ms:
            self.deadline_misses += 1
            return DeePCSolveResult(
                success=False,
                command=prev_cmd,
                solve_time_ms=solve_ms,
                status="deadline_miss",
                fallback_reason=f"Solver deadline miss ({solve_ms:.2f} ms > {self.cfg.solver_deadline_ms:.1f} ms)",
                tube_profile=tube_profile,
            )

        if res.info.status_val not in (1, 2) or res.x is None:
            return DeePCSolveResult(
                success=False,
                command=prev_cmd,
                solve_time_ms=solve_ms,
                status=str(res.info.status),
                fallback_reason=f"OSQP solver status: {res.info.status}",
                tube_profile=tube_profile,
            )

        x_opt = np.asarray(res.x, dtype=float)
        u_opt = x_opt[:n_u]
        xi_tilt_opt = float(x_opt[n_u])
        xi_corr_opt = float(x_opt[n_u + 1])

        tube_profile = self.compute_uncertainty_tube(z0=z0, uf=u_opt)
        y_pred = (y_free + self.Theta_u @ u_opt).reshape(N, 5)
        p_pred = (p_free + Theta_p @ u_opt).reshape(N, 3)

        if xi_tilt_opt > 0.075:
            return DeePCSolveResult(
                success=False,
                command=prev_cmd,
                solve_time_ms=solve_ms,
                status="tilt_violation",
                fallback_reason=f"Predicted tilt slack {xi_tilt_opt:.3f} rad exceeded limit",
                tube_profile=tube_profile,
            )

        if xi_corr_opt > 0.28:
            return DeePCSolveResult(
                success=False,
                command=prev_cmd,
                solve_time_ms=solve_ms,
                status="corridor_violation",
                fallback_reason=f"Predicted corridor slack {xi_corr_opt:.3f} m exceeded safe bound",
                tube_profile=tube_profile,
            )

        raw_cmd = OuterCommand.from_array(u_opt[0:3])
        limited_cmd = apply_outer_command_limits(raw_cmd, prev_cmd, est, self.limits)

        return DeePCSolveResult(
            success=True,
            command=limited_cmd,
            solve_time_ms=solve_ms,
            status="solved",
            pred_positions=p_pred,
            pred_velocities=y_pred[:, 0:3],
            pred_tilts=y_pred[:, 3:5],
            tube_profile=tube_profile,
            u_opt=u_opt.copy(),
            slack_tilt=xi_tilt_opt,
            slack_corr=xi_corr_opt,
        )
