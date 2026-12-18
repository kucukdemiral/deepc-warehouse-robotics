"""Six-degree-of-freedom rigid-body quadrotor dynamics with quaternion attitude,
individual rotor thrust and reaction torque, motor lag, actuator saturation,
aerodynamic drag, and configurable wind.
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np

from .config import AirframeConfig, WindConfig
from .math_utils import (
    euler_to_quat,
    quat_derivative,
    quat_normalize,
    quat_to_euler,
    quat_to_rotmat,
)


@dataclass
class TrueQuadState:
    """True simulator state (strictly kept behind the simulator boundary)."""
    t: float
    pos: np.ndarray          # [x, y, z] in world ENU [m]
    vel: np.ndarray          # [vx, vy, vz] in world ENU [m/s]
    quat: np.ndarray         # [w, x, y, z] body-to-world unit quaternion
    omega: np.ndarray        # [p, q, r] body angular velocity in FLU [rad/s]
    motor_speeds: np.ndarray # [w0, w1, w2, w3] rotor speeds [rad/s]
    acc_world: np.ndarray    # [ax, ay, az] true world linear acceleration [m/s^2]
    specific_force_body: np.ndarray  # [fx, fy, fz] true proper acceleration in body frame [m/s^2]
    rotor_thrusts: np.ndarray        # [T0, T1, T2, T3] actual rotor thrusts [N]

    def copy(self) -> "TrueQuadState":
        return TrueQuadState(
            t=float(self.t),
            pos=self.pos.copy(),
            vel=self.vel.copy(),
            quat=self.quat.copy(),
            omega=self.omega.copy(),
            motor_speeds=self.motor_speeds.copy(),
            acc_world=self.acc_world.copy(),
            specific_force_body=self.specific_force_body.copy(),
            rotor_thrusts=self.rotor_thrusts.copy(),
        )


class QuadrotorPlant:
    """X500-class 6-DOF quadrotor plant integrated at 400 Hz with RK4."""

    def __init__(self, airframe: AirframeConfig, wind: WindConfig) -> None:
        self.cfg = airframe
        self.wind_cfg = wind
        self.J = self.cfg.inertia_matrix
        self.J_inv = np.linalg.inv(self.J)

        # X-configuration geometry in FLU body frame:
        # Rotor 0: Front-Left  (+d, +d), CW  (sigma = -1)
        # Rotor 1: Front-Right (+d, -d), CCW (sigma = +1)
        # Rotor 2: Rear-Right  (-d, -d), CW  (sigma = -1)
        # Rotor 3: Rear-Left   (-d, +d), CCW (sigma = +1)
        d = self.cfg.arm_length / np.sqrt(2.0)
        km = self.cfg.moment_constant
        self.B_alloc = np.array([
            [1.0,  1.0,  1.0,  1.0],
            [+d,   -d,   -d,   +d],
            [-d,   -d,   +d,   +d],
            [-km,  +km,  -km,  +km],
        ], dtype=float)
        self.B_alloc_inv = np.linalg.inv(self.B_alloc)

        self.D1 = np.diag(self.cfg.linear_drag_diag)
        self.D2 = np.diag(self.cfg.quadratic_drag_diag)
        self.state: TrueQuadState = self.reset(np.zeros(3), 0.0)

    def hover_motor_speed(self, mass: float | None = None) -> float:
        m = self.cfg.total_mass if mass is None else mass
        hover_thrust_per_rotor = 0.25 * m * self.cfg.gravity
        return float(np.sqrt(hover_thrust_per_rotor / self.cfg.k_thrust))

    def reset(self, pos: np.ndarray | tuple[float, float, float], yaw: float = 0.0) -> TrueQuadState:
        p0 = np.asarray(pos, dtype=float).copy()
        q0 = euler_to_quat(0.0, 0.0, float(yaw))
        w_hover = self.hover_motor_speed(self.cfg.nominal_mass)
        t_hover = self.cfg.k_thrust * (w_hover ** 2)
        self.state = TrueQuadState(
            t=0.0,
            pos=p0,
            vel=np.zeros(3, dtype=float),
            quat=q0,
            omega=np.zeros(3, dtype=float),
            motor_speeds=np.full(4, w_hover, dtype=float),
            acc_world=np.zeros(3, dtype=float),
            specific_force_body=np.array([0.0, 0.0, self.cfg.gravity], dtype=float),
            rotor_thrusts=np.full(4, t_hover, dtype=float),
        )
        return self.state.copy()

    def wind_velocity_world(self, t: float, pos: np.ndarray) -> np.ndarray:
        if not self.wind_cfg.enabled:
            return np.zeros(3, dtype=float)
        steady = np.asarray(self.wind_cfg.steady_wind, dtype=float)
        amp = np.asarray(self.wind_cfg.gust_amplitude, dtype=float)
        freq = np.asarray(self.wind_cfg.gust_frequencies, dtype=float)
        phases = np.array([0.2, 1.3, 2.4], dtype=float) + 0.12 * pos
        gust = amp * np.sin(2.0 * np.pi * freq * t + phases)
        return steady + gust

    def wrench_to_motor_speeds_cmd(self, total_thrust_cmd: float, tau_cmd: np.ndarray) -> np.ndarray:
        """Mix desired collective thrust [N] and body torque [N*m] into saturated rotor speeds [rad/s]."""
        t_clamped = float(np.clip(
            total_thrust_cmd,
            self.cfg.min_total_thrust,
            self.cfg.max_total_thrust,
        ))
        wrench = np.array([t_clamped, tau_cmd[0], tau_cmd[1], tau_cmd[2]], dtype=float)
        rotor_thrusts_cmd = self.B_alloc_inv @ wrench
        rotor_thrusts_sat = np.clip(
            rotor_thrusts_cmd,
            self.cfg.min_thrust_per_rotor,
            self.cfg.max_thrust_per_rotor,
        )
        return np.sqrt(rotor_thrusts_sat / self.cfg.k_thrust)

    def _continuous_derivatives(
        self,
        t: float,
        pos: np.ndarray,
        vel: np.ndarray,
        quat: np.ndarray,
        omega: np.ndarray,
        motor_speeds: np.ndarray,
        motor_speeds_cmd: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        R_wb = quat_to_rotmat(quat)
        rotor_thrusts = self.cfg.k_thrust * (motor_speeds ** 2)
        wrench = self.B_alloc @ rotor_thrusts
        total_thrust = wrench[0]
        tau_body = wrench[1:4]

        # Aerodynamic drag in body frame
        v_wind = self.wind_velocity_world(t, pos)
        v_rel_world = vel - v_wind
        v_rel_body = R_wb.T @ v_rel_world
        f_drag_body = -(self.D1 @ v_rel_body) - (self.D2 @ (np.abs(v_rel_body) * v_rel_body))

        # Non-gravitational specific force in body frame (what an ideal accelerometer measures)
        f_total_body = np.array([0.0, 0.0, total_thrust], dtype=float) + f_drag_body
        specific_force_body = f_total_body / self.cfg.total_mass

        # World linear acceleration
        acc_world = R_wb @ specific_force_body - np.array([0.0, 0.0, self.cfg.gravity], dtype=float)

        # Rotational dynamics: J * omega_dot + omega x (J * omega) = tau_body
        omega_dot = self.J_inv @ (tau_body - np.cross(omega, self.J @ omega))
        quat_dot = quat_derivative(quat, omega)

        # First-order motor lag
        motor_dot = (motor_speeds_cmd - motor_speeds) / self.cfg.motor_tau

        return vel, acc_world, quat_dot, omega_dot, motor_dot, specific_force_body, rotor_thrusts

    def step(self, dt: float, motor_speeds_cmd: np.ndarray) -> TrueQuadState:
        """Advance 6-DOF dynamics by dt using 4th-order Runge-Kutta (RK4)."""
        s = self.state
        t0 = s.t
        p0, v0, q0, w0, m0 = s.pos, s.vel, s.quat, s.omega, s.motor_speeds

        k1_p, k1_v, k1_q, k1_w, k1_m, _, _ = self._continuous_derivatives(
            t0, p0, v0, q0, w0, m0, motor_speeds_cmd
        )
        k2_p, k2_v, k2_q, k2_w, k2_m, _, _ = self._continuous_derivatives(
            t0 + 0.5 * dt,
            p0 + 0.5 * dt * k1_p,
            v0 + 0.5 * dt * k1_v,
            quat_normalize(q0 + 0.5 * dt * k1_q),
            w0 + 0.5 * dt * k1_w,
            m0 + 0.5 * dt * k1_m,
            motor_speeds_cmd,
        )
        k3_p, k3_v, k3_q, k3_w, k3_m, _, _ = self._continuous_derivatives(
            t0 + 0.5 * dt,
            p0 + 0.5 * dt * k2_p,
            v0 + 0.5 * dt * k2_v,
            quat_normalize(q0 + 0.5 * dt * k2_q),
            w0 + 0.5 * dt * k2_w,
            m0 + 0.5 * dt * k2_m,
            motor_speeds_cmd,
        )
        k4_p, k4_v, k4_q, k4_w, k4_m, _, _ = self._continuous_derivatives(
            t0 + dt,
            p0 + dt * k3_p,
            v0 + dt * k3_v,
            quat_normalize(q0 + dt * k3_q),
            w0 + dt * k3_w,
            m0 + dt * k3_m,
            motor_speeds_cmd,
        )

        p_next = p0 + (dt / 6.0) * (k1_p + 2.0 * k2_p + 2.0 * k3_p + k4_p)
        v_next = v0 + (dt / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v)
        q_next = quat_normalize(q0 + (dt / 6.0) * (k1_q + 2.0 * k2_q + 2.0 * k3_q + k4_q))
        w_next = w0 + (dt / 6.0) * (k1_w + 2.0 * k2_w + 2.0 * k3_w + k4_w)
        m_next = m0 + (dt / 6.0) * (k1_m + 2.0 * k2_m + 2.0 * k3_m + k4_m)

        # Ground floor contact clamp (z >= body_half_height) if resting on floor
        if p_next[2] < self.cfg.body_half_height and v_next[2] < 0.0:
            p_next[2] = self.cfg.body_half_height
            v_next[2] = 0.0

        t_next = t0 + dt
        _, acc_w, _, _, _, sf_b, thrusts = self._continuous_derivatives(
            t_next, p_next, v_next, q_next, w_next, m_next, motor_speeds_cmd
        )

        self.state = TrueQuadState(
            t=t_next,
            pos=p_next,
            vel=v_next,
            quat=q_next,
            omega=w_next,
            motor_speeds=m_next,
            acc_world=acc_w,
            specific_force_body=sf_b,
            rotor_thrusts=thrusts,
        )
        return self.state.copy()


def verify_plant_properties() -> dict[str, object]:
    """Verify hover thrust equilibrium, mixer signs, and motor first-order lag."""
    cfg = AirframeConfig()
    wind = WindConfig(enabled=False)
    plant = QuadrotorPlant(cfg, wind)

    # 1. Hover thrust check
    plant.reset([0.0, 0.0, 1.5], yaw=0.0)
    hover_thrust = cfg.total_mass * cfg.gravity
    w_cmd = plant.wrench_to_motor_speeds_cmd(hover_thrust, np.zeros(3))
    for _ in range(400):  # 1.0 s at 400 Hz
        s = plant.step(1.0 / 400.0, w_cmd)
    hover_pos_err = float(np.linalg.norm(s.pos - np.array([0.0, 0.0, 1.5])))
    hover_vel_err = float(np.linalg.norm(s.vel))

    # 2. Mixer sign checks (positive roll, pitch, yaw torques produce positive angular accelerations)
    mixer_identity_err = float(np.linalg.norm(plant.B_alloc @ plant.B_alloc_inv - np.eye(4)))
    axis_signs_ok = True
    axis_rates = []
    for axis in range(3):
        plant.reset([0.0, 0.0, 1.5], yaw=0.0)
        tau = np.zeros(3)
        tau[axis] = 0.15  # +0.15 N*m torque on selected axis
        w_cmd_axis = plant.wrench_to_motor_speeds_cmd(hover_thrust, tau)
        for _ in range(20):  # 50 ms
            s_ax = plant.step(1.0 / 400.0, w_cmd_axis)
        rate_on_axis = float(s_ax.omega[axis])
        off_axis_norm = float(np.linalg.norm(np.delete(s_ax.omega, axis)))
        axis_rates.append(rate_on_axis)
        if rate_on_axis <= 0.0 or off_axis_norm > 1e-6:
            axis_signs_ok = False

    # 3. Motor lag step response check at t = tau_m (25 ms = 10 steps at 400 Hz)
    plant.reset([0.0, 0.0, 1.5], yaw=0.0)
    w0 = plant.state.motor_speeds[0]
    w_target = w0 + 100.0
    w_cmd_step = np.full(4, w_target, dtype=float)
    n_tau_steps = int(round(cfg.motor_tau * 400))
    for _ in range(n_tau_steps):
        s_m = plant.step(1.0 / 400.0, w_cmd_step)
    achieved_ratio = float((s_m.motor_speeds[0] - w0) / 100.0)
    expected_ratio = float(1.0 - np.exp(-1.0))  # 0.63212
    motor_tau_err = abs(achieved_ratio - expected_ratio)

    passed = (
        hover_pos_err < 1e-9
        and hover_vel_err < 1e-9
        and mixer_identity_err < 1e-12
        and axis_signs_ok
        and motor_tau_err < 1e-4
    )
    return {
        "passed": bool(passed),
        "nominal_mass_kg": cfg.total_mass,
        "hover_normalized_thrust": cfg.hover_normalized_thrust,
        "hover_pos_drift_m": hover_pos_err,
        "hover_vel_drift_mps": hover_vel_err,
        "mixer_identity_error": mixer_identity_err,
        "axis_signs_ok": axis_signs_ok,
        "axis_rates_radps": axis_rates,
        "motor_step_ratio_at_tau": achieved_ratio,
        "motor_step_expected_ratio": expected_ratio,
        "motor_tau_error": motor_tau_err,
    }

