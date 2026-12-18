"""Inner 200 Hz body-rate PID + fixed-heading yaw hold, outer 25 Hz cascade PID,
common outer-loop command interface, and command/slew/tilt limiter.
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np

from .config import AirframeConfig, ControlLimitsConfig
from .estimator import EstimatedState
from .math_utils import wrap_angle


@dataclass
class OuterCommand:
    """Common 25 Hz outer-loop command interface shared by PID, DeePC, and Fallback."""
    u_thrust: float  # Normalized collective thrust in [u_thrust_min, u_thrust_max]
    p_ref: float     # Body roll-rate reference [rad/s]
    q_ref: float     # Body pitch-rate reference [rad/s]

    def to_array(self) -> np.ndarray:
        return np.array([self.u_thrust, self.p_ref, self.q_ref], dtype=float)

    @staticmethod
    def from_array(arr: np.ndarray | list[float] | tuple[float, float, float]) -> "OuterCommand":
        return OuterCommand(u_thrust=float(arr[0]), p_ref=float(arr[1]), q_ref=float(arr[2]))


def apply_outer_command_limits(
    raw_cmd: OuterCommand,
    prev_cmd: OuterCommand | None,
    est: EstimatedState,
    limits: ControlLimitsConfig,
) -> OuterCommand:
    """Enforce magnitude bounds, tilt envelope protection, and slew-rate limits."""
    u_t = float(np.clip(raw_cmd.u_thrust, limits.u_thrust_min, limits.u_thrust_max))
    p_r = float(np.clip(raw_cmd.p_ref, -limits.max_roll_rate_cmd, limits.max_roll_rate_cmd))
    q_r = float(np.clip(raw_cmd.q_ref, -limits.max_pitch_rate_cmd, limits.max_pitch_rate_cmd))

    # Tilt envelope barrier: prevent rate commands from driving roll/pitch outside max_tilt_rad
    roll, pitch, _ = est.euler
    k_tilt_barrier = 6.0
    if roll > 0.85 * limits.max_tilt_rad:
        p_max_allowed = k_tilt_barrier * (limits.max_tilt_rad - roll)
        p_r = min(p_r, p_max_allowed)
    elif roll < -0.85 * limits.max_tilt_rad:
        p_min_allowed = k_tilt_barrier * (-limits.max_tilt_rad - roll)
        p_r = max(p_r, p_min_allowed)

    if pitch > 0.85 * limits.max_tilt_rad:
        q_max_allowed = k_tilt_barrier * (limits.max_tilt_rad - pitch)
        q_r = min(q_r, q_max_allowed)
    elif pitch < -0.85 * limits.max_tilt_rad:
        q_min_allowed = k_tilt_barrier * (-limits.max_tilt_rad - pitch)
        q_r = max(q_r, q_min_allowed)

    p_r = float(np.clip(p_r, -limits.max_roll_rate_cmd, limits.max_roll_rate_cmd))
    q_r = float(np.clip(q_r, -limits.max_pitch_rate_cmd, limits.max_pitch_rate_cmd))

    # Slew-rate limits relative to previous applied command
    if prev_cmd is not None:
        u_t = float(np.clip(
            u_t,
            prev_cmd.u_thrust - limits.max_slew_thrust,
            prev_cmd.u_thrust + limits.max_slew_thrust,
        ))
        p_r = float(np.clip(
            p_r,
            prev_cmd.p_ref - limits.max_slew_rate_cmd,
            prev_cmd.p_ref + limits.max_slew_rate_cmd,
        ))
        q_r = float(np.clip(
            q_r,
            prev_cmd.q_ref - limits.max_slew_rate_cmd,
            prev_cmd.q_ref + limits.max_slew_rate_cmd,
        ))

    return OuterCommand(u_thrust=u_t, p_ref=p_r, q_ref=q_r)


class InnerBodyRateController:
    """200 Hz inner-loop body-rate PID + fixed-heading yaw hold (active throughout mission)."""

    def __init__(self, airframe: AirframeConfig, yaw_ref: float = 0.0) -> None:
        self.airframe = airframe
        self.yaw_ref = float(yaw_ref)
        self.J = airframe.inertia_matrix

        # Body-rate PID gains [p, q, r] mapped to torque [N*m]
        self.kp_rate = np.array([0.28, 0.28, 0.20], dtype=float)
        self.ki_rate = np.array([0.45, 0.45, 0.25], dtype=float)
        self.kd_rate = np.array([0.0045, 0.0045, 0.002], dtype=float)
        self.k_yaw = 3.2  # Yaw angle P-gain [rad/s per rad]

        self.rate_int = np.zeros(3, dtype=float)
        self.prev_omega = np.zeros(3, dtype=float)
        self.d_omega_filt = np.zeros(3, dtype=float)

    def reset(self, yaw_ref: float = 0.0) -> None:
        self.yaw_ref = float(yaw_ref)
        self.rate_int[:] = 0.0
        self.prev_omega[:] = 0.0
        self.d_omega_filt[:] = 0.0

    def step(
        self,
        outer_cmd: OuterCommand,
        est: EstimatedState,
        dt: float,
    ) -> tuple[float, np.ndarray]:
        """Compute (total_thrust_cmd_N, tau_body_cmd_Nm) at 200 Hz."""
        yaw_err = float(wrap_angle(self.yaw_ref - est.euler[2]))
        r_ref = float(np.clip(self.k_yaw * yaw_err, -1.4, 1.4))

        omega_ref = np.array([outer_cmd.p_ref, outer_cmd.q_ref, r_ref], dtype=float)
        err_w = omega_ref - est.omega

        # Anti-windup integral
        self.rate_int = np.clip(self.rate_int + err_w * dt, -0.25, 0.25)

        # Low-pass filtered angular acceleration measurement
        raw_dw = (est.omega - self.prev_omega) / max(dt, 1e-5)
        alpha_d = 0.35
        self.d_omega_filt = (1.0 - alpha_d) * self.d_omega_filt + alpha_d * raw_dw
        self.prev_omega = est.omega.copy()

        # Gyroscopic coupling compensation + PID torque
        gyro_ff = np.cross(est.omega, self.J @ est.omega)
        tau_cmd = (
            self.kp_rate * err_w
            + self.ki_rate * self.rate_int
            - self.kd_rate * self.d_omega_filt
            + gyro_ff
        )
        tau_cmd = np.clip(tau_cmd, np.array([-1.2, -1.2, -0.5]), np.array([1.2, 1.2, 0.5]))

        total_thrust_cmd = float(outer_cmd.u_thrust * self.airframe.max_total_thrust)
        return total_thrust_cmd, tau_cmd


class OuterPIDController:
    """25 Hz outer-loop cascade position/velocity/attitude PID controller.

    Outputs the common command interface OuterCommand(u_thrust, p_ref, q_ref).
    Used for initial hover settling, excitation baseline, fallback braking, and PID benchmarks.
    """

    def __init__(self, airframe: AirframeConfig, limits: ControlLimitsConfig) -> None:
        self.airframe = airframe
        self.limits = limits

        # Position & velocity gains
        self.kp_pos = np.array([3.6, 3.6, 5.2], dtype=float)
        self.kd_vel = np.array([3.1, 3.1, 4.0], dtype=float)
        self.ki_pos = np.array([0.35, 0.35, 0.85], dtype=float)
        self.k_att = np.array([6.2, 6.2], dtype=float)  # [roll, pitch] -> [p_ref, q_ref]

        self.pos_int = np.zeros(3, dtype=float)

    def reset(self) -> None:
        self.pos_int[:] = 0.0

    def compute_command(
        self,
        est: EstimatedState,
        pos_ref: np.ndarray,
        vel_ref: np.ndarray,
        acc_ref: np.ndarray | None = None,
        dt: float = 0.04,
    ) -> OuterCommand:
        if acc_ref is None:
            acc_ref = np.zeros(3, dtype=float)

        err_p = np.clip(pos_ref - est.pos, -2.5, 2.5)
        err_v = np.clip(vel_ref - est.vel, -2.5, 2.5)

        self.pos_int = np.clip(
            self.pos_int + err_p * dt,
            np.array([-1.2, -1.2, -2.0]),
            np.array([1.2, 1.2, 2.0]),
        )

        acc_des = (
            acc_ref
            + self.kp_pos * err_p
            + self.kd_vel * err_v
            + self.ki_pos * self.pos_int
        )
        acc_des[0:2] = np.clip(acc_des[0:2], -3.8, 3.8)
        acc_des[2] = np.clip(acc_des[2], -3.5, 4.5)

        # Rotate desired horizontal acceleration into heading-aligned frame
        roll, pitch, yaw = est.euler
        cy, sy = np.cos(yaw), np.sin(yaw)
        a_fwd = cy * acc_des[0] + sy * acc_des[1]
        a_left = -sy * acc_des[0] + cy * acc_des[1]
        a_up = acc_des[2] + self.airframe.gravity
        a_up = max(a_up, 2.0)

        # Desired pitch (+theta pitches nose down in FLU to accelerate +x forward)
        # Desired roll (-phi rolls left wing down in FLU to accelerate +y left)
        pitch_des = float(np.clip(
            np.arctan2(a_fwd, a_up),
            -self.limits.max_tilt_rad,
            self.limits.max_tilt_rad,
        ))
        roll_des = float(np.clip(
            np.arctan2(-a_left, np.hypot(a_fwd, a_up)),
            -self.limits.max_tilt_rad,
            self.limits.max_tilt_rad,
        ))

        # Normalized collective thrust compensated for current tilt
        tilt_cos = max(float(np.cos(roll) * np.cos(pitch)), 0.70)
        f_total_des = self.airframe.nominal_mass * a_up / tilt_cos
        u_thrust = float(np.clip(
            f_total_des / self.airframe.max_total_thrust,
            self.limits.u_thrust_min,
            self.limits.u_thrust_max,
        ))

        p_ref = float(self.k_att[0] * (roll_des - roll))
        q_ref = float(self.k_att[1] * (pitch_des - pitch))

        return OuterCommand(u_thrust=u_thrust, p_ref=p_ref, q_ref=q_ref)

