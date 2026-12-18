"""Simulated noisy/biased IMU + delayed noisy Motion-Capture pose sensors,
and delay-compensated strapdown state estimator with pose history interpolation
for 3D LiDAR deskewing.
"""

from __future__ import annotations
from collections import deque
from dataclasses import dataclass
import numpy as np

from .config import EstimatorConfig
from .math_utils import (
    euler_to_quat,
    quat_conj,
    quat_derivative,
    quat_mul,
    quat_normalize,
    quat_to_euler,
    quat_to_rotmat,
)
from .plant import TrueQuadState


@dataclass
class ImuMeasurement:
    """200 Hz IMU measurement packet."""
    t: float
    gyro: np.ndarray   # [p, q, r] measured angular velocity in body FLU [rad/s]
    accel: np.ndarray  # [fx, fy, fz] measured specific force in body FLU [m/s^2]


@dataclass
class MocapMeasurement:
    """Delayed noisy motion-capture pose measurement packet."""
    t_meas: float      # True capture timestamp [s]
    t_arrival: float   # Timestamp when packet arrives at estimator [s]
    pos: np.ndarray    # [x, y, z] noisy position in world ENU [m]
    quat: np.ndarray   # [w, x, y, z] noisy attitude quaternion


@dataclass
class EstimatedState:
    """Timestamped fused state estimate provided to controllers and planner."""
    t: float
    last_pose_update_t: float
    pos: np.ndarray          # [x, y, z] [m]
    vel: np.ndarray          # [vx, vy, vz] [m/s]
    quat: np.ndarray         # [w, x, y, z]
    euler: np.ndarray        # [roll, pitch, yaw] [rad]
    omega: np.ndarray        # [p, q, r] bias-corrected body rates [rad/s]
    acc_world: np.ndarray    # [ax, ay, az] estimated world acceleration [m/s^2]
    gyro_bias: np.ndarray    # [bg_x, bg_y, bg_z] [rad/s]
    accel_bias: np.ndarray   # [ba_x, ba_y, ba_z] [m/s^2]

    def is_fresh(self, timeout_sec: float) -> bool:
        return (self.t - self.last_pose_update_t) <= timeout_sec

    def copy(self) -> "EstimatedState":
        return EstimatedState(
            t=float(self.t),
            last_pose_update_t=float(self.last_pose_update_t),
            pos=self.pos.copy(),
            vel=self.vel.copy(),
            quat=self.quat.copy(),
            euler=self.euler.copy(),
            omega=self.omega.copy(),
            acc_world=self.acc_world.copy(),
            gyro_bias=self.gyro_bias.copy(),
            accel_bias=self.accel_bias.copy(),
        )


class SensorSimulator:
    """Generates noisy/biased IMU and delayed/noisy Mocap measurements from true state.
    Runs strictly inside the simulator boundary.
    """

    def __init__(self, cfg: EstimatorConfig, rng: np.random.Generator) -> None:
        self.cfg = cfg
        self.rng = rng
        self.gyro_bias = np.asarray(cfg.gyro_bias_init, dtype=float).copy()
        self.accel_bias = np.asarray(cfg.accel_bias_init, dtype=float).copy()
        self._mocap_queue: deque[MocapMeasurement] = deque()
        self._last_mocap_capture_t: float = -1.0

    def reset(self, true_state: TrueQuadState) -> None:
        self.gyro_bias = np.asarray(self.cfg.gyro_bias_init, dtype=float).copy()
        self.accel_bias = np.asarray(self.cfg.accel_bias_init, dtype=float).copy()
        self._mocap_queue.clear()
        self._last_mocap_capture_t = -1.0

    def step_sensors(
        self, true_state: TrueQuadState, dt_inner: float
    ) -> tuple[ImuMeasurement, list[MocapMeasurement]]:
        t = true_state.t
        sqrt_dt = np.sqrt(max(dt_inner, 1e-6))

        # 1. Evolve IMU biases via random walk
        self.gyro_bias += self.rng.normal(0.0, self.cfg.gyro_bias_rw_std * sqrt_dt, size=3)
        self.accel_bias += self.rng.normal(0.0, self.cfg.accel_bias_rw_std * sqrt_dt, size=3)

        gyro_meas = (
            true_state.omega
            + self.gyro_bias
            + self.rng.normal(0.0, self.cfg.gyro_noise_std, size=3)
        )
        accel_meas = (
            true_state.specific_force_body
            + self.accel_bias
            + self.rng.normal(0.0, self.cfg.accel_noise_std, size=3)
        )
        imu = ImuMeasurement(t=t, gyro=gyro_meas, accel=accel_meas)

        # 2. Capture mocap pose at mocap_hz and push into transport delay queue
        mocap_period = 1.0 / self.cfg.mocap_hz
        if self._last_mocap_capture_t < 0.0 or (t - self._last_mocap_capture_t) >= mocap_period - 1e-6:
            self._last_mocap_capture_t = t
            pos_noisy = true_state.pos + self.rng.normal(0.0, self.cfg.mocap_pos_noise_std, size=3)
            att_err = self.rng.normal(0.0, self.cfg.mocap_att_noise_std, size=3)
            dq = euler_to_quat(att_err[0], att_err[1], att_err[2])
            quat_noisy = quat_normalize(quat_mul(true_state.quat, dq))
            self._mocap_queue.append(
                MocapMeasurement(
                    t_meas=t,
                    t_arrival=t + self.cfg.mocap_delay_sec,
                    pos=pos_noisy,
                    quat=quat_noisy,
                )
            )

        # 3. Pop all mocap packets whose arrival time has elapsed
        delivered: list[MocapMeasurement] = []
        while self._mocap_queue and self._mocap_queue[0].t_arrival <= t + 1e-9:
            delivered.append(self._mocap_queue.popleft())

        return imu, delivered


class StateEstimator:
    """Fuses 200 Hz IMU strapdown propagation with delayed 50 Hz Mocap pose updates.

    Maintains a timestamped pose ring buffer for LiDAR scan deskewing.
    """

    def __init__(self, cfg: EstimatorConfig, gravity: float = 9.81) -> None:
        self.cfg = cfg
        self.gravity = gravity
        self.pose_history: deque[tuple[float, np.ndarray, np.ndarray, np.ndarray]] = deque(maxlen=250)
        self._last_mocap_meas: MocapMeasurement | None = None
        self.est: EstimatedState = self.reset(np.zeros(3), 0.0)

    def reset(self, start_pos: np.ndarray | tuple[float, float, float], start_yaw: float = 0.0) -> EstimatedState:
        p0 = np.asarray(start_pos, dtype=float).copy()
        q0 = euler_to_quat(0.0, 0.0, float(start_yaw))
        self.pose_history.clear()
        self.pose_history.append((0.0, p0.copy(), np.zeros(3, dtype=float), q0.copy()))
        self._last_mocap_meas = None
        self.est = EstimatedState(
            t=0.0,
            last_pose_update_t=0.0,
            pos=p0,
            vel=np.zeros(3, dtype=float),
            quat=q0,
            euler=quat_to_euler(q0),
            omega=np.zeros(3, dtype=float),
            acc_world=np.zeros(3, dtype=float),
            gyro_bias=np.zeros(3, dtype=float),
            accel_bias=np.zeros(3, dtype=float),
        )
        return self.est.copy()

    def _lookup_history(self, t_query: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Find historical (pos, vel, quat) nearest to t_query."""
        if not self.pose_history:
            return self.est.pos.copy(), self.est.vel.copy(), self.est.quat.copy()
        best = min(self.pose_history, key=lambda item: abs(item[0] - t_query))
        return best[1].copy(), best[2].copy(), best[3].copy()

    def update(
        self,
        imu: ImuMeasurement,
        mocap_packets: list[MocapMeasurement],
        dt: float,
    ) -> EstimatedState:
        """Advance strapdown IMU prediction and fuse any arrived delayed Mocap packets."""
        # 1. Strapdown IMU prediction
        omega_corr = imu.gyro - self.est.gyro_bias
        sf_corr = imu.accel - self.est.accel_bias

        q_pred = quat_normalize(self.est.quat + dt * quat_derivative(self.est.quat, omega_corr))
        R_wb = quat_to_rotmat(q_pred)
        acc_w = R_wb @ sf_corr - np.array([0.0, 0.0, self.gravity], dtype=float)

        p_pred = self.est.pos + self.est.vel * dt + 0.5 * acc_w * (dt ** 2)
        v_pred = self.est.vel + acc_w * dt

        self.est.t = imu.t
        self.est.pos = p_pred
        self.est.vel = v_pred
        self.est.quat = q_pred
        self.est.omega = omega_corr
        self.est.acc_world = acc_w

        # 2. Delay-compensated Mocap fusion
        for pkt in mocap_packets:
            p_hist, v_hist, q_hist = self._lookup_history(pkt.t_meas)
            err_p = pkt.pos - p_hist

            # Quaternion innovation at measurement timestamp: dq = q_meas * conj(q_hist)
            dq = quat_mul(pkt.quat, quat_conj(q_hist))
            if dq[0] < 0.0:
                dq = -dq
            err_rot_world = 2.0 * dq[1:4]
            R_hist = quat_to_rotmat(q_hist)
            err_rot_body = R_hist.T @ err_rot_world

            # Delay-compensated steady-state Kalman / complementary filter gains
            # (natural frequency wn ~ 12 rad/s, damping zeta ~ 0.85 at 50 Hz mocap)
            kp_pos = 0.35
            kv_pos = 1.85
            k_ba = 0.15
            dp_corr = kp_pos * err_p
            dv_corr = kv_pos * err_p
            self.est.pos += dp_corr
            self.est.vel += dv_corr
            self.est.accel_bias = np.clip(
                self.est.accel_bias - k_ba * (R_hist.T @ err_p),
                -0.35,
                0.35,
            )

            # Attitude & gyro bias correction
            k_att = 0.38
            k_bg = 0.06
            dq_corr = np.array([
                1.0,
                0.5 * k_att * err_rot_world[0],
                0.5 * k_att * err_rot_world[1],
                0.5 * k_att * err_rot_world[2],
            ])
            self.est.quat = quat_normalize(quat_mul(dq_corr, self.est.quat))
            self.est.gyro_bias = np.clip(
                self.est.gyro_bias - k_bg * err_rot_body,
                -0.15,
                0.15,
            )
            self.est.omega = imu.gyro - self.est.gyro_bias
            self.est.last_pose_update_t = pkt.t_meas
            self._last_mocap_meas = pkt

            # Propagate delay-compensated correction through buffered history after t_meas
            for idx in range(len(self.pose_history)):
                th, ph, vh, qh = self.pose_history[idx]
                if th > pkt.t_meas:
                    dt_after = th - pkt.t_meas
                    self.pose_history[idx] = (
                        th,
                        ph + dp_corr + dv_corr * dt_after,
                        vh + dv_corr,
                        quat_normalize(quat_mul(dq_corr, qh)),
                    )

        self.est.euler = quat_to_euler(self.est.quat)
        self.pose_history.append((self.est.t, self.est.pos.copy(), self.est.vel.copy(), self.est.quat.copy()))
        return self.est.copy()

    def interpolate_pose(self, t_query: float) -> tuple[np.ndarray, np.ndarray]:
        """Linearly interpolate estimated position and quaternion at timestamp t_query for LiDAR deskewing."""
        if not self.pose_history:
            return self.est.pos.copy(), self.est.quat.copy()
        if t_query <= self.pose_history[0][0]:
            return self.pose_history[0][1].copy(), self.pose_history[0][3].copy()
        if t_query >= self.pose_history[-1][0]:
            return self.pose_history[-1][1].copy(), self.pose_history[-1][3].copy()

        # Binary search or reverse scan (history is short and queries are near the end)
        for i in range(len(self.pose_history) - 1, 0, -1):
            t0, p0, _, q0 = self.pose_history[i - 1]
            t1, p1, _, q1 = self.pose_history[i]
            if t0 <= t_query <= t1:
                alpha = (t_query - t0) / max(t1 - t0, 1e-9)
                pos = (1.0 - alpha) * p0 + alpha * p1
                q_1_aligned = q1 if np.dot(q0, q1) >= 0.0 else -q1
                quat = quat_normalize((1.0 - alpha) * q0 + alpha * q_1_aligned)
                return pos, quat

        return self.est.pos.copy(), self.est.quat.copy()
