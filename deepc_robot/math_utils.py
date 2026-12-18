"""Quaternion, rotation matrix, and angle utility functions.

Conventions:
- World frame: ENU (x: East, y: North, z: Up)
- Body frame: FLU (x: Forward, y: Left, z: Up)
- Quaternions: [w, x, y, z] (scalar-first, Hamilton convention)
- Euler angles: ZYX intrinsic (roll phi about x, pitch theta about y, yaw psi about z)
"""

from __future__ import annotations
import numpy as np


def quat_normalize(q: np.ndarray) -> np.ndarray:
    """Normalize a [w, x, y, z] quaternion with positive scalar convention."""
    n = np.linalg.norm(q)
    if n < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
    q_norm = q / n
    if q_norm[0] < 0.0:
        q_norm = -q_norm
    return q_norm


def quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product of two [w, x, y, z] quaternions."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dtype=float)


def quat_conj(q: np.ndarray) -> np.ndarray:
    """Conjugate of [w, x, y, z] quaternion."""
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=float)


def quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    """Convert unit quaternion [w, x, y, z] to 3x3 rotation matrix R_wb (body to world)."""
    w, x, y, z = quat_normalize(q)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array([
        [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz),       2.0 * (xz + wy)],
        [2.0 * (xy + wz),       1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
        [2.0 * (xz - wy),       2.0 * (yz + wx),       1.0 - 2.0 * (xx + yy)],
    ], dtype=float)


def quat_to_euler(q: np.ndarray) -> np.ndarray:
    """Convert unit quaternion [w, x, y, z] to [roll, pitch, yaw] (rad) in ZYX convention."""
    w, x, y, z = quat_normalize(q)
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = np.arctan2(sinr_cosp, cosr_cosp)

    sinp = np.clip(2.0 * (w * y - z * x), -1.0, 1.0)
    pitch = np.arcsin(sinp)

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = np.arctan2(siny_cosp, cosy_cosp)
    return np.array([roll, pitch, yaw], dtype=float)


def euler_to_quat(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Convert ZYX Euler angles [roll, pitch, yaw] (rad) to unit quaternion [w, x, y, z]."""
    cr, sr = np.cos(0.5 * roll), np.sin(0.5 * roll)
    cp, sp = np.cos(0.5 * pitch), np.sin(0.5 * pitch)
    cy, sy = np.cos(0.5 * yaw), np.sin(0.5 * yaw)
    q = np.array([
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ], dtype=float)
    return quat_normalize(q)


def quat_derivative(q: np.ndarray, omega_body: np.ndarray) -> np.ndarray:
    """Quaternion kinematic derivative q_dot = 0.5 * q (x) [0, omega_body]."""
    omega_quat = np.array([0.0, omega_body[0], omega_body[1], omega_body[2]], dtype=float)
    return 0.5 * quat_mul(q, omega_quat)


def wrap_angle(angle: float | np.ndarray) -> float | np.ndarray:
    """Wrap angle in radians to [-pi, pi)."""
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def euler_rate_matrix(roll: float, pitch: float) -> np.ndarray:
    """Map body angular rates [p, q, r] to ZYX Euler angle rates [roll_dot, pitch_dot, yaw_dot]."""
    cr, sr = np.cos(roll), np.sin(roll)
    cp = np.cos(pitch)
    if abs(cp) < 1e-4:
        cp = np.copysign(1e-4, cp if cp != 0 else 1.0)
    tp = np.sin(pitch) / cp
    return np.array([
        [1.0, sr * tp, cr * tp],
        [0.0, cr,      -sr],
        [0.0, sr / cp, cr / cp],
    ], dtype=float)

