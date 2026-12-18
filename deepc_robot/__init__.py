"""
DeePC Quadrotor Warehouse Navigation Package.

Implements a 6-DOF X500-class quadrotor simulation with:
- 400 Hz RK4 rigid-body physics, motor lag, aerodynamic drag, and wind
- 200 Hz inner-loop body-rate PID and fixed-heading yaw hold
- 200 Hz IMU + delayed noisy motion-capture pose fusion estimator
- 25 Hz outer-loop control with common command interface [u_T, p_ref, q_ref]
- Online commissioning, readiness gating, and ridge basis-function Koopman DeePC
- 10 Hz 32-channel 3D LiDAR with occlusion, dropout, latency, and deskewing
- Probabilistic 3D occupancy mapping, 3D Lazy Theta*, viewpoint exploration,
  and safe braking backup trajectories
"""

__version__ = "1.0.0"

