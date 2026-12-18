"""Centralized, documented configuration parameters for the X500-class quadrotor,
sensors, state estimator, PID/DeePC controllers, 3D LiDAR, occupancy grid,
planner, and warehouse scenario.
"""

from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np


@dataclass
class AirframeConfig:
    """Documented PX4 X500-class quadrotor with 3D LiDAR mount and payload.

    References:
    - PX4 X500 Gazebo SDF model (Holybro X500 v2 frame, 500 mm diagonal wheelbase)
    - RotorPy multirotor modeling reference (Folk et al., 2023, arXiv:2306.04485)
    """
    name: str = "PX4-X500-LiDAR-Payload"
    # Mass breakdown (kg)
    frame_mass: float = 1.50          # Base X500 airframe + 4x motors + battery
    sensor_mount_mass: float = 0.35   # Top 3D scanning LiDAR + riser mount
    payload_mass: float = 0.15        # Onboard companion computer & harness
    extra_payload_mass: float = 0.0   # Configurable held-out payload perturbation

    # Geometry
    arm_length: float = 0.25          # Distance from CoM to each rotor axis (m)
    body_radius: float = 0.36         # Bounding horizontal radius including 10-inch props (m)
    body_half_height: float = 0.16    # Bounding vertical half-height including LiDAR tower (m)

    # Inertia tensor about CoM including sensor mount (+0.08m z) and payload (-0.05m z) [kg*m^2]
    Ixx: float = 0.0245
    Iyy: float = 0.0248
    Izz: float = 0.0432

    # Rotor & motor parameters (4 rotors in X-configuration)
    k_thrust: float = 8.54858e-6      # Thrust coefficient k_T [N / (rad/s)^2] (PX4 X500 standard)
    moment_constant: float = 0.016    # Reaction torque ratio k_M / k_T [m] (PX4 X500 standard)
    max_thrust_per_rotor: float = 9.5 # Maximum thrust per rotor [N] (Total max = 38.0 N)
    min_thrust_per_rotor: float = 0.2 # Minimum idle thrust per rotor [N]
    motor_tau: float = 0.025          # First-order motor speed time constant [s]

    # Aerodynamic drag in body frame
    linear_drag_diag: tuple[float, float, float] = (0.22, 0.22, 0.30)      # [N / (m/s)]
    quadratic_drag_diag: tuple[float, float, float] = (0.09, 0.09, 0.14)   # [N / (m/s)^2]

    # Gravity
    gravity: float = 9.81             # [m/s^2]

    @property
    def total_mass(self) -> float:
        return self.frame_mass + self.sensor_mount_mass + self.payload_mass + self.extra_payload_mass

    @property
    def max_total_thrust(self) -> float:
        return 4.0 * self.max_thrust_per_rotor

    @property
    def min_total_thrust(self) -> float:
        return 4.0 * self.min_thrust_per_rotor

    @property
    def nominal_mass(self) -> float:
        return self.frame_mass + self.sensor_mount_mass + self.payload_mass

    @property
    def hover_normalized_thrust(self) -> float:
        return (self.nominal_mass * self.gravity) / self.max_total_thrust

    @property
    def inertia_matrix(self) -> np.ndarray:
        # Scale slightly if extra_payload_mass > 0
        scale = self.total_mass / self.nominal_mass
        return np.diag([self.Ixx * scale, self.Iyy * scale, self.Izz * scale])


@dataclass
class WindConfig:
    """Configurable ambient steady wind and gust model in world ENU frame."""
    enabled: bool = True
    steady_wind: tuple[float, float, float] = (0.25, -0.15, 0.0)   # [m/s] nominal warehouse draft
    gust_amplitude: tuple[float, float, float] = (0.20, 0.20, 0.05)  # [m/s]
    gust_frequencies: tuple[float, float, float] = (0.17, 0.23, 0.31)  # [Hz]


@dataclass
class SimTimingConfig:
    """Multi-rate simulation clocks."""
    physics_hz: int = 400
    inner_control_hz: int = 200
    outer_control_hz: int = 25
    lidar_hz: int = 10

    @property
    def dt_physics(self) -> float:
        return 1.0 / self.physics_hz

    @property
    def dt_inner(self) -> float:
        return 1.0 / self.inner_control_hz

    @property
    def dt_outer(self) -> float:
        return 1.0 / self.outer_control_hz

    @property
    def dt_lidar(self) -> float:
        return 1.0 / self.lidar_hz


@dataclass
class EstimatorConfig:
    """Simulated IMU + delayed noisy Motion-Capture pose sensor and fusion parameters."""
    # IMU (200 Hz)
    gyro_noise_std: float = 0.004           # [rad/s]
    gyro_bias_init: tuple[float, float, float] = (0.008, -0.006, 0.004)  # [rad/s]
    gyro_bias_rw_std: float = 0.0002        # [rad/s / sqrt(s)]
    accel_noise_std: float = 0.035          # [m/s^2]
    accel_bias_init: tuple[float, float, float] = (0.05, -0.04, 0.06)     # [m/s^2]
    accel_bias_rw_std: float = 0.001        # [m/s^2 / sqrt(s)]

    # Motion capture pose sensor (50 Hz with 20 ms latency)
    mocap_hz: int = 50
    mocap_delay_sec: float = 0.020          # 20 ms transport delay (4 inner-loop ticks)
    mocap_pos_noise_std: float = 0.008      # [m]
    mocap_att_noise_std: float = 0.005      # [rad]
    freshness_timeout_sec: float = 0.12     # Max age of fused pose estimate before gate/fallback trips


@dataclass
class ControlLimitsConfig:
    """Common outer-loop command interface limits and flight envelope constraints."""
    u_thrust_min: float = 0.22              # Normalized collective thrust lower bound
    u_thrust_max: float = 0.82              # Normalized collective thrust upper bound
    max_roll_rate_cmd: float = 2.2          # |p_ref| <= 2.2 rad/s
    max_pitch_rate_cmd: float = 2.2         # |q_ref| <= 2.2 rad/s
    max_tilt_rad: float = 0.38              # ~21.8 deg max roll/pitch angle envelope
    max_slew_thrust: float = 0.10           # Max delta u_T per outer tick (0.04 s) -> 2.5 /s
    max_slew_rate_cmd: float = 0.70         # Max delta p_ref, q_ref per outer tick -> 17.5 rad/s^2
    max_speed_xy: float = 2.0               # Validated horizontal speed envelope [m/s]
    max_speed_z: float = 1.0                # Validated vertical speed envelope [m/s]


@dataclass
class DeePCConfig:
    """Ridge basis-function Koopman DeePC and readiness gate configuration."""
    # Horizon and history at 25 Hz (dt = 0.04 s)
    T_ini: int = 8                          # 8 history samples (0.32 s history)
    N_horizon: int = 25                     # 25-step prediction horizon (1.00 s ahead)
    ridge_gamma: float = 0.80               # Ridge regularization gamma in (M M^T + gamma I) g = ...
    use_nonlinear_lift: bool = True         # True: Koopman nonlinear observables; False: linear history only

    # Commissioning budget
    settling_duration_sec: float = 2.5      # 2-3 s initial PID hover settling phase
    initial_excitation_sec: float = 18.0    # Initial commissioning excitation + validation budget (15-30 s)
    extension_step_sec: float = 4.0         # Extension increment if readiness gate fails initially
    max_commissioning_sec: float = 26.0     # Configured upper limit on commissioning duration
    train_fraction: float = 0.72            # Contiguous chronological split: 72% train, 28% validation

    # QP cost weights
    q_pos: tuple[float, float, float] = (28.0, 28.0, 38.0)
    q_vel: tuple[float, float, float] = (9.5, 9.5, 13.0)
    q_att: tuple[float, float] = (10.0, 10.0)
    q_terminal_mult: float = 2.5
    r_effort: tuple[float, float, float] = (10.0, 1.4, 1.4)
    r_du: tuple[float, float, float] = (45.0, 4.2, 4.2)
    corridor_half_width: float = 0.55       # Local safe box constraint around reference trajectory [m]

    # Readiness gate thresholds
    min_excitation_std_thrust: float = 0.015
    min_excitation_std_rate: float = 0.14
    max_condition_number: float = 5.0e5
    max_val_pos_rmse_m: float = 0.22        # Held-out 25-step (1.0 s) multi-step position RMSE threshold [m]
    max_val_vel_rmse_mps: float = 0.35      # Held-out 25-step velocity RMSE threshold [m/s]
    min_env_speed_xy: float = 0.75          # Minimum peak horizontal speed demonstrated in commissioning [m/s]
    min_env_tilt_rad: float = 0.08          # Minimum peak tilt demonstrated in commissioning [rad]
    min_env_climb_mps: float = 0.22         # Minimum vertical speed demonstrated in commissioning [m/s]
    min_env_braking_mps2: float = 0.90      # Minimum braking decel demonstrated in commissioning [m/s^2]
    required_shadow_solves: int = 6         # Consecutive timely, feasible shadow solves before handoff
    solver_deadline_ms: float = 25.0        # Wall-clock solve budget per 25 Hz tick (40 ms period)

    # Closed-loop uncertainty-to-planner tube coupling & online adaptation (Theorem 1, Theorem 2, Corollary 1)
    enable_uncertainty_tube: bool = False   # Close the loop between Koopman epistemic tube r_tube(z0) and planner/QP
    enable_planner_tube_coupling: bool = True  # When False with enable_uncertainty_tube=True: QP-only tightening (Zeilinger-style)
    use_bka_monotonic_tightening: bool = False  # Berberich-Kohler-Allgower offline monotonic scalar constraint tightening
    enable_online_adaptation: bool = False  # Recursive rank-1 Gramian & predictor updates during safe flight
    tube_confidence_quantile: float = 0.95  # Validation quantile for calibrating (L_{v,k}, eps_{v,k})
    est_pos_err_bound_m: float = 0.025      # Estimator position error bound e_{p,est} [m]
    est_vel_err_bound_mps: float = 0.08     # Estimator velocity error bound e_{v,est} [m/s]
    nominal_tube_Allowance_m: float = 0.18  # Baseline tracking tube allowance already budgeted in nominal inflation [m]
    min_speed_scale_unc: float = 0.42       # Minimum epistemic speed scaling factor kappa_min
    online_update_stride: int = 4           # Stride (in outer steps) for online rank-1 window incorporation


@dataclass
class LidarConfig:
    """10 Hz 3D scanning LiDAR configuration."""
    rate_hz: int = 10
    num_azimuth: int = 90                   # 360 deg horizontal coverage (4 deg resolution -> 2880 rays/scan)
    num_elevation: int = 32                 # 32 elevation channels over [-25 deg, +25 deg]
    fov_elev_min_deg: float = -25.0
    fov_elev_max_deg: float = 25.0
    min_range_m: float = 0.20
    max_range_m: float = 20.0
    mount_offset_body: tuple[float, float, float] = (0.0, 0.0, 0.10)  # Mounted 10 cm above CoM
    range_noise_std_m: float = 0.02         # 2 cm range noise
    base_dropout_prob: float = 0.015        # Base random beam dropout probability
    range_dropout_coeff: float = 0.04       # Additional dropout scaling with (range / max_range)^2
    grazing_cos_min: float = 0.18           # High dropout when incidence angle > ~79.6 deg
    delivery_latency_sec: float = 0.04      # 40 ms scan delivery latency
    sweep_duration_sec: float = 0.08        # 80 ms mechanical/solid-state sweep duration for deskewing


@dataclass
class PlannerConfig:
    """Probabilistic 3D occupancy map, Lazy Theta*, and safe trajectory configuration."""
    bounds_min: tuple[float, float, float] = (-2.0, -4.5, 0.0)
    bounds_max: tuple[float, float, float] = (16.5, 4.5, 4.0)
    voxel_size: float = 0.25                # 25 cm cubic voxels

    # Log-odds occupancy parameters (OctoMap style)
    l_free: float = -0.45                   # Free update per ray traversal
    l_occ: float = 1.15                     # Occupied update on surface hit
    l_min: float = -4.0                     # Clamping lower bound
    l_max: float = 4.5                      # Clamping upper bound
    thresh_free: float = -0.35              # Voxel considered observed-free if log-odds <= thresh_free
    thresh_occ: float = 0.65                # Voxel considered occupied if log-odds >= thresh_occ

    # Safety inflation breakdown:
    # rotor_radius (0.36) + half_voxel_diag (0.22) + pose_err (0.04) + tracking_err (0.18) = 0.80 m horizontal
    inflation_radius_xy: float = 0.80       # Horizontal obstacle inflation [m]
    inflation_radius_z: float = 0.55        # Vertical obstacle inflation [m]
    unknown_margin_xy: float = 0.30         # Margin from unknown space for executable corridor [m]

    # Trajectory speed & braking limits (FASTER style)
    nominal_cruise_speed: float = 1.55      # Desired cruise speed in open observed-free space [m/s]
    max_accel: float = 1.80                 # Trajectory acceleration limit [m/s^2]
    conservative_braking_decel: float = 1.50 # Conservative measured braking rate a_brake [m/s^2]
    sensing_to_actuation_latency: float = 0.16 # Worst-case LiDAR period + delivery + outer tick [s]
    replan_period_sec: float = 0.30         # Online replanning check period [s]
    goal_tolerance_m: float = 0.40          # Goal arrival radius [m]
    goal_settle_speed_mps: float = 0.20     # Max speed during settled goal arrival [m/s]
    goal_settle_duration_sec: float = 2.0   # Required settle duration at goal [s]
    min_nominal_clearance_m: float = 0.22   # Predefined minimum true surface clearance for nominal pass [m]


@dataclass
class SimulationScenarioConfig:
    """Top-level scenario bundle."""
    seed: int = 42
    airframe: AirframeConfig = field(default_factory=AirframeConfig)
    wind: WindConfig = field(default_factory=WindConfig)
    timing: SimTimingConfig = field(default_factory=SimTimingConfig)
    estimator: EstimatorConfig = field(default_factory=EstimatorConfig)
    limits: ControlLimitsConfig = field(default_factory=ControlLimitsConfig)
    deepc: DeePCConfig = field(default_factory=DeePCConfig)
    lidar: LidarConfig = field(default_factory=LidarConfig)
    planner: PlannerConfig = field(default_factory=PlannerConfig)

    # Launch & Goal coordinates in warehouse (ENU frame, meters)
    start_pos: tuple[float, float, float] = (0.8, 0.0, 1.15)
    start_yaw: float = 0.0
    clear_launch_radius_xy: float = 2.2     # Declared clear commissioning volume radius [m]
    clear_launch_z_range: tuple[float, float] = (0.2, 2.8)
    goal_pos: tuple[float, float, float] = (13.8, -1.6, 2.55)
    max_mission_time_sec: float = 56.0
