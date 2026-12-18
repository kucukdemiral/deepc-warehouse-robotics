"""Configurable ray-based 3D scanning LiDAR simulation (10 Hz, 360 deg x 32 channels)
with mounting offset, exact AABB occlusion, incidence- and range-dependent dropouts,
range noise, delivery latency, and estimated pose-history deskewing.
"""

from __future__ import annotations
from collections import deque
from dataclasses import dataclass
import numpy as np

from .config import LidarConfig
from .estimator import StateEstimator
from .math_utils import quat_normalize, quat_to_rotmat
from .warehouse import WarehouseWorld

RETURN_DROPOUT = -1   # Missing or ambiguous return -> treated as unknown (never clears voxels)
RETURN_MAX_RANGE = 0  # Clear line-of-sight to max_range_m -> free space along ray
RETURN_HIT = 1        # Valid surface reflection -> free up to hit, occupied at endpoint


@dataclass
class RawLidarScan:
    """Raw 3D LiDAR scan packet delivered after sensor latency."""
    t_scan_start: float
    t_scan_end: float
    t_arrival: float
    azimuth_timestamps: np.ndarray   # (N_az,) timestamp of each azimuth firing column [s]
    sensor_dirs_body: np.ndarray     # (N_rays, 3) unit ray directions in body FLU frame
    azimuth_indices: np.ndarray      # (N_rays,) index in [0, N_az-1] for each ray
    ranges_m: np.ndarray             # (N_rays,) measured range [m] (NaN if RETURN_DROPOUT)
    status: np.ndarray               # (N_rays,) int8 in {RETURN_DROPOUT, RETURN_MAX_RANGE, RETURN_HIT}
    hit_obstacle_idx: np.ndarray     # (N_rays,) ground-truth obstacle index (-1 if none/floor)


@dataclass
class DeskewedLidarScan:
    """Deskewed 3D LiDAR scan in world ENU coordinates using estimated pose history."""
    t_scan_end: float
    ray_origins_world: np.ndarray    # (N_rays, 3) deskewed sensor origin for each ray [m]
    ray_dirs_world: np.ndarray       # (N_rays, 3) deskewed unit direction in world ENU
    ranges_m: np.ndarray             # (N_rays,) measured ranges [m]
    status: np.ndarray               # (N_rays,) int8 return status
    hit_points_world: np.ndarray     # (N_hits, 3) valid surface hit coordinates in world ENU [m]


class LidarSimulator:
    """Configurable ray-based 3D scanning LiDAR simulator running inside simulator boundary."""

    def __init__(self, cfg: LidarConfig, rng: np.random.Generator) -> None:
        self.cfg = cfg
        self.rng = rng

        # Precompute 360 deg x 32 channel ray directions in sensor/body FLU frame
        az_angles = np.linspace(-np.pi, np.pi, cfg.num_azimuth, endpoint=False)
        el_angles = np.deg2rad(
            np.linspace(cfg.fov_elev_min_deg, cfg.fov_elev_max_deg, cfg.num_elevation)
        )
        az_grid, el_grid = np.meshgrid(az_angles, el_angles, indexing="ij")  # (N_az, N_el)
        az_flat = az_grid.reshape(-1)
        el_flat = el_grid.reshape(-1)

        cos_el = np.cos(el_flat)
        dirs_x = cos_el * np.cos(az_flat)
        dirs_y = cos_el * np.sin(az_flat)
        dirs_z = np.sin(el_flat)
        self.sensor_dirs_body = np.column_stack([dirs_x, dirs_y, dirs_z])  # (N_rays, 3)
        self.azimuth_indices = np.repeat(np.arange(cfg.num_azimuth, dtype=int), cfg.num_elevation)
        self.num_rays = len(az_flat)

        self._true_pose_buffer: deque[tuple[float, np.ndarray, np.ndarray]] = deque(maxlen=200)
        self._delivery_queue: deque[RawLidarScan] = deque()
        self._last_scan_t: float = -1.0

    def reset(self, t0: float, pos0: np.ndarray, quat0: np.ndarray) -> None:
        self._true_pose_buffer.clear()
        self._true_pose_buffer.append((float(t0), pos0.copy(), quat0.copy()))
        self._delivery_queue.clear()
        self._last_scan_t = -1.0

    def record_true_pose(self, t: float, pos: np.ndarray, quat: np.ndarray) -> None:
        self._true_pose_buffer.append((float(t), pos.copy(), quat.copy()))

    def _interpolate_true_pose(self, t_query: float) -> tuple[np.ndarray, np.ndarray]:
        if not self._true_pose_buffer:
            raise RuntimeError("True pose buffer is empty")
        if t_query <= self._true_pose_buffer[0][0]:
            return self._true_pose_buffer[0][1].copy(), self._true_pose_buffer[0][2].copy()
        if t_query >= self._true_pose_buffer[-1][0]:
            return self._true_pose_buffer[-1][1].copy(), self._true_pose_buffer[-1][2].copy()

        for i in range(len(self._true_pose_buffer) - 1, 0, -1):
            t0, p0, q0 = self._true_pose_buffer[i - 1]
            t1, p1, q1 = self._true_pose_buffer[i]
            if t0 <= t_query <= t1:
                alpha = (t_query - t0) / max(t1 - t0, 1e-9)
                pos = (1.0 - alpha) * p0 + alpha * p1
                q1_a = q1 if np.dot(q0, q1) >= 0.0 else -q1
                quat = quat_normalize((1.0 - alpha) * q0 + alpha * q1_a)
                return pos, quat
        return self._true_pose_buffer[-1][1].copy(), self._true_pose_buffer[-1][2].copy()

    def capture_scan(self, t_scan_end: float, world: WarehouseWorld) -> RawLidarScan:
        """Cast timestamped beams from the moving sensor against ground-truth warehouse geometry."""
        t_scan_start = max(0.0, t_scan_end - self.cfg.sweep_duration_sec)
        az_times = np.linspace(t_scan_start, t_scan_end, self.cfg.num_azimuth)

        mount_offset = np.asarray(self.cfg.mount_offset_body, dtype=float)
        origins_az = np.zeros((self.cfg.num_azimuth, 3), dtype=float)
        rotmats_az = np.zeros((self.cfg.num_azimuth, 3, 3), dtype=float)

        for a_idx, t_a in enumerate(az_times):
            p_a, q_a = self._interpolate_true_pose(float(t_a))
            R_a = quat_to_rotmat(q_a)
            origins_az[a_idx] = p_a + R_a @ mount_offset
            rotmats_az[a_idx] = R_a

        # Expand to all rays (N_rays, 3)
        ray_origins = origins_az[self.azimuth_indices]  # (N_rays, 3)
        ray_rotmats = rotmats_az[self.azimuth_indices]  # (N_rays, 3, 3)
        ray_dirs = np.einsum("nij,nj->ni", ray_rotmats, self.sensor_dirs_body)  # (N_rays, 3)

        # Vectorized slab intersection against all M AABBs
        safe_dirs = np.where(np.abs(ray_dirs) > 1e-9, ray_dirs, np.where(ray_dirs >= 0.0, 1e-9, -1e-9))
        inv_dirs = 1.0 / safe_dirs
        t1 = (world.min_pts[None, :, :] - ray_origins[:, None, :]) * inv_dirs[:, None, :]  # (N_rays, M, 3)
        t2 = (world.max_pts[None, :, :] - ray_origins[:, None, :]) * inv_dirs[:, None, :]

        t_min_axes = np.minimum(t1, t2)  # (N_rays, M, 3)
        t_max_axes = np.maximum(t1, t2)

        t_near = np.max(t_min_axes, axis=2)  # (N_rays, M)
        t_far = np.min(t_max_axes, axis=2)   # (N_rays, M)

        valid_box_hit = (t_far >= np.maximum(t_near, 0.0)) & (t_far > 1e-5)
        t_box_dist = np.where(valid_box_hit, np.maximum(t_near, 0.0), np.inf)

        # Nearest box hit per ray
        best_box_idx = np.argmin(t_box_dist, axis=1)                # (N_rays,)
        best_box_dist = t_box_dist[np.arange(self.num_rays), best_box_idx]  # (N_rays,)

        # Determine incidence cosine at the hit face of the nearest box
        best_tmin_axes = t_min_axes[np.arange(self.num_rays), best_box_idx]  # (N_rays, 3)
        hit_axis = np.argmax(best_tmin_axes, axis=1)                         # (N_rays,) in {0, 1, 2}
        cos_inc_box = np.abs(ray_dirs[np.arange(self.num_rays), hit_axis])

        # Also check floor z = 0 intersection
        t_floor = np.where(ray_dirs[:, 2] < -1e-6, -ray_origins[:, 2] / ray_dirs[:, 2], np.inf)
        t_floor = np.where(t_floor > 0.0, t_floor, np.inf)
        cos_inc_floor = np.abs(ray_dirs[:, 2])

        use_floor = t_floor < best_box_dist
        true_dist = np.where(use_floor, t_floor, best_box_dist)
        cos_incidence = np.where(use_floor, cos_inc_floor, cos_inc_box)
        hit_obs_idx = np.where(use_floor, -2, np.where(np.isfinite(best_box_dist), best_box_idx, -1))

        # Classify returns
        status = np.full(self.num_rays, RETURN_MAX_RANGE, dtype=np.int8)
        meas_ranges = np.full(self.num_rays, self.cfg.max_range_m, dtype=float)

        # Ambiguous / too-close return (< min_range_m) -> treated as unknown dropout
        too_close = true_dist < self.cfg.min_range_m
        status[too_close] = RETURN_DROPOUT
        meas_ranges[too_close] = np.nan

        in_range_hit = (true_dist >= self.cfg.min_range_m) & (true_dist <= self.cfg.max_range_m)

        # Range- and incidence-dependent dropout probability on surface hits
        norm_r = np.clip(true_dist / self.cfg.max_range_m, 0.0, 1.0)
        grazing_penalty = np.where(
            cos_incidence < self.cfg.grazing_cos_min,
            0.55 * (1.0 - cos_incidence / max(self.cfg.grazing_cos_min, 1e-4)),
            0.0,
        )
        drop_prob = (
            self.cfg.base_dropout_prob
            + self.cfg.range_dropout_coeff * (norm_r ** 2)
            + grazing_penalty
        )
        rand_u = self.rng.uniform(0.0, 1.0, size=self.num_rays)
        dropped_mask = rand_u < drop_prob

        valid_hit_mask = in_range_hit & (~dropped_mask)
        dropped_hit_mask = in_range_hit & dropped_mask

        # Also allow small random dropout on max-range beams
        max_range_drop = (~in_range_hit) & (~too_close) & (rand_u < 0.5 * self.cfg.base_dropout_prob)

        status[dropped_hit_mask | max_range_drop] = RETURN_DROPOUT
        meas_ranges[dropped_hit_mask | max_range_drop] = np.nan

        noise = self.rng.normal(0.0, self.cfg.range_noise_std_m, size=self.num_rays)
        noisy_hit_ranges = np.clip(
            true_dist + noise,
            self.cfg.min_range_m,
            self.cfg.max_range_m,
        )
        status[valid_hit_mask] = RETURN_HIT
        meas_ranges[valid_hit_mask] = noisy_hit_ranges[valid_hit_mask]

        return RawLidarScan(
            t_scan_start=t_scan_start,
            t_scan_end=t_scan_end,
            t_arrival=t_scan_end + self.cfg.delivery_latency_sec,
            azimuth_timestamps=az_times,
            sensor_dirs_body=self.sensor_dirs_body,
            azimuth_indices=self.azimuth_indices,
            ranges_m=meas_ranges,
            status=status,
            hit_obstacle_idx=hit_obs_idx,
        )

    def step(
        self,
        t: float,
        true_pos: np.ndarray,
        true_quat: np.ndarray,
        world: WarehouseWorld,
        lidar_enabled: bool = True,
    ) -> list[RawLidarScan]:
        """Record true pose, trigger 10 Hz scan capture if due, and deliver matured scans."""
        self.record_true_pose(t, true_pos, true_quat)
        scan_period = 1.0 / self.cfg.rate_hz
        if lidar_enabled and (self._last_scan_t < 0.0 or (t - self._last_scan_t) >= scan_period - 1e-6):
            self._last_scan_t = t
            scan = self.capture_scan(t, world)
            self._delivery_queue.append(scan)

        delivered: list[RawLidarScan] = []
        if lidar_enabled:
            while self._delivery_queue and self._delivery_queue[0].t_arrival <= t + 1e-9:
                delivered.append(self._delivery_queue.popleft())
        else:
            self._delivery_queue.clear()
        return delivered


def deskew_lidar_scan(
    raw_scan: RawLidarScan,
    estimator: StateEstimator,
    cfg: LidarConfig,
) -> DeskewedLidarScan:
    """Deskew a raw LiDAR scan using the estimator's pose history buffer."""
    mount_offset = np.asarray(cfg.mount_offset_body, dtype=float)
    num_az = len(raw_scan.azimuth_timestamps)
    origins_az = np.zeros((num_az, 3), dtype=float)
    rotmats_az = np.zeros((num_az, 3, 3), dtype=float)

    for a_idx, t_a in enumerate(raw_scan.azimuth_timestamps):
        p_est, q_est = estimator.interpolate_pose(float(t_a))
        R_est = quat_to_rotmat(q_est)
        origins_az[a_idx] = p_est + R_est @ mount_offset
        rotmats_az[a_idx] = R_est

    ray_origins = origins_az[raw_scan.azimuth_indices]
    ray_rotmats = rotmats_az[raw_scan.azimuth_indices]
    ray_dirs = np.einsum("nij,nj->ni", ray_rotmats, raw_scan.sensor_dirs_body)

    hit_mask = raw_scan.status == RETURN_HIT
    hit_pts = ray_origins[hit_mask] + ray_dirs[hit_mask] * raw_scan.ranges_m[hit_mask, None]

    return DeskewedLidarScan(
        t_scan_end=raw_scan.t_scan_end,
        ray_origins_world=ray_origins,
        ray_dirs_world=ray_dirs,
        ranges_m=raw_scan.ranges_m,
        status=raw_scan.status,
        hit_points_world=hit_pts,
    )


def verify_lidar_occlusion_and_dropout() -> dict[str, object]:
    """Verify that:
    1) A closer wall occludes an obstacle behind it (zero rays pass through the wall to hit
       the rear obstacle, and voxels behind the wall remain UNKNOWN).
    2) Dropped/missing beams (RETURN_DROPOUT) are treated as unknown and cannot erase an
       already mapped wall even after repeated high-dropout scans.
    """
    from .config import EstimatorConfig, PlannerConfig
    from .mapping_planning import OccupancyGrid3D, VOXEL_OCCUPIED, VOXEL_UNKNOWN

    rng = np.random.default_rng(7)
    lidar_cfg = LidarConfig(base_dropout_prob=0.0)
    lidar_sim = LidarSimulator(lidar_cfg, rng)
    world = WarehouseWorld(blocked_route_variant=False)
    est = StateEstimator(EstimatorConfig())

    sensor_pos = np.array([1.5, -0.5, 1.0], dtype=float)
    sensor_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
    est.reset(sensor_pos, 0.0)
    lidar_sim.reset(0.0, sensor_pos, sensor_quat)
    lidar_sim.record_true_pose(0.10, sensor_pos, sensor_quat)

    # 1. Capture scan from in front of Rack_Wall_1_BlindCorner (x in [4.35, 5.05], y in [-4.20, 1.05])
    #    Mezzanine_Barrier_2b (x in [7.75, 8.55], y in [-4.20, 1.45], z in [0.0, 1.70]) sits directly behind it
    raw_scan = lidar_sim.capture_scan(0.10, world)
    deskewed = deskew_lidar_scan(raw_scan, est, lidar_cfg)

    # Identify rays pointing into the shadow cone where Mezzanine_Barrier_2b sits behind Rack_Wall_1
    dirs = deskewed.ray_dirs_world
    shadow_cone = (dirs[:, 0] > 0.85) & (dirs[:, 1] > -0.25) & (dirs[:, 1] < 0.20) & (np.abs(dirs[:, 2]) < 0.15)
    hits_on_front_wall = int(np.sum((raw_scan.hit_obstacle_idx == 4) & shadow_cone))
    hits_on_occluded_rear = int(np.sum((raw_scan.hit_obstacle_idx == 6) & shadow_cone))

    # Map the scan and check voxel states on the front wall vs behind the front wall
    grid = OccupancyGrid3D(PlannerConfig())
    for _ in range(3):
        grid.integrate_scan(deskewed, sensor_pos)

    st_before = grid.state_grid
    # Voxels on front face of Rack_Wall_1 (x ~ 4.38 m, y in [-1.5, 0.5], z in [0.6, 1.4])
    wall_occ_count_before = int(np.sum(st_before == VOXEL_OCCUPIED))

    # Voxel directly behind Rack_Wall_1 at (6.0, -0.5, 1.0) must remain VOXEL_UNKNOWN
    behind_idx = grid.world_to_grid(np.array([6.0, -0.5, 1.0]))
    behind_state_is_unknown = bool(st_before[tuple(behind_idx)] == VOXEL_UNKNOWN)

    # 2. Now simulate 15 consecutive scans where ALL beams toward the wall suffer dropout (RETURN_DROPOUT)
    dropout_scan = DeskewedLidarScan(
        t_scan_end=0.20,
        ray_origins_world=deskewed.ray_origins_world.copy(),
        ray_dirs_world=deskewed.ray_dirs_world.copy(),
        ranges_m=np.full_like(deskewed.ranges_m, np.nan),
        status=np.full_like(deskewed.status, RETURN_DROPOUT),
        hit_points_world=np.empty((0, 3), dtype=float),
    )
    for _ in range(15):
        grid.integrate_scan(dropout_scan, sensor_pos)

    st_after = grid.state_grid
    wall_occ_count_after = int(np.sum(st_after == VOXEL_OCCUPIED))
    erased_voxels = wall_occ_count_before - wall_occ_count_after

    # 3. Also verify that moving around the blind corner to (5.6, 2.2, 1.2) reveals Mezzanine_Barrier_2b
    corner_pos = np.array([5.6, 2.2, 1.2], dtype=float)
    est.reset(corner_pos, 0.0)
    lidar_sim.reset(1.0, corner_pos, sensor_quat)
    lidar_sim.record_true_pose(1.1, corner_pos, sensor_quat)
    scan_corner = lidar_sim.capture_scan(1.1, world)
    hits_on_rear_from_corner = int(np.sum(scan_corner.hit_obstacle_idx == 6))

    passed = (
        hits_on_front_wall > 20
        and hits_on_occluded_rear == 0
        and behind_state_is_unknown
        and wall_occ_count_before > 15
        and erased_voxels == 0
        and hits_on_rear_from_corner > 10
    )
    return {
        "passed": bool(passed),
        "hits_on_front_wall": hits_on_front_wall,
        "hits_on_occluded_rear_through_wall": hits_on_occluded_rear,
        "behind_wall_voxel_is_unknown": behind_state_is_unknown,
        "wall_occupied_voxels_before_dropouts": wall_occ_count_before,
        "wall_occupied_voxels_after_dropouts": wall_occ_count_after,
        "erased_wall_voxels_by_dropouts": erased_voxels,
        "hits_on_rear_obstacle_from_corner": hits_on_rear_from_corner,
    }

