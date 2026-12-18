"""Probabilistic 3D Occupancy Grid (OctoMap-style log-odds), obstacle inflation,
3D Lazy Theta* path planner on observed free space, frontier viewpoint selection,
time-parameterized trajectory generator, and FASTER-style safe braking backup trajectory.
"""

from __future__ import annotations
from dataclasses import dataclass, field
import heapq
import numpy as np
from scipy import ndimage

from .config import PlannerConfig
from .lidar import DeskewedLidarScan, RETURN_DROPOUT, RETURN_HIT, RETURN_MAX_RANGE

VOXEL_UNKNOWN = 0
VOXEL_FREE = 1
VOXEL_OCCUPIED = 2


@dataclass
class PlannedTrajectory:
    """Time-parameterized 3D reference trajectory and committed braking backup segment."""
    t_created: float
    target_is_goal: bool
    subgoal_pos: np.ndarray           # (3,) goal or intermediate frontier viewpoint
    waypoints: np.ndarray             # (K, 3) 3D Lazy Theta* waypoints
    s_knots: np.ndarray               # (M,) arc-length samples [m]
    t_knots: np.ndarray               # (M,) time samples relative to t_created [s]
    pos_knots: np.ndarray             # (M, 3) reference positions [m]
    vel_knots: np.ndarray             # (M, 3) reference velocities [m/s]
    corridor_hw_knots: np.ndarray     # (M,) local safe corridor half-width [m]
    total_duration: float
    total_length: float
    replan_reason: str = "periodic"

    def sample(self, t_now: float) -> tuple[np.ndarray, np.ndarray, float]:
        """Sample (pos_ref, vel_ref, corridor_hw) at time t_now."""
        tau = float(np.clip(t_now - self.t_created, 0.0, self.total_duration))
        if len(self.t_knots) <= 1 or self.total_duration <= 1e-6:
            return self.pos_knots[-1].copy(), np.zeros(3, dtype=float), float(self.corridor_hw_knots[-1])

        idx = int(np.searchsorted(self.t_knots, tau, side="right")) - 1
        idx = max(0, min(idx, len(self.t_knots) - 2))
        t0, t1 = self.t_knots[idx], self.t_knots[idx + 1]
        alpha = (tau - t0) / max(t1 - t0, 1e-9)
        pos = (1.0 - alpha) * self.pos_knots[idx] + alpha * self.pos_knots[idx + 1]
        if tau >= self.total_duration - 1e-4:
            vel = np.zeros(3, dtype=float)
        else:
            vel = (1.0 - alpha) * self.vel_knots[idx] + alpha * self.vel_knots[idx + 1]
        hw = float((1.0 - alpha) * self.corridor_hw_knots[idx] + alpha * self.corridor_hw_knots[idx + 1])
        return pos, vel, hw

    def sample_horizon(
        self, t_now: float, N: int, dt: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Sample N-step receding horizon (ref_positions, ref_velocities, corridor_hws)."""
        pos_h = np.zeros((N, 3), dtype=float)
        vel_h = np.zeros((N, 3), dtype=float)
        hw_h = np.zeros(N, dtype=float)
        for j in range(N):
            p_j, v_j, hw_j = self.sample(t_now + (j + 1) * dt)
            pos_h[j] = p_j
            vel_h[j] = v_j
            hw_h[j] = hw_j
        return pos_h, vel_h, hw_h


@dataclass
class BrakingTrajectory:
    """Committed safe stopping trajectory in observed free space."""
    t_start: float
    p_start: np.ndarray
    v_start: np.ndarray
    p_stop: np.ndarray
    t_stop_duration: float
    decel_mps2: float

    def sample(self, t_now: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (pos_ref, vel_ref, acc_ref) along the braking segment and hold at p_stop."""
        tau = max(0.0, t_now - self.t_start)
        if tau >= self.t_stop_duration or self.t_stop_duration <= 1e-5:
            return self.p_stop.copy(), np.zeros(3, dtype=float), np.zeros(3, dtype=float)
        v_norm = float(np.linalg.norm(self.v_start))
        if v_norm < 1e-5:
            return self.p_stop.copy(), np.zeros(3, dtype=float), np.zeros(3, dtype=float)
        dir_unit = self.v_start / v_norm
        acc = -self.decel_mps2 * dir_unit
        pos = self.p_start + self.v_start * tau + 0.5 * acc * (tau ** 2)
        vel = self.v_start + acc * tau
        return pos, vel, acc


class OccupancyGrid3D:
    """Probabilistic 3D voxel occupancy grid distinguishing FREE, OCCUPIED, and UNKNOWN."""

    def __init__(self, cfg: PlannerConfig) -> None:
        self.cfg = cfg
        self.b_min = np.asarray(cfg.bounds_min, dtype=float)
        self.b_max = np.asarray(cfg.bounds_max, dtype=float)
        self.res = float(cfg.voxel_size)

        dims = np.ceil((self.b_max - self.b_min) / self.res).astype(int)
        self.nx, self.ny, self.nz = int(dims[0]), int(dims[1]), int(dims[2])
        self.shape = (self.nx, self.ny, self.nz)

        # Log-odds array initialized to 0.0 (UNKNOWN)
        self.log_odds = np.zeros(self.shape, dtype=np.float32)

        # Cached distance fields and inflated safety masks
        self.dist_to_occ_m = np.full(self.shape, 10.0, dtype=np.float32)
        self.is_safe_free = np.zeros(self.shape, dtype=bool)
        self.is_exec_corridor = np.zeros(self.shape, dtype=bool)
        self.dynamic_extra_inflation_m: float = 0.0

        # Precompute voxel center coordinates (nx, ny, nz, 3)
        xs = self.b_min[0] + (np.arange(self.nx) + 0.5) * self.res
        ys = self.b_min[1] + (np.arange(self.ny) + 0.5) * self.res
        zs = self.b_min[2] + (np.arange(self.nz) + 0.5) * self.res
        gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
        self.voxel_centers = np.stack([gx, gy, gz], axis=-1)

    def reset(self) -> None:
        self.log_odds.fill(0.0)
        self.dist_to_occ_m.fill(10.0)
        self.is_safe_free.fill(False)
        self.is_exec_corridor.fill(False)
        self.dynamic_extra_inflation_m = 0.0

    def world_to_grid(self, pts: np.ndarray) -> np.ndarray:
        """Convert world coordinates (..., 3) to integer voxel indices (..., 3)."""
        idx = np.floor((pts - self.b_min) / self.res).astype(int)
        return idx

    def grid_to_world(self, idx: np.ndarray | tuple[int, int, int]) -> np.ndarray:
        """Convert voxel index (i, j, k) to voxel center in world coordinates [m]."""
        arr = np.asarray(idx, dtype=float)
        return self.b_min + (arr + 0.5) * self.res

    def in_bounds(self, idx: np.ndarray) -> np.ndarray:
        return (
            (idx[..., 0] >= 0) & (idx[..., 0] < self.nx)
            & (idx[..., 1] >= 0) & (idx[..., 1] < self.ny)
            & (idx[..., 2] >= 0) & (idx[..., 2] < self.nz)
        )

    @property
    def state_grid(self) -> np.ndarray:
        """Classify voxels into VOXEL_UNKNOWN (0), VOXEL_FREE (1), VOXEL_OCCUPIED (2)."""
        st = np.full(self.shape, VOXEL_UNKNOWN, dtype=np.uint8)
        st[self.log_odds <= self.cfg.thresh_free] = VOXEL_FREE
        st[self.log_odds >= self.cfg.thresh_occ] = VOXEL_OCCUPIED
        return st

    def seed_launch_volume(
        self,
        center: np.ndarray | tuple[float, float, float],
        radius_xy: float,
        z_range: tuple[float, float],
    ) -> None:
        """Seed ONLY the declared clear launch volume as free; all other voxels remain unknown."""
        c = np.asarray(center, dtype=float)
        dx = self.voxel_centers[..., 0] - c[0]
        dy = self.voxel_centers[..., 1] - c[1]
        z = self.voxel_centers[..., 2]
        mask = (np.hypot(dx, dy) <= radius_xy) & (z >= z_range[0]) & (z <= z_range[1])
        self.log_odds[mask] = float(2.5 * self.cfg.l_free)
        self.update_inflated_masks(c)

    def integrate_scan(self, scan: DeskewedLidarScan, current_pos: np.ndarray | None = None) -> None:
        """Update log-odds occupancy grid from a deskewed 3D LiDAR scan.

        Missing or ambiguous returns (RETURN_DROPOUT) are strictly ignored so dropped
        beams never erase occupied voxels or fabricate free space.
        """
        valid_mask = (scan.status == RETURN_HIT) | (scan.status == RETURN_MAX_RANGE)
        if not np.any(valid_mask):
            return

        origins = scan.ray_origins_world[valid_mask]
        dirs = scan.ray_dirs_world[valid_mask]
        ranges = scan.ranges_m[valid_mask]
        statuses = scan.status[valid_mask]

        # 1. Free-space raycasting along valid beams up to (range - 0.5*voxel_size)
        max_free_dist = np.clip(ranges - 0.55 * self.res, 0.0, self.cfg.bounds_max[0] - self.cfg.bounds_min[0] + 4.0)
        step_size = 0.85 * self.res
        max_steps = int(np.ceil(float(np.max(max_free_dist)) / step_size))

        free_flat_indices: list[np.ndarray] = []
        for s_idx in range(1, max_steps + 1):
            d_step = s_idx * step_size
            active = d_step < max_free_dist
            if not np.any(active):
                break
            pts = origins[active] + d_step * dirs[active]
            g_idx = self.world_to_grid(pts)
            in_b = self.in_bounds(g_idx)
            g_valid = g_idx[in_b]
            if len(g_valid) > 0:
                flat = np.ravel_multi_index((g_valid[:, 0], g_valid[:, 1], g_valid[:, 2]), self.shape)
                free_flat_indices.append(flat)

        if free_flat_indices:
            unique_free = np.unique(np.concatenate(free_flat_indices))
            lo_flat = self.log_odds.reshape(-1)
            lo_flat[unique_free] = np.clip(
                lo_flat[unique_free] + self.cfg.l_free,
                self.cfg.l_min,
                self.cfg.l_max,
            )

        # 2. Occupied endpoint update for RETURN_HIT beams above floor level (z > 0.12 m)
        hit_submask = statuses == RETURN_HIT
        if np.any(hit_submask):
            hit_pts = origins[hit_submask] + ranges[hit_submask, None] * dirs[hit_submask]
            above_floor = hit_pts[:, 2] > 0.12
            hit_pts = hit_pts[above_floor]
            if len(hit_pts) > 0:
                g_hit = self.world_to_grid(hit_pts)
                in_b = self.in_bounds(g_hit)
                g_hit_valid = g_hit[in_b]
                if len(g_hit_valid) > 0:
                    unique_occ = np.unique(
                        np.ravel_multi_index(
                            (g_hit_valid[:, 0], g_hit_valid[:, 1], g_hit_valid[:, 2]),
                            self.shape,
                        )
                    )
                    lo_flat = self.log_odds.reshape(-1)
                    lo_flat[unique_occ] = np.clip(
                        lo_flat[unique_occ] + self.cfg.l_occ,
                        self.cfg.l_min,
                        self.cfg.l_max,
                    )

        self.update_inflated_masks(current_pos)

    def update_inflated_masks(self, current_pos: np.ndarray | None = None) -> None:
        """Compute 3D Euclidean obstacle inflation and executable observed-free masks."""
        st = self.state_grid
        occ_mask = st == VOXEL_OCCUPIED
        free_mask = st == VOXEL_FREE

        if np.any(occ_mask):
            # Exact Euclidean distance transform (anisotropic scaling in meters)
            # We scale z by (inflation_xy / inflation_z) so a single threshold checks ellipsoidal clearance
            z_scale = self.res * (self.cfg.inflation_radius_xy / max(self.cfg.inflation_radius_z, 0.2))
            self.dist_to_occ_m = ndimage.distance_transform_edt(
                ~occ_mask,
                sampling=(self.res, self.res, z_scale),
            ).astype(np.float32)
        else:
            self.dist_to_occ_m.fill(10.0)

        z_coords = self.voxel_centers[..., 2]
        z_valid = (z_coords >= 0.55) & (z_coords <= 3.40)

        eff_inflation_xy = self.cfg.inflation_radius_xy + self.dynamic_extra_inflation_m

        # Safe observed-free space for planning: strictly observed FREE and >= eff_inflation_xy from occupied
        self.is_safe_free = (
            free_mask
            & (self.dist_to_occ_m >= eff_inflation_xy)
            & z_valid
        )
        # Executable corridor (excludes unknown space and obstacles)
        self.is_exec_corridor = (
            free_mask
            & (self.dist_to_occ_m >= max(0.50, eff_inflation_xy - 0.15))
            & z_valid
        )

        # Ensure immediate neighborhood of current vehicle pose remains traversable if free of obstacles
        if current_pos is not None:
            g_cur = self.world_to_grid(current_pos)
            if bool(self.in_bounds(g_cur)):
                i0, j0, k0 = int(g_cur[0]), int(g_cur[1]), int(g_cur[2])
                for di in (-1, 0, 1):
                    for dj in (-1, 0, 1):
                        for dk in (-1, 0, 1):
                            ii, jj, kk = i0 + di, j0 + dj, k0 + dk
                            if 0 <= ii < self.nx and 0 <= jj < self.ny and 0 <= kk < self.nz:
                                if not occ_mask[ii, jj, kk] and self.dist_to_occ_m[ii, jj, kk] >= 0.45:
                                    self.is_safe_free[ii, jj, kk] = True
                                    self.is_exec_corridor[ii, jj, kk] = True

    def is_point_safe(self, pt: np.ndarray, margin_m: float | None = None) -> bool:
        """Check whether world coordinate pt is in observed free space with required obstacle clearance."""
        idx = self.world_to_grid(pt)
        if not bool(self.in_bounds(idx)):
            return False
        i, j, k = int(idx[0]), int(idx[1]), int(idx[2])
        if margin_m is None:
            return bool(self.is_safe_free[i, j, k])
        is_free = self.log_odds[i, j, k] <= self.cfg.thresh_free
        return bool(is_free and self.dist_to_occ_m[i, j, k] >= margin_m and 0.50 <= pt[2] <= 3.45)

    def has_line_of_sight_3d(
        self,
        p_a: np.ndarray,
        p_b: np.ndarray,
        margin_m: float | None = None,
    ) -> bool:
        """Conservative 3D line-of-sight check strictly through observed-free inflated space."""
        dist = float(np.linalg.norm(p_b - p_a))
        if dist < 1e-6:
            return self.is_point_safe(p_a, margin_m)
        step = 0.45 * self.res
        n_steps = max(2, int(np.ceil(dist / step)) + 1)
        alphas = np.linspace(0.0, 1.0, n_steps)
        pts = p_a[None, :] + alphas[:, None] * (p_b - p_a)[None, :]
        g_idx = self.world_to_grid(pts)
        if not np.all(self.in_bounds(g_idx)):
            return False

        ii, jj, kk = g_idx[:, 0], g_idx[:, 1], g_idx[:, 2]
        if margin_m is None:
            return bool(np.all(self.is_safe_free[ii, jj, kk]))
        free_ok = np.all(self.log_odds[ii, jj, kk] <= self.cfg.thresh_free)
        occ_ok = np.all(self.dist_to_occ_m[ii, jj, kk] >= margin_m)
        z_ok = np.all((pts[:, 2] >= 0.50) & (pts[:, 2] <= 3.45))
        return bool(free_ok and occ_ok and z_ok)

    def local_clearance_m(self, pt: np.ndarray) -> float:
        idx = self.world_to_grid(pt)
        if not bool(self.in_bounds(idx)):
            return 0.0
        return float(self.dist_to_occ_m[int(idx[0]), int(idx[1]), int(idx[2])])


class OnlineNavigator:
    """3D Lazy Theta* path planner on observed free space, frontier viewpoint selector,
    and FASTER-style safe trajectory and backup braking generator.
    """

    def __init__(self, cfg: PlannerConfig, goal_pos: np.ndarray) -> None:
        self.cfg = cfg
        self.goal_pos = np.asarray(goal_pos, dtype=float).copy()
        self.grid = OccupancyGrid3D(cfg)
        self.current_plan: PlannedTrajectory | None = None
        self.current_braking: BrakingTrajectory | None = None
        self.replan_events: list[dict[str, object]] = []
        self._neighbors_26 = self._build_26_neighbors()

        # Closed-loop Koopman uncertainty-to-planner coupling state (Theorem 2)
        self.uncertainty_extra_inflation_m: float = 0.0
        self.uncertainty_speed_scale: float = 1.0
        self.uncertainty_terminal_tube_m: float = 0.18
        self._last_plan_speed_scale: float = 1.0

    def set_uncertainty_coupling(
        self,
        extra_inflation_m: float,
        speed_scale_kappa: float,
        r_tube_terminal_m: float,
        current_pos: np.ndarray | None = None,
    ) -> None:
        """Update dynamic obstacle clearance margin, stopping margin, and reference speed scale
        from the Koopman predictor's live epistemic uncertainty tube (Theorem 2).
        """
        self.uncertainty_extra_inflation_m = float(np.clip(extra_inflation_m, 0.0, 0.16))
        self.uncertainty_speed_scale = float(np.clip(speed_scale_kappa, 0.50, 1.0))
        self.uncertainty_terminal_tube_m = float(max(0.05, r_tube_terminal_m))

    @staticmethod
    def _build_26_neighbors() -> list[tuple[int, int, int, float]]:
        out: list[tuple[int, int, int, float]] = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    if dx == 0 and dy == 0 and dz == 0:
                        continue
                    # Slightly penalize vertical changes unless needed so horizontal paths stay level
                    z_weight = 1.15 if dz != 0 else 1.0
                    cost = float(np.sqrt(dx * dx + dy * dy + (z_weight * dz) ** 2))
                    out.append((dx, dy, dz, cost))
        return out

    def reset(
        self,
        start_pos: np.ndarray,
        clear_radius_xy: float,
        clear_z_range: tuple[float, float],
    ) -> None:
        self.grid.reset()
        self.grid.seed_launch_volume(start_pos, clear_radius_xy, clear_z_range)
        self.current_plan = None
        self.current_braking = None
        self.replan_events.clear()

    def _select_reachable_target(
        self, start_idx: tuple[int, int, int], start_pos: np.ndarray
    ) -> tuple[tuple[int, int, int], bool]:
        """Determine connected component of observed-free safe voxels containing start_idx.
        If goal is inside it, return goal voxel; otherwise select best observed-free
        frontier viewpoint looking toward the goal.
        """
        safe_mask = self.grid.is_safe_free.copy()
        safe_mask[start_idx] = True

        structure = np.ones((3, 3, 3), dtype=int)
        labeled, _ = ndimage.label(safe_mask, structure=structure)
        comp_id = int(labeled[start_idx])
        reachable_mask = labeled == comp_id

        goal_idx_arr = self.grid.world_to_grid(self.goal_pos)
        goal_idx = (
            int(np.clip(goal_idx_arr[0], 0, self.grid.nx - 1)),
            int(np.clip(goal_idx_arr[1], 0, self.grid.ny - 1)),
            int(np.clip(goal_idx_arr[2], 0, self.grid.nz - 1)),
        )
        if reachable_mask[goal_idx]:
            return goal_idx, True

        # Check if any voxel within goal_tolerance_m (0.40 m) of goal_pos is reachable
        r_indices = np.argwhere(reachable_mask)
        r_pts = self.grid.voxel_centers[reachable_mask]  # (K, 3)
        dists_to_goal = np.linalg.norm(r_pts - self.goal_pos[None, :], axis=1)
        min_goal_idx = int(np.argmin(dists_to_goal))
        if dists_to_goal[min_goal_idx] <= 0.38:
            vi = r_indices[min_goal_idx]
            return (int(vi[0]), int(vi[1]), int(vi[2])), True

        # Goal is disconnected by unknown space (or an obstacle requiring unseen bypass):
        # Select an observed-free viewpoint in reachable_mask with high clearance and visibility
        unknown_mask = self.grid.state_grid == VOXEL_UNKNOWN
        dilated_unknown = ndimage.binary_dilation(unknown_mask, structure=structure, iterations=2)
        frontier_candidates_mask = reachable_mask & dilated_unknown & (
            self.grid.dist_to_occ_m >= self.cfg.inflation_radius_xy + 0.08
        )
        if not np.any(frontier_candidates_mask):
            frontier_candidates_mask = reachable_mask

        cand_indices = np.argwhere(frontier_candidates_mask)
        cand_pts = self.grid.voxel_centers[frontier_candidates_mask]
        cand_clearances = self.grid.dist_to_occ_m[frontier_candidates_mask]

        d_goal = np.linalg.norm(cand_pts - self.goal_pos[None, :], axis=1)
        d_start = np.linalg.norm(cand_pts - start_pos[None, :], axis=1)

        # Prefer viewpoints that make progress toward the goal while maintaining generous clearance
        scores = d_goal + 0.18 * d_start - 0.35 * np.minimum(cand_clearances, 1.5)
        best_c = int(np.argmin(scores))
        b_idx = cand_indices[best_c]
        return (int(b_idx[0]), int(b_idx[1]), int(b_idx[2])), False

    def _run_lazy_theta_star(
        self,
        start_idx: tuple[int, int, int],
        goal_idx: tuple[int, int, int],
    ) -> list[np.ndarray]:
        """3D Lazy Theta* any-angle search on observed-free inflated voxel grid."""
        if start_idx == goal_idx:
            return [self.grid.grid_to_world(start_idx), self.grid.grid_to_world(goal_idx)]

        safe_mask = self.grid.is_safe_free.copy()
        safe_mask[start_idx] = True
        safe_mask[goal_idx] = True

        def _heuristic(u: tuple[int, int, int]) -> float:
            dx = u[0] - goal_idx[0]
            dy = u[1] - goal_idx[1]
            dz = 1.15 * (u[2] - goal_idx[2])
            return float(np.sqrt(dx * dx + dy * dy + dz * dz))

        g_score: dict[tuple[int, int, int], float] = {start_idx: 0.0}
        parent: dict[tuple[int, int, int], tuple[int, int, int]] = {start_idx: start_idx}
        closed: set[tuple[int, int, int]] = set()
        open_heap: list[tuple[float, tuple[int, int, int]]] = [(_heuristic(start_idx), start_idx)]

        nx, ny, nz = self.grid.shape
        dist_occ = self.grid.dist_to_occ_m

        while open_heap:
            _, s = heapq.heappop(open_heap)
            if s in closed:
                continue

            # Lazy Theta* line-of-sight verification upon expansion
            p_s = parent[s]
            if p_s != s:
                pt_ps = self.grid.grid_to_world(p_s)
                pt_s = self.grid.grid_to_world(s)
                if not self.grid.has_line_of_sight_3d(pt_ps, pt_s):
                    # Fall back to best closed 26-connected neighbor
                    best_g = float("inf")
                    best_nbr = p_s
                    for dx, dy, dz, step_c in self._neighbors_26:
                        nb = (s[0] + dx, s[1] + dy, s[2] + dz)
                        if nb in closed:
                            cand_g = g_score[nb] + step_c
                            if cand_g < best_g:
                                best_g = cand_g
                                best_nbr = nb
                    g_score[s] = best_g
                    parent[s] = best_nbr

            if s == goal_idx:
                break

            closed.add(s)
            p_s = parent[s]
            pt_ps = self.grid.grid_to_world(p_s)

            for dx, dy, dz, _ in self._neighbors_26:
                s_next = (s[0] + dx, s[1] + dy, s[2] + dz)
                if not (0 <= s_next[0] < nx and 0 <= s_next[1] < ny and 0 <= s_next[2] < nz):
                    continue
                if not safe_mask[s_next] or s_next in closed:
                    continue

                # Lazy Theta* Path 2: optimistically assume line-of-sight from parent(s) to s_next
                pt_next = self.grid.grid_to_world(s_next)
                euclid_steps = float(np.linalg.norm(pt_next - pt_ps) / self.grid.res)
                # Slight preference for higher-clearance voxels to stay away from walls/pillars
                clearance_bonus = 0.22 / max(float(dist_occ[s_next]) - 0.35, 0.25)
                tentative_g = g_score[p_s] + euclid_steps + clearance_bonus

                if tentative_g < g_score.get(s_next, float("inf")):
                    g_score[s_next] = tentative_g
                    parent[s_next] = p_s
                    f_val = tentative_g + _heuristic(s_next)
                    heapq.heappush(open_heap, (f_val, s_next))

        if goal_idx not in parent:
            return [self.grid.grid_to_world(start_idx)]

        # Reconstruct any-angle waypoint chain
        chain_idx: list[tuple[int, int, int]] = []
        curr = goal_idx
        visited_safety = 0
        while curr != start_idx and visited_safety < 500:
            chain_idx.append(curr)
            curr = parent[curr]
            visited_safety += 1
        chain_idx.append(start_idx)
        chain_idx.reverse()

        waypoints = [self.grid.grid_to_world(idx) for idx in chain_idx]
        # Post-smoothing greedy line-of-sight shortcutting
        if len(waypoints) > 2:
            pruned = [waypoints[0]]
            i = 0
            while i < len(waypoints) - 1:
                j = len(waypoints) - 1
                while j > i + 1:
                    if self.grid.has_line_of_sight_3d(
                        waypoints[i], waypoints[j], margin_m=self.cfg.inflation_radius_xy + 0.08
                    ):
                        break
                    j -= 1
                pruned.append(waypoints[j])
                i = j
            waypoints = pruned

        return waypoints

    def _time_parameterize_waypoints(
        self,
        t_now: float,
        waypoints: list[np.ndarray],
        target_is_goal: bool,
        subgoal_pos: np.ndarray,
        reason: str,
    ) -> PlannedTrajectory:
        """Corner-round waypoints, recheck every smoothed sample for clearance in observed-free
        space, and time-parameterize under speed, acceleration, and braking distance limits.
        """
        pts = [np.asarray(w, dtype=float) for w in waypoints]
        if len(pts) == 1:
            p0 = pts[0]
            return PlannedTrajectory(
                t_created=t_now,
                target_is_goal=target_is_goal,
                subgoal_pos=subgoal_pos.copy(),
                waypoints=np.array([p0]),
                s_knots=np.array([0.0]),
                t_knots=np.array([0.0]),
                pos_knots=np.array([p0]),
                vel_knots=np.zeros((1, 3)),
                corridor_hw_knots=np.array([0.50]),
                total_duration=0.0,
                total_length=0.0,
                replan_reason=reason,
            )

        # 1. Subdivide polyline at ~0.10 m spatial resolution
        dense_pts: list[np.ndarray] = [pts[0]]
        for i in range(len(pts) - 1):
            seg = pts[i + 1] - pts[i]
            seg_len = float(np.linalg.norm(seg))
            n_sub = max(1, int(np.ceil(seg_len / 0.10)))
            for k in range(1, n_sub + 1):
                dense_pts.append(pts[i] + (k / n_sub) * seg)
        raw_curve = np.array(dense_pts, dtype=float)

        # 2. Apply conservative corner smoothing and RECHECK every point for clearance
        # Under Theorem 2, require higher obstacle clearance margin during corner smoothing
        # and push tight-clearance points outward along the distance-field gradient.
        smoothed = raw_curve.copy()
        smooth_margin = self.cfg.inflation_radius_xy - 0.03 + 1.25 * self.uncertainty_extra_inflation_m
        if len(smoothed) >= 5:
            for _ in range(2):
                cand = smoothed.copy()
                cand[1:-1] = 0.25 * smoothed[:-2] + 0.50 * smoothed[1:-1] + 0.25 * smoothed[2:]
                # Clearance recheck on every smoothed point
                for m in range(1, len(cand) - 1):
                    if self.grid.is_point_safe(cand[m], margin_m=smooth_margin):
                        smoothed[m] = cand[m]

            if self.uncertainty_extra_inflation_m > 1e-4:
                shift_step = min(0.10, 1.15 * self.uncertainty_extra_inflation_m)
                delta_probe = 0.15
                for m in range(1, len(smoothed) - 1):
                    c0 = self.grid.local_clearance_m(smoothed[m])
                    if c0 < 1.15:
                        gx = self.grid.local_clearance_m(smoothed[m] + np.array([delta_probe, 0.0, 0.0])) - self.grid.local_clearance_m(smoothed[m] - np.array([delta_probe, 0.0, 0.0]))
                        gy = self.grid.local_clearance_m(smoothed[m] + np.array([0.0, delta_probe, 0.0])) - self.grid.local_clearance_m(smoothed[m] - np.array([0.0, delta_probe, 0.0]))
                        g_vec = np.array([gx, gy, 0.0], dtype=float)
                        g_norm = float(np.linalg.norm(g_vec))
                        if g_norm > 1e-4:
                            cand_pt = smoothed[m] + shift_step * (g_vec / g_norm)
                            if self.grid.is_point_safe(cand_pt, margin_m=smooth_margin):
                                smoothed[m] = cand_pt

        # 3. Compute arc-length s_knots
        diffs = np.diff(smoothed, axis=0)
        seg_ds = np.linalg.norm(diffs, axis=1)
        keep = np.concatenate([[True], seg_ds > 1e-4])
        smoothed = smoothed[keep]
        if len(smoothed) == 1:
            smoothed = np.vstack([smoothed[0], pts[-1]])

        diffs = np.diff(smoothed, axis=0)
        seg_ds = np.linalg.norm(diffs, axis=1)
        s_knots = np.concatenate([[0.0], np.cumsum(seg_ds)])
        total_len = float(s_knots[-1])
        M = len(s_knots)

        # 4. Compute speed limit at each knot s_k using:
        #    - observed free distance remaining d_free = max(0, total_len - s_k - extra_tube_margin)
        #    - worst-case sensing-to-actuation latency tau_lat
        #    - conservative measured braking rate a_brake
        #    - local path curvature / turn angle
        #    - Theorem 2 epistemic confidence speed scaling factor kappa_unc = self.uncertainty_speed_scale
        a_brake = self.cfg.conservative_braking_decel
        tau_lat = self.cfg.sensing_to_actuation_latency
        eff_cruise_speed = self.cfg.nominal_cruise_speed * self.uncertainty_speed_scale
        v_max_knot = np.full(M, eff_cruise_speed, dtype=float)
        v_max_knot[-1] = 0.0  # Always come to a complete stop at end of observed-free path!
        extra_stop_margin = max(0.0, 0.35 * (self.uncertainty_terminal_tube_m - 0.25))

        tangents = diffs / np.maximum(seg_ds[:, None], 1e-6)
        for k in range(M - 1):
            d_free = max(0.0, total_len - float(s_knots[k]) - extra_stop_margin)
            # Exact braking-limited speed: v^2/(2*a_brake) + v*tau_lat <= d_free
            v_brake_lim = -a_brake * tau_lat + np.sqrt((a_brake * tau_lat) ** 2 + 2.0 * a_brake * d_free)
            v_max_knot[k] = min(v_max_knot[k], float(v_brake_lim))

            # Curvature speed limit at corners
            if 0 < k < M - 1:
                cos_turn = float(np.clip(np.dot(tangents[k - 1], tangents[k]), -1.0, 1.0))
                turn_angle = float(np.arccos(cos_turn))
                if turn_angle > 0.08:
                    v_turn = eff_cruise_speed * max(0.35, 1.0 - 0.85 * (turn_angle / np.pi))
                    v_max_knot[k] = min(v_max_knot[k], v_turn)

        # 5. Forward-backward pass to enforce acceleration & braking limits along arc-length
        v_prof = v_max_knot.copy()
        # Start near current speed or modest initial launch speed
        v_prof[0] = min(v_prof[0], 0.85)
        a_acc = self.cfg.max_accel * (0.80 + 0.20 * self.uncertainty_speed_scale)
        for k in range(M - 1):
            ds = float(s_knots[k + 1] - s_knots[k])
            v_prof[k + 1] = min(v_prof[k + 1], float(np.sqrt(v_prof[k] ** 2 + 2.0 * a_acc * ds)))
        for k in range(M - 2, -1, -1):
            ds = float(s_knots[k + 1] - s_knots[k])
            v_prof[k] = min(v_prof[k], float(np.sqrt(v_prof[k + 1] ** 2 + 2.0 * a_brake * ds)))

        # 6. Integrate time t_knots and velocity vectors vel_knots
        t_knots = np.zeros(M, dtype=float)
        vel_knots = np.zeros((M, 3), dtype=float)
        corridor_hw = np.zeros(M, dtype=float)
        unc_hw_tighten = 0.55 * self.uncertainty_extra_inflation_m

        for k in range(M - 1):
            ds = float(s_knots[k + 1] - s_knots[k])
            v_avg = max(0.12, 0.5 * (v_prof[k] + v_prof[k + 1]))
            t_knots[k + 1] = t_knots[k] + ds / v_avg
            vel_knots[k] = tangents[k] * v_prof[k]
            c_loc = self.grid.local_clearance_m(smoothed[k])
            corridor_hw[k] = float(np.clip(c_loc - 0.38 - unc_hw_tighten, 0.22, 0.60))

        vel_knots[-1] = np.zeros(3, dtype=float)
        corridor_hw[-1] = float(np.clip(self.grid.local_clearance_m(smoothed[-1]) - 0.38 - unc_hw_tighten, 0.22, 0.60))
        self._last_plan_speed_scale = self.uncertainty_speed_scale

        return PlannedTrajectory(
            t_created=t_now,
            target_is_goal=target_is_goal,
            subgoal_pos=subgoal_pos.copy(),
            waypoints=np.array(pts, dtype=float),
            s_knots=s_knots,
            t_knots=t_knots,
            pos_knots=smoothed,
            vel_knots=vel_knots,
            corridor_hw_knots=corridor_hw,
            total_duration=float(t_knots[-1]),
            total_length=total_len,
            replan_reason=reason,
        )

    def update_braking_backup(self, t_now: float, pos: np.ndarray, vel: np.ndarray) -> BrakingTrajectory:
        """Maintain an executable FASTER-style braking segment in observed free space."""
        v_norm = float(np.linalg.norm(vel))
        a_brake = self.cfg.conservative_braking_decel
        if v_norm < 0.03:
            self.current_braking = BrakingTrajectory(
                t_start=t_now,
                p_start=pos.copy(),
                v_start=np.zeros(3, dtype=float),
                p_stop=pos.copy(),
                t_stop_duration=0.0,
                decel_mps2=a_brake,
            )
            return self.current_braking

        t_stop = v_norm / a_brake
        dir_unit = vel / v_norm
        d_stop = (v_norm ** 2) / (2.0 * a_brake)
        p_stop = pos + d_stop * dir_unit

        # Verify braking segment lies in observed free space; if needed, increase deceleration within limits
        if not self.grid.has_line_of_sight_3d(pos, p_stop, margin_m=0.45):
            a_brake_fast = min(2.8, 1.6 * a_brake)
            t_stop = v_norm / a_brake_fast
            d_stop = (v_norm ** 2) / (2.0 * a_brake_fast)
            p_stop = pos + d_stop * dir_unit
            a_brake = a_brake_fast

        self.current_braking = BrakingTrajectory(
            t_start=t_now,
            p_start=pos.copy(),
            v_start=vel.copy(),
            p_stop=p_stop,
            t_stop_duration=t_stop,
            decel_mps2=a_brake,
        )
        return self.current_braking

    def plan_or_replan(
        self,
        t_now: float,
        est_pos: np.ndarray,
        est_vel: np.ndarray,
        force: bool = False,
    ) -> tuple[PlannedTrajectory, bool, str]:
        """Check whether current trajectory is still valid or needs replanning; if so,
        run 3D Lazy Theta* on observed free space and generate a new time-parameterized plan.
        """
        self.update_braking_backup(t_now, est_pos, est_vel)

        reason = ""
        if self.current_plan is None:
            reason = "initial_plan"
        elif force:
            reason = "forced_replan"
        else:
            dt_since_plan = t_now - self.current_plan.t_created
            # 1. Check if any upcoming point (>0.40m ahead) on the active plan is now invalidated by newly observed obstacles
            if dt_since_plan >= 0.18:
                rem_mask = self.current_plan.t_knots >= dt_since_plan
                rem_pts = self.current_plan.pos_knots[rem_mask]
                for pt in rem_pts:
                    if float(np.linalg.norm(pt - est_pos)) > 0.40 and not self.grid.is_point_safe(pt):
                        reason = "obstacle_discovered_on_route"
                        break

            # 2. Check if drone is approaching the end of an intermediate frontier subgoal
            if not reason and not self.current_plan.target_is_goal and dt_since_plan >= 0.40:
                dist_sub = float(np.linalg.norm(est_pos - self.current_plan.subgoal_pos))
                if dist_sub < 1.35 or dt_since_plan >= 0.90:
                    reason = "frontier_expansion"

            # 3. Periodic replanning check to exploit newly revealed shortcuts / blind corners
            if not reason and dt_since_plan >= 1.10:
                reason = "new_lidar_coverage"

        if not reason:
            assert self.current_plan is not None
            return self.current_plan, False, ""

        # Execute 3D Lazy Theta* planning from current estimated position
        g_start_arr = self.grid.world_to_grid(est_pos)
        start_idx = (
            int(np.clip(g_start_arr[0], 0, self.grid.nx - 1)),
            int(np.clip(g_start_arr[1], 0, self.grid.ny - 1)),
            int(np.clip(g_start_arr[2], 0, self.grid.nz - 1)),
        )
        target_idx, target_is_goal = self._select_reachable_target(start_idx, est_pos)
        subgoal_pos = self.goal_pos.copy() if target_is_goal else self.grid.grid_to_world(target_idx)

        waypoints = self._run_lazy_theta_star(start_idx, target_idx)
        waypoints[0] = est_pos.copy()
        if target_is_goal:
            waypoints[-1] = self.goal_pos.copy()

        # Check if new route differs materially from previous route (e.g. blind-corner discovery or altitude change)
        route_changed = True
        if self.current_plan is not None and reason == "new_lidar_coverage":
            old_sub = self.current_plan.subgoal_pos
            old_len = self.current_plan.total_length
            new_len = float(np.sum(np.linalg.norm(np.diff(np.array(waypoints), axis=0), axis=1))) if len(waypoints) > 1 else 0.0
            p_now_ref, _, _ = self.current_plan.sample(t_now)
            # Only replace an already-goal-reaching plan if the path changed significantly or tracking drifted
            if (
                self.current_plan.target_is_goal
                and target_is_goal
                and np.linalg.norm(old_sub - subgoal_pos) < 0.25
                and abs(new_len - (old_len - float(np.linalg.norm(est_pos - self.current_plan.waypoints[0])))) < 0.45
                and np.linalg.norm(est_pos - p_now_ref) < 0.35
            ):
                route_changed = False

        if not route_changed and self.current_plan is not None:
            return self.current_plan, False, ""

        new_plan = self._time_parameterize_waypoints(
            t_now=t_now,
            waypoints=waypoints,
            target_is_goal=target_is_goal,
            subgoal_pos=subgoal_pos,
            reason=reason,
        )
        self.current_plan = new_plan
        self.replan_events.append({
            "t": float(t_now),
            "reason": reason,
            "target_is_goal": bool(target_is_goal),
            "subgoal_pos": subgoal_pos.tolist(),
            "num_waypoints": len(waypoints),
            "path_length_m": float(new_plan.total_length),
            "waypoints": [w.tolist() for w in waypoints],
        })
        return new_plan, True, reason
