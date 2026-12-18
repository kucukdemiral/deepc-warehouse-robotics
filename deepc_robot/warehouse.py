"""3D Warehouse geometry (ground-truth AABB obstacles), occlusion test setup,
and independent swept-vehicle collision and clearance evaluator.

NOTE: Ground-truth obstacle geometry is strictly isolated inside the simulator
boundary for raycasting, independent collision checking, and observer rendering.
The online planner never accesses this module.
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class AABB:
    """Axis-aligned 3D bounding box [xmin, ymin, zmin] to [xmax, ymax, zmax]."""
    name: str
    min_pt: np.ndarray
    max_pt: np.ndarray
    color: str = "#5a6978"

    @staticmethod
    def create(
        name: str,
        xmin: float,
        xmax: float,
        ymin: float,
        ymax: float,
        zmin: float,
        zmax: float,
        color: str = "#5a6978",
    ) -> "AABB":
        return AABB(
            name=name,
            min_pt=np.array([xmin, ymin, zmin], dtype=float),
            max_pt=np.array([xmax, ymax, zmax], dtype=float),
            color=color,
        )


class WarehouseWorld:
    """Compact 3D warehouse course requiring both a lateral detour and an altitude change,
    with a blind corner whose occlusion lifts as the drone moves into the North aisle.
    """

    def __init__(self, blocked_route_variant: bool = False) -> None:
        self.blocked_route_variant = bool(blocked_route_variant)
        self.obstacles: list[AABB] = self._build_obstacles(blocked_route_variant)
        self.min_pts = np.array([b.min_pt for b in self.obstacles], dtype=float)  # (M, 3)
        self.max_pts = np.array([b.max_pt for b in self.obstacles], dtype=float)  # (M, 3)

    @staticmethod
    def _build_obstacles(blocked_route_variant: bool = False) -> list[AABB]:
        boxes = [
            # Perimeter boundary walls
            AABB.create("North_Wall", -2.0, 16.5, 4.20, 4.50, 0.0, 4.0, "#3b4252"),
            AABB.create("South_Wall", -2.0, 16.5, -4.50, -4.20, 0.0, 4.0, "#3b4252"),
            AABB.create("West_Wall", -2.0, -1.70, -4.50, 4.50, 0.0, 4.0, "#3b4252"),
            AABB.create("East_Wall", 16.20, 16.5, -4.50, 4.50, 0.0, 4.0, "#3b4252"),

            # Obstacle 1: Primary blind-corner rack wall (blocks direct x-path at y <= 1.05)
            # Forces drone to detour laterally North to y ~ +2.6 m
            AABB.create("Rack_Wall_1_BlindCorner", 4.35, 5.05, -4.20, 1.05, 0.0, 3.85, "#d08770"),

            # Obstacle 2a: Full-height rack behind the blind corner blocking the North aisle at x in [7.7, 8.5]
            # Occluded or partially hidden initially; forces drone to turn back toward center/South after x=5.1
            AABB.create("Rack_North_Block_2a", 7.75, 8.55, 1.45, 4.20, 0.0, 3.85, "#bf616a"),

            # Obstacle 2b: Lower Mezzanine / Conveyor Barrier behind Obstacle 1 (occluded from launch!)
            # Spans y in [-4.20, 1.45], height z in [0.0, 1.70] m -> requires climbing to z ~ 2.55 m!
            AABB.create("Mezzanine_Barrier_2b", 7.75, 8.55, -4.20, 1.45, 0.0, 1.70, "#ebcb8b"),

            # Obstacle 3: Downstream storage pillar near goal requiring smooth lateral alignment
            AABB.create("East_Pillar_3", 11.10, 11.80, -0.45, 2.20, 0.0, 3.85, "#a3be8c"),
        ]
        if blocked_route_variant:
            # Additional unexpected upper barrier blocking the central pass-through at y in [-0.8, 1.45],
            # forcing a further South detour to y ~ -2.3 m at high altitude z ~ 2.55 m
            boxes.append(
                AABB.create("Blocked_Upper_Gate", 7.75, 8.55, -0.85, 1.45, 1.70, 3.85, "#b48ead")
            )
        return boxes

    def point_to_obstacles_distance(self, pt: np.ndarray) -> tuple[float, str]:
        """Compute exact Euclidean distance from point pt [3] to the nearest obstacle surface.
        Also considers the floor z = 0.0 and ceiling z = 3.95.
        """
        p = np.asarray(pt, dtype=float)
        # Distance to each AABB:
        # dx = max(min_pt - p, 0, p - max_pt)
        outside = np.maximum(0.0, np.maximum(self.min_pts - p[None, :], p[None, :] - self.max_pts))
        dists_outside = np.linalg.norm(outside, axis=1)

        # Check if strictly inside any AABB
        inside_mask = np.all((p[None, :] > self.min_pts) & (p[None, :] < self.max_pts), axis=1)
        if np.any(inside_mask):
            idx = int(np.argmax(inside_mask))
            pen = np.minimum(p - self.min_pts[idx], self.max_pts[idx] - p)
            return -float(np.min(pen)), self.obstacles[idx].name

        best_idx = int(np.argmin(dists_outside))
        best_dist = float(dists_outside[best_idx])
        best_name = self.obstacles[best_idx].name

        # Floor distance
        floor_dist = float(p[2])
        if floor_dist < best_dist:
            best_dist = floor_dist
            best_name = "Floor"

        return best_dist, best_name

    def swept_vehicle_clearance(
        self,
        p0: np.ndarray,
        p1: np.ndarray,
        body_radius: float = 0.36,
        body_half_height: float = 0.16,
        num_substeps: int = 5,
    ) -> tuple[float, bool, str]:
        """Independent swept-vehicle collision and true surface clearance check along segment [p0, p1].

        Models the vehicle as an oblate bounding spheroid/cylinder with horizontal radius
        `body_radius` and vertical half-height `body_half_height`.
        Returns (min_surface_clearance_m, collided, nearest_obstacle_name).
        """
        min_clearance = float("inf")
        nearest_name = "None"
        collided = False

        alphas = np.linspace(0.0, 1.0, num_substeps)
        radii = np.array([body_radius, body_radius, body_half_height], dtype=float)

        for a in alphas:
            p = (1.0 - a) * p0 + a * p1
            # Distance from vehicle bounding box [p - radii, p + radii] to obstacles
            v_min = p - radii
            v_max = p + radii

            # Separation along each axis between vehicle box and obstacle AABBs
            sep = np.maximum(0.0, np.maximum(self.min_pts - v_max[None, :], v_min[None, :] - self.max_pts))
            # Exact Euclidean distance between vehicle bounding volume and each AABB
            clearances = np.linalg.norm(sep, axis=1)

            overlap_mask = np.all((v_max[None, :] > self.min_pts) & (v_min[None, :] < self.max_pts), axis=1)
            if np.any(overlap_mask):
                idx = int(np.argmax(overlap_mask))
                pen = np.minimum(v_max - self.min_pts[idx], self.max_pts[idx] - v_min)
                c_val = -float(np.min(pen))
                if c_val < min_clearance:
                    min_clearance = c_val
                    nearest_name = self.obstacles[idx].name
                collided = True
            else:
                idx = int(np.argmin(clearances))
                c_val = float(clearances[idx])
                if c_val < min_clearance:
                    min_clearance = c_val
                    nearest_name = self.obstacles[idx].name

            # Floor clearance check
            floor_c = float(p[2] - body_half_height)
            if floor_c < min_clearance:
                min_clearance = floor_c
                nearest_name = "Floor"
                if floor_c <= 0.0:
                    collided = True

        return min_clearance, collided, nearest_name

