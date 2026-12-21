"""Geometry-aware commands for the opt-in ROUGH terrain *play preview*.

This module deliberately does not change the training cell-map planner.  The
preview uses a fine surface grid published by its mesher, and computes sparse
CPU shortest paths only when an episode resets.  Policy observations retain the
normal navigation command interface; the route oracle is not fed to the actor.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from isaaclab.utils.math import subtract_frame_transforms, transform_points

from .goal_commands import CellMapSampler, GeodesicField, RobotNavigationGoalCommand


class RoughPreviewGeodesicField(GeodesicField):
    """Four-neighbour graph built from actual surface heights and free space.

    Grid rows run from +Y to -Y.  ``walkable`` means the physical surface is
    available, before applying body clearance.  ``transition_axis`` optionally
    marks straight flights: 1 permits height changes along X, 2 along Y, and
    0 is unrestricted (pyramid stairs, ramps, ordinary ground).
    """

    def __init__(self, metadata: list[dict], device, clearance: float = 0.25, *, max_step_height: float = 0.185):
        if not metadata:
            raise ValueError("ROUGH preview terrain supplied no navigation metadata.")
        self.device = device
        self.metadata = metadata
        self.num_terrains = len(metadata)
        first = metadata[0]
        self.cell_size = float(first["cell_size"])
        self.border = float(first["border"])
        self.full_size = float(first["full_size"])
        self.grid_h, self.grid_w = np.asarray(first["heights"]).shape
        self.clearance = float(clearance)
        self.max_step_height = float(max_step_height)
        if not np.isfinite(self.max_step_height) or self.max_step_height <= 0:
            raise ValueError("max_step_height must be positive and finite.")
        self._graphs = []
        self._safe = []
        self._height_cpu = []
        self._edges = []
        self._field_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
        self.field_cache_limit = 64
        stairs = []
        for item in metadata:
            if (float(item["cell_size"]), float(item["border"]), float(item["full_size"])) != (
                self.cell_size, self.border, self.full_size
            ):
                raise ValueError("All preview tiles must have the same grid geometry.")
            z = np.asarray(item["heights"], dtype=np.float32)
            walkable = np.asarray(item["walkable"], dtype=bool)
            stair = np.asarray(item["stairs_mask"], dtype=bool)
            axis = np.asarray(item.get("transition_axis", np.zeros_like(z)), dtype=np.uint8)
            if any(a.shape != (self.grid_h, self.grid_w) for a in (z, walkable, stair, axis)):
                raise ValueError("Preview height, walkable, stairs and axis grids must match.")
            if not np.isfinite(z[walkable]).all():
                raise ValueError("Walkable preview surfaces have non-finite heights.")
            safe, graph, edges = self._build_graph(
                z, walkable, axis, item.get("obstacle_rects", ()), item.get("obstacle_clearance_mask"),
            )
            self._safe.append(safe)
            self._graphs.append(graph)
            self._edges.append(edges)
            self._height_cpu.append(z)
            stairs.append(stair & walkable)
        self.heights = torch.as_tensor(np.stack(self._height_cpu), device=device)
        self.stairs_mask = torch.as_tensor(np.stack(stairs), device=device)
        self.pillar_safe_xy_cpu = [None] * self.num_terrains
        self.pillar_passable_cpu = [None] * self.num_terrains

    def _build_graph(self, z, walkable, axis, obstacle_rects, obstacle_clearance_mask=None):
        # Distance to true obstacles/borders.  Subtract half a cell because the
        # occupancy distance is between cell centres, not the physical boundary.
        occupied_distance = distance_transform_edt(np.pad(walkable, 1))[1:-1, 1:-1]
        safe = walkable & (occupied_distance * self.cell_size - 0.5 * self.cell_size >= self.clearance - 1e-6)
        # Thin railings can fall entirely between raster centres.  Their exact
        # projected rectangles remain authoritative even when the raw mask has
        # no occupied sample.  This is another constraint, not a second erosion.
        ii, jj = np.indices(z.shape)
        centres = self.cell_xy(np.stack((ii, jj), axis=-1))
        for x0, x1, y0, y1 in obstacle_rects:
            dx = np.maximum(np.maximum(x0 - centres[..., 0], centres[..., 0] - x1), 0.0)
            dy = np.maximum(np.maximum(y0 - centres[..., 1], centres[..., 1] - y1), 0.0)
            safe &= dx * dx + dy * dy >= (self.clearance + 0.5 * self.cell_size) ** 2 - 1e-9
        if obstacle_clearance_mask is not None:
            constraint = np.asarray(obstacle_clearance_mask)
            if constraint.shape != walkable.shape or constraint.dtype != bool:
                raise ValueError("Obstacle clearance mask must be a bool array matching the surface grid.")
            # This mask already applies continuous obstacle geometry and body
            # clearance. Intersect once; do not erode the padded geometry again.
            safe &= constraint
        edges = []
        cliff = np.zeros_like(walkable)
        for direction in (0, 1):  # 0: neighbours in X; 1: neighbours in Y
            a = (slice(None), slice(None, -1)) if direction == 0 else (slice(None, -1), slice(None))
            b = (slice(None), slice(1, None)) if direction == 0 else (slice(1, None), slice(None))
            dz = np.abs(z[a] - z[b])
            # A 15 cm first riser still must not become a side entrance through
            # the open side of a straight staircase.
            wrong_axis = ((axis[a] == 2) | (axis[b] == 2)) if direction == 0 else ((axis[a] == 1) | (axis[b] == 1))
            legal_height = (dz <= self.max_step_height + 1e-6) & ~(wrong_axis & (dz > 0.035))
            exposed_edge = walkable[a] & walkable[b] & ~legal_height
            cliff[a] |= exposed_edge
            cliff[b] |= exposed_edge
            edges.append((a, b, legal_height, dz))
        if cliff.any():
            # Cliff seed cells straddle the real edge; this conservative margin
            # still leaves a usable centre strip in the narrowest 0.8 m flight.
            distance = distance_transform_edt(~cliff) * self.cell_size
            safe &= distance >= self.clearance - 0.5 * self.cell_size - 1e-6
        ids = np.arange(z.size, dtype=np.int32).reshape(z.shape)
        sources, targets, weights = [], [], []
        accepted = []
        for a, b, legal_height, dz in edges:
            valid = safe[a] & safe[b] & legal_height
            u, v = ids[a][valid], ids[b][valid]
            w = np.sqrt(self.cell_size ** 2 + dz[valid] ** 2)
            sources.extend((u, v))
            targets.extend((v, u))
            weights.extend((w, w))
            accepted.append(valid)
        graph = csr_matrix((np.concatenate(weights), (np.concatenate(sources), np.concatenate(targets))), shape=(z.size, z.size))
        return safe, graph, accepted

    def local_xy_to_cell(self, local_xy: torch.Tensor) -> torch.Tensor:
        x, y = local_xy[:, 0], local_xy[:, 1]
        j = (x + self.full_size / 2 - self.border) / self.cell_size - 0.5
        i = self.grid_h - 1 - ((y + self.full_size / 2 - self.border) / self.cell_size - 0.5)
        return torch.stack((i, j), dim=-1)

    def cell_xy(self, ij) -> np.ndarray:
        ij = np.asarray(ij)
        x = self.border + (ij[..., 1] + 0.5) * self.cell_size - self.full_size / 2
        y = self.border + (self.grid_h - ij[..., 0] - 0.5) * self.cell_size - self.full_size / 2
        return np.stack((x, y), axis=-1)

    def point_cell(self, xy) -> np.ndarray:
        x, y = xy
        j = int(np.floor((x + self.full_size / 2 - self.border) / self.cell_size))
        i = self.grid_h - 1 - int(np.floor((y + self.full_size / 2 - self.border) / self.cell_size))
        return np.array([np.clip(i, 0, self.grid_h - 1), np.clip(j, 0, self.grid_w - 1)], dtype=np.int64)

    def snap_route_point(self, terrain_id: int, xy, *, safe_mask=None) -> np.ndarray:
        """Snap a documented endpoint locally, without moving to another floor."""
        requested = np.asarray(xy, dtype=float)
        ij = self.point_cell(requested)
        z = self._height_cpu[terrain_id]
        height = z[tuple(ij)]
        if safe_mask is None:
            safe_mask = self._safe[terrain_id]
        elif safe_mask[tuple(ij)] and np.linalg.norm(self.cell_xy(ij) - requested) <= self.cell_size / np.sqrt(2):
            return ij
        candidates = np.argwhere(safe_mask & (np.abs(z - height) <= 0.04))
        if len(candidates) == 0:
            raise ValueError(f"Preview route endpoint {xy} has no safe surface at height {height}.")
        d2 = ((self.cell_xy(candidates) - requested) ** 2).sum(axis=1)
        best = int(d2.argmin())
        if d2[best] > 0.6 ** 2:
            raise ValueError(f"Preview route endpoint {xy} is more than 0.6 m from a safe same-height surface.")
        return candidates[best]

    def _field(self, terrain_id: int, goal_ij):
        goal_node = int(goal_ij[0]) * self.grid_w + int(goal_ij[1])
        key = (int(terrain_id), goal_node)
        if key not in self._field_cache:
            if not self._safe[terrain_id][tuple(goal_ij)]:
                raise ValueError("Preview path endpoint lies outside the safe surface grid.")
            distance, predecessor = dijkstra(self._graphs[terrain_id], directed=False, indices=goal_node, return_predecessors=True)
            distance = np.where(np.isfinite(distance), distance, 1.0e9).astype(np.float32)
            if len(self._field_cache) >= self.field_cache_limit:
                self._field_cache.pop(next(iter(self._field_cache)))
            self._field_cache[key] = (distance.reshape(self.grid_h, self.grid_w), predecessor)
        return self._field_cache[key]

    def compute_field(self, terrain_ids: torch.Tensor, goal_ij: torch.Tensor) -> torch.Tensor:
        fields = [self._field(int(t), ij)[0] for t, ij in zip(terrain_ids.cpu().tolist(), goal_ij.cpu().numpy())]
        return torch.as_tensor(np.stack(fields), device=self.device)

    def trace_path(self, terrain_id: int, start_ij, goal_ij) -> np.ndarray:
        distance, predecessor = self._field(terrain_id, goal_ij)
        start = int(start_ij[0]) * self.grid_w + int(start_ij[1])
        goal = int(goal_ij[0]) * self.grid_w + int(goal_ij[1])
        if distance.reshape(-1)[start] >= 1.0e8:
            raise ValueError(f"ROUGH preview route is disconnected: start={start_ij}, goal={goal_ij}.")
        nodes = [start]
        while nodes[-1] != goal:
            nxt = int(predecessor[nodes[-1]])
            if nxt < 0 or len(nodes) > self.grid_h * self.grid_w:
                raise RuntimeError("Malformed predecessor chain in preview shortest path.")
            nodes.append(nxt)
        nodes = np.asarray(nodes)
        return np.stack((nodes // self.grid_w, nodes % self.grid_w), axis=-1)

    def segment_clear(self, terrain_id: int, a, b) -> bool:
        """Check a proposed path segment against the same safe cells and edges.

        Conservative supercover: at diagonal crossings require both possible
        cardinal transitions, so a line cannot clip a wall or a stair side.
        """
        a, b = np.asarray(a), np.asarray(b)
        length = float(np.linalg.norm(b - a))
        t = np.linspace(0.0, 1.0, max(2, int(np.ceil(length / (self.cell_size * 0.2))) + 1))
        points = a[None] + t[:, None] * (b - a)[None]
        j = np.floor((points[:, 0] + self.full_size / 2 - self.border) / self.cell_size).astype(int)
        i = self.grid_h - 1 - np.floor((points[:, 1] + self.full_size / 2 - self.border) / self.cell_size).astype(int)
        if np.any((i < 0) | (i >= self.grid_h) | (j < 0) | (j >= self.grid_w)):
            return False
        if not self._safe[terrain_id][i, j].all():
            return False
        horizontal, vertical = self._edges[terrain_id]
        for k in range(1, len(i)):
            ai, aj, bi, bj = i[k - 1], j[k - 1], i[k], j[k]
            if abs(ai - bi) > 1 or abs(aj - bj) > 1:
                return False
            if aj != bj and not (horizontal[ai, min(aj, bj)] and horizontal[bi, min(aj, bj)]):
                return False
            if ai != bi and not (vertical[min(ai, bi), aj] and vertical[min(ai, bi), bj]):
                return False
        return True

    def simplify_path(self, terrain_id: int, cells: np.ndarray) -> np.ndarray:
        xy = self.cell_xy(cells)
        output = [xy[0]]
        current = 0
        while current < len(xy) - 1:
            candidate = len(xy) - 1
            while candidate > current + 1 and not self.segment_clear(terrain_id, xy[current], xy[candidate]):
                candidate -= 1
            output.append(xy[candidate])
            current = candidate
        return np.asarray(output)

    def surface_height(self, terrain_ids: torch.Tensor, xy: torch.Tensor) -> torch.Tensor:
        shape = xy.shape[:-1]
        ij = self.local_xy_to_cell(xy.reshape(-1, 2)).round().long()
        ij[:, 0].clamp_(0, self.grid_h - 1)
        ij[:, 1].clamp_(0, self.grid_w - 1)
        tids = terrain_ids.reshape(-1)
        return self.heights[tids, ij[:, 0], ij[:, 1]].reshape(shape)


class RoughPreviewCellMapSampler(CellMapSampler):
    """Cycle explicit demonstration routes; do not change training curricula."""

    def __init__(self, geodesic: RoughPreviewGeodesicField, num_envs: int, route_name: str = "all"):
        self.geodesic = geodesic
        self.device = geodesic.device
        self.cell_size, self.border, self.full_size = geodesic.cell_size, geodesic.border, geodesic.full_size
        self.grid_h, self.grid_w = geodesic.grid_h, geodesic.grid_w
        self.cell_z = geodesic.heights
        self.paired = torch.zeros(geodesic.num_terrains, device=self.device, dtype=torch.bool)
        self.routes = []
        self._counter = np.arange(num_envs, dtype=np.int64)
        self._batch_ids = []
        self.active_routes: dict[int, dict] = {}
        for terrain_id, item in enumerate(geodesic.metadata):
            routes = []
            for route in item["routes"]:
                if route_name != "all" and route["name"] != route_name:
                    continue
                route = dict(route)
                route["spawn_ij"] = geodesic.snap_route_point(terrain_id, route["spawn_xy"])
                route["goal_ij"] = geodesic.snap_route_point(terrain_id, route["goal_xy"])
                routes.append(route)
            if not routes:
                available = ", ".join(r["name"] for r in item["routes"])
                raise ValueError(f"Unknown/empty preview route {route_name!r}; choose all or one of: {available}")
            self.routes.append(routes)

    def begin_batch(self, env_ids: torch.Tensor):
        self._batch_ids = env_ids.cpu().tolist()

    def sample(self, terrain_ids):
        ij = []
        for env_id, terrain_id in zip(self._batch_ids, terrain_ids.cpu().tolist()):
            routes = self.routes[terrain_id]
            route = routes[int(self._counter[env_id]) % len(routes)]
            self._counter[env_id] += 1
            self.active_routes[env_id] = route
            ij.append(route["spawn_ij"])
        return self._coordinates(terrain_ids, ij)

    def _coordinates(self, terrain_ids, ij):
        cells = torch.as_tensor(np.asarray(ij), device=self.device, dtype=torch.long)
        xy = torch.as_tensor(self.geodesic.cell_xy(np.asarray(ij)), device=self.device, dtype=torch.float32)
        z = self.cell_z[terrain_ids, cells[:, 0], cells[:, 1]]
        return xy[:, 0], xy[:, 1], z

    def sample_near_geo(self, terrain_ids, geo_from_spawn, radius):
        # Demonstration endpoints are explicit and must fit the requested play
        # radius.  Never silently alter the normal 4->40 m training curriculum.
        ij = np.asarray([self.active_routes[e]["goal_ij"] for e in self._batch_ids])
        cells = torch.as_tensor(ij, device=self.device, dtype=torch.long)
        distance = geo_from_spawn[torch.arange(len(ij), device=self.device), cells[:, 0], cells[:, 1]]
        if bool((distance >= 1.0e8).any()):
            bad = [self.active_routes[self._batch_ids[k]]["name"] for k in (distance >= 1.0e8).nonzero().flatten().tolist()]
            raise ValueError(f"Preview routes have no clearance-respecting path: {bad}")
        if bool((distance > radius + 1e-4).any()):
            bad = [(self.active_routes[self._batch_ids[k]]["name"], round(float(distance[k]), 2)) for k in (distance > radius + 1e-4).nonzero().flatten().tolist()]
            raise ValueError(f"Preview routes exceed --goal_radius: {bad}; use --goal_radius 40 to view the complete preview.")
        return self._coordinates(terrain_ids, ij)


class RoughPreviewNavigationGoalCommand(RobotNavigationGoalCommand):
    """Normal NAV observations with an explicit, geometry-checked preview route."""

    @torch.inference_mode()
    def set_goal_world_xy(self, env_id: int, world_xy: Sequence[float]) -> tuple[float, float, float]:
        """Retarget from the current robot position without resetting its physical state.

        Both endpoints must be near safe surfaces of their requested height, and
        connected in the preview graph. Invalid requests leave the previous goal
        and its tracking state intact. The returned position includes the normal
        0.5 m goal-marker height above the actual terrain surface.
        """
        if not 0 <= env_id < self.num_envs:
            raise ValueError(f"Environment index {env_id} is out of range.")
        requested = np.asarray(world_xy, dtype=float)
        if requested.shape != (2,) or not np.isfinite(requested).all():
            raise ValueError("A manual goal must contain two finite world coordinates.")
        self._initialize_position_sampling()
        terrain = self.env.scene.terrain
        level, kind = terrain.terrain_levels[env_id], terrain.terrain_types[env_id]
        terrain_id = int(level * self.num_terrain_cols + kind)
        origin = terrain.terrain_origins[level, kind]
        current_position = self.robot.data.root_pos_w[env_id].clone()
        current_local = current_position[:2] - origin[:2]
        goal_local = requested - origin[:2].detach().cpu().numpy()
        start_local = current_local.detach().cpu().numpy()
        half_extent = self._geodesic.full_size / 2 - self._geodesic.border
        for name, xy in (("Robot", start_local), ("Goal", goal_local)):
            if not np.isfinite(xy).all() or np.any(xy < -half_extent) or np.any(xy >= half_extent):
                raise ValueError(f"{name} lies outside the preview navigation surface.")

        # Prepare every operation that can reject a target before committing it.
        # Snapping never writes a robot pose or changes its physical elevation.
        start_ij = self._geodesic.snap_route_point(terrain_id, start_local)
        goal_ij = self._geodesic.snap_route_point(terrain_id, goal_local)
        waypoints = self._plan_waypoint_path(terrain_id, start_ij, goal_ij)
        ids = torch.tensor([env_id], dtype=torch.long, device=self.device)
        terrain_ids = torch.tensor([terrain_id], dtype=torch.long, device=self.device)
        goal_cells = torch.as_tensor(goal_ij, dtype=torch.long, device=self.device).unsqueeze(0)
        field = self._geodesic.compute_field(terrain_ids, goal_cells)
        goal_xy = torch.as_tensor(self._geodesic.cell_xy(goal_ij), device=self.device, dtype=torch.float32)
        goal_z = self._geodesic.heights[terrain_id, int(goal_ij[0]), int(goal_ij[1])]
        goal = torch.cat((goal_xy + origin[:2], (goal_z + origin[2] + 0.5).reshape(1)))
        distance = torch.norm(current_position - goal)
        geo_distance = self._geodesic.sample_distance(field, current_local.unsqueeze(0))

        self.goal_position_world[env_id] = goal
        self.geo_field[env_id] = field[0]
        self.path_waypoints_local[env_id] = waypoints
        self._recompute_path_arclength(ids)
        self._update_path_tracking(current_local.unsqueeze(0), ids, seed=True)
        self.steps_at_goal[env_id] = 0.0
        self.time_at_goal[env_id] = 0.0
        self.initial_distance_to_goal[env_id] = distance
        self.distance_to_goal[env_id] = distance
        self.previous_distance_to_goal[env_id] = distance
        self.closest_distance_to_goal[env_id] = distance
        self.geo_distance_to_goal[env_id] = geo_distance[0]
        self.previous_geo_distance_to_goal[env_id] = geo_distance[0]
        self.previous_position[env_id] = current_position
        self.total_distance_traveled[env_id] = 0.0
        self._cruise_vel_sum[env_id] = 0.0
        self._approach_steps[env_id] = 0.0
        self.metrics["geo_distance"][env_id] = geo_distance[0]
        self.metrics["geo_path_ratio"][env_id] = geo_distance[0] / distance.clamp_min(1e-6)

        # Refresh the command without advancing dwell, travel or stair counters.
        inverse_pos, inverse_rot = subtract_frame_transforms(
            current_position.unsqueeze(0), self.robot.data.root_quat_w[env_id].unsqueeze(0)
        )
        body_goal = transform_points(goal.reshape(1, 1, 3), inverse_pos, inverse_rot).reshape(3)
        body_distance = torch.norm(body_goal, keepdim=True)
        self.goal_command_body_unscaled[env_id] = body_goal
        self.goal_command_body[env_id, :3] = body_goal / body_distance.clamp_min(1e-6)
        self.goal_command_body[env_id, 3:] = torch.log1p(body_distance)
        return tuple(float(value) for value in goal.cpu().tolist())

    def _initialize_position_sampling(self):
        if self._sampling_initialized:
            return
        metadata = getattr(self.env.scene.terrain, "rough_preview_metadata", None)
        if not metadata:
            raise ValueError("Select the ROUGH preview terrain before using its command generator.")
        self._geodesic = RoughPreviewGeodesicField(metadata, self.device)
        self._position_sampler = RoughPreviewCellMapSampler(
            self._geodesic, self.num_envs, getattr(self.cfg, "rough_preview_route", "all")
        )
        self.geo_field = torch.zeros(self.num_envs, self._geodesic.grid_h, self._geodesic.grid_w, device=self.device)
        self._sampling_initialized = True

    def _resample_command(self, env_ids: Sequence[int]):
        self._initialize_position_sampling()
        if isinstance(env_ids, slice):
            ids = torch.arange(self.num_envs, device=self.device)[env_ids]
        else:
            ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        if ids.numel() == 0:
            return
        self._position_sampler.begin_batch(ids)
        super()._resample_command(ids)
        # Preview starts face the first legal path segment, so camera comparisons
        # are reproducible rather than dominated by a random initial yaw.
        direction = self.path_waypoints_local[ids, 1] - self.path_waypoints_local[ids, 0]
        heading = torch.atan2(direction[:, 1], direction[:, 0])
        pose = self.robot.data.root_pos_w[ids].new_zeros((len(ids), 7))
        pose[:, :3] = self.robot.data.default_root_state[ids, :3] + self.env.scene.env_origins[ids]
        pose[:, 3] = torch.cos(heading * 0.5)
        pose[:, 6] = torch.sin(heading * 0.5)
        self.robot.write_root_pose_to_sim(pose, env_ids=ids)
        self.spawn_heading_world[ids] = heading
        for env_id in ids.cpu().tolist():
            route = self._position_sampler.active_routes[env_id]
            print(f"[ROUGH preview] env={env_id} route={route['name']} path={self.path_length[env_id].item():.2f} m")

    def _build_waypoint_paths(self, env_ids, terrain_indices, start_local_xy, goal_local_xy, start_ij, goal_ij):
        for k, env_id in enumerate(env_ids.cpu().tolist()):
            terrain_id = int(terrain_indices[k])
            self.path_waypoints_local[env_id] = self._plan_waypoint_path(
                terrain_id, start_ij[k].cpu().numpy(), goal_ij[k].cpu().numpy()
            )
        self._recompute_path_arclength(env_ids)

    def _plan_waypoint_path(self, terrain_id: int, start_ij, goal_ij) -> torch.Tensor:
        """Prepare the complete path before replacing an existing manual goal."""
        n_wp = self.cfg.path_waypoint_count
        planner = getattr(self._geodesic, "guided_planner", None)
        if planner is None:
            cells = self._geodesic.trace_path(terrain_id, start_ij, goal_ij)
            corners = self._geodesic.simplify_path(terrain_id, cells)
        else:
            corners = planner.plan(start_ij, goal_ij)
        # Keep every validated corner. Uniform resampling across a corner can
        # otherwise silently connect points through a stair rail/wall.
        segments = np.diff(corners, axis=0)
        lengths = np.linalg.norm(segments, axis=1)
        counts = np.maximum(1, np.ceil(lengths / self.cfg.path_waypoint_spacing).astype(int))
        if int(counts.sum()) + 1 > n_wp:
            counts[:] = 1
        if int(counts.sum()) + 1 > n_wp:
            raise ValueError("Preview route has more legal corners than the waypoint buffer can retain.")
        points = [corners[0]]
        for a, delta, count in zip(corners[:-1], segments, counts):
            points.extend(a + delta * (index / count) for index in range(1, count + 1))
        points.extend([corners[-1]] * (n_wp - len(points)))
        return torch.as_tensor(np.asarray(points), device=self.device, dtype=torch.float32)

    def _visualize_path(self):
        if not self._sampling_initialized:
            return
        terrain = self.env.scene.terrain
        tids = terrain.terrain_levels * self.num_terrain_cols + terrain.terrain_types
        origins = terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]
        xy = self.path_waypoints_local
        pts = torch.zeros(self.num_envs, self.cfg.path_waypoint_count, 3, device=self.device)
        pts[..., :2] = xy + origins[:, None, :2]
        pts[..., 2] = self._geodesic.surface_height(tids[:, None].expand(xy.shape[:-1]), xy) + 0.15
        self.path_marker.visualize(pts.reshape(-1, 3))
        carrot_xy = self._interpolate_path_points((self.path_progress + self.cfg.path_obs_spacing).unsqueeze(1)).squeeze(1)
        carrot = torch.zeros(self.num_envs, 3, device=self.device)
        carrot[:, :2] = carrot_xy + origins[:, :2]
        carrot[:, 2] = self._geodesic.surface_height(tids, carrot_xy) + 0.25
        self.carrot_marker.visualize(carrot)
