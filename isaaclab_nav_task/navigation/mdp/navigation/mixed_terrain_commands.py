"""Mixed training: unchanged legacy routing plus physical ROUGH surface routing.

The two grids intentionally remain separate (2 m semantic cells versus 10 cm
surfaces). They share the existing command/reward interface, not cell indices.
"""
from contextlib import contextmanager

import numpy as np
import torch

from .goal_commands import RobotNavigationGoalCommand
from .rough_preview_commands import RoughPreviewGeodesicField, RoughPreviewNavigationGoalCommand


class IndexedRoughGeodesic:
    """Translate atlas tile ids to the compact collection of new terrain graphs."""

    def __init__(self, metadata, device, cache_limit=1024):
        ids = [i for i, item in enumerate(metadata) if item is not None]
        self.engine = RoughPreviewGeodesicField([metadata[i] for i in ids], device)
        self.engine.field_cache_limit = cache_limit
        self.lookup = torch.full((len(metadata),), -1, device=device, dtype=torch.long)
        self.lookup[torch.tensor(ids, device=device)] = torch.arange(len(ids), device=device)
        self.lookup_cpu = self.lookup.cpu().numpy()

    def __getattr__(self, name):
        return getattr(self.engine, name)

    def compute_field(self, terrain_ids, goal_ij):
        return self.engine.compute_field(self.lookup[terrain_ids], goal_ij)

    def is_on_stairs(self, terrain_ids, xy):
        return self.engine.is_on_stairs(self.lookup[terrain_ids], xy)

    def surface_height(self, terrain_ids, xy):
        return self.engine.surface_height(self.lookup[terrain_ids], xy)

    def trace_path(self, terrain_id, start_ij, goal_ij):
        return self.engine.trace_path(int(self.lookup_cpu[terrain_id]), start_ij, goal_ij)

    def simplify_path(self, terrain_id, cells):
        return self.engine.simplify_path(int(self.lookup_cpu[terrain_id]), cells)


class RoughTrainingSampler:
    """Random terrain tasks with the original per-environment 4->40 m curriculum.

    Landings/endpoints form a finite, safe goal bank so distance fields can be
    reused across resets. Geometry, side obstacles, widths and approach headings
    vary; this does not replay the fixed-order preview routes.
    """

    def __init__(self, geodesic, num_tiles, seed, task_weights):
        self.geodesic = geodesic
        self.engine = geodesic.engine
        self.device = self.engine.device
        self.rng = np.random.default_rng(seed)
        self.weights = np.asarray(task_weights, dtype=float)
        self.weights /= self.weights.sum()
        self.paired = torch.zeros(num_tiles, device=self.device, dtype=torch.bool)
        self.banks = {}
        self.active_routes = {}
        self.assigned_groups = {}
        self._batch_ids = []

    @staticmethod
    def group(name):
        if name.startswith("straight_stairs"):
            return 0
        if name.startswith(("single_step", "two_steps")):
            return 1
        if "pyramid_stairs" in name:
            return 2
        if name.startswith(("double_", "pyramid_slope", "inverted_pyramid_slope")):
            return 3
        return None

    def _bank(self, tid):
        if tid in self.banks:
            return self.banks[tid]
        metadata = self.engine.metadata[tid]
        routes = [[] for _ in range(4)]
        points = {}

        def snap(xy):
            ij = self.engine.snap_route_point(tid, xy)
            points[tuple(ij)] = ij
            return ij

        for item in metadata["routes"]:
            group = self.group(item["name"])
            if group is None:
                continue
            start, goal = snap(item["spawn_xy"]), snap(item["goal_xy"])
            routes[group].append((item["name"], start, goal))
            # Keep a short version of pyramid tasks within the initial 4 m
            # radius, including raster quantization at the 18 cm maximum rise.
            if group == 2:
                a, b = np.asarray(item["spawn_xy"]), np.asarray(item["goal_xy"])
                direction = (b - a) / np.linalg.norm(b - a)
                if self.engine._height_cpu[tid][tuple(start)] == 0:
                    start = snap(a + .25 * direction)
                else:
                    goal = snap(b - .25 * direction)
                routes[group].append((item["name"] + "_near", start, goal))
        # World-scale endpoints remain available as the goal radius grows.
        for x in (-18., -9., 0., 9., 18.):
            for y in (-18., 18.):
                try:
                    snap((x, y))
                except ValueError:
                    pass
        self.banks[tid] = routes, np.stack(list(points.values()))
        return self.banks[tid]

    def begin_batch(self, env_ids, radius):
        self._batch_ids = env_ids.cpu().tolist()
        self._radius = radius.cpu().numpy()

    def _coordinates(self, tids, cells):
        cells = np.asarray(cells)
        xy = torch.as_tensor(self.engine.cell_xy(cells), dtype=torch.float32, device=self.device)
        z = torch.as_tensor([self.engine._height_cpu[t][tuple(ij)] for t, ij in zip(tids, cells)], device=self.device)
        return xy[:, 0], xy[:, 1], z

    def sample(self, terrain_ids):
        tids = self.geodesic.lookup[terrain_ids].cpu().tolist()
        starts = []
        for env_id, tid, radius in zip(self._batch_ids, tids, self._radius):
            group = self.assigned_groups.get(env_id)
            if group is None:
                group = int(self.rng.choice(4, p=self.weights))
            routes, _ = self._bank(tid)
            options = routes[group]
            chosen = None
            for k in self.rng.permutation(len(options)):
                name, start, goal = options[k]
                distance = self.engine._field(tid, goal)[0][tuple(start)]
                if 0.5 < distance <= radius + 1e-4:
                    chosen = dict(name=name, spawn_ij=start, goal_ij=goal, group=group)
                    break
            if chosen is None:
                raise ValueError(f"No ROUGH group {group} route fits radius {radius} on tile {tid}.")
            self.active_routes[env_id] = chosen
            starts.append(chosen["spawn_ij"])
        return self._coordinates(tids, starts)

    def sample_near_geo(self, terrain_ids, geo_from_spawn, radius):
        tids = self.geodesic.lookup[terrain_ids].cpu().tolist()
        goals = []
        radii = radius.cpu().numpy()
        for k, (env_id, tid, r) in enumerate(zip(self._batch_ids, tids, radii)):
            selected = self.active_routes[env_id]
            # Local terrain tasks dominate; one quarter of eligible resets use
            # a longer route connecting modules. Never lower the 40 m ceiling.
            if r >= 8 and self.rng.random() < .25:
                _, points = self._bank(tid)
                indices = torch.as_tensor(points, device=self.device)
                distances = geo_from_spawn[k, indices[:, 0], indices[:, 1]].cpu().numpy()
                valid = np.flatnonzero((distances >= .5 * r) & (distances <= r))
                if len(valid):
                    selected["goal_ij"] = points[int(self.rng.choice(valid))]
                    selected["name"] = "between_modules"
            goals.append(selected["goal_ij"])
        cells = torch.as_tensor(np.asarray(goals), device=self.device)
        distance = geo_from_spawn[torch.arange(len(goals), device=self.device), cells[:, 0], cells[:, 1]]
        if not bool(((distance <= radius + 1e-4) & (distance < 1e8)).all()):
            raise ValueError("ROUGH training sampled a disconnected or out-of-radius goal.")
        return self._coordinates(tids, goals)


class MixedTerrainNavigationGoalCommand(RobotNavigationGoalCommand):
    """Choose the corresponding backend without changing legacy terrain semantics."""

    def _initialize_position_sampling(self):
        if self._sampling_initialized:
            return
        super()._initialize_position_sampling()
        metadata = self.env.scene.terrain.rough_preview_metadata
        if not metadata or not any(item is not None for item in metadata):
            raise ValueError("mixed_rough requires new terrain metadata in its atlas.")
        self._legacy_geodesic, self._legacy_sampler = self._geodesic, self._position_sampler
        self._legacy_field = self.geo_field
        self._rough_geodesic = IndexedRoughGeodesic(metadata, self.device, self.cfg.rough_field_cache_limit)
        self._rough_sampler = RoughTrainingSampler(
            self._rough_geodesic, len(metadata), self.env.cfg.seed, self.cfg.rough_task_weights
        )
        self._rough_field = torch.zeros(self.num_envs, 400, 400, device=self.device)
        self._resampling_rough = False
        terrain = self.env.scene.terrain
        # Columns are fixed; terrain curriculum changes rows only. This split
        # avoids searching/copying the large fine grid for legacy environments.
        tids = terrain.terrain_levels * self.num_terrain_cols + terrain.terrain_types
        self._rough_env_mask = self._rough_geodesic.lookup[tids] >= 0
        self._rough_env_ids = self._rough_env_mask.nonzero().flatten()
        self._legacy_env_ids = (~self._rough_env_mask).nonzero().flatten()
        boundaries = np.rint(np.r_[0, self._rough_sampler.weights.cumsum()] * len(self._rough_env_ids)).astype(int)
        groups = np.repeat(np.arange(4), np.diff(boundaries))
        self._rough_sampler.assigned_groups = dict(zip(self._rough_env_ids.cpu().tolist(), groups.tolist()))
        print(f"[Terrain mix] legacy={len(self._legacy_env_ids)}, rough={len(self._rough_env_ids)}, "
              f"rough task groups={np.diff(boundaries).tolist()}, old grids=20x20, "
              f"new grids=400x400; {len(metadata)} terrain tiles")

    @contextmanager
    def _backend(self, rough):
        previous = self._geodesic, self._position_sampler, self.geo_field, self._resampling_rough
        if rough:
            self._geodesic, self._position_sampler, self.geo_field = self._rough_geodesic, self._rough_sampler, self._rough_field
        else:
            self._geodesic, self._position_sampler, self.geo_field = self._legacy_geodesic, self._legacy_sampler, self._legacy_field
        self._resampling_rough = rough
        try:
            yield
        finally:
            self._geodesic, self._position_sampler, self.geo_field, self._resampling_rough = previous

    def _resample_command(self, env_ids):
        self._initialize_position_sampling()
        ids = torch.arange(self.num_envs, device=self.device)[env_ids] if isinstance(env_ids, slice) else torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        for rough in (False, True):
            selected = ids[self._rough_env_mask[ids] == rough]
            if selected.numel() == 0:
                continue
            with self._backend(rough):
                if rough:
                    # Swap among the three prebuilt new-layout variants on reset,
                    # while retaining the environment's old/new and task quota.
                    self.env.scene.terrain.terrain_types[selected] = torch.randint(
                        10, self.num_terrain_cols, (len(selected),), device=self.device
                    )
                    self._rough_sampler.begin_batch(selected, self.goal_radius[selected])
                super()._resample_command(selected)
                if rough:
                    # New narrow flights begin approximately aligned with their
                    # approach. Legacy yaw randomization remains untouched.
                    direction = self.path_waypoints_local[selected, 1] - self.path_waypoints_local[selected, 0]
                    heading = torch.atan2(direction[:, 1], direction[:, 0])
                    heading += (torch.rand(len(selected), device=self.device) * 2 - 1) * (np.pi / 12)
                    pose = self.robot.data.default_root_state[selected, :7].clone()
                    pose[:, :3] += self.env.scene.env_origins[selected]
                    pose[:, 3:7] = 0
                    pose[:, 3], pose[:, 6] = torch.cos(heading / 2), torch.sin(heading / 2)
                    self.robot.write_root_pose_to_sim(pose, env_ids=selected)
                    self.spawn_heading_world[selected] = heading

    def _build_waypoint_paths(self, *args):
        if self._resampling_rough:
            return RoughPreviewNavigationGoalCommand._build_waypoint_paths(self, *args)
        return super()._build_waypoint_paths(*args)

    def _update_distance_tracking(self):
        self.previous_distance_to_goal = self.distance_to_goal.clone()
        self.distance_to_goal = torch.norm(self.robot.data.root_pos_w - self.goal_position_world, dim=1)
        self.closest_distance_to_goal = torch.minimum(self.closest_distance_to_goal, self.distance_to_goal)
        if self._sampling_initialized:
            terrain = self.env.scene.terrain
            origins = terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]
            xy = self.robot.data.root_pos_w[:, :2] - origins[:, :2]
            tids = terrain.terrain_levels * self.num_terrain_cols + terrain.terrain_types
            self.previous_geo_distance_to_goal = self.geo_distance_to_goal.clone()
            previous_stairs = self.on_stairs.clone()
            for ids, graph, field in ((self._legacy_env_ids, self._legacy_geodesic, self._legacy_field),
                                      (self._rough_env_ids, self._rough_geodesic, self._rough_field)):
                if ids.numel():
                    self.geo_distance_to_goal[ids] = graph.sample_distance(field[ids], xy[ids])
                    self.on_stairs[ids] = graph.is_on_stairs(tids[ids], xy[ids])
            self._update_path_tracking(xy)
            self._update_stair_traversal(previous_stairs)
        self.total_distance_traveled += torch.norm(self.robot.data.root_pos_w - self.previous_position, dim=1)
        self.previous_position = self.robot.data.root_pos_w.clone()

    def _stair_thresholds(self):
        return (torch.where(self._rough_env_mask, .2, self.cfg.stairs_min_dwell_time),
                torch.where(self._rough_env_mask, .1, self.cfg.stairs_min_z_change))

    def reset(self, env_ids=None):
        if env_ids is None or isinstance(env_ids, slice):
            ids = torch.arange(self.num_envs, device=self.device)[slice(None) if env_ids is None else env_ids]
        else:
            ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        results = {}
        if self._sampling_initialized:
            for name, mask in (("legacy", ~self._rough_env_mask), ("rough", self._rough_env_mask)):
                selected = ids[mask[ids]]
                if selected.numel():
                    results[f"{name}/arrival_rate"] = float((self.time_at_goal[selected] > 0).float().mean())
                    results[f"{name}/goal_radius"] = float(self.goal_radius[selected].mean())
                    results[f"{name}/cross_track"] = float(self.path_cross_track_error[selected].mean())
            for group, name in enumerate(("straight_stairs", "short_steps", "pyramid_stairs", "platforms_slopes")):
                selected = [i for i in ids.cpu().tolist() if self._rough_sampler.assigned_groups.get(i) == group]
                if selected:
                    results[f"rough_{name}/arrival_rate"] = float((self.time_at_goal[selected] > 0).float().mean())
        results.update(super().reset(env_ids))
        return results

    def path_surface_heights(self, xy):
        terrain = self.env.scene.terrain
        tids = terrain.terrain_levels * self.num_terrain_cols + terrain.terrain_types
        result = torch.zeros(xy.shape[:-1], device=self.device)
        old, new = self._legacy_env_ids, self._rough_env_ids
        if old.numel():
            ij = self._legacy_geodesic.local_xy_to_cell(xy[old].reshape(-1, 2)).round().long().clamp(0, 19)
            result[old] = self._legacy_sampler.cell_z[tids[old, None].expand(-1, xy.shape[1]).reshape(-1), ij[:, 0], ij[:, 1]].reshape(len(old), -1)
        if new.numel():
            result[new] = self._rough_geodesic.surface_height(tids[new, None].expand(xy[new].shape[:-1]), xy[new])
        return result

    def _visualize_path(self):
        if not self._sampling_initialized:
            return
        terrain = self.env.scene.terrain
        origins = terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]
        xy = self.path_waypoints_local
        points = torch.cat((xy + origins[:, None, :2], (self.path_surface_heights(xy) + .15 + origins[:, None, 2]).unsqueeze(-1)), dim=-1)
        self.path_marker.visualize(points.reshape(-1, 3))
        carrot_xy = self._interpolate_path_points((self.path_progress + self.cfg.path_obs_spacing).unsqueeze(1))
        carrot = torch.cat((carrot_xy[:, 0] + origins[:, :2], (self.path_surface_heights(carrot_xy)[:, 0] + .25 + origins[:, 2]).unsqueeze(-1)), dim=-1)
        self.carrot_marker.visualize(carrot)
