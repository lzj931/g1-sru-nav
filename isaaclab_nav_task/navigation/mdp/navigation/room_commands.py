"""Random, surface-checked navigation tasks for identical USD laboratory rooms.

Each physical terrain tile retains its own origin. Identical local navigation
geometry shares a CPU distance-field cache. Guided training adds one shared
clearance-weighted planner for the reference path.
"""

from __future__ import annotations

import copy

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt, maximum_filter, minimum_filter
from scipy.sparse.csgraph import connected_components

from .goal_commands import RobotNavigationGoalCommand
from .rough_preview_commands import RoughPreviewGeodesicField, RoughPreviewNavigationGoalCommand


class SharedRoomGeodesic:
    """Map identical physical room tile IDs onto one local surface graph."""

    def __init__(self, metadata, device, *, avoidance_only=False):
        if not metadata or any(item is None for item in metadata):
            raise ValueError("Room training requires navigation metadata for every terrain tile.")
        if avoidance_only:
            # New profile only: build its field on the actual flat floor. The
            # source metadata/mesh remain immutable, and the old room graph is
            # unchanged. Graph clearance adds the usual body reserve once.
            derived = []
            for item in metadata:
                floor = (np.asarray(item["walkable"]) & ~np.asarray(item["stairs_mask"])
                         & (np.asarray(item["heights"]) < .10))
                floor = floor.copy()
                floor.setflags(write=False)
                derived.append(dict(item, walkable=floor, avoidance_floor_mask=floor))
            metadata = derived
        first = metadata[0]
        for item in metadata[1:]:
            for key in ("cell_size", "border", "full_size"):
                if item[key] != first[key]:
                    raise ValueError("Shared room tiles must use identical local grid geometry.")
            for key in ("heights", "walkable", "stairs_mask", "transition_axis") + (("obstacle_clearance_mask",) if "obstacle_clearance_mask" in first else ()):
                if not np.array_equal(item[key], first[key]):
                    raise ValueError(f"Shared room tiles differ in {key}; separate graphs are required.")
        self.engine = RoughPreviewGeodesicField([first], device, max_step_height=0.205)
        self.engine.field_cache_limit = 128
        self.guided_planner = None
        self.metadata = metadata
        self.num_terrains = len(metadata)
        # Broadcast views also support the inherited manual-goal helper without
        # allocating a second copy of the surface map for each physical room.
        self.heights = self.engine.heights.expand(self.num_terrains, -1, -1)
        self.stairs_mask = self.engine.stairs_mask.expand(self.num_terrains, -1, -1)
        self.pillar_safe_xy_cpu = [None] * self.num_terrains
        self.pillar_passable_cpu = [None] * self.num_terrains

    def __getattr__(self, name):
        return getattr(self.engine, name)

    @staticmethod
    def _local_ids(terrain_ids):
        return torch.zeros_like(terrain_ids)

    def compute_field(self, terrain_ids, goal_ij):
        return self.engine.compute_field(self._local_ids(terrain_ids), goal_ij)

    def is_on_stairs(self, terrain_ids, xy):
        return self.engine.is_on_stairs(self._local_ids(terrain_ids), xy)

    def surface_height(self, terrain_ids, xy):
        return self.engine.surface_height(self._local_ids(terrain_ids), xy)

    def snap_route_point(self, terrain_id, xy):
        if self.guided_planner is not None:
            return self.engine.snap_route_point(0, xy, safe_mask=self.guided_planner.endpoint_mask)
        return self.engine.snap_route_point(0, xy)

    def trace_path(self, terrain_id, start_ij, goal_ij):
        return self.engine.trace_path(0, start_ij, goal_ij)

    def simplify_path(self, terrain_id, cells):
        return self.engine.simplify_path(0, cells)

    def segment_clear(self, terrain_id, a, b):
        return self.engine.segment_clear(0, a, b)


def _direction_sign(value):
    if value in (1, "+1", "up", "ascending", "forward"):
        return 1
    if value in (-1, "-1", "down", "descending", "reverse"):
        return -1
    raise ValueError(f"Room stair route direction must be +1 or -1, received {value!r}.")


class RoomTrainingSampler:
    """Sample ground, staircase and opt-in low-obstacle bypass tasks.

    ``active_routes[env_id]`` exposes ``flight_id``, ``direction``, ``task``,
    ``spawn_ij`` and ``goal_ij`` to the independent current-pose stair provider.
    General room tasks have flight_id=None and direction=0; their graph path is
    still available in the command's normal path_waypoints_local buffer.
    Gate tasks expose obstacle_id/bypass_side/direction for separate evaluation.
    The ordinary room profile retains its original 30% stair mixture by default.
    """

    def __init__(self, geodesic, num_envs, *, seed=0, stair_probability=0.3,
                 bank_size=192, route_variants=6, random_ground_only=True,
                 low_obstacle_probability=0.0, low_obstacle_route_variants=6,
                 eval_task="mixed", avoidance_only=False,
                 ground_distance_range=(2., 4.), hard_pool_probability=0.,
                 curriculum_stage=0, allow_partial_gate_routes=False,
                 low_obstacle_group_weights=None):
        self.avoidance_only = bool(avoidance_only)
        # Opt-in for a floor-only profile whose real clearance mask can seal a
        # door side/direction. Never relax a candidate's geometry/path checks.
        self.allow_partial_gate_routes = bool(allow_partial_gate_routes)
        if self.avoidance_only:
            if stair_probability != 0.:
                raise ValueError("Pure avoidance requires exactly zero stair-task probability.")
        elif not 0.2 <= stair_probability <= 0.4:
            raise ValueError("Room stair task probability must lie within [0.2, 0.4].")
        if not 128 <= bank_size <= 256:
            raise ValueError("Room endpoint bank size must lie within [128, 256].")
        if route_variants < 1:
            raise ValueError("Room routes need at least their validated nominal endpoint pair.")
        if (not np.isfinite(low_obstacle_probability) or low_obstacle_probability < 0
                or stair_probability + low_obstacle_probability > 1.0 + 1e-9):
            raise ValueError("Room stair and low-obstacle probabilities must be nonnegative and sum to at most one.")
        if low_obstacle_route_variants < 6:
            raise ValueError("Low-obstacle tasks require at least six endpoint variants per gate/side/direction.")
        self.geodesic = geodesic
        self.engine = geodesic.engine
        self.device = geodesic.device
        self.rng = np.random.default_rng(seed)
        self.stair_probability = float(stair_probability)
        self.low_obstacle_probability = float(low_obstacle_probability)
        self.eval_task = str(eval_task)
        self.random_ground_only = bool(random_ground_only)
        self.paired = torch.zeros(geodesic.num_terrains, dtype=torch.bool, device=self.device)
        self.active_routes = {}
        self._batch_ids = []
        self._radius = np.empty(0)
        self._stairs = [] if self.avoidance_only else self._build_stair_routes(route_variants)
        self.flat_floor_mask = self.engine.metadata[0].get("avoidance_floor_mask")
        self.curriculum_stage = 0
        self.ground_distance_range = (2., 4.)
        self.hard_pool_probability = 0.
        self._sample_counts = {"total": 0, "tasks": {}, "routes": {}, "stages": {},
                               "obstacles": {}, "hard_pool": {}, "stage_tasks": {}}
        self.low_obstacle_route_report = {"accepted": [], "skipped": [], "partial": []}
        if self.avoidance_only:
            self.set_avoidance_stage(curriculum_stage, low_obstacle_probability,
                                     ground_distance_range, hard_pool_probability)
        known_tasks = {"mixed", "ground", "low_obstacle", "stairs"}
        if self.avoidance_only:
            known_tasks.discard("stairs")
        known_tasks.update(route["name"] for route in self._stairs)
        if self.eval_task not in known_tasks:
            raise ValueError(f"Unknown room_eval_task {self.eval_task!r}; choose from {sorted(known_tasks)}.")
        self._low_obstacles = (self._build_low_obstacle_routes(low_obstacle_route_variants)
                               if self.avoidance_only or self.low_obstacle_probability > 0
                               or self.eval_task == "low_obstacle" else [])
        self.set_low_obstacle_group_weights(low_obstacle_group_weights)
        self.bank = self._build_bank(bank_size)

    def set_low_obstacle_group_weights(self, weights):
        """Optional physical-group quotas, independent of feasible variant count.

        None keeps the original family-first sampler, including its RNG draws.
        An omitted or zero-weight group is deliberately excluded. Positive groups
        must each have a validated route; radius eligibility is checked per reset.
        """
        if weights is None:
            self.low_obstacle_group_weights = None
            return
        if not self.avoidance_only or not isinstance(weights, dict) or not weights:
            raise ValueError("Low-obstacle group weights require a nonempty dictionary in avoidance-only mode.")
        known = {route["obstacle_id"] for route in self._low_obstacles}
        converted = {str(key): float(value) for key, value in weights.items()}
        if (set(converted) - known or not np.isfinite(list(converted.values())).all()
                or any(value < 0. for value in converted.values())
                or not np.isfinite(sum(converted.values())) or sum(converted.values()) <= 0.):
            raise ValueError(f"Invalid low-obstacle group weights; validated physical groups are {sorted(known)}.")
        self.low_obstacle_group_weights = dict(sorted(converted.items()))

    def set_avoidance_stage(self, stage, low_obstacle_probability,
                            ground_distance_range=(2., 4.), hard_pool_probability=0.):
        """Update only future reset samples; active episodes retain their labels."""
        if not self.avoidance_only:
            raise ValueError("Avoidance curriculum cannot alter an original room profile.")
        low, hard = float(low_obstacle_probability), float(hard_pool_probability)
        distances = tuple(float(x) for x in ground_distance_range)
        if (stage not in (0, 1, 2) or len(distances) != 2
                or not np.isfinite((low, hard, *distances)).all()
                or not 0. <= low <= 1. or not 0. <= hard <= 1.
                or not .5 <= distances[0] <= distances[1]
                or (stage == 0 and hard != 0.)):
            raise ValueError("Invalid pure-avoidance stage, probabilities, or ground distance range.")
        self.curriculum_stage = int(stage)
        self.low_obstacle_probability = low
        self.ground_distance_range = distances
        self.hard_pool_probability = hard

    def summary(self):
        """Actual cumulative reset distribution, suitable for checkpoints/logs."""
        summary = copy.deepcopy(dict(self._sample_counts, stage=self.curriculum_stage,
            low_obstacle_probability=self.low_obstacle_probability,
            hard_pool_probability=self.hard_pool_probability,
            ground_distance_range=list(self.ground_distance_range)))
        if self.low_obstacle_group_weights is not None:
            weights = self.low_obstacle_group_weights
            total = sum(weights.values())
            summary["low_obstacle_group_weights"] = dict(weights)
            summary["low_obstacle_group_probabilities"] = {key: value / total for key, value in weights.items()}
            summary["obstacle_task_probabilities"] = {
                key: self.low_obstacle_probability * value / total for key, value in weights.items()}
        if self.avoidance_only and any(route.get("obstacle_kind") == "stair_obstacle"
                                       for route in self._low_obstacles):
            hard_names = {"gate_01_left_forward", "gate_left_reverse"}
            summary["hard_pool_route_families_active"] = len({route["name"] for route in self._low_obstacles
                if route["name"] in hard_names and route["distance"] <= self.ground_distance_range[1] + 1e-4})
        return summary

    def export_state(self):
        state = dict(version=1, rng_state=copy.deepcopy(self.rng.bit_generator.state),
                     summary=self.summary())
        if self.low_obstacle_group_weights is not None:
            state.update(version=2, low_obstacle_group_weights=dict(self.low_obstacle_group_weights))
        return state

    def import_state(self, state, *, preserve_sampling_configuration=False, reset_sample_counts=False):
        """Restore RNG/counters; an explicit migration may retain the new task mix."""
        if not self.avoidance_only or state.get("version") not in (1, 2):
            raise ValueError("Unsupported avoidance sampler state/profile.")
        summary = state["summary"]
        saved_weights = state.get("low_obstacle_group_weights")
        if state["version"] == 2 and not isinstance(saved_weights, dict):
            raise ValueError("Weighted avoidance sampler checkpoint is missing group weights.")
        if not preserve_sampling_configuration and saved_weights != self.low_obstacle_group_weights:
            raise ValueError("Avoidance sampler group weights differ; an explicit curriculum migration is required.")
        counts = {key: copy.deepcopy(summary[key]) for key in
            ("total", "tasks", "routes", "stages", "obstacles", "hard_pool", "stage_tasks")}
        # Check the RNG before mutating any live sampler state.
        checked_rng = np.random.default_rng()
        checked_rng.bit_generator.state = copy.deepcopy(state["rng_state"])
        if not preserve_sampling_configuration:
            self.set_avoidance_stage(summary["stage"], summary["low_obstacle_probability"],
                summary["ground_distance_range"], summary["hard_pool_probability"])
        self.rng.bit_generator.state = copy.deepcopy(state["rng_state"])
        self._sample_counts = (dict(total=0, tasks={}, routes={}, stages={}, obstacles={}, hard_pool={}, stage_tasks={})
                               if reset_sample_counts else counts)
        # Physical states and currently running episodes are not serialized.
        self.active_routes.clear()

    def _record_sample(self, route):
        route["curriculum_stage"] = self.curriculum_stage
        self._sample_counts["total"] += 1
        route["task_sample_index"] = self._sample_counts["total"]
        labels = {"tasks": route["task"], "routes": route["name"],
                  "stages": str(self.curriculum_stage),
                  "obstacles": route.get("obstacle_id", "none"),
                  "hard_pool": str(bool(route.get("hard_pool_sample", False))).lower(),
                  "stage_tasks": f"{self.curriculum_stage}/{route['task']}"}
        for key, label in labels.items():
            counts = self._sample_counts[key]
            counts[label] = counts.get(label, 0) + 1

    def _height(self, ij):
        return float(self.engine._height_cpu[0][tuple(ij)])

    def _validate_stair_route(self, route):
        """Reject reachable paths that actually bypass the named stair flight."""
        flights = self.engine.metadata[0].get("stair_flights", ())
        matches = [f for f in flights if f["id"] == route["flight_id"]]
        if len(matches) != 1:
            raise ValueError(f"Room route {route['name']} needs exactly one matching stair flight.")
        flight = matches[0]
        axis = np.asarray(flight["axis"], dtype=float)
        if axis.shape != (2,) or not np.isfinite(axis).all() or np.linalg.norm(axis) < 1e-6:
            raise ValueError(f"Invalid stair axis for {flight['id']}.")
        axis = axis / np.linalg.norm(axis)
        entry, exit_ = np.asarray(flight["entry_xy"]), np.asarray(flight["exit_xy"])
        length = float(np.dot(exit_ - entry, axis))
        if length <= 0:
            raise ValueError(f"Stair flight {flight['id']} axis must point entry -> exit.")
        direction = _direction_sign(route["direction"])
        near_edge = entry if direction == 1 else exit_
        far_edge = exit_ if direction == 1 else entry
        spawn_xy = self.engine.cell_xy(route["spawn_ij"])
        spawn_clearance = float(np.dot(near_edge - spawn_xy, direction * axis))
        if spawn_clearance < 0.55 - 1e-5:
            raise ValueError(f"Room route {route['name']} spawns too close to its first riser "
                             f"({spawn_clearance:.3f} m < 0.55 m preparation distance).")
        goal_xy = self.engine.cell_xy(route["goal_ij"])
        clearance_at_first_arrival = float(np.dot(goal_xy - far_edge, direction * axis)) - 0.25
        if clearance_at_first_arrival < 0.30 - 1e-5:
            raise ValueError(f"Room route {route['name']} goal arrival ball reaches the stair exit "
                             f"too early: body clearance {clearance_at_first_arrival:.3f} m < 0.30 m.")
        cells = self.engine.trace_path(0, route["spawn_ij"], route["goal_ij"])
        xy = self.engine.cell_xy(cells)
        z = self.engine._height_cpu[0][cells[:, 0], cells[:, 1]]
        s = (xy - entry) @ axis
        lateral = np.abs((xy - entry) @ np.array([-axis[1], axis[0]]))
        u = direction * (s - (0.0 if direction == 1 else length))
        start_z, end_z = ((float(flight["low_z"]), float(flight["high_z"]))
                          if direction == 1 else (float(flight["high_z"]), float(flight["low_z"])))
        width = float(flight["half_width"]) - self.engine.clearance + self.engine.cell_size
        margin = max(0.15, self.engine.cell_size * 2)
        in_width = lateral <= max(width, self.engine.cell_size)
        starts = np.flatnonzero(in_width & (u >= -0.25) & (u <= margin) & (np.abs(z - start_z) <= 0.06))
        ends = np.flatnonzero(in_width & (u >= length - margin) & (u <= length + 0.25)
                             & (np.abs(z - end_z) <= 0.06))
        if not len(starts) or not len(ends):
            raise ValueError(f"Room route {route['name']} does not reach both ends/heights of its stair flight.")
        a = int(starts[np.abs(u[starts]).argmin()])
        after = ends[ends > a]
        if not len(after):
            raise ValueError(f"Room route {route['name']} crosses its flight in the wrong direction.")
        b = int(after[np.abs(u[after] - length).argmin()])
        section = slice(a, b + 1)
        if (not in_width[section].all() or (u[section] < -0.25).any()
                or (u[section] > length + 0.25).any()
                or (np.diff(u[section]) < -self.engine.cell_size * 1.1).any()):
            raise ValueError(f"Room route {route['name']} bypasses or reverses on its named stair flight.")
        expected_min = float(flight.get("surface_min_z", min(start_z, end_z)))
        expected_max = float(flight.get("surface_max_z", max(start_z, end_z)))
        if (float(z[section].min()) > expected_min + 0.06
                or float(z[section].max()) < expected_max - 0.06):
            raise ValueError(f"Room route {route['name']} does not traverse the flight's actual height range.")
        distance = float(self.engine._field(0, route["goal_ij"])[0][tuple(route["spawn_ij"])])
        if not np.isfinite(distance) or distance >= 1e8 or distance <= 0.5:
            raise ValueError(f"Invalid geodesic distance for room stair route {route['name']}.")
        route["direction"] = direction
        route["distance"] = distance
        route["task"] = "stairs"
        return route

    def _build_stair_routes(self, variants):
        output = []
        routes = self.engine.metadata[0].get("routes", ())
        if not routes:
            raise ValueError("Room training needs explicit validated staircase tasks.")
        for item in routes:
            nominal = dict(item)
            nominal["spawn_ij"] = self.engine.snap_route_point(0, item["spawn_xy"])
            nominal["goal_ij"] = self.engine.snap_route_point(0, item["goal_xy"])
            output.append(self._validate_stair_route(nominal))
            seen = {(tuple(nominal["spawn_ij"]), tuple(nominal["goal_ij"]))}
            # Keep the nominal route as an explicit contract. Extra safe nearby
            # pairs vary the approach and finish; failed variants never replace
            # or excuse an invalid nominal staircase task.
            for _ in range((variants - 1) * 5):
                if len(seen) >= variants:
                    break
                varied = dict(item)
                try:
                    for key in ("spawn", "goal"):
                        jitter = 0.15 if key == "spawn" else 0.025
                        requested = np.asarray(item[key + "_xy"], dtype=float) + self.rng.uniform(-jitter, jitter, 2)
                        ij = self.engine.snap_route_point(0, requested)
                        if abs(self._height(ij) - self._height(nominal[key + "_ij"])) > 0.04:
                            raise ValueError("Endpoint variation changed floors.")
                        varied[key + "_ij"] = ij
                        varied[key + "_xy"] = tuple(self.engine.cell_xy(ij))
                    pair = (tuple(varied["spawn_ij"]), tuple(varied["goal_ij"]))
                    if pair in seen:
                        continue
                    self._validate_stair_route(varied)
                except ValueError:
                    continue
                seen.add(pair)
                output.append(varied)
        return output

    def _validate_low_obstacle_route(self, route, group):
        """Require a real, ground-level detour around the named gate end.

        Facing a goal behind the bottom board exposes the low obstacle in the
        initial view. A small lateral endpoint bias selects one bypass side;
        no invisible intermediate goal or scripted steering is given to the
        actor. The ordinary goal/path machinery still supplies its rewards.
        """
        center = np.asarray(group["center_xy"], dtype=float)
        axis = np.asarray(group["axis_xy"], dtype=float)
        normal = np.asarray(group["normal_xy"], dtype=float)
        if (center.shape != (2,) or axis.shape != (2,) or normal.shape != (2,)
                or not np.isfinite(np.r_[center, axis, normal]).all()
                or abs(np.linalg.norm(axis) - 1) > 1e-4
                or abs(np.linalg.norm(normal) - 1) > 1e-4
                or abs(np.dot(axis, normal)) > 1e-4):
            raise ValueError(f"Invalid low-obstacle frame for {group.get('id')}.")
        half_width = float(group["half_width"])
        half_depth = float(group["half_depth"])
        clearance = float(group.get("clearance", self.engine.clearance))
        side = int(route["bypass_side"])
        direction = int(route["direction"])
        if side not in (-1, 1) or direction not in (-1, 1):
            raise ValueError("Low-obstacle bypass side and direction must be +1 or -1.")
        start, goal = route["spawn_ij"], route["goal_ij"]
        endpoints = self.engine.cell_xy(np.asarray([start, goal]))
        normal_distance = (endpoints - center) @ normal
        lateral_distance = (endpoints - center) @ axis
        # Endpoints remain in front of the board. Their direct goal bearing
        # must still intersect it, rather than merely follow a clear side aisle.
        if (direction * normal_distance[0] >= -(half_depth + clearance - 1e-4)
                or direction * normal_distance[1] <= half_depth + clearance - 1e-4
                or (np.abs(lateral_distance) >= half_width - 0.10).any()):
            raise ValueError(f"Low-obstacle route {route['name']} does not face the board from safe opposite sides.")
        if self.engine.segment_clear(0, endpoints[0], endpoints[1]):
            raise ValueError(f"Low-obstacle route {route['name']} has no obstacle blocking its direct goal bearing.")
        cells = self.engine.trace_path(0, start, goal)
        xy = self.engine.cell_xy(cells)
        heights = self.engine._height_cpu[0][cells[:, 0], cells[:, 1]]
        if (np.abs(heights - float(group.get("floor_z", 0.0))) > 0.06).any():
            raise ValueError(f"Low-obstacle route {route['name']} leaves its ground surface.")
        if np.asarray(self.engine.metadata[0]["stairs_mask"])[cells[:, 0], cells[:, 1]].any():
            raise ValueError(f"Low-obstacle route {route['name']} uses a stair tread.")
        lateral = (xy - center) @ axis
        travel = (xy - center) @ normal
        crossing = np.abs(travel) <= float(group.get("bar_half_depth", 0.05)) + self.engine.cell_size
        required = half_width + clearance - self.engine.cell_size * 0.51
        if not crossing.any() or (side * lateral[crossing] < required - 1e-5).any():
            raise ValueError(f"Low-obstacle route {route['name']} does not bypass its requested side with clearance.")
        distance = float(self.engine._field(0, goal)[0][tuple(start)])
        if not np.isfinite(distance) or distance >= 1e8 or distance <= 0.5:
            raise ValueError(f"Disconnected/invalid low-obstacle route {route['name']}.")
        route.update(distance=distance, task="low_obstacle", flight_id=None,
                     obstacle_id=str(group["id"]), obstacle_kind=str(group.get("kind", "gate")),
                     plane_center_xy=center.tolist(),
                     axis_xy=axis.tolist(), normal_xy=normal.tolist(),
                     half_width=half_width, required_bypass_clearance=clearance)
        return route

    def _build_low_obstacle_routes(self, variants):
        groups = self.engine.metadata[0].get("low_obstacle_groups", ())
        if not groups:
            raise ValueError("Low-obstacle tasks requested, but room metadata contains no low_obstacle_groups.")
        output = []
        candidate_groups = []
        for group in groups:
            if group.get("kind") in ("stair_obstacle", "furniture"):
                if not self.avoidance_only:
                    continue
                frames = group.get("bypass_frames", ())
                if len(frames) != 2 or len({frame.get("id") for frame in frames}) != 2:
                    raise ValueError(f"Stair obstacle {group['id']} needs two distinct bypass frames.")
                for frame in frames:
                    candidate_groups.append(dict(group,
                        **{key: value for key, value in frame.items() if key != "id"},
                        bypass_frame_id=str(frame["id"]),
                        route_name_prefix=f"{group['id']}_{frame['id']}"))
            else:
                candidate_groups.append(group)
        for group in candidate_groups:
            kind = group.get("kind", "gate")
            if kind != "gate" and not (self.avoidance_only and kind in ("cart", "stair_obstacle", "furniture")):
                continue
            center = np.asarray(group["center_xy"], dtype=float)
            axis = np.asarray(group["axis_xy"], dtype=float)
            normal = np.asarray(group["normal_xy"], dtype=float)
            clearance = float(group.get("clearance", self.engine.clearance))
            # Source gates have 35 cm feet. A 90--120 cm center distance
            # presents the board while keeping each initial foot pose clear.
            minimum = max(0.90, float(group["half_depth"]) + clearance + 0.10)
            approaches = minimum + np.arange(4) * 0.10
            biases = (np.linspace(.20, float(group["half_width"]) - .125, 6)
                      if kind in ("cart", "stair_obstacle", "furniture") else np.asarray((0.15, 0.25, 0.35)))
            biases = biases[biases < float(group["half_width"]) - 0.10]
            for side in (-1, 1):
                for direction in (1, -1):
                    accepted, seen, errors = [], set(), []
                    attempted_candidates, duplicate_pairs = 0, 0
                    for approach in approaches:
                        for bias in biases:
                            attempted_candidates += 1
                            prefix = group.get("route_name_prefix", group["id"])
                            route = dict(name=f"{prefix}_{'left' if side < 0 else 'right'}_"
                                              f"{'forward' if direction > 0 else 'reverse'}",
                                         bypass_side=side, direction=direction)
                            if kind in ("stair_obstacle", "furniture"):
                                route["bypass_frame"] = group["bypass_frame_id"]
                            try:
                                for key, sign in (("spawn", -direction), ("goal", direction)):
                                    requested = center + sign * approach * normal + side * bias * axis
                                    cell = self.engine.snap_route_point(0, requested)
                                    actual = self.engine.cell_xy(cell)
                                    if np.linalg.norm(actual - requested) > self.engine.cell_size * 1.5:
                                        raise ValueError("Endpoint would need a large safety snap.")
                                    route[key + "_ij"] = cell
                                    route[key + "_xy"] = actual.tolist()
                                pair = (tuple(route["spawn_ij"]), tuple(route["goal_ij"]))
                                if pair in seen:
                                    duplicate_pairs += 1
                                    continue
                                self._validate_low_obstacle_route(route, group)
                            except ValueError as error:
                                errors.append(str(error))
                                continue
                            seen.add(pair)
                            accepted.append(route)
                            if len(accepted) == variants:
                                break
                        if len(accepted) == variants:
                            break
                    if len(accepted) < variants:
                        reason = errors[-1] if errors else "No distinct safe endpoint pairs."
                        if not self.avoidance_only or (kind == "gate" and not self.allow_partial_gate_routes):
                            raise ValueError(f"Low-obstacle {group['id']} side={side} direction={direction} "
                                             f"has only {len(accepted)}/{variants} validated variants: {reason}")
                        report_key = "partial" if accepted else "skipped"
                        report = dict(
                            obstacle_id=group["id"], side=side, direction=direction,
                            count=len(accepted), reason=reason)
                        if kind == "gate" and self.allow_partial_gate_routes:
                            # Keep legacy/cart report structure untouched. New
                            # gate reports distinguish duplicate candidates from
                            # actual safety failures without admitting either.
                            report.update(name=f"{group['id']}_{'left' if side < 0 else 'right'}_"
                                               f"{'forward' if direction > 0 else 'reverse'}",
                                kind=kind, requested_variants=int(variants),
                                attempted_candidates=attempted_candidates,
                                duplicate_pairs=duplicate_pairs,
                                failure_counts={message: errors.count(message) for message in sorted(set(errors))},
                                clearance_m=clearance)
                        if kind in ("stair_obstacle", "furniture"):
                            report.update(name=f"{group['route_name_prefix']}_{'left' if side < 0 else 'right'}_"
                                               f"{'forward' if direction > 0 else 'reverse'}",
                                kind=kind, frame=group["bypass_frame_id"],
                                requested_variants=int(variants), attempted_candidates=attempted_candidates,
                                duplicate_pairs=duplicate_pairs,
                                failure_counts={message: errors.count(message) for message in sorted(set(errors))},
                                clearance_m=clearance)
                        self.low_obstacle_route_report[report_key].append(report)
                    if accepted:
                        self.low_obstacle_route_report["accepted"].append(dict(
                            name=accepted[0]["name"], kind=kind, count=len(accepted),
                            min_distance=min(r["distance"] for r in accepted),
                            max_distance=max(r["distance"] for r in accepted)))
                        output.extend(accepted)
        if not output:
            if self.avoidance_only and self.allow_partial_gate_routes:
                raise ValueError("No validated low-obstacle routes remain after geometry/path checks; "
                                 "inspect low_obstacle_route_report for skipped directions.")
            raise ValueError("Low-obstacle metadata contains no supported gate group.")
        return output

    def _build_bank(self, bank_size):
        safe = self.engine._safe[0]
        z = self.engine._height_cpu[0]
        stairs = np.asarray(self.engine.metadata[0]["stairs_mask"], dtype=bool)
        # Sample standing surfaces rather than stair treads or ledge cells. A
        # local height-range check rejects residual ramps/risers as endpoints.
        local_range = maximum_filter(z, size=5) - minimum_filter(z, size=5)
        away_from_stairs = distance_transform_edt(~stairs) * self.engine.cell_size >= 0.25
        endpoint_mask = safe & ~stairs & away_from_stairs & (local_range < 0.035)
        if self.random_ground_only:
            endpoint_mask &= z < 0.10
        candidates = np.argwhere(endpoint_mask)
        if len(candidates) < 2:
            raise ValueError("Room contains fewer than two safe, flat endpoint cells.")
        _, labels = connected_components(self.engine._graphs[0], directed=False)
        nodes = candidates[:, 0] * self.engine.grid_w + candidates[:, 1]
        component, counts = np.unique(labels[nodes], return_counts=True)
        candidates = candidates[labels[nodes] == component[counts.argmax()]]
        if len(candidates) < 2:
            raise ValueError("Room has no useful connected endpoint component.")
        # Shuffle then retain spatial bins, distributing endpoints throughout
        # the room rather than letting a dense open patch dominate the bank.
        order = self.rng.permutation(len(candidates))
        xy = self.engine.cell_xy(candidates)
        bins = np.floor(xy / 0.65).astype(np.int64)
        selected, seen_bins = [], set()
        for index in order:
            key = tuple(bins[index])
            if key not in seen_bins:
                selected.append(candidates[index])
                seen_bins.add(key)
            if len(selected) == bank_size:
                break
        if len(selected) < min(bank_size, len(candidates)):
            used = {tuple(cell) for cell in selected}
            for index in order:
                cell = candidates[index]
                if tuple(cell) not in used:
                    selected.append(cell)
                    used.add(tuple(cell))
                if len(selected) == min(bank_size, len(candidates)):
                    break
        return np.asarray(selected, dtype=np.int64)

    def begin_batch(self, env_ids, radius):
        self._batch_ids = env_ids.detach().cpu().tolist()
        self._radius = radius.detach().cpu().numpy()
        if len(self._batch_ids) != len(self._radius):
            raise ValueError("Room reset environment IDs and radii differ in length.")

    def _coordinates(self, cells):
        cells = np.asarray(cells, dtype=np.int64)
        xy = torch.as_tensor(self.engine.cell_xy(cells), device=self.device, dtype=torch.float32)
        z = torch.as_tensor(self.engine._height_cpu[0][cells[:, 0], cells[:, 1]],
                            device=self.device, dtype=torch.float32)
        return xy[:, 0], xy[:, 1], z

    def sample(self, terrain_ids):
        if len(terrain_ids) != len(self._batch_ids):
            raise ValueError("Room sampler requires begin_batch before each reset batch.")
        starts = []
        for env_id, radius in zip(self._batch_ids, self._radius):
            if self.eval_task == "mixed":
                draw = self.rng.random()
                task = ("stairs" if draw < self.stair_probability else
                        "low_obstacle" if draw < self.stair_probability + self.low_obstacle_probability else "ground")
            else:
                task = self.eval_task
            if task == "ground":
                route = self._sample_random_pair(float(radius))
            elif task == "low_obstacle":
                route = self._sample_explicit_route(self._low_obstacles, radius, "low-obstacle")
            else:
                routes = self._stairs if task == "stairs" else [r for r in self._stairs if r["name"] == task]
                route = self._sample_explicit_route(routes, radius, task)
            if self.avoidance_only:
                self._record_sample(route)
            self.active_routes[env_id] = route
            starts.append(route["spawn_ij"])
        return self._coordinates(starts)

    def _sample_explicit_route(self, routes, radius, label):
        eligible = [route for route in routes if route["distance"] <= radius + 1e-4]
        if not eligible:
            minimum = min((route["distance"] for route in routes), default=float("inf"))
            raise ValueError(f"No complete room {label} task fits radius {radius:.2f} m; minimum is {minimum:.2f} m.")
        hard = False
        if self.avoidance_only and label == "low-obstacle":
            if self.low_obstacle_group_weights is not None:
                weights = self.low_obstacle_group_weights
                groups = [key for key, value in weights.items() if value > 0.]
                missing = set(groups) - {route["obstacle_id"] for route in eligible}
                if missing:
                    raise ValueError(f"Weighted low-obstacle groups {sorted(missing)} have no safe route within radius {radius:.2f} m.")
                probabilities = np.asarray([weights[key] for key in groups], dtype=float)
                probabilities /= probabilities.sum()
                group = groups[int(self.rng.choice(len(groups), p=probabilities))]
                eligible = [route for route in eligible if route["obstacle_id"] == group]
            if self.rng.random() < self.hard_pool_probability:
                difficult = [route for route in eligible if route["name"] in
                             ("gate_01_left_forward", "gate_left_reverse")]
                if difficult:
                    eligible, hard = difficult, True
            # First choose a route family, then its endpoint variant; a family
            # with fewer geometrically feasible variants is not undersampled.
            names = sorted({route["name"] for route in eligible})
            name = names[int(self.rng.integers(len(names)))]
            eligible = [route for route in eligible if route["name"] == name]
        result = dict(eligible[int(self.rng.integers(len(eligible)))])
        if self.avoidance_only:
            result["hard_pool_sample"] = hard
        return result

    def _sample_random_pair(self, radius):
        lower = self.ground_distance_range[0] if self.avoidance_only else min(1.0, radius * 0.25)
        upper = min(float(radius), self.ground_distance_range[1]) if self.avoidance_only else float(radius)
        for index in self.rng.permutation(len(self.bank)):
            start = self.bank[index]
            field = self.engine._field(0, start)[0]
            distance = field[self.bank[:, 0], self.bank[:, 1]]
            valid = np.flatnonzero((distance >= max(0.5, lower)) & (distance <= upper + 1e-4))
            for goal_index in self.rng.permutation(valid):
                goal_index = int(goal_index)
                if self.random_ground_only:
                    # Ground endpoints can still produce a shorter path over an
                    # elevated bridge. Initial random tasks must avoid that too;
                    # the explicit staircase tasks train the approved flights.
                    cells = self.engine.trace_path(0, start, self.bank[goal_index])
                    if (self.engine._height_cpu[0][cells[:, 0], cells[:, 1]] >= 0.10).any():
                        continue
                return dict(name="room_random", spawn_ij=start, goal_ij=self.bank[goal_index],
                            task="ground" if self.avoidance_only else "random", flight_id=None,
                            direction=0, distance=float(distance[goal_index]))
        raise ValueError(f"No connected room endpoint pair fits radius {radius:.2f} m.")

    def sample_near_geo(self, terrain_ids, geo_from_spawn, radius):
        cells = np.asarray([self.active_routes[env_id]["goal_ij"] for env_id in self._batch_ids])
        ids = torch.as_tensor(cells, dtype=torch.long, device=self.device)
        distances = geo_from_spawn[torch.arange(len(ids), device=self.device), ids[:, 0], ids[:, 1]]
        if bool(((distances >= 1e8) | (distances > radius + 1e-4)).any()):
            raise ValueError("A preselected room task violates its actual spawn-rooted field/radius.")
        return self._coordinates(cells)


class RoomNavigationGoalCommand(RoughPreviewNavigationGoalCommand):
    """Training commands over actual room surfaces, with correct-floor arrival."""

    def _initialize_position_sampling(self):
        if self._sampling_initialized:
            return
        metadata = getattr(self.env.scene.terrain, "rough_preview_metadata", None)
        avoidance_only = bool(getattr(self.cfg, "room_avoidance_only", False))
        self._geodesic = SharedRoomGeodesic(metadata, self.device, avoidance_only=avoidance_only)
        self._position_sampler = RoomTrainingSampler(
            self._geodesic, self.num_envs, seed=self.env.cfg.seed,
            stair_probability=getattr(self.cfg, "room_stair_probability", 0.3),
            bank_size=getattr(self.cfg, "room_endpoint_bank_size", 192),
            route_variants=getattr(self.cfg, "room_stair_route_variants", 6),
            random_ground_only=getattr(self.cfg, "room_random_ground_only", True),
            low_obstacle_probability=getattr(self.cfg, "room_low_obstacle_probability", 0.0),
            low_obstacle_route_variants=getattr(self.cfg, "room_low_obstacle_route_variants", 6),
            eval_task=getattr(self.cfg, "room_eval_task", "mixed"),
            avoidance_only=avoidance_only,
            ground_distance_range=getattr(self.cfg, "room_ground_distance_range", (2., 4.)),
            hard_pool_probability=getattr(self.cfg, "room_hard_pool_probability", 0.),
            curriculum_stage=getattr(self.cfg, "room_curriculum_stage", 0),
            allow_partial_gate_routes=getattr(self.cfg, "room_allow_partial_gate_routes", False),
            low_obstacle_group_weights=getattr(self.cfg, "room_low_obstacle_group_weights", None),
        )
        clearance = getattr(self.cfg, "guided_clearance_m", None)
        if clearance:
            from .guided_planner import GuidedRoomPlanner

            if not avoidance_only or self._position_sampler.eval_task != "ground":
                raise ValueError("Guided paths require spread4e ground-only avoidance tasks.")
            self._geodesic.guided_planner = GuidedRoomPlanner(self._geodesic.engine, clearance)
        self.geo_field = torch.zeros(self.num_envs, self._geodesic.grid_h, self._geodesic.grid_w,
                                     device=self.device)
        self._sampling_initialized = True

    def _resample_command(self, env_ids):
        self._initialize_position_sampling()
        ids = (torch.arange(self.num_envs, device=self.device)[env_ids] if isinstance(env_ids, slice)
               else torch.as_tensor(env_ids, dtype=torch.long, device=self.device))
        if ids.numel() == 0:
            return
        self._position_sampler.begin_batch(ids, self.goal_radius[ids])
        # Bypass the preview's deterministic route/yaw reset. The original base
        # implementation retains goal encoding, spawn bookkeeping and rewards.
        RobotNavigationGoalCommand._resample_command(self, ids)
        direction = self.path_waypoints_local[ids, 1] - self.path_waypoints_local[ids, 0]
        aligned_heading = torch.atan2(direction[:, 1], direction[:, 0])
        yaw_jitter = (torch.rand(len(ids), device=self.device) * 2 - 1) * (np.pi / 12)
        aligned_heading += yaw_jitter
        random_heading = (torch.rand(len(ids), device=self.device) * 2 - 1) * np.pi
        routes = [self._position_sampler.active_routes[i] for i in ids.cpu().tolist()]
        stair_task = torch.as_tensor([r["task"] == "stairs" for r in routes], device=self.device)
        low_obstacle_task = torch.as_tensor([r["task"] == "low_obstacle" for r in routes], device=self.device)
        direct = np.asarray([self._geodesic.engine.cell_xy(r["goal_ij"])
                             - self._geodesic.engine.cell_xy(r["spawn_ij"]) for r in routes])
        direct = torch.as_tensor(direct, dtype=direction.dtype, device=self.device)
        goal_heading = torch.atan2(direct[:, 1], direct[:, 0]) + yaw_jitter
        if getattr(self.env.cfg, 'path_recovery_enabled', False):
            heading = aligned_heading
        else:
            heading = torch.where(stair_task, aligned_heading, random_heading)
        # The board is deliberately ahead at reset: choosing the first path
        # segment here would pre-turn the robot and hide the obstacle lesson.
        heading = torch.where(low_obstacle_task, goal_heading, heading)
        pose = self.robot.data.default_root_state[ids, :7].clone()
        pose[:, :3] += self.env.scene.env_origins[ids]
        pose[:, 3:7] = 0.0
        pose[:, 3], pose[:, 6] = torch.cos(heading / 2), torch.sin(heading / 2)
        self.robot.write_root_pose_to_sim(pose, env_ids=ids)
        self.spawn_heading_world[ids] = heading

    def replan_blocked(self, request):
        """Refresh the global route to the same goal after the local filter brakes."""
        ok = torch.zeros_like(request)
        ids = request.nonzero(as_tuple=True)[0]
        if ids.numel() == 0:
            return ok
        terrain = self.env.scene.terrain
        origins = terrain.terrain_origins[terrain.terrain_levels[ids], terrain.terrain_types[ids], :2]
        local = self.robot.data.root_pos_w[ids, :2] - origins
        endpoints = torch.stack((local, self.goal_position_world[ids, :2] - origins), dim=1)
        accepted, plans = [], []
        for index, (current, goal) in enumerate(endpoints.cpu().numpy()):
            try:
                start_ij = self._geodesic.snap_route_point(0, current)
                goal_ij = self._geodesic.snap_route_point(0, goal)
                if np.array_equal(start_ij, goal_ij):
                    continue
                plans.append(self._plan_waypoint_path(0, start_ij, goal_ij))
                accepted.append(index)
            except ValueError:
                # No safe snapped endpoint or connected route. Keep the old
                # route, target, episode state and contact history intact.
                continue
        if accepted:
            updated = ids[accepted]
            self.path_waypoints_local[updated] = torch.stack(plans)
            self._recompute_path_arclength(updated)
            self._update_path_tracking(local[accepted], updated, seed=True)
            ok[updated] = True
        return ok

    def _update_goal_dwell(self):
        xy_error = torch.norm(self.goal_position_world[:, :2] - self.robot.data.root_pos_w[:, :2], dim=1)
        expected_base_z = (self.goal_position_world[:, 2] - 0.5
                           + self.robot.data.default_root_state[:, 2] + 0.05)
        height_error = (self.robot.data.root_pos_w[:, 2] - expected_base_z).abs()
        at_goal = ((xy_error < self.cfg.at_goal_threshold)
                   & (height_error < getattr(self.cfg, "room_goal_height_tolerance", 0.25)))
        self.time_at_goal[at_goal] += self.env.step_dt
        sticky = at_goal | (self.time_at_goal > 0.0)
        self.steps_at_goal[sticky] += 1
