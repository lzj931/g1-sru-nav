"""Simulation-only low-obstacle costs and read-only diagnostics for the lab room.

The deployable actor observations and both cameras are unchanged.  The costs use
privileged static geometry only as training feedback.  Contact attribution is a
geometric approximation: the room is one collision mesh, so a net link force
cannot identify its contact partner.  A non-foot leg force is counted only when
that leg's segment is also close to an explicitly tagged low obstacle in 3-D.

No command update, manager compute, stair-region provider, episode counter, or
robot state is changed here.  Repeated diagnostic calls have no temporal effect.
"""

import torch

from isaaclab_nav_task.terrains.room_obstacles import (
    pack_torch_polygons,
    torch_signed_distance_to_convex_polygons,
)


def _get_cache(env, asset_name, sensor_name):
    terrain = env.scene.terrain
    metadata = terrain.rough_preview_metadata
    robot = env.scene[asset_name]
    sensor = env.scene.sensors[sensor_name]
    position = robot.data.root_pos_w
    body_names = tuple(robot.body_names)
    sensor_names = tuple(sensor.body_names)
    key = (id(metadata), asset_name, sensor_name, position.device,
           position.dtype, body_names, sensor_names)
    cache = getattr(env, "_room_low_obstacle_cache", None)
    if cache is not None and cache["key"] == key:
        return cache, robot, sensor, terrain
    if not metadata or "low_obstacle_polygons" not in metadata[0]:
        raise ValueError("Room low-obstacle costs require explicit low_obstacle_polygons metadata.")
    polygons = metadata[0]["low_obstacle_polygons"]
    # Every tile is a translated copy of this immutable room.  Catch accidentally
    # mixing another room/table rather than silently evaluating it as tile zero.
    signature = tuple((p["prim"], float(p["min_z"]), float(p["max_z"])) for p in polygons)
    for tile in metadata[1:]:
        other = tile.get("low_obstacle_polygons", ())
        if tuple((p["prim"], float(p["min_z"]), float(p["max_z"])) for p in other) != signature:
            raise ValueError("Low-obstacle costs require the same ordered obstacle geometry in every room tile.")
    selected, segment_for_link, leg_for_link, segment_start, segment_end = [], [], [], [], []
    for leg, side in enumerate(("left", "right")):
        hip, knee = side + "_hip_pitch_link", side + "_knee_link"
        ankle = side + "_ankle_roll_link"
        for name in (hip, knee, ankle):
            if name not in body_names:
                raise ValueError("Low-obstacle leg geometry requires G1 body: " + name)
        segment_start.extend((body_names.index(hip), body_names.index(knee)))
        segment_end.extend((body_names.index(knee), body_names.index(ankle)))
        # Ankle/foot forces are deliberately excluded: ordinary floor/stair foot
        # contacts must never be interpreted as obstacle collisions.
        for suffix in ("hip_pitch_link", "hip_roll_link", "hip_yaw_link", "knee_link"):
            name = side + "_" + suffix
            if name not in body_names:
                continue
            if name not in sensor_names:
                raise ValueError("Low-obstacle contact sensor is missing body: " + name)
            selected.append(sensor_names.index(name))
            segment_for_link.append(2 * leg + (suffix == "knee_link"))
            leg_for_link.append(leg)
    cache = dict(key=key, empty=not polygons,
                 selected=torch.tensor(selected, device=position.device, dtype=torch.long),
                 segment_for_link=torch.tensor(segment_for_link, device=position.device, dtype=torch.long),
                 leg_for_link=torch.tensor(leg_for_link, device=position.device, dtype=torch.long),
                 segment_start=torch.tensor(segment_start, device=position.device, dtype=torch.long),
                 segment_end=torch.tensor(segment_end, device=position.device, dtype=torch.long),
                 samples=torch.linspace(0., 1., 5, device=position.device, dtype=position.dtype))
    if polygons:
        cache["polygons"] = pack_torch_polygons(polygons, device=position.device, dtype=position.dtype)
    env._room_low_obstacle_cache = cache
    return cache, robot, sensor, terrain


@torch.no_grad()
def room_low_obstacle_diagnostics(
    env, asset_name="robot", sensor_name="contact_forces", threshold=5.0,
    geometry_margin=0.12, safe_distance=0.40, strong_distance=0.25,
):
    """Return per-environment costs/events without advancing any simulation state.

    Candidate defaults are in metres/Newtons and require empirical calibration.
    ``leg_contact_cost`` is bounded [0,1]: each leg uses the largest non-foot
    force severity and the two legs are averaged.  ``leg_collision`` is the
    thresholded *geometrically attributed* event, not contact-pair ground truth.
    ``clearance_cost`` is bounded [0,1], zero at >=40 cm from the actual low
    obstacle projection, >=0.5 inside 25 cm, and 1 inside its XY footprint.
    It is evaluated on every step, so lingering near an obstacle keeps costing.
    """
    if threshold <= 0 or geometry_margin <= 0 or not 0 < strong_distance < safe_distance:
        raise ValueError("Need positive force/margin and 0 < strong_distance < safe_distance.")
    cache, robot, sensor, terrain = _get_cache(env, asset_name, sensor_name)
    position = robot.data.root_pos_w
    n, device, dtype = position.shape[0], position.device, position.dtype
    zeros = torch.zeros(n, device=device, dtype=dtype)
    if cache["empty"]:
        return dict(leg_contact_cost=zeros, clearance_cost=zeros.clone(),
                    leg_collision=zeros.bool(), leg_collision_count=zeros.long(),
                    near_low_obstacle=zeros.bool(), root_low_obstacle_distance=zeros + float("inf"),
                    leg_low_obstacle_distance=torch.full((n, 2), float("inf"), device=device, dtype=dtype),
                    nonfoot_leg_force_max=zeros.clone())
    origins = terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]
    local_root = position - origins
    packed = cache["polygons"]

    # G1's knee body origin is above its shin collision geometry.  Query the
    # actual hip->knee and knee->ankle segments rather than only that origin.
    body_pos = robot.data.body_pos_w
    start = body_pos[:, cache["segment_start"]] - origins[:, None, :]
    end = body_pos[:, cache["segment_end"]] - origins[:, None, :]
    points = start[:, :, None, :] + (end - start)[:, :, None, :] * cache["samples"][None, None, :, None]
    flat = points.flatten(1, 2)
    xy_distance = torch_signed_distance_to_convex_polygons(flat[..., :2], packed).clamp_min(0.)
    z = flat[..., 2, None]
    z_gap = torch.maximum(packed["min_z"] - z, z - packed["max_z"]).clamp_min(0.)
    distance_3d = torch.sqrt(xy_distance.square() + z_gap.square())
    attribution = bool(getattr(getattr(env, "cfg", None), "navigation_failure_diagnostics", False))
    if attribution:
        point_distance, point_polygon = distance_3d.min(-1)
        segment_distance, sample_index = point_distance.view(n, 4, 5).min(-1)
        segment_polygon = point_polygon.view(n, 4, 5).gather(-1, sample_index[..., None]).squeeze(-1)
    else:
        segment_distance = distance_3d.amin(-1).view(n, 4, 5).amin(-1)
    segment_near = segment_distance <= geometry_margin
    forces = sensor.data.net_forces_w_history[:, :, cache["selected"], :].norm(dim=-1).amax(dim=1)
    geometric_gate = segment_near[:, cache["segment_for_link"]]
    link_collision = (forces > threshold) & geometric_gate
    severity = ((forces - threshold) / threshold).clamp(0., 1.).square() * geometric_gate
    leg_scores = torch.stack([severity[:, cache["leg_for_link"] == leg].amax(-1) for leg in (0, 1)], -1)
    leg_events = torch.stack([link_collision[:, cache["leg_for_link"] == leg].any(-1) for leg in (0, 1)], -1)

    root_xy_distance = torch_signed_distance_to_convex_polygons(local_root[:, :2], packed)
    default = robot.data.default_root_state
    standing_height = default[2] if default.ndim == 1 else default[:, 2]
    # Match the room pose convention (+5 cm reset lift).  An elevated platform
    # above a ground obstacle is not a collision corridor on that floor.
    support_z = local_root[:, 2] - standing_height - 0.05
    same_floor = ((support_z[:, None] >= packed["min_z"] - 0.30)
                  & (support_z[:, None] <= packed["max_z"] + 0.05))
    root_distance = torch.where(same_floor, root_xy_distance, float("inf")).amin(-1)
    # Piecewise quadratic: low cost starts outside 25 cm and rises to a strong,
    # bounded cost closer to the obstacle.  Negative signed distance means inside.
    outer = .5 * ((safe_distance - root_distance) / (safe_distance - strong_distance)).clamp(0., 1.).square()
    inner = .5 + .5 * (1. - root_distance.clamp_min(0.) / strong_distance).clamp(0., 1.).square()
    clearance_cost = torch.where(root_distance < strong_distance, inner, outer)
    result = dict(leg_contact_cost=leg_scores.mean(-1), clearance_cost=clearance_cost,
                leg_collision=leg_events.any(-1), leg_collision_count=leg_events.sum(-1),
                near_low_obstacle=root_distance < safe_distance,
                root_low_obstacle_distance=root_distance,
                leg_low_obstacle_distance=segment_distance.view(n, 2, 2).amin(-1),
                nonfoot_leg_force_max=forces.amax(-1))
    if attribution:
        distances = torch.where(link_collision, segment_distance[:, cache["segment_for_link"]], float("inf"))
        closest, link = distances.min(-1)
        polygon = segment_polygon[:, cache["segment_for_link"]].gather(-1, link[:, None]).squeeze(-1)
        result["leg_obstacle_index"] = torch.where(torch.isfinite(closest), polygon, -1)
    return result


def room_low_obstacle_leg_contact(
    env, asset_name="robot", sensor_name="contact_forces", threshold=5.0,
    geometry_margin=0.12, safe_distance=0.40, strong_distance=0.25,
):
    """Nonnegative [0,1] cost; suggested initial reward weight is -2 (candidate)."""
    return _cost_diagnostics(env, dict(asset_name=asset_name, sensor_name=sensor_name,
        threshold=threshold, geometry_margin=geometry_margin, safe_distance=safe_distance,
        strong_distance=strong_distance))["leg_contact_cost"]


def room_low_obstacle_clearance(
    env, asset_name="robot", sensor_name="contact_forces", threshold=5.0,
    geometry_margin=0.12, safe_distance=0.40, strong_distance=0.25,
):
    """Nonnegative [0,1] cost; suggested initial reward weight is -0.5 (candidate)."""
    return _cost_diagnostics(env, dict(asset_name=asset_name, sensor_name=sensor_name,
        threshold=threshold, geometry_margin=geometry_margin, safe_distance=safe_distance,
        strong_distance=strong_distance))["clearance_cost"]


def _cost_diagnostics(env, kwargs):
    """Share geometry work between reward terms within one environment step.

    Public diagnostics deliberately bypass this result cache: GUI/evaluation can
    inspect a pose before or after stepping without accidentally reading an older
    snapshot.  Cache invalidation includes reset-buffer version and metadata ID.
    """
    step = getattr(env, "common_step_counter", None)
    if step is None:
        return room_low_obstacle_diagnostics(env, **kwargs)
    episodes = getattr(env, "episode_length_buf", None)
    try:
        episode_version = getattr(episodes, "_version", None)
    except RuntimeError:  # Tensors created in inference_mode have no version counter.
        episode_version = None
    key = (step, episode_version,
           id(env.scene.terrain.rough_preview_metadata), tuple(sorted(kwargs.items())))
    cached = getattr(env, "_room_low_obstacle_step_costs", None)
    if cached is None or cached[0] != key:
        cached = (key, room_low_obstacle_diagnostics(env, **kwargs))
        env._room_low_obstacle_step_costs = cached
    return cached[1]


def room_low_obstacle_cached_diagnostics(env):
    """Read this step's reward snapshot, or None if costs have not run this step.

    RewardManager computes before automatic episode resets.  Reading this cache
    after ``env.step`` preserves a terminal collision that a freshly reset pose
    would erase.  The caller must associate it with the task IDs saved before the
    step.  This accessor never computes or changes a cache/command/tracker, and
    deliberately ignores reset-buffer versions when retrieving that snapshot.
    Treat the returned tensors as read-only.
    """
    cached = getattr(env, "_room_low_obstacle_step_costs", None)
    if cached is None or cached[0][0] != getattr(env, "common_step_counter", None):
        return None
    return cached[1]
