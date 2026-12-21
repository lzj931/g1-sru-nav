"""Current-pose stair regions for the room simulation; no Isaac imports.

The task must publish precise ``stair_flights`` in every tile's navigation
metadata. This provider never changes a command, reward, robot pose, or goal.
Only its own tracker on the goal command is updated. It is a simulation region
provider, not a deployment detector or an emergency-stop controller.
"""

import torch


_APPROACH_LENGTH = 0.90
_SIDE_MARGIN = 0.15
_BODY_TRANSITION = 0.15
_CLEAR_DISTANCE = 0.30
_HEIGHT_TOLERANCE = 0.22
_DIRECTION_COSINE = 0.866
_GOAL_MARKER_HEIGHT = 0.50


def _new_tracker(metadata, num_envs, device):
    """Validate the small static flight table once, before moving it to GPU."""
    if not metadata or not metadata[0].get("stair_flights"):
        raise ValueError("Room stair regions require explicit stair_flights metadata.")
    flight_ids = [flight["id"] for flight in metadata[0]["stair_flights"]]
    if len(set(flight_ids)) != len(flight_ids):
        raise ValueError("Room stair flight IDs must be unique within each tile.")
    rows = []
    for tile in metadata:
        flights = tile.get("stair_flights", ())
        if [flight["id"] for flight in flights] != flight_ids:
            raise ValueError("Every room tile must publish the same ordered flight IDs.")
        rows.append([
            [*flight["axis"], *flight["entry_xy"], *flight["exit_xy"],
             flight["half_width"], flight["low_z"], flight["high_z"],
             flight.get("surface_min_z", min(flight["low_z"], flight["high_z"])),
             flight.get("surface_max_z", max(flight["low_z"], flight["high_z"]))]
            for flight in flights
        ])
    geometry = torch.tensor(rows, dtype=torch.float64)
    if geometry.ndim != 3 or geometry.shape[2] != 11 or not torch.isfinite(geometry).all():
        raise ValueError("Room stair flight geometry must be finite 2-D axes and endpoints.")
    axes = geometry[..., :2]
    delta = geometry[..., 4:6] - geometry[..., 2:4]
    lengths = (delta * axes).sum(-1)
    lateral = delta[..., 0] * axes[..., 1] - delta[..., 1] * axes[..., 0]
    if (not ((axes.square().sum(-1) - 1.0).abs() <= 1e-3).all()
            or not (lengths > 0).all()
            or not (lateral.abs() <= 0.02).all()
            or not (geometry[..., 6] > _SIDE_MARGIN).all()
            or not (geometry[..., 8] >= geometry[..., 7]).all()
            or not (geometry[..., 9] <= geometry[..., 7:9].amin(-1)).all()
            or not (geometry[..., 10] >= geometry[..., 7:9].amax(-1)).all()):
        raise ValueError("Room flights need unit axes, aligned endpoints, width and consistent surface heights.")
    return {
        "flight_idx": torch.full((num_envs,), -1, dtype=torch.long, device=device),
        "direction": torch.zeros(num_envs, dtype=torch.int8, device=device),
        "entered": torch.zeros(num_envs, dtype=torch.bool, device=device),
        "geometry": geometry.to(device=device, dtype=torch.float32),
        "metadata_identity": id(metadata),
        "flight_ids": tuple(flight_ids),
    }


def _forget(tracker, mask):
    tracker["flight_idx"].masked_fill_(mask, -1)
    tracker["direction"].masked_fill_(mask, 0)
    tracker["entered"].masked_fill_(mask, False)


@torch.no_grad()
def room_stair_regions(env):
    """Return approach/on_stairs/exit_clear boolean tensors of shape ``(N,)``.

    An available planner tangent determines entry intent. Only when the tangent
    is absent/degenerate do we fall back to a goal on the opposite-height side.
    Heading gates entry; it never revokes an entered flight. Whole-body exit
    needs 30 cm beyond the destination boundary and the destination height.
    The tracker survives mask flicker and the governor's smooth release.
    """
    terrain = env.scene.terrain
    command = env.command_manager.get_term("robot_goal")
    robot = env.scene[command.cfg.asset_name]
    position = robot.data.root_pos_w
    device, num_envs = position.device, position.shape[0]
    metadata = terrain.rough_preview_metadata
    tracker = getattr(command, "_room_stair_tracking", None)
    if (tracker is None or tracker.get("metadata_identity") != id(metadata)
            or tracker["flight_idx"].shape != (num_envs,)
            or tracker["flight_idx"].device != device):
        tracker = _new_tracker(metadata, num_envs, device)
        command._room_stair_tracking = tracker

    _forget(tracker, env.episode_length_buf == 0)
    num_cols = terrain.terrain_origins.shape[1]
    tile_ids = terrain.terrain_levels * num_cols + terrain.terrain_types
    origins = terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]
    table = tracker["geometry"][tile_ids]
    axes, entries, exits = table[..., :2], table[..., 2:4], table[..., 4:6]
    widths, low_z, high_z = table[..., 6], table[..., 7], table[..., 8]
    surface_min, surface_max = table[..., 9], table[..., 10]
    lengths = ((exits - entries) * axes).sum(-1)
    local_xy = position[:, :2] - origins[:, :2]
    relative = local_xy[:, None, :] - entries
    along = (relative * axes).sum(-1)
    across = (relative[..., 0] * axes[..., 1] - relative[..., 1] * axes[..., 0]).abs()

    default_root = robot.data.default_root_state
    base_height = default_root[2] if default_root.ndim == 1 else default_root[:, 2]
    surface_z = position[:, 2] - origins[:, 2] - base_height - 0.05
    quaternion = robot.data.root_quat_w
    quaternion_norm = quaternion.square().sum(-1).sqrt()
    quaternion = quaternion / quaternion_norm.clamp_min(1e-8)[:, None]
    w, x, y, z = quaternion.unbind(-1)  # Isaac Lab's root quaternion is wxyz.
    yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y.square() + z.square()))
    heading = torch.stack((yaw.cos(), yaw.sin()), -1)
    heading_cosine = (heading[:, None, :] * axes).sum(-1)
    state_valid = torch.isfinite(position).all(-1) & torch.isfinite(quaternion).all(-1) & (quaternion_norm > 1e-8)

    tangent = getattr(command, "path_tangent_world", None)
    if tangent is None:
        tangent = torch.zeros((num_envs, 2), dtype=position.dtype, device=device)
    tangent = tangent[:, :2]
    tangent_length = tangent.square().sum(-1).sqrt()
    tangent_valid = torch.isfinite(tangent).all(-1) & (tangent_length > 1e-6)
    tangent_unit = torch.nan_to_num(tangent / tangent_length.clamp_min(1e-6)[:, None])
    tangent_cosine = (tangent_unit[:, None, :] * axes).sum(-1)

    goal = getattr(command, "goal_position_world", None)
    fallback_up = torch.zeros_like(along, dtype=torch.bool)
    fallback_down = torch.zeros_like(along, dtype=torch.bool)
    if goal is not None:
        goal_relative = goal[:, None, :2] - origins[:, None, :2] - entries
        goal_along = (goal_relative * axes).sum(-1)
        goal_z = goal[:, 2] - origins[:, 2] - _GOAL_MARKER_HEIGHT
        fallback_up = (goal_along >= lengths) & ((goal_z[:, None] - high_z).abs() <= _HEIGHT_TOLERANCE)
        fallback_down = (goal_along <= 0) & ((goal_z[:, None] - low_z).abs() <= _HEIGHT_TOLERANCE)
    up_intent = (tangent_valid[:, None] & (tangent_cosine >= _DIRECTION_COSINE)) | (~tangent_valid[:, None] & fallback_up)
    down_intent = (tangent_valid[:, None] & (tangent_cosine <= -_DIRECTION_COSINE)) | (~tangent_valid[:, None] & fallback_down)
    centered = across <= widths - _SIDE_MARGIN
    up_ready = (centered & (along >= -_APPROACH_LENGTH) & (along <= 0)
                & ((surface_z[:, None] - low_z).abs() <= _HEIGHT_TOLERANCE)
                & (heading_cosine >= _DIRECTION_COSINE) & up_intent & state_valid[:, None])
    down_ready = (centered & (along >= lengths) & (along <= lengths + _APPROACH_LENGTH)
                  & ((surface_z[:, None] - high_z).abs() <= _HEIGHT_TOLERANCE)
                  & (heading_cosine <= -_DIRECTION_COSINE) & down_intent & state_valid[:, None])

    # Nearest eligible entrance wins; +1 means up, -1 means down.
    candidates = torch.stack((up_ready, down_ready), -1)
    distances = torch.stack((along.abs(), (along - lengths).abs()), -1)
    scores = torch.where(candidates, distances, torch.full_like(distances, float("inf")))
    choice = scores.flatten(1).argmin(-1)
    acquire = (tracker["flight_idx"] < 0) & candidates.flatten(1).any(-1)
    tracker["flight_idx"] = torch.where(acquire, choice // 2, tracker["flight_idx"])
    chosen_direction = torch.where(choice % 2 == 0, 1, -1).to(torch.int8)
    tracker["direction"] = torch.where(acquire, chosen_direction, tracker["direction"])

    rows = torch.arange(num_envs, device=device)
    indices = tracker["flight_idx"].clamp_min(0)
    locked = tracker["flight_idx"] >= 0
    selected_along, selected_length = along[rows, indices], lengths[rows, indices]
    selected_low, selected_high = low_z[rows, indices], high_z[rows, indices]
    upward = tracker["direction"] > 0
    on_stairs = (locked & state_valid & (across[rows, indices] <= widths[rows, indices])
                 & (selected_along >= -_BODY_TRANSITION)
                 & (selected_along <= selected_length + _BODY_TRANSITION)
                 & (surface_z >= surface_min[rows, indices] - _HEIGHT_TOLERANCE)
                 & (surface_z <= surface_max[rows, indices] + _HEIGHT_TOLERANCE))
    tracker["entered"] |= on_stairs
    approach = (locked & ~tracker["entered"]
                & torch.where(upward, up_ready[rows, indices], down_ready[rows, indices]))
    destination_height = torch.where(upward, selected_high, selected_low)
    destination_passed = torch.where(upward, selected_along - selected_length, -selected_along)
    exit_clear = (locked & tracker["entered"] & state_valid
                  & (destination_passed >= _CLEAR_DISTANCE)
                  & ((surface_z - destination_height).abs() <= _HEIGHT_TOLERANCE))

    governor = env.action_manager.get_term("velocity_command").stair_velocity_governor
    # Do not erase exit_clear while confirmation or a smooth release is active.
    finished = exit_clear & ~governor.active
    cancelled_before_entry = locked & ~tracker["entered"] & ~approach & ~governor.active
    _forget(tracker, finished | cancelled_before_entry)
    return {"approach": approach, "on_stairs": on_stairs, "exit_clear": exit_clear}
