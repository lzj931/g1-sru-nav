"""Low-obstacle avoidance feedback, isolated from the original room profile.

Geometry is privileged TRAINING feedback, never an actor input.  Enabled G1 USD
colliders are enclosed by conservative link-local spheres/capsules.  Low-room
objects are convex XY prisms, so these are *geometric proxies*, not contact-pair
ground truth.  In particular a diagonal brace's empty underside may be filled.
Floor and walkable-stair primitives are absent from the obstacle table.

During a gate-bypass task, the target low pieces additionally reserve a 27.5 cm
root-centre corridor in XY, regardless of foot lift.  This task-specific rule
discourages stepping over the board; it is never applied to a stair task.
The opt-in pure-avoidance profile additionally reserves XY space around *every*
near-ground obstacle at or below its configured 30 cm limit on every task,
including ordinary ground goals and non-target obstacles, regardless of foot lift.
Explicitly designated obstacle assemblies also reserve their entire footprint,
including retained stair platforms above that height limit.
This uses the same packed geometry; it does not alter collisions or actor inputs.

Reward snapshots are computed once before automatic reset.  Only private reward
history changes; commands, stair trackers, actions and observations are untouched.
"""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

import torch

from . import room_low_obstacle_rewards as v1
from isaaclab_nav_task.terrains.room_obstacles import (
    pack_torch_polygons,
    torch_signed_distance_to_convex_polygons,
)


MODEL_PATH = Path(__file__).with_name("g1_collision_geometry.json")
SOFT_CLEARANCE = 0.12  # default metres beyond the conservative envelope
TARGET_ROOT_RADIUS = 0.275  # metres; only the current gate-bypass task
CAPSULE_SAMPLES = 9
SWEEP_SAMPLES = 3
ARM_CAPSULE_SAMPLES = 5
# Conservative link-centreline radii for the frozen G1 arm controller.  These
# are training-time clearance proxies; contact termination still comes from
# the simulator contact sensor.
ARM_SEGMENT_RADII = (0.14, 0.12, 0.10, 0.13)


@lru_cache(maxsize=1)
def _collision_model():
    model = json.loads(MODEL_PATH.read_text(encoding="utf-8"))
    if model["units"] != "m" or model["quaternion_order"] != "wxyz":
        raise ValueError("G1 avoidance geometry must be link-local metres and wxyz.")
    return model


def _quat_apply(quaternion, vector):
    """Rotate link-local vectors with Isaac Lab's scalar-first world quaternion."""
    xyz = quaternion[..., 1:]
    twice_cross = 2.0 * torch.cross(xyz, vector, dim=-1)
    return vector + quaternion[..., :1] * twice_cross + torch.cross(xyz, twice_cross, dim=-1)


def _find_body_index(body_names, candidates, label, fallback_prefix=None):
    for name in candidates:
        if name in body_names:
            return body_names.index(name)
    prefix = fallback_prefix or candidates[0].removesuffix("_link")
    matches = [i for i, name in enumerate(body_names)
               if name.startswith(prefix) and name.endswith("_link")]
    if matches:
        return matches[0]
    raise ValueError("G1 arm clearance requires body: " + label)


def _arm_segments(body_names):
    """Return conservative shoulder/elbow/wrist centreline segments."""
    starts, ends = [], []
    for side in ("left", "right"):
        shoulder = _find_body_index(
            body_names,
            (f"{side}_shoulder_pitch_link", f"{side}_shoulder_roll_link",
             f"{side}_shoulder_yaw_link"),
            f"{side}_shoulder_*_link", fallback_prefix=f"{side}_shoulder")
        elbow = _find_body_index(body_names, (f"{side}_elbow_link",), f"{side}_elbow_link")
        wrist = _find_body_index(body_names, (f"{side}_wrist_yaw_link",), f"{side}_wrist_yaw_link")
        # Shoulder sphere, upper-arm capsule, forearm capsule, wrist/hand sphere.
        starts.extend((shoulder, shoulder, elbow, wrist))
        ends.extend((shoulder, elbow, wrist, wrist))
    return starts, ends


def _geometry_cache(env):
    base, robot, sensor, terrain = v1._get_cache(env, "robot", "contact_forces")
    cached = getattr(env, "_room_low_obstacle_v2_geometry", None)
    if cached is not None and cached["key"] == base["key"]:
        return cached, robot, terrain, base
    position = robot.data.root_pos_w
    body_names = tuple(robot.body_names)
    model = _collision_model()
    points, radii, indices, feet = [], [], [], []

    def capsule(name, start, end, radius):
        start = torch.tensor(start, dtype=torch.float64)
        end = torch.tensor(end, dtype=torch.float64)
        length = float((end - start).norm())
        count = CAPSULE_SAMPLES if length > 1e-9 else 1
        # Every point on the centreline is within half a sampling interval of a
        # sample. Subtracting that extra radius makes the proxy conservative.
        guard = length / (2.0 * (count - 1)) if count > 1 else 0.0
        for alpha in torch.linspace(0., 1., count):
            points.append((start + alpha * (end - start)).tolist())
            radii.append(float(radius) + guard)
            indices.append(body_names.index(name))
            feet.append(name.endswith("ankle_roll_link"))

    for name, shape in model["bodies"].items():
        if name not in robot.body_names:
            raise ValueError("G1 low-obstacle v2 is missing collision body: " + name)
        if name.endswith("ankle_roll_link"):
            lower, upper = shape["bounds_min"], shape["bounds_max"]
            centre = [(a + b) * .5 for a, b in zip(lower, upper)]
            half_y, half_z = (upper[1] - lower[1]) * .5, (upper[2] - lower[2]) * .5
            # This capsule encloses the complete enabled box + toe/heel spheres,
            # including pitch and roll. It is deliberately larger than the USD.
            capsule(name, [lower[0], centre[1], centre[2]],
                    [upper[0], centre[1], centre[2]], (half_y**2 + half_z**2)**.5)
        elif shape["capsules"]:
            for item in shape["capsules"]:
                capsule(name, item["start"], item["end"], item["recommended_radius_with_margin"])
        else:
            lower, upper = shape["bounds_min"], shape["bounds_max"]
            centre = [(a + b) * .5 for a, b in zip(lower, upper)]
            radius = sum(((b - a) * .5)**2 for a, b in zip(lower, upper))**.5
            capsule(name, centre, centre, radius)
    if not any(feet) or all(feet):
        raise ValueError("G1 avoidance geometry must include feet and non-foot bodies.")
    polygons = terrain.rough_preview_metadata[0]["low_obstacle_polygons"]
    groups = terrain.rough_preview_metadata[0].get("low_obstacle_groups", ())
    masks = [[polygon["prim"] in group["prims"] for polygon in polygons] for group in groups]
    # The composite upper-body reward also sees obstacles that aren't part of
    # the low-obstacle/forced-bypass rules. Reuse the low-distance results and
    # query only the remaining obstacles when the full table contains the low table.
    all_polygons = terrain.rough_preview_metadata[0].get("obstacle_polygons", polygons)
    low_ids = {id(polygon) for polygon in polygons}
    arm_includes_low = low_ids.issubset(id(polygon) for polygon in all_polygons)
    arm_only_polygons = [polygon for polygon in all_polygons
                         if not arm_includes_low or id(polygon) not in low_ids]
    arm_polygons = (pack_torch_polygons(arm_only_polygons, device=position.device, dtype=position.dtype)
                    if arm_only_polygons else None)
    front_polygons = None if base["empty"] else base["polygons"]
    if all_polygons and getattr(getattr(env, "cfg", None), "room_avoidance_front_all_obstacles", False):
        front_polygons = pack_torch_polygons(all_polygons, device=position.device, dtype=position.dtype)
    arm_start, arm_end = _arm_segments(body_names)
    cached = dict(key=base["key"],
        local_points=torch.tensor(points, device=position.device, dtype=position.dtype),
        radii=torch.tensor(radii, device=position.device, dtype=position.dtype),
        body_indices=torch.tensor(indices, device=position.device, dtype=torch.long),
        feet=torch.tensor(feet, device=position.device, dtype=torch.bool),
        arm_segment_start=torch.tensor(arm_start, device=position.device, dtype=torch.long),
        arm_segment_end=torch.tensor(arm_end, device=position.device, dtype=torch.long),
        arm_radii=torch.tensor(ARM_SEGMENT_RADII * 2, device=position.device, dtype=position.dtype),
        arm_polygons=arm_polygons, arm_includes_low=arm_includes_low, front_polygons=front_polygons,
        group_indices={group["id"]: i for i, group in enumerate(groups)},
        group_masks=torch.tensor(masks, device=position.device, dtype=torch.bool).reshape(len(groups), len(polygons)))
    if getattr(getattr(env, 'cfg', None), 'arm_sweep_enabled', False):
        cached['wrists'] = cached['arm_segment_end'][[3, 7]]
        cached['hand_offset'] = position.new_tensor([.10, 0., 0.])
        cached['arm_radii'] = torch.cat((cached['arm_radii'], position.new_full((2,), .09)))
    env._room_low_obstacle_v2_geometry = cached
    return cached, robot, terrain, base


def _poses(env, cached, robot, terrain):
    indices = cached["body_indices"]
    origins = terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]
    quaternion = robot.data.body_quat_w[:, indices]
    local = cached["local_points"].unsqueeze(0).expand_as(quaternion[..., 1:])
    points = robot.data.body_pos_w[:, indices] + _quat_apply(quaternion, local) - origins[:, None]
    arm_start = robot.data.body_pos_w[:, cached["arm_segment_start"]] - origins[:, None]
    arm_end = robot.data.body_pos_w[:, cached["arm_segment_end"]] - origins[:, None]
    if 'wrists' in cached:
        wrists = cached['wrists']
        wrist_q = robot.data.body_link_quat_w[:, wrists]
        hand = robot.data.body_link_pos_w[:, wrists] - origins[:, None]
        hand = hand + _quat_apply(wrist_q, cached['hand_offset'].expand_as(hand))
        arm_start = torch.cat((arm_start, hand), 1)
        arm_end = torch.cat((arm_end, hand), 1)
    alpha = torch.linspace(0., 1., ARM_CAPSULE_SAMPLES,
                           device=points.device, dtype=points.dtype)
    arm_points = (arm_start[:, :, None, :]
                  + alpha[None, None, :, None] * (arm_end - arm_start)[:, :, None, :])
    return points, robot.data.root_pos_w - origins, arm_points


def _prism_distance(points, packed):
    planar = torch_signed_distance_to_convex_polygons(points[..., :2], packed)
    z = points[..., 2, None]
    vertical = torch.maximum(packed["min_z"] - z, z - packed["max_z"])
    outside = torch.sqrt(planar.clamp_min(0.).square() + vertical.clamp_min(0.).square())
    return outside + torch.maximum(planar, vertical).clamp_max(0.)


def _target_bypass_distance(env, cached, packed, roots, *, planar_distances=None, return_index=False):
    n = roots.shape[0]
    if not cached["group_indices"] or packed["edges_a"].shape[0] == 0:
        empty = roots.new_full((n,), float("inf"))
        return (empty, torch.full((n,), -1, device=roots.device, dtype=torch.long)) if return_index else empty
    command = env.command_manager.get_term("robot_goal")
    sampler = getattr(command, "_position_sampler", None)
    routes = getattr(sampler, "active_routes", {})
    selection = [cached["group_indices"].get(routes.get(i, {}).get("obstacle_id"), -1)
                 if routes.get(i, {}).get("task") == "low_obstacle" else -1 for i in range(n)]
    selection = torch.tensor(selection, device=roots.device, dtype=torch.long)
    mask = cached["group_masks"][selection.clamp_min(0)] & (selection[:, None] >= 0)
    distances = (torch_signed_distance_to_convex_polygons(roots[..., :2], packed)
                 if planar_distances is None else planar_distances)
    # roots can be (N,T,3) for a linear cross-frame sweep.
    if roots.ndim == 3:
        mask = mask[:, None, :]
    distances = torch.where(mask, distances, float("inf"))
    if return_index:
        distances, polygon = distances.min(-1)
        if roots.ndim == 3:
            distances, sample = distances.min(-1)
            polygon = polygon.gather(-1, sample[:, None]).squeeze(-1)
        return distances - TARGET_ROOT_RADIUS, torch.where(torch.isfinite(distances), polygon, -1)
    distances = distances.amin(-1) - TARGET_ROOT_RADIUS
    return distances.amin(-1) if roots.ndim == 3 else distances


def _all_low_bypass_distance(env, cached, packed, roots, *, planar_distances, return_index=False):
    """Reserve root XY around low objects and explicit whole-assembly obstacles.

    The static room floor is z=0 in local coordinates. Positive max_z rejects
    geometry entirely beneath the floor; epsilon admits authored 30cm boards
    whose float32 vertex height is a few ulps above the configured boundary.
    Feet lifted above a board and an unrelated/currently absent route target do
    not exempt it. Walkable stairs and floors are absent from this table; stairs
    explicitly authored as bypass obstacles include their taller platforms.
    """
    cfg = env.cfg
    height = float(getattr(cfg, "room_avoidance_low_height_limit", .30))
    reserve = float(getattr(cfg, "room_avoidance_root_reserve", TARGET_ROOT_RADIUS))
    if not math.isfinite(height) or not 0. < height <= .35:
        raise ValueError("All-low bypass height must be finite and lie in (0, .35] m; "
                         "ordinary low primitives have a .35 m ceiling.")
    if not math.isfinite(reserve) or reserve <= 0.:
        raise ValueError("All-low bypass root reserve must be positive and finite.")
    signature = (height, reserve, id(packed))
    if cached.get("all_low_bypass_signature") != signature:
        low = ((packed["max_z"] > 1e-6)
               & (packed["max_z"] <= height + 1e-6))
        forced = packed.get("forced_bypass_mask", torch.zeros_like(low))
        cached["all_low_bypass_mask"] = low | forced
        cached["all_low_bypass_signature"] = signature
    distances = torch.where(cached["all_low_bypass_mask"], planar_distances, float("inf"))
    if return_index:
        raw, polygon = distances.min(-1)
        if roots.ndim == 3:
            raw, sample = raw.min(-1)
            polygon = polygon.gather(-1, sample[:, None]).squeeze(-1)
        return raw, raw - reserve, torch.where(torch.isfinite(raw), polygon, -1)
    raw = distances.amin(-1)
    if roots.ndim == 3:
        raw = raw.amin(-1)
    return raw, raw - reserve


def _soft_clearance(env):
    """Configure reward shaping only; the physical/strict boundary stays fixed."""
    value = getattr(getattr(env, "cfg", None), "room_avoidance_soft_clearance", SOFT_CLEARANCE)
    try:
        clearance = float(value)
    except (TypeError, ValueError):
        raise ValueError("Avoidance soft clearance must be positive and finite.") from None
    if isinstance(value, bool) or not math.isfinite(clearance) or clearance <= 0.:
        raise ValueError("Avoidance soft clearance must be positive and finite.")
    return clearance


def _front_clearance(env, root, robot, packed, *, lookahead_m=0.8, root_reserve=TARGET_ROOT_RADIUS):
    """Estimate first obstacle clearance along the robot's forward ray.

    This is privileged training feedback. It is separate from
    ``minimum_clearance_m``: a side obstacle should not make the policy brake
    its forward command, while an obstacle directly ahead should.
    """
    n = root.shape[0]
    if packed["edges_a"].shape[0] == 0:
        return root.new_full((n,), float("inf"))

    quaternion = robot.data.root_quat_w
    yaw = torch.atan2(
        2.0 * (quaternion[:, 0] * quaternion[:, 3] + quaternion[:, 1] * quaternion[:, 2]),
        1.0 - 2.0 * (quaternion[:, 2].square() + quaternion[:, 3].square()),
    )
    forward = torch.stack((torch.cos(yaw), torch.sin(yaw)), dim=-1)

    # A short ray is enough for a braking gradient and keeps this diagnostic
    # cheap at larger environment counts. Signed distance handles obstacles
    # that intersect the ray; s + distance estimates the boundary position.
    samples = torch.linspace(0.0, float(lookahead_m), 9,
                             device=root.device, dtype=root.dtype)
    query = root[:, None, :2] + samples[None, :, None] * forward[:, None, :]
    signed = torch_signed_distance_to_convex_polygons(query, packed)

    bounds = packed["bounds_xy"]
    centres = (bounds[:, 0] + bounds[:, 1]) * 0.5
    half_extent = (bounds[:, 1] - bounds[:, 0]) * 0.5
    projection = ((centres[None] - root[:, None, :2]) * forward[:, None, :]).sum(-1)
    projected_radius = (half_extent[None, :, 0] * forward[:, None, 0].abs()
                        + half_extent[None, :, 1] * forward[:, None, 1].abs())
    lateral = ((centres[None] - root[:, None, :2])
               * torch.stack((-forward[:, 1], forward[:, 0]), dim=-1)[:, None]).sum(-1).abs()
    lateral_radius = (half_extent[None, :, 0] * forward[:, None, 1].abs()
                      + half_extent[None, :, 1] * forward[:, None, 0].abs())
    cfg = getattr(env, "cfg", None)
    half_width = float(getattr(cfg, "room_avoidance_front_half_width", root_reserve))
    in_front = ((projection + projected_radius >= -0.05)
                & (lateral <= lateral_radius + half_width))
    if getattr(cfg, "room_avoidance_front_all_obstacles", False):
        # Also test the world axes of the forward strip against the box. A long
        # wall behind the robot can overlap both robot axes when turned diagonally.
        start = root[:, :2] - 0.05 * forward
        span = half_width * forward.flip(-1).abs()
        in_front &= ((forward[:, None] > 0) | (bounds[None, :, 0] <= (start + span)[:, None])).all(-1)
        in_front &= ((forward[:, None] < 0) | (bounds[None, :, 1] >= (start - span)[:, None])).all(-1)

    approach_distance = samples[None, :, None] + signed.clamp_min(0.0)
    approach_distance = torch.where(in_front[:, None, :], approach_distance, float("inf"))
    return approach_distance.amin(dim=(1, 2)) - float(root_reserve)


def _diagnostics(env, *, base=None, previous_points=None, previous_root=None,
                 previous_arm_points=None):
    soft_clearance = _soft_clearance(env)
    cached, robot, terrain, original_cache = _geometry_cache(env)
    base = v1.room_low_obstacle_diagnostics(env) if base is None else base
    result = dict(base)
    points, root, arm_points = _poses(env, cached, robot, terrain)
    n = points.shape[0]
    attribution = bool(getattr(getattr(env, "cfg", None), "navigation_failure_diagnostics", False))
    if attribution:
        for name in ("body_obstacle_index", "foot_obstacle_index", "bypass_obstacle_index"):
            result[name] = torch.full((n,), -1, device=root.device, dtype=torch.long)
    forbid_all_low = bool(getattr(getattr(env, "cfg", None), "room_avoidance_forbid_all_low", False))
    all_low_raw = all_low_clearance = None
    arm = root.new_full((n,), float("inf"))
    arm_all = arm
    if 'wrists' in cached:
        segment_d = root.new_full((n, len(cached['arm_radii'])), float('inf'))
    if original_cache["empty"]:
        minimum = root.new_full((n,), float("inf"))
        body, foot, bypass = minimum, minimum.clone(), minimum.clone()
        if forbid_all_low:
            all_low_raw, all_low_clearance = minimum.clone(), minimum.clone()
    else:
        packed = original_cache["polygons"]
        if previous_points is None:
            query = points[:, None]
            radius = cached["radii"][None, None, :]
            roots = root
        else:
            alpha = torch.linspace(0., 1., SWEEP_SAMPLES, device=points.device, dtype=points.dtype)
            query = previous_points[:, None] + alpha[None, :, None, None] * (points - previous_points)[:, None]
            # Conservatively cover the linear sweep between policy samples. It
            # cannot reconstruct the true high-frequency curved foot trajectory.
            sweep_guard = (points - previous_points).norm(dim=-1) / (2. * (SWEEP_SAMPLES - 1))
            radius = cached["radii"][None, None, :] + sweep_guard[:, None]
            roots = previous_root[:, None] + alpha[None, :, None] * (root - previous_root)[:, None]
        distances = _prism_distance(query.flatten(1, 2), packed)
        if attribution:
            nearest, polygon = distances.min(-1)
            clearance = nearest.view(query.shape[:-1]) - radius
            polygon = polygon.view(query.shape[:-1])
            for label, mask in (("body", ~cached["feet"]), ("foot", cached["feet"])):
                witness = clearance[..., mask].flatten(1).argmin(-1)
                result[f"{label}_obstacle_index"] = polygon[..., mask].flatten(1).gather(
                    -1, witness[:, None]).squeeze(-1)
        else:
            clearance = distances.amin(-1).view(query.shape[:-1]) - radius
        del distances
        body = clearance[..., ~cached["feet"]].amin(dim=(-1, -2))
        foot = clearance[..., cached["feet"]].amin(dim=(-1, -2))
        # One root-to-polygon distance table serves the existing target rule
        # and the opt-in all-low rule; do not run another body/all-pairs query.
        planar = (torch_signed_distance_to_convex_polygons(roots[..., :2], packed)
                  if forbid_all_low else None)
        target_result = _target_bypass_distance(env, cached, packed, roots, planar_distances=planar,
                                                return_index=attribution)
        if attribution:
            bypass, result["bypass_obstacle_index"] = target_result
        else:
            bypass = target_result
        if forbid_all_low:
            all_result = _all_low_bypass_distance(
                env, cached, packed, roots, planar_distances=planar, return_index=attribution)
            if attribution:
                all_low_raw, all_low_clearance, all_polygon = all_result
                result["bypass_obstacle_index"] = torch.where(
                    all_low_clearance < bypass, all_polygon, result["bypass_obstacle_index"])
            else:
                all_low_raw, all_low_clearance = all_result

        if previous_arm_points is None:
            arm_query = arm_points[:, :, None, :, :]
            arm_radius = cached["arm_radii"][None, :, None, None]
        else:
            alpha = torch.linspace(0., 1., SWEEP_SAMPLES,
                                   device=arm_points.device, dtype=arm_points.dtype)
            arm_query = (previous_arm_points[:, :, None, :, :]
                         + alpha[None, None, :, None, None]
                         * (arm_points - previous_arm_points)[:, :, None, :, :])
            sweep_guard = ((arm_points - previous_arm_points).norm(dim=-1).amax(-1)
                           / (2. * (SWEEP_SAMPLES - 1)))
            arm_radius = (cached["arm_radii"][None, :, None, None]
                          + sweep_guard[:, :, None, None])
        arm_distances = _prism_distance(arm_query.flatten(1, -2), packed)
        nearest_arm = arm_distances.amin(-1).view(arm_query.shape[:-1])
        arm_margin = nearest_arm - arm_radius
        arm = arm_margin.amin(dim=(1, 2, 3))
        if cached["arm_includes_low"]:
            # The endpoint doesn't use the sweep's extra motion margin. This
            # makes adjacent snapshots comparable when estimating closing speed.
            current = nearest_arm[:, :, -1] - cached['arm_radii'][None, :, None]
            arm_all = current.amin(dim=(1, 2))
            if 'wrists' in cached:
                segment_d = current.amin(-1)
        if attribution:
            polygon = arm_distances.argmin(-1)
            witness = arm_margin.flatten(1).argmin(-1)
            result["arm_obstacle_index"] = polygon.reshape(n, -1).gather(
                -1, witness[:, None]).squeeze(-1)
    if cached["front_polygons"] is None:
        front = root.new_full((n,), float("inf"))
    else:
        root_reserve = float(getattr(getattr(env, "cfg", None),
                                     "room_avoidance_root_reserve", TARGET_ROOT_RADIUS))
        front = _front_clearance(env, root, robot, cached["front_polygons"], root_reserve=root_reserve)
    if cached["arm_polygons"] is not None:
        current_arm = _prism_distance(arm_points.flatten(1, 2), cached["arm_polygons"])
        current_arm = current_arm.amin(-1).view(arm_points.shape[:-1])
        extra = current_arm - cached['arm_radii'][None, :, None]
        extra_clearance = extra.amin(dim=(1, 2))
        if 'wrists' in cached:
            segment_d = torch.minimum(segment_d, extra.amin(-1))
        arm_all = torch.minimum(arm_all, extra_clearance)
    if 'wrists' in cached:
        result['arm_segment_clearance_m'] = segment_d

    minimum = torch.minimum(torch.minimum(body, foot), bypass)
    if forbid_all_low:
        minimum = torch.minimum(minimum, all_low_clearance)
        result.update(all_low_bypass_min_distance_m=all_low_raw,
                      all_low_bypass_clearance_m=all_low_clearance,
                      all_low_bypass_violation=all_low_clearance <= 0.)
    violation = minimum <= 0.
    reward_minimum = torch.minimum(minimum, arm)
    result.update(arm_clearance_m=arm, arm_clearance_all_m=arm_all, minimum_clearance_m=reward_minimum,
        body_low_clearance_m=body, foot_low_clearance_m=foot,
        front_clearance_m=front,
        target_bypass_clearance_m=bypass, target_bypass_violation=bypass <= 0.,
        geometry_violation=violation,
        geometry_clearance_cost=((soft_clearance - reward_minimum) / soft_clearance).clamp(0., 1.).square(),
        geometry_intrusion_cost=violation.to(root.dtype))
    return result, points, root


@torch.no_grad()
def room_low_obstacle_v2_diagnostics(env):
    """Current-pose geometry only; does not advance episode reward history."""
    return _diagnostics(env)[0]


@torch.no_grad()
def _snapshot(env):
    step = env.common_step_counter
    metadata_id = id(env.scene.terrain.rough_preview_metadata)
    cached = getattr(env, "_room_low_obstacle_v2_step", None)
    if cached is not None and cached[0] == (step, metadata_id):
        return cached[1]
    lengths = env.episode_length_buf
    history = getattr(env, "_room_low_obstacle_v2_history", None)
    cached_geometry, robot, terrain, _ = _geometry_cache(env)
    current_points, current_root, current_arm_points = _poses(env, cached_geometry, robot, terrain)
    if (history is None or history["metadata_id"] != metadata_id
            or history["lengths"].device != lengths.device or history["lengths"].shape != lengths.shape):
        reset = torch.ones_like(lengths, dtype=torch.bool)
        previous_points = previous_root = previous_arm_points = None
        history = dict(metadata_id=metadata_id, geometry=torch.zeros_like(reset), leg=torch.zeros_like(reset))
    else:
        reset = (lengths <= 1) | (lengths <= history["lengths"])
        previous_points = torch.where(reset[:, None, None], current_points, history["points"])
        previous_root = torch.where(reset[:, None], current_root, history["root"])
        previous_arm_points = torch.where(reset[:, None, None, None], current_arm_points,
                                          history["arm_points"])
    base = v1._cost_diagnostics(env, dict(asset_name="robot", sensor_name="contact_forces",
        threshold=5.0, geometry_margin=0.12, safe_distance=0.40, strong_distance=0.25))
    diagnostics, points, root = _diagnostics(env, base=base,
        previous_points=previous_points, previous_root=previous_root,
        previous_arm_points=previous_arm_points)
    arm_clearance = diagnostics["arm_clearance_all_m"]
    previous_arm_clearance = history.get("arm_clearance_all_m", arm_clearance)
    diagnostics["previous_arm_clearance_m"] = torch.where(reset, arm_clearance, previous_arm_clearance)
    if 'arm_segment_clearance_m' in diagnostics:
        segments = diagnostics['arm_segment_clearance_m']
        diagnostics['previous_arm_segment_clearance_m'] = torch.where(
            reset[:, None], segments, history.get('segments', segments))
        history['segments'] = segments.clone()
    current_violation = diagnostics["geometry_violation"] | diagnostics["leg_collision"]
    previous_violation = history.get("previous_violation", torch.zeros_like(reset)) & ~reset
    # In this installed Isaac Lab, command.compute (geodesic progress update)
    # runs AFTER reward.compute.  The next reward therefore publishes the last
    # physical interval's progress. Gate both intervals and reset the carry on
    # episode boundaries; otherwise crossing a thin board could pay one step late.
    diagnostics["progress_interval_violation"] = current_violation | previous_violation
    history["geometry"] = (history["geometry"] & ~reset) | diagnostics["geometry_violation"]
    history["leg"] = (history["leg"] & ~reset) | diagnostics["leg_collision"]
    history.update(lengths=lengths.clone(), points=points.clone(), root=root.clone(),
                   arm_points=current_arm_points.clone(),
                   arm_clearance_all_m=arm_clearance.clone(),
                   previous_violation=current_violation.clone())
    # Clones keep the terminal snapshot valid after automatic episode resets.
    diagnostics["episode_geometry_violation"] = history["geometry"].clone()
    diagnostics["episode_leg_contact"] = history["leg"].clone()
    env._room_low_obstacle_v2_history = history
    env._room_low_obstacle_v2_step = ((step, metadata_id), diagnostics)
    return diagnostics


def room_low_obstacle_v2_cached_diagnostics(env):
    """Return this step's pre-reset snapshot without computing or mutating it."""
    cached = getattr(env, "_room_low_obstacle_v2_step", None)
    return cached[1] if cached is not None and cached[0][0] == env.common_step_counter else None


def room_low_obstacle_v2_clearance(env):
    return _snapshot(env)["geometry_clearance_cost"]


def room_low_obstacle_v2_intrusion(env):
    return _snapshot(env)["geometry_intrusion_cost"]


def room_low_obstacle_v2_safe_goal(env, command_name, sigmoid, T_r, probability, flat, ratio):
    """Retain the original goal shaping only for an episode without violations."""
    from isaaclab_nav_task.navigation.mdp.rewards import reach_goal_xyz
    diagnostics = _snapshot(env)
    original = reach_goal_xyz(env, command_name=command_name, sigmoid=sigmoid, T_r=T_r,
        probability=probability, flat=flat, ratio=ratio)
    safe = ~(diagnostics["episode_geometry_violation"] | diagnostics["episode_leg_contact"])
    return torch.where(safe, original, torch.zeros_like(original))


def room_low_obstacle_v2_safe_progress(env, command_name="robot_goal"):
    """Preserve recovery/negative progress; deny positive shortcut progress now."""
    from isaaclab_nav_task.navigation.mdp.rewards import geodesic_progress
    diagnostics = _snapshot(env)
    original = geodesic_progress(env, command_name=command_name)
    violation = diagnostics["progress_interval_violation"]
    return torch.where(violation & (original > 0.), torch.zeros_like(original), original)
