"""Static obstacle projections and batched distances; no Isaac Sim imports.

The geometry remains unchanged. Convex XY footprints are taken per USD
primitive, preserving thin wheels/axles that fall between raster centres.
Planning masks reserve a whole grid cell around each accepted centre.
"""

from __future__ import annotations

import math

import numpy as np


def _readonly(array, dtype=None):
    result = np.asarray(array, dtype=dtype)
    result.setflags(write=False)
    return result


def convex_hull_xy(points):
    """Return the counterclockwise convex hull, without a repeated endpoint."""
    points = np.unique(np.asarray(points, dtype=np.float64), axis=0)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3 or not np.isfinite(points).all():
        raise ValueError("Obstacle projection needs at least three finite 2-D points.")

    def cross(a, b, c):
        ab, ac = b - a, c - a
        return ab[0] * ac[1] - ab[1] * ac[0]

    lower, upper = [], []
    for point in points:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 1e-12:
            lower.pop()
        lower.append(point)
    for point in points[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 1e-12:
            upper.pop()
        upper.append(point)
    hull = np.asarray(lower[:-1] + upper[:-1], dtype=np.float64)
    if len(hull) < 3:
        raise ValueError("Obstacle has a degenerate XY projection.")
    return _readonly(hull, np.float32)


def build_obstacle_polygons(vertices, records, *, low_height_limit=0.35,
                            low_clearance=0.375, other_clearance=0.275):
    """Build immutable local-room footprints for all role=obstacle primitives."""
    vertices = np.asarray(vertices)
    polygons = []
    for record in records:
        if record["role"] != "obstacle":
            continue
        start, count = int(record["vertex_start"]), int(record["vertex_count"])
        points = vertices[start:start + count]
        if len(points) != count or not count or not np.isfinite(points).all():
            raise ValueError(f"Invalid obstacle vertices: {record['prim']}")
        polygon = convex_hull_xy(points[:, :2])
        minimum_z, maximum_z = float(points[:, 2].min()), float(points[:, 2].max())
        low = maximum_z <= float(low_height_limit) + 1e-6
        polygons.append(dict(
            vertices_xy=polygon, clearance=float(low_clearance if low else other_clearance),
            prim=record["prim"], low=low, min_z=minimum_z, max_z=maximum_z,
            bounds_xy=_readonly(np.stack((polygon.min(axis=0), polygon.max(axis=0))), np.float32),
        ))
    return tuple(polygons)


def numpy_signed_distance_to_convex_polygon(points, vertices_xy):
    """Euclidean polygon distance: positive outside, negative inside.

    ``points`` has shape (...,2), vertices have shape (M,2). Either polygon
    winding is accepted. Boundary points have distance zero.
    """
    points = np.asarray(points, dtype=np.float64)
    vertices = np.asarray(vertices_xy, dtype=np.float64)
    if points.shape[-1:] != (2,) or vertices.ndim != 2 or vertices.shape[1] != 2 or len(vertices) < 3:
        raise ValueError("Expected points (...,2) and polygon (M>=3,2).")
    a, b = vertices, np.roll(vertices, -1, axis=0)
    edge = b - a
    length_sq = (edge * edge).sum(axis=1)
    if (length_sq <= 1e-14).any():
        raise ValueError("Polygon contains zero-length edges.")
    relative = points[..., None, :] - a
    t = np.clip((relative * edge).sum(axis=-1) / length_sq, 0.0, 1.0)
    delta = relative - t[..., None] * edge
    distance = np.sqrt((delta * delta).sum(axis=-1).min(axis=-1))
    cross = edge[:, 0] * relative[..., 1] - edge[:, 1] * relative[..., 0]
    area2 = np.sum(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
    if abs(area2) < 1e-12:
        raise ValueError("Polygon has zero area.")
    inside = (cross * np.sign(area2) >= -1e-10).all(axis=-1)
    return np.where(inside, -distance, distance)


def numpy_distance_to_convex_polygon(points, vertices_xy):
    """Unsigned distance to a filled convex polygon; zero inside."""
    return np.maximum(numpy_signed_distance_to_convex_polygon(points, vertices_xy), 0.0)


def build_obstacle_clearance_mask(shape, *, cell_size, border, full_size,
                                  polygons, protect_cell=True):
    """Reserve each polygon's clearance, plus a cell circumradius by default.

    This mask only constrains the navigation graph. It must be intersected with
    the final safe mask, not inserted into raw walkable before another erosion.
    An AABB broad phase limits exact distance work without missing thin parts.
    """
    height, width = shape
    rows, columns = np.indices(shape)
    xy = np.stack((border + (columns + .5) * cell_size - full_size / 2,
                   border + (height - rows - .5) * cell_size - full_size / 2), axis=-1)
    output = np.ones(shape, dtype=bool)
    margin = cell_size * math.sqrt(2) / 2 if protect_cell else 0.0
    for polygon in polygons:
        distance = float(polygon["clearance"]) + margin
        bounds = np.asarray(polygon["bounds_xy"])
        broad = ((xy[..., 0] >= bounds[0, 0] - distance)
                 & (xy[..., 0] <= bounds[1, 0] + distance)
                 & (xy[..., 1] >= bounds[0, 1] - distance)
                 & (xy[..., 1] <= bounds[1, 1] + distance))
        if broad.any():
            exact = numpy_signed_distance_to_convex_polygon(xy[broad], polygon["vertices_xy"])
            output[broad] &= exact >= distance - 1e-8
    return _readonly(output)


def build_low_obstacle_groups(polygons, records, *, include_non_gate=False):
    """Describe the two gate assemblies for explicit left/right bypass tasks.

    ``axis_xy`` follows LeftPost -> RightPost; ``normal_xy`` is its +90 degree
    normal. Bounds include posts, while prims/indices identify the five low
    pieces. Polygon indices refer to the complete obstacle_polygons tuple.
    """
    groups = []
    indices = {polygon["prim"]: i for i, polygon in enumerate(polygons)}
    prefixes = sorted({record["prim"].rsplit("/", 1)[0] for record in records
                       if record["prim"].endswith("/BottomBoard") and "/gate" in record["prim"]})
    for prefix in prefixes:
        members = [r for r in records if r["prim"].rsplit("/", 1)[0] == prefix]
        by_name = {r["prim"].rsplit("/", 1)[-1]: r for r in members}
        if not all(name in by_name for name in ("BottomBoard", "LeftPost", "RightPost")):
            raise ValueError(f"Gate group lacks board/posts: {prefix}")

        def centre(record):
            return (np.asarray(record["min_m"])[:2] + np.asarray(record["max_m"])[:2]) / 2

        centre_xy = centre(by_name["BottomBoard"])
        axis = centre(by_name["RightPost"]) - centre(by_name["LeftPost"])
        axis /= np.linalg.norm(axis)
        normal = np.array([-axis[1], axis[0]])
        member_polygons = [polygons[indices[r["prim"]]] for r in members]
        all_xy = np.concatenate([p["vertices_xy"] for p in member_polygons])
        low_indices = tuple(indices[r["prim"]] for r in members if polygons[indices[r["prim"]]]["low"])
        low = [polygons[index] for index in low_indices]
        if not low:
            raise ValueError(f"Gate has no low obstacle members: {prefix}")
        board_xy = polygons[indices[by_name["BottomBoard"]["prim"]]]["vertices_xy"]
        groups.append(dict(
            id=prefix.rsplit("/", 1)[-1], kind="gate",
            center_xy=_readonly(centre_xy, np.float32), axis_xy=_readonly(axis, np.float32),
            normal_xy=_readonly(normal, np.float32),
            half_width=float(np.abs((all_xy - centre_xy) @ axis).max()),
            half_depth=float(np.abs((all_xy - centre_xy) @ normal).max()),
            bar_half_depth=float(np.abs((board_xy - centre_xy) @ normal).max()),
            bounds_xy=_readonly(np.stack((all_xy.min(axis=0), all_xy.max(axis=0))), np.float32),
            clearance=max(p["clearance"] for p in low),
            min_z=min(p["min_z"] for p in low), max_z=max(p["max_z"] for p in low),
            floor_z=float(by_name["BottomBoard"]["min_m"][2]),
            prims=tuple(p["prim"] for p in low), polygon_indices=low_indices,
        ))
    if include_non_gate:
        # The complete assembly determines its bypass frame.  The reward target
        # includes only its actual low wheel/frame primitives, not its high mast.
        # Gate braces are already in their gate group and never duplicated here.
        cart_prefixes = sorted({r["prim"].split("/Frame/")[0] for r in records
                                if "/four_wheel" in r["prim"] and "/Frame/" in r["prim"]})
        for prefix in cart_prefixes:
            members = [p for p in polygons if p["prim"].startswith(prefix + "/")]
            low = [p for p in members if p["low"]]
            if not low:
                continue
            all_xy = np.concatenate([p["vertices_xy"] for p in members])
            lower, upper = all_xy.min(axis=0), all_xy.max(axis=0)
            center = (lower + upper) * .5
            # The supplied carts share a world-X length axis. Derive the frame
            # from their measured XY extent rather than copying scene positions.
            axis = np.eye(2)[int(np.argmax(upper - lower))]
            normal = np.array([-axis[1], axis[0]])
            groups.append(dict(
                id=prefix.rsplit("/", 1)[-1], kind="cart",
                center_xy=_readonly(center, np.float32), axis_xy=_readonly(axis, np.float32),
                normal_xy=_readonly(normal, np.float32),
                half_width=float(np.abs((all_xy - center) @ axis).max()),
                half_depth=float(np.abs((all_xy - center) @ normal).max()),
                bar_half_depth=float(np.abs((all_xy - center) @ normal).max()),
                bounds_xy=_readonly(np.stack((lower, upper)), np.float32),
                clearance=max(p["clearance"] for p in low),
                min_z=min(p["min_z"] for p in low), max_z=max(p["max_z"] for p in low),
                floor_z=0., prims=tuple(p["prim"] for p in low),
                polygon_indices=tuple(indices[p["prim"]] for p in low),
            ))
    return tuple(groups)


def build_stair_obstacle_groups(polygons, records, definitions):
    """Describe explicit whole stair/furniture assemblies as bypass obstacles.

    Used only by a derived ``avoidance_only`` scene, never inferred from old
    climbing routes. Physical IDs and complete primitive membership stay fixed;
    two orthogonal approach frames only vary the floor-side training endpoints.
    Even a 40/60cm platform belongs to its whole assembly, not a low-height subset.
    """
    records_by_prim = {record["prim"]: record for record in records}
    polygon_indices = {polygon["prim"]: index for index, polygon in enumerate(polygons)}
    if len(records_by_prim) != len(records) or len(polygon_indices) != len(polygons):
        raise ValueError("Stair-obstacle geometry has duplicate primitive paths.")
    groups, used_ids, used_prims = [], set(), set()
    for definition in definitions:
        identifier = definition.get("id")
        kind = definition.get("kind", "stair_obstacle")
        if kind not in ("stair_obstacle", "furniture"):
            raise ValueError(f"Unsupported bypass obstacle kind: {kind!r}")
        prims = tuple(definition.get("prims", ()))
        if (not isinstance(identifier, str) or not identifier or identifier in used_ids
                or not prims or len(set(prims)) != len(prims) or used_prims.intersection(prims)):
            raise ValueError("Stair-obstacle IDs and nonempty primitive lists must be unique.")
        missing = [prim for prim in prims if prim not in records_by_prim or prim not in polygon_indices]
        if missing:
            raise ValueError(f"Stair obstacle {identifier} references absent obstacle primitives: {missing}")
        if any(records_by_prim[prim]["role"] != "obstacle" for prim in prims):
            raise ValueError(f"Stair obstacle {identifier} must contain role=obstacle primitives only.")
        members = [polygons[polygon_indices[prim]] for prim in prims]
        points = np.concatenate([polygon["vertices_xy"] for polygon in members])
        lower, upper = points.min(axis=0), points.max(axis=0)
        center = (lower + upper) * .5
        if not np.isfinite(points).all() or ((upper - lower) <= .20).any():
            raise ValueError(f"Stair obstacle {identifier} has an invalid/degenerate XY footprint.")
        frames = []
        # First try an approach normal to the longest extent: its shorter
        # crossing distance leaves useful candidates within the initial 4m goal
        # budget. The other orientation remains available at higher difficulty.
        first_axis = int(np.argmax(upper - lower))
        for axis_index in (first_axis, 1 - first_axis):
            axis = np.eye(2)[axis_index]
            normal = np.array([-axis[1], axis[0]])
            half_depth = float(np.abs((points - center) @ normal).max())
            frames.append(dict(
                id="axis_x" if axis_index == 0 else "axis_y",
                axis_xy=_readonly(axis, np.float32), normal_xy=_readonly(normal, np.float32),
                half_width=float(np.abs((points - center) @ axis).max()),
                half_depth=half_depth, bar_half_depth=half_depth,
            ))
        floor_z = float(definition.get("floor_z", 0.))
        if not np.isfinite(floor_z):
            raise ValueError(f"Stair obstacle {identifier} has an invalid floor height.")
        groups.append(dict(
            id=identifier, kind=kind, center_xy=_readonly(center, np.float32),
            **{key: value for key, value in frames[0].items() if key != "id"},
            bounds_xy=_readonly(np.stack((lower, upper)), np.float32),
            clearance=max(float(polygon["clearance"]) for polygon in members),
            min_z=min(float(polygon["min_z"]) for polygon in members),
            max_z=max(float(polygon["max_z"]) for polygon in members), floor_z=floor_z,
            prims=prims, polygon_indices=tuple(polygon_indices[prim] for prim in prims),
            bypass_frames=tuple(frames),
        ))
        used_ids.add(identifier)
        used_prims.update(prims)
    return tuple(groups)


def pack_torch_polygons(polygons, *, device=None, dtype=None):
    """Cache a padded polygon table once; accepts an empty polygon collection."""
    import torch

    dtype = torch.float32 if dtype is None else dtype
    count = len(polygons)
    max_edges = max((len(p["vertices_xy"]) for p in polygons), default=0)
    a = np.zeros((count, max_edges, 2), dtype=np.float32)
    b = np.zeros_like(a)
    valid = np.zeros((count, max_edges), dtype=bool)
    for i, polygon in enumerate(polygons):
        vertices = np.asarray(polygon["vertices_xy"], dtype=np.float32)
        # Builder emits CCW. Also allow caller-supplied clockwise test polygons.
        twice_area = np.sum(vertices[:, 0] * np.roll(vertices[:, 1], -1)
                            - vertices[:, 1] * np.roll(vertices[:, 0], -1))
        if twice_area < 0:
            vertices = vertices[::-1]
        n = len(vertices)
        if n < 3 or abs(float(twice_area)) < 1e-12:
            raise ValueError("Cannot pack a degenerate polygon.")
        a[i, :n], b[i, :n], valid[i, :n] = vertices, np.roll(vertices, -1, axis=0), True
    bounds = np.asarray([p["bounds_xy"] for p in polygons], dtype=np.float32).reshape(count, 2, 2)
    return dict(
        edges_a=torch.tensor(a, device=device, dtype=dtype),
        edges_b=torch.tensor(b, device=device, dtype=dtype),
        edge_mask=torch.tensor(valid, device=device, dtype=torch.bool),
        bounds_xy=torch.tensor(bounds, device=device, dtype=dtype),
        min_z=torch.tensor([p["min_z"] for p in polygons], device=device, dtype=dtype),
        max_z=torch.tensor([p["max_z"] for p in polygons], device=device, dtype=dtype),
        clearance=torch.tensor([p["clearance"] for p in polygons], device=device, dtype=dtype),
        prims=tuple(p["prim"] for p in polygons),
        forced_bypass_mask=torch.tensor([bool(p.get("forced_bypass", False)) for p in polygons],
                                        device=device, dtype=torch.bool),
    )


def torch_signed_distance_to_convex_polygons(points, packed, *, max_points_per_chunk=2048):
    """Return exact signed distances (...,P) for points (...,2), on one device.

    Typical input is (num_envs,num_link_samples,2). Large point batches use
    bounded chunks, limiting padded-edge intermediates during larger training
    runs. No host synchronization, per-environment loops, or simulation changes.
    """
    import torch

    if points.shape[-1:] != (2,) or not points.is_floating_point():
        raise ValueError("Expected floating points of shape (...,2).")
    a, b = packed["edges_a"], packed["edges_b"]
    if a.device != points.device or a.dtype != points.dtype:
        raise ValueError("Packed polygons and points must share device and dtype.")
    if a.shape[0] == 0:
        return points.new_empty((*points.shape[:-1], 0))
    if (isinstance(max_points_per_chunk, bool) or not isinstance(max_points_per_chunk, int)
            or max_points_per_chunk < 1):
        raise ValueError("max_points_per_chunk must be a positive integer.")
    flat = points.reshape(-1, 2)
    if len(flat) > max_points_per_chunk:
        distances = [_torch_polygon_distance_block(flat[start:start + max_points_per_chunk], packed)
                     for start in range(0, len(flat), max_points_per_chunk)]
        return torch.cat(distances, dim=0).reshape(*points.shape[:-1], a.shape[0])
    return _torch_polygon_distance_block(points, packed)


def _torch_polygon_distance_block(points, packed):
    import torch

    a, b = packed["edges_a"], packed["edges_b"]
    valid = packed["edge_mask"]
    edge = b - a
    relative = points[..., None, None, :] - a
    length_sq = (edge * edge).sum(dim=-1).clamp_min(1e-12)
    t = ((relative * edge).sum(dim=-1) / length_sq).clamp(0.0, 1.0)
    delta = relative - t.unsqueeze(-1) * edge
    distance_sq = (delta * delta).sum(dim=-1)
    distance_sq = torch.where(valid, distance_sq, torch.inf)
    distance = distance_sq.amin(dim=-1).sqrt()
    cross = edge[..., 0] * relative[..., 1] - edge[..., 1] * relative[..., 0]
    inside = ((cross >= -1e-7) | ~valid).all(dim=-1)
    return torch.where(inside, -distance, distance)
