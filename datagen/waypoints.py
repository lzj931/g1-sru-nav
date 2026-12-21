"""Dense, smooth waypoint path from a geodesic field (offline prototype, NumPy).

Pipeline (matches what we will port to batched torch inside ``RobotNavigationGoalCommand``):

    trace steepest-descent cell path on the goal-rooted geodesic field
      -> convert to local-xy, pin the *real* spawn/goal endpoints
      -> line-of-sight shortcut (drops the 2 m-grid zig-zag; keeps stair segments)
      -> Catmull-Rom smoothing
      -> arc-length resample to a fixed number of evenly-spaced waypoints

The raw geodesic gradient is what made the velocity-oracle jerky; the smoothing here is
what turns it into a geometrically reasonable path suitable to (a) reward-shape and
(b) feed into the privileged teacher's observation.
"""

from __future__ import annotations

import numpy as np

from .geodesic import GeodesicField
from .terrain_cache import TerrainCache


_EDGE_DIR_FOR_STEP = {
    (1, 0): 0,    # neighbour below: GeodesicField._shift(..., di=-1)
    (-1, 0): 1,   # neighbour above
    (0, 1): 2,    # neighbour right
    (0, -1): 3,   # neighbour left
}


def _edge_dir_for_step(di: int, dj: int) -> int | None:
    return _EDGE_DIR_FOR_STEP.get((int(di), int(dj)))


def _has_geodesic_edge(geo: GeodesicField, a, b) -> bool:
    """True when neighbouring cells ``a`` -> ``b`` are connected in the geodesic graph."""
    ai, aj = int(a[0]), int(a[1])
    bi, bj = int(b[0]), int(b[1])
    d = _edge_dir_for_step(bi - ai, bj - aj)
    if d is None:
        return False
    return bool(np.isfinite(geo.edge_weight[ai, aj, d]))


def trace_cells(geo: GeodesicField, field: np.ndarray, start_ij, goal_ij, max_len: int = 400) -> np.ndarray:
    """Steepest-descent cell path from ``start_ij`` to ``goal_ij`` on a geodesic field.

    Greedy descent must be constrained to the same graph edges used by Dijkstra. A nearby
    low/high ledge cell may have a smaller distance value, but if there is no geodesic edge
    to it the robot would have to jump. Returns an ``(M, 2)`` array of ``(i, j)`` cells.
    """
    H, W = field.shape
    cur = (int(start_ij[0]), int(start_ij[1]))
    goal = (int(goal_ij[0]), int(goal_ij[1]))
    path = [cur]
    visited = {cur}
    for _ in range(max_len):
        if cur == goal:
            break
        best, best_v = None, field[cur]
        for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ni, nj = cur[0] + di, cur[1] + dj
            if not (0 <= ni < H and 0 <= nj < W) or (ni, nj) in visited:
                continue
            if not _has_geodesic_edge(geo, cur, (ni, nj)):
                continue
            if field[ni, nj] < best_v:
                best, best_v = (ni, nj), field[ni, nj]
        if best is None:  # local minimum / disconnected -> stop
            break
        path.append(best)
        visited.add(best)
        cur = best
    return np.asarray(path, dtype=int)


def _segment_cells(cache: TerrainCache, pts: np.ndarray) -> np.ndarray:
    i, j = cache.local_xy_to_cell(pts[:, 0], pts[:, 1])
    H = cache.meta.num_cells
    ij = np.stack([
        np.clip(np.round(i).astype(int), 0, H - 1),
        np.clip(np.round(j).astype(int), 0, H - 1),
    ], axis=1)
    keep = np.ones(len(ij), dtype=bool)
    keep[1:] = np.any(ij[1:] != ij[:-1], axis=1)
    return ij[keep]


def _same_open_group(cache: TerrainCache, row: int, col: int, a, b, stair_ids) -> bool:
    cm = cache.cell_map_of(row, col)
    sa = int(cm[int(a[0]), int(a[1])])
    sb = int(cm[int(b[0]), int(b[1])])
    if sa in stair_ids or sb in stair_ids:
        return False
    if {sa, sb} == {cache.meta.low_platform_id, cache.meta.pit_id}:
        return False
    return (sa == cache.meta.high_platform_id) == (sb == cache.meta.high_platform_id)


def _seg_clear(cache: TerrainCache, row: int, col: int, geo: GeodesicField, a, b, stair_ids,
               step: float = 0.15, allow_stairs: bool = False) -> bool:
    """True if the straight segment a->b stays on traversable terrain.

    ``allow_stairs=False`` is used for shortcutting, so shortcuts stay on one open elevation
    group and never replace an explicit stair traversal. ``allow_stairs=True`` validates a
    candidate smoothed curve: stair transitions are allowed, but only along geodesic edges.
    """
    a = np.asarray(a, float); b = np.asarray(b, float)
    d = float(np.hypot(*(b - a)))
    n = max(2, int(d / step) + 1)
    t = np.linspace(0.0, 1.0, n)
    pts = a[None] + (b - a)[None] * t[:, None]
    walk = np.asarray(cache.sample(row, col, pts[:, 0], pts[:, 1], channel="walkable"))
    sem = np.asarray(cache.sample(row, col, pts[:, 0], pts[:, 1], channel="semantic"))
    if not np.all(walk):
        return False
    if not allow_stairs and np.any(np.isin(sem, list(stair_ids))):
        return False

    cells = _segment_cells(cache, pts)
    for ca, cb in zip(cells[:-1], cells[1:]):
        if _same_open_group(cache, row, col, ca, cb, stair_ids):
            continue
        if allow_stairs and _has_geodesic_edge(geo, ca, cb):
            continue
        return False
    return True


def _polyline_clear(cache: TerrainCache, row: int, col: int, geo: GeodesicField, xy: np.ndarray,
                    stair_ids, step: float = 0.15, allow_stairs: bool = True) -> bool:
    return all(_seg_clear(cache, row, col, geo, a, b, stair_ids, step=step, allow_stairs=allow_stairs)
               for a, b in zip(xy[:-1], xy[1:]))


def shortcut(cache: TerrainCache, row: int, col: int, geo: GeodesicField, xy: np.ndarray, stair_ids) -> np.ndarray:
    """Greedy line-of-sight pruning: keep the farthest reachable point at each step.

    Stair segments are never shortcut (``_seg_clear`` fails on them), so the staircase
    approach/traversal is preserved while open-ground zig-zag is removed.
    """
    if len(xy) <= 2:
        return xy
    out = [xy[0]]
    i = 0
    n = len(xy)
    while i < n - 1:
        j = n - 1
        while j > i + 1 and not _seg_clear(cache, row, col, geo, xy[i], xy[j], stair_ids):
            j -= 1
        out.append(xy[j])
        i = j
    return np.asarray(out)


def catmull_rom(points: np.ndarray, samples_per_seg: int = 12) -> np.ndarray:
    """Centripetal-ish Catmull-Rom spline through ``points`` (endpoints duplicated)."""
    p = np.asarray(points, float)
    if len(p) < 3:
        return p
    ext = np.vstack([p[0], p, p[-1]])
    out = []
    for k in range(1, len(ext) - 2):
        p0, p1, p2, p3 = ext[k - 1], ext[k], ext[k + 1], ext[k + 2]
        t = np.linspace(0.0, 1.0, samples_per_seg, endpoint=False)[:, None]
        out.append(0.5 * ((2 * p1) + (-p0 + p2) * t
                          + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t ** 2
                          + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    out.append(p[-1][None])
    return np.vstack(out)


def resample_arclength(curve: np.ndarray, n: int) -> np.ndarray:
    """Resample a polyline to ``n`` evenly arc-length-spaced points (endpoints preserved)."""
    c = np.asarray(curve, float)
    if len(c) <= 1:
        return np.repeat(c, n, axis=0)[:n]
    seg = np.hypot(*(np.diff(c, axis=0).T))
    s = np.concatenate([[0.0], np.cumsum(seg)])
    total = s[-1]
    if total < 1e-9:
        return np.repeat(c[:1], n, axis=0)
    targets = np.linspace(0.0, total, n)
    x = np.interp(targets, s, c[:, 0])
    y = np.interp(targets, s, c[:, 1])
    return np.stack([x, y], axis=1)


def plan_waypoints(cache: TerrainCache, row: int, col: int, geo: GeodesicField, field: np.ndarray,
                   start_xy, goal_xy, n_out: int = 24, do_shortcut: bool = True,
                   samples_per_seg: int = 12) -> dict:
    """Full spawn->goal waypoint plan. Returns dict with 'raw' cell-path xy and smoothed 'waypoints'."""
    stair_ids = set(cache.meta.stairs_axis_x_ids.tolist()) | set(cache.meta.stairs_axis_y_ids.tolist())
    si, sj = cache.local_xy_to_cell(np.asarray(start_xy[0]), np.asarray(start_xy[1]))
    gi, gj = cache.local_xy_to_cell(np.asarray(goal_xy[0]), np.asarray(goal_xy[1]))
    start_ij = (int(np.clip(round(float(si)), 0, geo.H - 1)), int(np.clip(round(float(sj)), 0, geo.W - 1)))
    goal_ij = (int(np.clip(round(float(gi)), 0, geo.H - 1)), int(np.clip(round(float(gj)), 0, geo.W - 1)))

    cells = trace_cells(geo, field, start_ij, goal_ij)
    x, y = cache.cell_to_local_xy(cells[:, 0].astype(float), cells[:, 1].astype(float))
    xy = np.stack([x, y], axis=1)
    xy[0] = np.asarray(start_xy, float)     # pin the true spawn/goal points (cell centres can be ~1.4 m off)
    xy[-1] = np.asarray(goal_xy, float)

    raw = xy.copy()
    if do_shortcut:
        xy = shortcut(cache, row, col, geo, xy, stair_ids)
    curve = catmull_rom(xy, samples_per_seg)
    if not _polyline_clear(cache, row, col, geo, curve, stair_ids, allow_stairs=True):
        curve = xy
    waypoints = resample_arclength(curve, n_out)
    if not _polyline_clear(cache, row, col, geo, waypoints, stair_ids, allow_stairs=True):
        waypoints = resample_arclength(raw, n_out)
    return {"raw": raw, "shortcut": xy, "waypoints": waypoints}
