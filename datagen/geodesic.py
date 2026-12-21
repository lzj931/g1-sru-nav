"""Offline geodesic field over a single sub-terrain's semantic cell map.

A NumPy re-implementation of the connectivity + wavefront-Dijkstra in
``isaaclab_nav_task.navigation.mdp.navigation.goal_commands.GeodesicField`` (which is
torch + sim-coupled). Reproducing it here lets the oracle plan fully offline, on the same
``cell_maps`` the cache stores, with the identical flow-graph semantics so a path planned
here would match the geodesic-progress reward the env computes.

Flow-graph rule (mirrors ``_build_flow_graph``): a 4-neighbour edge exists iff both cells
are walkable (not wall) AND one of
  * both in the *low group* {ground, low_platform, pit, pillars}, except that a
    low_platform and pit never connect directly across their 0.6 m discontinuity,
  * both ``high_platform``, or
  * either is a stairs cell aligned with the travel axis (the only low<->high link).
Furniture is walkable-but-edgeless (routed around). Edge weight = ``cell_size * mean cost``.

Everything here is in **cell-index space** (row ``i``, col ``j``); the oracle owns the
local-xy <-> cell conversion (via :class:`~datagen.terrain_cache.TerrainCache`).
"""

from __future__ import annotations

import numpy as np

from .terrain_cache import TerrainMeta

# Same neighbour ordering / stair-axis mapping as goal_commands.py.
_GEO_DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))
_GEO_J_AXIS = (2, 3)   # left/right neighbours: bridged by stairs_right/left (stairs_x)
_INF = 1.0e9
_UNREACH = 1.0e5       # field values >= this are "no path"; excluded from bilinear averaging


def _shift(x: np.ndarray, di: int, dj: int, fill):
    """Neighbour values at offset (di, dj); border filled with ``fill``. Mirrors GeodesicField._shift."""
    out = np.full_like(x, fill)
    H, W = x.shape
    si, sj = slice(max(di, 0), H + min(di, 0)), slice(max(dj, 0), W + min(dj, 0))
    gi, gj = slice(max(-di, 0), H + min(-di, 0)), slice(max(-dj, 0), W + min(-dj, 0))
    out[si, sj] = x[gi, gj]
    return out


class GeodesicField:
    """Flow graph + geodesic distance fields for one sub-terrain ``cell_map`` (H, W)."""

    def __init__(self, cell_map: np.ndarray, meta: TerrainMeta):
        self.cell_map = np.asarray(cell_map)
        self.meta = meta
        self.H, self.W = self.cell_map.shape
        self.cell_size = meta.cell_size
        self._build_flow_graph()

    def _build_flow_graph(self) -> None:
        cells = self.cell_map
        m = self.meta
        stairs_x = np.isin(cells, m.stairs_axis_x_ids)   # bridge along j
        stairs_y = np.isin(cells, m.stairs_axis_y_ids)   # bridge along i
        walkable = cells != m.wall_id
        high = cells == m.high_platform_id
        # low group = walkable, not wall/furniture/high/stairs == {ground, low_platform, pit, pillars}.
        low = walkable & ~high & ~stairs_x & ~stairs_y & (cells != m.furniture_id)
        low_platform = cells == m.low_platform_id
        pit = cells == m.pit_id
        cost = m.cost_by_id[cells]

        self.edge_weight = np.full((self.H, self.W, 4), np.inf, dtype=np.float64)
        for d, (di, dj) in enumerate(_GEO_DIRS):
            nb_walk = _shift(walkable, di, dj, fill=False)
            nb_low = _shift(low, di, dj, fill=False)
            nb_high = _shift(high, di, dj, fill=False)
            nb_low_platform = _shift(low_platform, di, dj, fill=False)
            nb_pit = _shift(pit, di, dj, fill=False)
            nb_sx = _shift(stairs_x, di, dj, fill=False)
            nb_sy = _shift(stairs_y, di, dj, fill=False)
            nb_cost = _shift(cost, di, dj, fill=1.0)
            valid = _shift(np.ones_like(walkable), di, dj, fill=False)

            axis_stairs = (stairs_x | nb_sx) if d in _GEO_J_AXIS else (stairs_y | nb_sy)
            low_pit_boundary = (low_platform & nb_pit) | (pit & nb_low_platform)
            connect = (low & nb_low & ~low_pit_boundary) | (high & nb_high) | axis_stairs
            edge = walkable & nb_walk & valid & connect
            w = self.cell_size * 0.5 * (cost + nb_cost)
            self.edge_weight[..., d] = np.where(edge, w, np.inf)

    def compute(self, goal_ij, num_iters: int | None = None) -> np.ndarray:
        """Geodesic distance from every cell to ``goal_ij=(i,j)`` via a weighted wavefront.

        Unreachable cells stay at ~1e9. Mirrors ``GeodesicField.compute_field``.
        """
        gi, gj = int(goal_ij[0]), int(goal_ij[1])
        n_iters = num_iters if num_iters is not None else 2 * (self.H + self.W)
        dist = np.full((self.H, self.W), _INF, dtype=np.float64)
        dist[gi, gj] = 0.0
        for _ in range(n_iters):
            best = dist
            for d, (di, dj) in enumerate(_GEO_DIRS):
                nb_dist = _shift(dist, di, dj, fill=_INF)
                best = np.minimum(best, nb_dist + self.edge_weight[..., d])
            if np.array_equal(best, dist):
                break
            dist = best
        return dist

    def sample_distance(self, field: np.ndarray, i_frac, j_frac):
        """Masked-bilinear geodesic distance at fractional cell (i, j). Mirrors ``sample_distance``.

        Unreachable corners (>= 1e5) are dropped and the weights renormalised so an adjacent
        obstacle can't blow up the interpolated value; fully-unreachable -> a bounded "far".
        """
        i = np.clip(np.asarray(i_frac, dtype=np.float64), 0.0, self.H - 1.0)
        j = np.clip(np.asarray(j_frac, dtype=np.float64), 0.0, self.W - 1.0)
        i0 = np.floor(i).astype(int); i1 = np.clip(i0 + 1, 0, self.H - 1)
        j0 = np.floor(j).astype(int); j1 = np.clip(j0 + 1, 0, self.W - 1)
        fi = i - i0; fj = j - j0
        num = np.zeros(np.broadcast(i, j).shape, dtype=np.float64)
        den = np.zeros_like(num)
        for (ii, jj, wgt) in (
            (i0, j0, (1 - fi) * (1 - fj)), (i0, j1, (1 - fi) * fj),
            (i1, j0, fi * (1 - fj)),       (i1, j1, fi * fj),
        ):
            v = field[ii, jj]
            m = wgt * (v < _UNREACH)
            num = num + np.where(v < _UNREACH, v, 0.0) * m
            den = den + m
        far = 2.0 * self.meta.sub_terrain_size
        with np.errstate(invalid="ignore", divide="ignore"):
            out = np.where(den > 0, np.minimum(num / np.maximum(den, 1e-9), far), far)
        return out

    def is_reachable(self, field: np.ndarray, i_frac, j_frac) -> np.ndarray:
        """True where the (bilinear) geodesic distance is finite (a path to the goal exists)."""
        return np.asarray(self.sample_distance(field, i_frac, j_frac)) < 2.0 * self.meta.sub_terrain_size - 1e-6
