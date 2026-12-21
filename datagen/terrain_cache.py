"""Offline terrain cache for the navigation data-generation pipeline.

This is step (0)+(1) of the oracle data pipeline: a reproducible, sim-free artifact
that downstream components (oracle command generation, validation, archiving) can load
without launching Isaac Sim.

Design
------
* The **cache file** stores only the semantic ``cell_maps`` (a tiny ``(R, C, H, W)``
  int8 array, the source of truth produced by ``TerrainGeneratorWithCellMap``), the
  per-sub-terrain world origins, the terrain geometry constants, and the cell-type
  lookup tables (cost / height / class ids). Everything else -- the fine-resolution
  semantic / cost / walkable / height rasters and robot-centred BEV crops -- is
  **derived on load** from ``cell_maps``. This keeps the file ~100 kB and makes the
  read side depend on nothing but NumPy.
* The **write side** (baking ``cell_maps`` out of a live terrain) needs Isaac Sim and
  belongs outside this NumPy-only module; it injects the constant tables read from
  ``TERRAIN_DATA`` so this module never imports the (sim-dependent) task package.

Coordinate convention
----------------------
Cell ``(i, j)`` <-> sub-terrain-local ``(x, y)`` in metres mirrors
``GeodesicField`` / ``CellMapSampler`` exactly (note the y-flip), so a fine raster or
BEV crop produced here lines up pixel-for-pixel with the geodesic field the oracle
plans on::

    x = border + (j + 0.5) * cell_size - full_size / 2
    y = border + (H - 1 - i + 0.5) * cell_size - full_size / 2     # y flipped

Internally the fine rasters keep cell-index orientation (row ``i`` down, col ``j``
right, an integer-factor upsample of ``cell_maps``); the y-flip is applied only when
converting between local ``(x, y)`` and cell indices. Getting the y-flip or the border
offset wrong silently mirrors/shifts the maps, so the inverse round-trip is unit-tested.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

# Version tag written into every cache; bump when the on-disk schema changes.
CACHE_FORMAT_VERSION = 1


@dataclass
class TerrainMeta:
    """Terrain geometry + cell-type lookup tables needed to rasterise ``cell_maps``.

    All fields are plain scalars / small 1-D arrays so they round-trip cleanly through
    ``np.savez``. ``*_by_id`` tables are indexed by the cell-type enum value, so
    ``cost_by_id[cell_maps]`` broadcasts a per-cell cost map in one shot.
    """

    cell_size: float                 # metres per cell edge (CELL_SIZE, e.g. 2.0)
    sub_terrain_size: float          # full sub-terrain edge incl. border (SUB_TERRAIN_SIZE, e.g. 46.0)
    border_width: float              # per-side border ring width (SUB_TERRAIN_BORDER_WIDTH, e.g. 3.0)
    num_cells: int                   # cells per sub-terrain edge = H = W (e.g. 20)
    horizontal_scale: float          # underlying mesh horizontal resolution (HORIZONAL_SCALE, e.g. 0.05)

    cost_by_id: np.ndarray           # (n_types,) float; per-cell traversal cost
    height_by_id: np.ndarray         # (n_types,) float; flat surface height per cell type (stairs overridden by ramp)

    wall_id: int
    furniture_id: int
    high_platform_id: int
    high_platform_height: float      # top height a staircase ramps up to (CELL_HEIGHT['high_platform'])

    stairs_axis_x_ids: np.ndarray    # ids that bridge along j/cols (stairs_right, stairs_left)
    stairs_axis_y_ids: np.ndarray    # ids that bridge along i/rows (stairs_up, stairs_down)

    def __post_init__(self) -> None:
        self.cost_by_id = np.asarray(self.cost_by_id, dtype=np.float32)
        self.height_by_id = np.asarray(self.height_by_id, dtype=np.float32)
        self.stairs_axis_x_ids = np.asarray(self.stairs_axis_x_ids, dtype=np.int64)
        self.stairs_axis_y_ids = np.asarray(self.stairs_axis_y_ids, dtype=np.int64)

    @property
    def inner_size(self) -> float:
        """Walkable inner extent per sub-terrain edge (border excluded), in metres."""
        return self.num_cells * self.cell_size

    @property
    def low_platform_id(self) -> int:
        """Semantic id of the low platform, derived from its intermediate positive height."""
        candidates = np.flatnonzero(
            (self.height_by_id > 0.0) & (self.height_by_id < self.high_platform_height)
        )
        if candidates.size != 1:
            raise ValueError(
                f"expected one low-platform height id, found {candidates.tolist()}"
            )
        return int(candidates[0])

    @property
    def pit_id(self) -> int:
        """Semantic id of the pit, derived from its negative standing height."""
        candidates = np.flatnonzero(self.height_by_id < 0.0)
        if candidates.size != 1:
            raise ValueError(f"expected one pit height id, found {candidates.tolist()}")
        return int(candidates[0])

    @property
    def x0(self) -> float:
        """Local x (and y) of the inner region's lower edge: ``border - full/2``."""
        return self.border_width - self.sub_terrain_size / 2.0

    def upsample_factor(self, res: float) -> int:
        """Integer fine-pixels per cell for the requested resolution; ``res`` must divide ``cell_size``."""
        s_f = self.cell_size / res
        s = int(round(s_f))
        if abs(s_f - s) > 1e-6 or s < 1:
            raise ValueError(
                f"resolution {res} must divide cell_size {self.cell_size} into an integer number of "
                f"pixels (got {s_f}); pick e.g. res in {{{self.cell_size}, {self.cell_size/2}, "
                f"{self.cell_size/10}, {self.cell_size/20}}}."
            )
        return s


# =============================================================================
# Pure rasterisation (NumPy only, no sim) -- cell_maps -> fine channels
# =============================================================================


def semantic_raster(cell_map: np.ndarray, s: int) -> np.ndarray:
    """Nearest-neighbour upsample a ``(H, W)`` cell map to ``(H*s, W*s)`` cell-type ids."""
    return np.repeat(np.repeat(cell_map, s, axis=0), s, axis=1)


def cost_raster(cell_map: np.ndarray, meta: TerrainMeta, s: int) -> np.ndarray:
    """Per-fine-pixel traversal cost from ``meta.cost_by_id``."""
    return meta.cost_by_id[semantic_raster(cell_map, s)]


def walkable_raster(cell_map: np.ndarray, meta: TerrainMeta, s: int) -> np.ndarray:
    """Boolean walkable mask: everything except walls and (isolated) furniture cells.

    Mirrors ``GeodesicField._build_flow_graph``: walls are impassable and furniture
    cells form no edges (routed around), so both are non-walkable here. Pillars stay
    walkable (the robot threads between the thin columns); their sub-cell footprints are
    only resolvable from the fine mesh (v1), so v0 leaves them walkable and relies on the
    execution filter to reject rollouts that actually clip a pillar.
    """
    sem = semantic_raster(cell_map, s)
    return ~np.isin(sem, [meta.wall_id, meta.furniture_id])


def height_raster(cell_map: np.ndarray, meta: TerrainMeta, s: int) -> np.ndarray:
    """Semantic height surface: flat ``height_by_id`` per cell, with staircases ramped.

    Non-stair cells are filled with their flat surface height. Each stair cell is filled
    with a linear ramp from 0 (its ground-side edge) to ``high_platform_height`` (its
    high-platform-side edge), along the bridging axis, with polarity inferred from which
    neighbour is the high platform. This is a coarse but geometrically-consistent surface;
    true per-tread geometry comes from the mesh in v1.
    """
    H, W = cell_map.shape
    hi = float(meta.high_platform_height)
    fine = meta.height_by_id[semantic_raster(cell_map, s)].astype(np.float32)

    stairs_x = set(meta.stairs_axis_x_ids.tolist())   # bridge along j (cols)
    stairs_y = set(meta.stairs_axis_y_ids.tolist())   # bridge along i (rows)
    high = meta.high_platform_id
    t = (np.arange(s, dtype=np.float32) + 0.5) / s     # within-cell fractional centre, 0..1

    def _is_high(ii: int, jj: int) -> bool:
        return 0 <= ii < H and 0 <= jj < W and cell_map[ii, jj] == high

    for i in range(H):
        for j in range(W):
            c = int(cell_map[i, j])
            if c not in stairs_x and c not in stairs_y:
                continue
            block = np.full((s, s), hi * 0.5, dtype=np.float32)  # safe fallback if no high neighbour
            if c in stairs_y:  # ramp along rows (i)
                if _is_high(i - 1, j):        # high at small i -> top of block is high
                    ramp = hi * (1.0 - t)
                elif _is_high(i + 1, j):      # high at large i
                    ramp = hi * t
                else:
                    ramp = None
                if ramp is not None:
                    block = np.repeat(ramp[:, None], s, axis=1)
            else:              # stairs_x: ramp along cols (j)
                if _is_high(i, j - 1):        # high at small j -> left of block is high
                    ramp = hi * (1.0 - t)
                elif _is_high(i, j + 1):      # high at large j
                    ramp = hi * t
                else:
                    ramp = None
                if ramp is not None:
                    block = np.repeat(ramp[None, :], s, axis=0)
            fine[i * s:(i + 1) * s, j * s:(j + 1) * s] = block
    return fine


# =============================================================================
# Terrain cache
# =============================================================================


@dataclass
class TerrainCache:
    """Loaded terrain cache: semantic ``cell_maps`` + geometry, with derived-on-demand rasters.

    Index a sub-terrain by ``(row, col)`` (a curriculum row and a type column) or by the
    flat ``terrain_id = row * num_cols + col`` used by ``GeodesicField``.
    """

    cell_maps: np.ndarray                    # (R, C, H, W) int, cell-type enums
    meta: TerrainMeta
    seed: int
    terrain_origins: Optional[np.ndarray] = None   # (R, C, 3) world origin of each sub-terrain, or None
    cell_map_hash: str = ""                        # md5 of cell_maps, for determinism checks
    format_version: int = CACHE_FORMAT_VERSION
    extras: dict = field(default_factory=dict)     # reserved for v1 (e.g. mesh-baked fine height)

    # ---- shape helpers -------------------------------------------------------
    @property
    def num_rows(self) -> int:
        return self.cell_maps.shape[0]

    @property
    def num_cols(self) -> int:
        return self.cell_maps.shape[1]

    def cell_map_of(self, row: int, col: int) -> np.ndarray:
        return self.cell_maps[row, col]

    def terrain_id(self, row: int, col: int) -> int:
        return row * self.num_cols + col

    # ---- coordinate transforms (mirror GeodesicField) -----------------------
    def local_xy_to_cell(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Sub-terrain-local (x, y) metres -> fractional cell (i, j); integer == cell centre."""
        m = self.meta
        j = (np.asarray(x) + m.sub_terrain_size / 2.0 - m.border_width) / m.cell_size - 0.5
        i = (m.num_cells - 1) - ((np.asarray(y) + m.sub_terrain_size / 2.0 - m.border_width) / m.cell_size - 0.5)
        return i, j

    def cell_to_local_xy(self, i: np.ndarray, j: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Fractional cell (i, j) -> sub-terrain-local (x, y) metres (inverse of :meth:`local_xy_to_cell`)."""
        m = self.meta
        x = m.border_width + (np.asarray(j) + 0.5) * m.cell_size - m.sub_terrain_size / 2.0
        y = m.border_width + (m.num_cells - 1 - np.asarray(i) + 0.5) * m.cell_size - m.sub_terrain_size / 2.0
        return x, y

    def world_to_local(self, row: int, col: int, world_xy: np.ndarray) -> np.ndarray:
        """World (x, y) -> sub-terrain-local (x, y) by subtracting the sub-terrain origin."""
        world_xy = np.asarray(world_xy, dtype=np.float64)
        if self.terrain_origins is None:
            raise ValueError("terrain_origins not stored in this cache; cannot map world->local.")
        return world_xy - self.terrain_origins[row, col, :2]

    # ---- fine rasters (derived) ---------------------------------------------
    def rasterize(self, row: int, col: int, res: float, channels=("semantic", "cost", "walkable", "height")) -> dict:
        """Materialise the requested fine channels for one sub-terrain at ``res`` metres/pixel.

        Returns a dict of ``(num_cells*s, num_cells*s)`` arrays in cell-index orientation
        (row ``i`` down = decreasing y, col ``j`` right = increasing x).
        """
        s = self.meta.upsample_factor(res)
        return self._raster(row, col, s, channels)

    def _snap_factor(self, res: float) -> int:
        """Integer fine-pixels per cell nearest to ``res`` (always divides the cell exactly).

        Used for the *internal* raster that :meth:`sample` / :meth:`crop_bev` draw from, so
        the query grid spacing (``res`` / ``out_res``) can be arbitrary while the raster
        resolution stays an exact cell divisor.
        """
        return max(1, int(round(self.meta.cell_size / res)))

    def _raster(self, row: int, col: int, s: int, channels) -> dict:
        """Build the requested fine channels for one sub-terrain given integer upsample ``s``."""
        cm = self.cell_maps[row, col]
        out = {}
        for ch in channels:
            if ch == "semantic":
                out[ch] = semantic_raster(cm, s)
            elif ch == "cost":
                out[ch] = cost_raster(cm, self.meta, s)
            elif ch == "walkable":
                out[ch] = walkable_raster(cm, self.meta, s)
            elif ch == "height":
                out[ch] = height_raster(cm, self.meta, s)
            else:
                raise ValueError(f"unknown channel {ch!r}")
        return out

    def sample(self, row: int, col: int, local_x, local_y, channel: str = "height", res: Optional[float] = None):
        """Sample one channel at continuous sub-terrain-local (x, y).

        ``height``/``cost`` use bilinear interpolation; ``semantic``/``walkable`` use
        nearest (labels don't interpolate). ``res`` sets the internal fine grid the sample
        is drawn from (snapped to the nearest exact cell divisor; defaults to one pixel per
        cell for semantic/walkable, else ``cell/10``). Positions outside the inner walkable
        region return the fill value (NaN for continuous channels, ``wall_id`` for semantic,
        ``False`` for walkable).
        """
        nearest = channel in ("semantic", "walkable")
        if res is None:
            res = self.meta.cell_size if nearest else self.meta.cell_size / 10.0
        s = self._snap_factor(res)
        fine = self._raster(row, col, s, channels=(channel,))[channel]
        return self._sample_fine(fine, local_x, local_y, s, nearest=nearest, channel=channel)

    def _sample_fine(self, fine: np.ndarray, x, y, s: int, nearest: bool, channel: str):
        """Bilinear/nearest sample a fine raster at local (x, y); mirrors the cell<->fine mapping."""
        i_frac, j_frac = self.local_xy_to_cell(x, y)
        # cell-centre i -> fine-row (i+0.5)*s - 0.5 (cell i spans fine rows [i*s, (i+1)*s)).
        rf = (np.asarray(i_frac, dtype=np.float64) + 0.5) * s - 0.5
        cf = (np.asarray(j_frac, dtype=np.float64) + 0.5) * s - 0.5
        Hf, Wf = fine.shape
        inside = (rf >= -0.5) & (rf <= Hf - 0.5) & (cf >= -0.5) & (cf <= Wf - 0.5)

        if nearest:
            ri = np.clip(np.round(rf).astype(int), 0, Hf - 1)
            ci = np.clip(np.round(cf).astype(int), 0, Wf - 1)
            val = fine[ri, ci]
            if channel == "walkable":
                return np.where(inside, val, False)
            return np.where(inside, val, self.meta.wall_id)

        r0 = np.clip(np.floor(rf).astype(int), 0, Hf - 1); r1 = np.clip(r0 + 1, 0, Hf - 1)
        c0 = np.clip(np.floor(cf).astype(int), 0, Wf - 1); c1 = np.clip(c0 + 1, 0, Wf - 1)
        fr = np.clip(rf - r0, 0.0, 1.0); fc = np.clip(cf - c0, 0.0, 1.0)
        v = (fine[r0, c0] * (1 - fr) * (1 - fc) + fine[r0, c1] * (1 - fr) * fc
             + fine[r1, c0] * fr * (1 - fc) + fine[r1, c1] * fr * fc)
        return np.where(inside, v, np.nan)

    def crop_bev(self, row: int, col: int, center_xy, yaw: float, out_size: int, out_res: float,
                 channels=("semantic", "cost", "walkable", "height")) -> dict:
        """Robot-centred, yaw-aligned BEV crop (the diffusion terrain conditioning).

        Samples an ``out_size x out_size`` window at ``out_res`` metres/pixel centred on
        ``center_xy`` (sub-terrain-local) and rotated by ``yaw`` so +row points along the
        robot's forward (+x body) axis. ``out_res`` is arbitrary -- the internal raster is
        built at the nearest exact cell divisor. Returns a dict of ``(out_size, out_size)``
        arrays.
        """
        cx, cy = float(center_xy[0]), float(center_xy[1])
        # Body-frame pixel grid: u forward (+x_body), v left (+y_body); centre at (0,0).
        half = (out_size - 1) / 2.0
        gu, gv = np.meshgrid((np.arange(out_size) - half) * out_res,
                             (np.arange(out_size) - half) * out_res, indexing="ij")
        cyaw, syaw = np.cos(yaw), np.sin(yaw)
        # body (u,v) -> world/local (x,y): rotate by yaw, translate to centre.
        lx = cx + cyaw * gu - syaw * gv
        ly = cy + syaw * gu + cyaw * gv
        # Internal raster at ~out_res (snapped to an exact cell divisor) keeps labels crisp.
        s = self._snap_factor(out_res)
        out = {}
        for ch in channels:
            nearest = ch in ("semantic", "walkable")
            fine = self._raster(row, col, s, channels=(ch,))[ch]
            out[ch] = self._sample_fine(fine, lx, ly, s, nearest=nearest, channel=ch)
        return out

    # ---- persistence ---------------------------------------------------------
    def save(self, path: str) -> None:
        m = self.meta
        np.savez_compressed(
            path,
            format_version=np.int64(self.format_version),
            seed=np.int64(self.seed),
            cell_map_hash=np.array(self.cell_map_hash),
            cell_maps=self.cell_maps.astype(np.int16),
            terrain_origins=(np.array([]) if self.terrain_origins is None
                             else self.terrain_origins.astype(np.float32)),
            cell_size=np.float64(m.cell_size),
            sub_terrain_size=np.float64(m.sub_terrain_size),
            border_width=np.float64(m.border_width),
            num_cells=np.int64(m.num_cells),
            horizontal_scale=np.float64(m.horizontal_scale),
            cost_by_id=m.cost_by_id,
            height_by_id=m.height_by_id,
            wall_id=np.int64(m.wall_id),
            furniture_id=np.int64(m.furniture_id),
            high_platform_id=np.int64(m.high_platform_id),
            high_platform_height=np.float64(m.high_platform_height),
            stairs_axis_x_ids=m.stairs_axis_x_ids,
            stairs_axis_y_ids=m.stairs_axis_y_ids,
        )

    @classmethod
    def load(cls, path: str) -> "TerrainCache":
        d = np.load(path, allow_pickle=False)
        meta = TerrainMeta(
            cell_size=float(d["cell_size"]),
            sub_terrain_size=float(d["sub_terrain_size"]),
            border_width=float(d["border_width"]),
            num_cells=int(d["num_cells"]),
            horizontal_scale=float(d["horizontal_scale"]),
            cost_by_id=d["cost_by_id"],
            height_by_id=d["height_by_id"],
            wall_id=int(d["wall_id"]),
            furniture_id=int(d["furniture_id"]),
            high_platform_id=int(d["high_platform_id"]),
            high_platform_height=float(d["high_platform_height"]),
            stairs_axis_x_ids=d["stairs_axis_x_ids"],
            stairs_axis_y_ids=d["stairs_axis_y_ids"],
        )
        origins = d["terrain_origins"]
        origins = None if origins.size == 0 else origins
        return cls(
            cell_maps=d["cell_maps"].astype(np.int16),
            meta=meta,
            seed=int(d["seed"]),
            terrain_origins=origins,
            cell_map_hash=str(d["cell_map_hash"]),
            format_version=int(d["format_version"]),
        )


def hash_cell_maps(cell_maps: np.ndarray) -> str:
    """Stable md5 of the cell maps, for verifying terrain determinism across runs."""
    import hashlib

    return hashlib.md5(np.ascontiguousarray(cell_maps, dtype=np.int16).tobytes()).hexdigest()
