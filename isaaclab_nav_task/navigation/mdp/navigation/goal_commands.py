# Copyright (c) 2022-2025, Fan Yang and Per Frivik, ETH Zurich.
# All rights reserved.
#
# SPDX-License-Identifier: MIT

"""Goal command generator for robot navigation tasks.

Cell-map architecture:
1. Terrain generation produces a semantic ``cell_map`` per sub-terrain
   (``TerrainImporterWithCellMap.cell_maps``), a coarse grid of cell-type
   enumerations (ground / platform / wall / pit / stairs).
2. This module derives walkable masks from cell semantics and samples
   goal/spawn positions at cell granularity (one cell = ``CELL_SIZE`` metres).
3. Z-height is looked up per cell type from ``CELL_HEIGHT``.

Reachability rules (see :class:`CellMapSampler`):
- Unreachable: walls, and high platforms with no adjacent stairs.
- Spawn / goal candidates: every reachable cell except stairs, i.e.
  ground, low platform, pit, and high platform that has adjacent stairs.

Goals are placed at the cell centre (no intra-cell jitter): entering the
cell is treated as reaching the goal.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Tuple, Optional

import torch

import isaaclab.utils.math as math_utils
from isaaclab.assets import Articulation
from isaaclab.managers import CommandTerm
from isaaclab.markers import VisualizationMarkers
from isaaclab.markers.config import (
    CUBOID_MARKER_CFG,
    GREEN_ARROW_X_MARKER_CFG,
    RED_ARROW_X_MARKER_CFG,
    SPHERE_MARKER_CFG,
)
from isaaclab.utils.math import subtract_frame_transforms, transform_points, yaw_quat

from isaaclab_nav_task.navigation.mdp.math_utils import vec_to_quat
from isaaclab_nav_task.terrains import TERRAIN_DATA as TD

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from .goal_commands_cfg import RobotNavigationGoalCommandCfg


# =============================================================================
# Cell-Map Position Sampler
# =============================================================================

class CellMapSampler:
    """Samples spawn/goal positions from a semantic cell map.

    The terrain exposes a coarse ``cell_map`` per sub-terrain where each cell
    holds a type enum from ``TD.CELL_ENUMERATION``. This sampler derives the set
    of spawn/goal cells from those semantics and returns cell-centre positions
    in sub-terrain-local metres (no intra-cell jitter).

    Coordinate convention -- mirrors ``terrains/mesh/mesh_utils.cell_map_to_mesh``::

        x_local = border + (j + 0.5) * cell_size - full_size / 2
        y_local = border + (H - 1 - i + 0.5) * cell_size - full_size / 2   # y flipped

    where ``(i, j)`` indexes ``cell_map[i, j]`` (i = first axis / +y row, j = column).
    Getting the y-flip or the border offset wrong silently mirrors/shifts goals,
    so this must stay in lock-step with the mesher.
    """

    def __init__(
        self,
        cell_maps: torch.Tensor,
        device: torch.device,
        platform_repeat_count: int = 10,
    ):
        """Initialize the sampler.

        Args:
            cell_maps: Long tensor ``(num_rows, num_cols, H, W)`` of cell-type enums.
            device: Torch device.
            platform_repeat_count: How many times platform cells are weighted in the
                goal/spawn pool (curriculum bias toward platforms).
        """
        self.device = device
        num_rows, num_cols, grid_h, grid_w = cell_maps.shape
        self.num_rows = num_rows
        self.num_cols = num_cols
        self.grid_h = grid_h
        self.grid_w = grid_w
        num_terrains = num_rows * num_cols

        # Flatten terrains with terrain_id = row * num_cols + col.
        # Must match the flattening used in RobotNavigationGoalCommand._resample_command.
        cells = cell_maps.reshape(num_terrains, grid_h, grid_w)

        # Geometry constants (metres).
        self.cell_size = TD.CELL_SIZE
        self.border = TD.SUB_TERRAIN_BORDER_WIDTH
        self.full_size = TD.SUB_TERRAIN_SIZE

        # Per-cell standable height (m) and walkable masks.
        self.cell_z = self._lookup_cell_height(cells)  # (num_terrains, H, W) float
        spawn_goal_mask, platform_mask, high_reachable = self._derive_masks(cells)
        ground_mask = spawn_goal_mask & ~high_reachable   # the low (ground/low/pit) candidates
        self._build_position_tables(
            spawn_goal_mask, platform_mask, high_reachable, ground_mask,
            num_terrains, platform_repeat_count,
        )

    @staticmethod
    def _stairs_enums():
        return [TD.CELL_ENUMERATION[k] for k in TD.STAIRS_ENUMERATION]

    @staticmethod
    def _ramp_enums():
        """Ramp cells only -- the wheeled-terrain subset of the incline family.

        ``_stairs_enums`` covers stairs *and* ramps (they share the ``on_stairs`` exemptions);
        this narrower list is what seeds the half-height reachability flood-fill, so a
        staircase can never be mistaken for access onto a ``mid_platform`` island.
        """
        return [TD.CELL_ENUMERATION[k] for k in getattr(TD, "RAMP_ENUMERATION", {})]

    def _lookup_cell_height(self, cells: torch.Tensor) -> torch.Tensor:
        """Map each cell enum to the height (m) the robot stands at on that cell."""
        H = TD.CELL_HEIGHT
        E = TD.CELL_ENUMERATION
        z_by_enum = {
            E["ground"]:        H["ground"],
            E["low_platform"]:  H["low_platform"],
            E["high_platform"]: H["high_platform"],
            E["wall"]:          H["wall"],
            E["pit"]:           H["pit"],          # pit floor (negative): robot stands in it
            E["pillars"]:       H["wall"],         # obstacle region; height copies wall (never sampled)
            E["furniture"]:     H["wall"],         # dining-set obstacle region; height copies wall (never sampled)
            E["mid_platform"]:  H["mid_platform"], # half-height platform used by the wheeled terrains
            E["deep_pit"]:      H["wall"],         # negative obstacle; height copies wall (never sampled)
        }
        # Stairs are never sampled, but give them a sane height anyway.
        for s in self._stairs_enums():
            z_by_enum[s] = H["high_platform"]

        lut = torch.zeros(max(z_by_enum) + 1, device=self.device)
        for enum_val, z in z_by_enum.items():
            lut[enum_val] = float(z)
        return lut[cells.clamp(min=0)]

    def _derive_masks(self, cells: torch.Tensor):
        """Derive ``(spawn_goal_mask, platform_mask, high_reachable)`` from cell semantics.

        Spawn/goal candidates = ``ground | low_platform | pit | reachable high_platform``.
        Everything else is excluded as a non-target region: walls, stairs, high platforms
        with no stair access, pillars cells (scattered columns), and furniture cells (dining
        sets) -- a cell centre could land on a column/table/chair, so they are obstacle
        regions, never spawn/goal. ``platform_mask`` (low + reachable-high) is a curriculum
        weighting hint.

        A high-platform cell is *reachable* iff its high<->high connected component touches a
        stair: flood-fill from the high cells adjacent to a stair, expanding only through
        high-high 4-adjacency. (The previous ``is_high & stairs_adj`` rule was a bug -- it
        admitted only the single cell physically next to the stair, leaving the interior of
        any multi-cell platform/island unsamplable even though the whole component is
        walkable once climbed.)
        """
        E = TD.CELL_ENUMERATION
        is_ground = cells == E["ground"]
        is_low    = cells == E["low_platform"]
        is_high   = cells == E["high_platform"]
        is_pit    = cells == E["pit"]
        is_wall   = cells == E["wall"]

        is_stairs = torch.zeros_like(cells, dtype=torch.bool)
        for s in self._stairs_enums():
            is_stairs |= cells == s

        high_reachable = is_high & self._neighbor_any(is_stairs)   # seeds: high cells at a stair
        for _ in range(self.grid_h + self.grid_w):                 # flood-fill through high<->high
            grown = high_reachable | (self._neighbor_any(high_reachable) & is_high)
            if torch.equal(grown, high_reachable):
                break
            high_reachable = grown

        # Half-height platforms behave exactly like high platforms one tier down: a direct
        # ground<->mid adjacency is impassable (see _build_flow_graph), so a mid island is
        # reachable only through a ramp. Seeded from ramps only, flood-filled through mid<->mid,
        # then folded into `high_reachable` -- that mask *is* the "elevated group" downstream
        # (spawn<->goal pairing across a bottleneck, platform weighting), so merging here gives
        # the wheeled terrains the same pairing behaviour with no further changes.
        is_mid = cells == E["mid_platform"]
        is_ramp = torch.zeros_like(cells, dtype=torch.bool)
        for r in self._ramp_enums():
            is_ramp |= cells == r

        mid_reachable = is_mid & self._neighbor_any(is_ramp)       # seeds: mid cells at a ramp
        for _ in range(self.grid_h + self.grid_w):                 # flood-fill through mid<->mid
            grown = mid_reachable | (self._neighbor_any(mid_reachable) & is_mid)
            if torch.equal(grown, mid_reachable):
                break
            mid_reachable = grown
        high_reachable = high_reachable | mid_reachable

        spawn_goal_mask = is_ground | is_low | is_pit | high_reachable
        # Defensive: never sample walls, stairs/ramps, or stair-less high platforms.
        spawn_goal_mask &= ~is_wall & ~is_stairs
        platform_mask = is_low | high_reachable
        return spawn_goal_mask, platform_mask, high_reachable

    @staticmethod
    def _neighbor_any(mask: torch.Tensor) -> torch.Tensor:
        """4-neighbourhood OR over the (H, W) grid axes of a (T, H, W) bool tensor."""
        out = torch.zeros_like(mask)
        out[:, 1:, :]  |= mask[:, :-1, :]   # neighbour at i-1
        out[:, :-1, :] |= mask[:, 1:, :]    # neighbour at i+1
        out[:, :, 1:]  |= mask[:, :, :-1]   # neighbour at j-1
        out[:, :, :-1] |= mask[:, :, 1:]    # neighbour at j+1
        return out

    def _build_table(self, mask, num_terrains, repeat_mask=None, repeat_count=1):
        """Pre-compute a padded ``(num_terrains, max_count, 2)`` table of (i, j) cells from a
        boolean ``(num_terrains, H, W)`` mask, plus a per-terrain count. Cells that are also in
        ``repeat_mask`` are duplicated ``repeat_count`` times so a uniform index draw lands on
        them more often (a weighting bias). Padding rows are marked with -1.
        """
        valid_indices = mask.nonzero(as_tuple=False)  # (N, 3): terrain, i, j
        enhanced = []
        for t in range(num_terrains):
            t_valid = valid_indices[valid_indices[:, 0] == t]
            if repeat_mask is not None and repeat_count > 1 and len(t_valid) > 0:
                t_rep = repeat_mask[t].nonzero(as_tuple=False)  # (P, 2): i, j
                if len(t_rep) > 0:
                    vij = t_valid[:, 1:]                          # (V, 2)
                    matches = (vij.unsqueeze(1) == t_rep.unsqueeze(0)).all(dim=2)
                    rep_valid = t_valid[matches.any(dim=1)]
                    if len(rep_valid) > 0:
                        t_valid = torch.cat([t_valid, rep_valid.repeat(repeat_count - 1, 1)], dim=0)
            enhanced.append(t_valid)

        counts = torch.zeros(num_terrains, dtype=torch.long, device=self.device)
        for t in range(num_terrains):
            counts[t] = len(enhanced[t])
        max_count = max(1, int(counts.max().item()))
        positions = torch.full((num_terrains, max_count, 2), -1, dtype=torch.long, device=self.device)
        for t in range(num_terrains):
            n = enhanced[t].shape[0]
            if n > 0:
                positions[t, :n] = enhanced[t][:, 1:]
        return positions, counts

    def _build_position_tables(
        self, spawn_goal_mask, platform_mask, high_mask, ground_mask, num_terrains, platform_repeat_count
    ):
        """Build the default (platform-weighted) candidate table plus the two elevation-group
        tables used by bottleneck terrains, and flag which terrains pair spawn<->goal.
        """
        # Default pool: all spawn/goal candidates, platform cells up-weighted (legacy bias).
        self.positions, self.count_per_terrain = self._build_table(
            spawn_goal_mask, num_terrains, repeat_mask=platform_mask, repeat_count=platform_repeat_count
        )
        # Per-elevation pools (uniform within group), used when spawn/goal must straddle a stair.
        self.positions_high, self.count_high = self._build_table(high_mask, num_terrains)
        self.positions_ground, self.count_ground = self._build_table(ground_mask, num_terrains)
        # A terrain pairs spawn<->goal across the bottleneck iff it has a sizable *connected*
        # reachable-high region (one island) AND ground to pair it with. Using the largest
        # connected component -- not the total high count -- is what excludes the random
        # terrain, whose high platforms are scattered single cells: many of them are reachable
        # (so the total can be large), but no single component approaches an island's size.
        min_high = getattr(TD, "PAIRED_MIN_HIGH_CELLS", 8)
        self.paired = (self._max_component_size(high_mask) >= min_high) & (self.count_ground > 0)

    def _max_component_size(self, mask: torch.Tensor) -> torch.Tensor:
        """Largest 4-connected component size per terrain over a ``(num_terrains, H, W)`` bool
        mask. Iterative label propagation (each cell adopts the min flat-index label among its
        in-mask 4-neighbours until stable); component size = cells sharing a label.
        """
        T, H, W = mask.shape
        idx = torch.arange(T * H * W, device=self.device, dtype=torch.long).reshape(T, H, W)
        BIG = T * H * W + 1
        label = torch.where(mask, idx, torch.full_like(idx, BIG))
        for _ in range(H + W):
            new = label.clone()
            new[:, 1:, :]  = torch.minimum(new[:, 1:, :],  label[:, :-1, :])
            new[:, :-1, :] = torch.minimum(new[:, :-1, :], label[:, 1:, :])
            new[:, :, 1:]  = torch.minimum(new[:, :, 1:],  label[:, :, :-1])
            new[:, :, :-1] = torch.minimum(new[:, :, :-1], label[:, :, 1:])
            new = torch.where(mask, new, torch.full_like(new, BIG))   # non-mask cells stay BIG
            if torch.equal(new, label):
                break
            label = new
        sizes = torch.zeros(T, device=self.device, dtype=torch.long)
        for t in range(T):
            lt = label[t][mask[t]]
            if lt.numel() > 0:
                sizes[t] = torch.unique(lt, return_counts=True)[1].max()
        return sizes   # store (i, j)

    def _sample_table(
        self, positions: torch.Tensor, counts: torch.Tensor, terrain_ids: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Uniformly sample a cell centre per env from a ``(num_terrains, M, 2)`` table.

        Returns (x, y, z) sub-terrain-local metres. Envs whose terrain has no entry in this
        table (count 0 -> padding) return zeros; callers must not use those (e.g. group tables
        are only consumed for ``paired`` terrains, which are guaranteed non-empty).
        """
        n = terrain_ids.shape[0]
        c = counts[terrain_ids].clamp(min=1)
        rand_idx = (torch.rand(n, device=self.device) * c.float()).long()
        selected = positions[terrain_ids, rand_idx]   # (n, 2): i, j
        is_valid = selected[:, 0] >= 0

        x = torch.zeros(n, device=self.device)
        y = torch.zeros(n, device=self.device)
        z = torch.zeros(n, device=self.device)

        if is_valid.any():
            t = terrain_ids[is_valid]
            i = selected[is_valid, 0]
            j = selected[is_valid, 1]
            x[is_valid] = self.border + (j.float() + 0.5) * self.cell_size - self.full_size / 2
            y[is_valid] = self.border + (self.grid_h - 1 - i).float() * self.cell_size \
                + 0.5 * self.cell_size - self.full_size / 2
            z[is_valid] = self.cell_z[t, i, j]

        return x, y, z

    def sample(self, terrain_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample cell-centre positions (default platform-weighted pool) for flat terrain ids
        (row * num_cols + col). Returns (x, y, z) sub-terrain-local metres."""
        return self._sample_table(self.positions, self.count_per_terrain, terrain_ids)

    def sample_group(
        self, terrain_ids: torch.Tensor, high: bool
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample uniformly from one elevation group: the reachable-high cells (``high=True``)
        or the ground/low cells (``high=False``). Used by bottleneck terrains to place spawn
        and goal on opposite sides of the staircase."""
        if high:
            return self._sample_table(self.positions_high, self.count_high, terrain_ids)
        return self._sample_table(self.positions_ground, self.count_ground, terrain_ids)

    def _cell_local_xy(self, ij: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Cell index (i, j) -> sub-terrain-local cell-centre (x, y) in metres.

        Same convention as :meth:`sample`; ``ij`` may be any broadcastable shape.
        """
        i = ij[..., 0].float()
        j = ij[..., 1].float()
        x = self.border + (j + 0.5) * self.cell_size - self.full_size / 2
        y = self.border + (self.grid_h - 1 - i) * self.cell_size + 0.5 * self.cell_size - self.full_size / 2
        return x, y

    def _sample_near_table(
        self, positions: torch.Tensor, terrain_ids: torch.Tensor,
        anchor_xy: torch.Tensor, radius: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample a cell centre within ``radius`` m of ``anchor_xy`` from a position table.

        Args:
            positions: (num_terrains, M, 2) padded cell (i, j) table; -1 = pad.
            terrain_ids: (n,) flat terrain ids (row * num_cols + col).
            anchor_xy: (n, 2) sub-terrain-local anchor (e.g. the spawn cell centre).
            radius: (n,) per-env max distance in metres.

        Returns:
            (x, y, z) sub-terrain-local coordinates in metres. When no candidate lies
            within the radius for an env, falls back to that env's nearest valid cell.
        """
        n = terrain_ids.shape[0]
        cand = positions[terrain_ids]                      # (n, M, 2) cell (i, j); -1 = pad
        valid = cand[..., 0] >= 0                          # (n, M)

        cx, cy = self._cell_local_xy(cand.clamp(min=0))    # (n, M) each
        dist = torch.sqrt((cx - anchor_xy[:, 0:1]) ** 2 + (cy - anchor_xy[:, 1:2]) ** 2)

        within = valid & (dist <= radius.unsqueeze(1))     # (n, M)

        # Envs with nothing inside the radius: fall back to the single nearest valid cell.
        none_within = ~within.any(dim=1)
        if none_within.any():
            d_valid = torch.where(valid, dist, torch.full_like(dist, float("inf")))
            nearest = d_valid.argmin(dim=1)
            within[none_within, nearest[none_within]] = True
            within = within & valid

        weights = within.float() + 1e-9                    # uniform over the in-radius set
        idx = torch.multinomial(weights, 1).squeeze(1)     # (n,)
        rows = torch.arange(n, device=self.device)
        sel = cand[rows, idx].clamp(min=0)                 # (n, 2)

        x, y = self._cell_local_xy(sel)
        z = self.cell_z[terrain_ids, sel[:, 0], sel[:, 1]]
        return x, y, z

    def sample_near(
        self, terrain_ids: torch.Tensor, anchor_xy: torch.Tensor, radius: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample a walkable cell centre within ``radius`` m of ``anchor_xy`` (default pool)."""
        return self._sample_near_table(self.positions, terrain_ids, anchor_xy, radius)

    def sample_near_group(
        self, terrain_ids: torch.Tensor, anchor_xy: torch.Tensor, radius: torch.Tensor, high: bool
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Like :meth:`sample_near` but restricted to one elevation group (reachable-high if
        ``high`` else ground/low). Used to place the goal on the opposite side of the stair
        from the spawn."""
        table = self.positions_high if high else self.positions_ground
        return self._sample_near_table(table, terrain_ids, anchor_xy, radius)

    def _sample_near_geo_table(
        self, positions: torch.Tensor, terrain_ids: torch.Tensor,
        geo_from_spawn: torch.Tensor, radius: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample a cell centre whose GEODESIC (path-length) distance from the spawn is within
        ``radius`` m, from a position table.

        ``geo_from_spawn`` is a per-env spawn-rooted geodesic field (n, H, W) (see
        :meth:`GeodesicField.compute_field`); each candidate cell is scored by its value there
        rather than by straight-line distance, so a goal that is Euclidean-near but only
        reachable via a long detour (e.g. across a bottleneck staircase) is correctly treated
        as far. Falls back to the geodesically nearest *reachable* cell when nothing lies
        within the radius.

        Args:
            positions: (num_terrains, M, 2) padded cell (i, j) table; -1 = pad.
            terrain_ids: (n,) flat terrain ids (row * num_cols + col).
            geo_from_spawn: (n, H, W) spawn-rooted geodesic distance field, aligned with
                ``terrain_ids``. Unreachable cells hold the field's large sentinel.
            radius: (n,) per-env max geodesic distance in metres.

        Returns:
            (x, y, z) sub-terrain-local coordinates in metres.
        """
        n = terrain_ids.shape[0]
        cand = positions[terrain_ids]                      # (n, M, 2) cell (i, j); -1 = pad
        valid = cand[..., 0] >= 0                          # (n, M)
        ci = cand[..., 0].clamp(min=0)
        cj = cand[..., 1].clamp(min=0)
        rows = torch.arange(n, device=self.device).unsqueeze(1)
        geo = geo_from_spawn[rows, ci, cj]                 # (n, M) geodesic dist from spawn

        reachable = valid & (geo < _GEO_UNREACHABLE)       # finite path from spawn exists
        within = reachable & (geo <= radius.unsqueeze(1))  # (n, M) inside the geodesic radius

        # Envs with nothing inside the radius: fall back to the geodesically nearest reachable
        # cell (NOT straight-line nearest), so the goal still respects path topology.
        none_within = ~within.any(dim=1)
        if none_within.any():
            d = torch.where(reachable, geo, torch.full_like(geo, float("inf")))
            nearest = d.argmin(dim=1)
            within[none_within, nearest[none_within]] = True
            within = within & reachable

        weights = within.float() + 1e-9                    # uniform over the in-radius set
        idx = torch.multinomial(weights, 1).squeeze(1)     # (n,)
        sel = cand[torch.arange(n, device=self.device), idx].clamp(min=0)  # (n, 2)

        x, y = self._cell_local_xy(sel)
        z = self.cell_z[terrain_ids, sel[:, 0], sel[:, 1]]
        return x, y, z

    def sample_near_geo(
        self, terrain_ids: torch.Tensor, geo_from_spawn: torch.Tensor, radius: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample a walkable cell centre within ``radius`` m GEODESIC of the spawn (default pool)."""
        return self._sample_near_geo_table(self.positions, terrain_ids, geo_from_spawn, radius)

    def sample_near_geo_group(
        self, terrain_ids: torch.Tensor, geo_from_spawn: torch.Tensor, radius: torch.Tensor, high: bool
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Like :meth:`sample_near_geo` but restricted to one elevation group (reachable-high if
        ``high`` else ground/low). Used to place the goal on the opposite side of the stair from
        the spawn while still honouring the geodesic distance curriculum."""
        table = self.positions_high if high else self.positions_ground
        return self._sample_near_geo_table(table, terrain_ids, geo_from_spawn, radius)


# =============================================================================
# Geodesic Flow Field
# =============================================================================

# Geodesic field values at or above this are treated as "unreachable" (the field's INF
# sentinel is 1e9; real path lengths are < ~100 m, so this cleanly separates them).
_GEO_UNREACHABLE = 1.0e8

# 4-neighbour directions (di, dj): 0 up, 1 down, 2 left, 3 right.
_GEO_DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))
_GEO_J_AXIS = (2, 3)   # left/right -> bridged by stairs_left/right
_GEO_I_AXIS = (0, 1)   # up/down    -> bridged by stairs_up/down
_GEO_EDGE_DIR_FOR_STEP = {
    (1, 0): 0,    # neighbour below: GeodesicField._shift(..., di=-1)
    (-1, 0): 1,   # neighbour above
    (0, 1): 2,    # neighbour right
    (0, -1): 3,   # neighbour left
}
_GEO_STEP_FOR_EDGE_DIR = {
    d: (-di, -dj) for d, (di, dj) in enumerate(_GEO_DIRS)
}


class GeodesicField:
    """Geodesic distance/flow over the terrain cell map (path-aware navigation reward).

    Replaces straight-line distance -- which makes the robot park at the closest point to
    a platform (never detouring to the stairs) and drop off ledges -- with distance along
    the *traversable* path. Connectivity is derived from cell-type semantics + stair
    direction (NOT height), matching how the generator built the terrain: stairs are the
    only ground<->high-platform link, a direct ground/high adjacency is impassable. The
    field is a training-only privileged signal; the policy never sees it (SRU: planning
    internalised into the network from depth + the straight-line goal command).
    """

    def __init__(
        self,
        cell_maps: torch.Tensor,
        device: torch.device,
        num_iters: int | None = None,
        pillar_footprints=None,
        pillar_clearance: float = 0.0,
    ):
        self.device = device
        self.num_rows, self.num_cols, self.grid_h, self.grid_w = cell_maps.shape
        self.num_terrains = self.num_rows * self.num_cols
        self.cell_size = TD.CELL_SIZE
        self.border = TD.SUB_TERRAIN_BORDER_WIDTH
        self.full_size = TD.SUB_TERRAIN_SIZE
        self.num_iters = num_iters if num_iters is not None else 2 * (self.grid_h + self.grid_w)
        self.pillar_clearance = float(pillar_clearance)
        self.pillar_rects_cpu = self._build_pillar_rects_cpu(pillar_footprints)

        cells = cell_maps.reshape(self.num_terrains, self.grid_h, self.grid_w).to(device=device, dtype=torch.long)
        self.cells = cells
        self.pillar_safe_xy_cpu, self.pillar_passable_cpu = self._build_pillar_safe_points_cpu()
        E = TD.CELL_ENUMERATION
        self._cost = torch.ones(max(E.values()) + 1, device=device)
        for name, enum_val in E.items():
            self._cost[enum_val] = float(TD.CELL_TRAVERSAL_COST.get(name, 1.0))
        self.adjacency, self.edge_weight = self._build_flow_graph(cells)

        # Stairs mask (T, H, W): cells the robot legitimately changes height on. Used by
        # ``is_on_stairs`` to exempt stair traversal from the ledge-drop guards -- a step-down
        # spikes the base's downward velocity above the drop threshold just like a free-fall,
        # so without this exemption descending stairs is mis-classified as a drop (terminated +
        # penalised), and the policy learns to refuse stairs (and, downstream, to refuse going
        # up at all). Keyed on cell *type*, not velocity, so it never mistakes a real drop.
        stairs_names = ("stairs_up", "stairs_down", "stairs_left", "stairs_right")
        self.stairs_mask = torch.zeros_like(cells, dtype=torch.bool)
        for name in stairs_names:
            if name in E:
                self.stairs_mask |= cells == E[name]

    def _build_flow_graph(self, cells: torch.Tensor):
        """4-neighbour connectivity + edge weights from cell-type semantics (no height).

        Edge A-B exists iff both walkable and one of: both low-group
        {ground, low_platform, pit, pillars}, except low_platform<->pit; both
        high_platform; or A/B is a stairs cell
        aligned with the travel axis (the only ground<->high link). Weight = cell_size x
        mean per-cell traversal cost. Pillar cells stay connected because some can be threaded,
        but each edge through/near them is additionally checked against the actual pillar box
        footprints, inflated by the path pillar-clearance margin.

        `furniture` (dining sets) is deliberately NOT in the low group: unlike the thin
        `pillars` the robot threads between, a dining set fills its cell, so it forms no
        edges and becomes an isolated obstacle the flow routes AROUND (the masked bilinear
        sample in `sample_distance` drops these unreachable cells, keeping the field smooth).
        """
        E = TD.CELL_ENUMERATION
        T, H, W = cells.shape
        walkable = cells != E["wall"]
        # NOTE: furniture is intentionally absent here -> no connecting edges -> routed around.
        low = (cells == E["ground"]) | (cells == E["low_platform"]) | (cells == E["pit"]) | (cells == E["pillars"])
        low_platform = cells == E["low_platform"]
        pit = cells == E["pit"]
        high = cells == E["high_platform"]
        # Ramps bridge exactly like stairs, one elevation tier down (ground <-> mid_platform),
        # and share the "name says which way the platform lies" convention, so they join the
        # same per-axis bridge sets. `mid` is deliberately NOT folded into the `low` group:
        # keeping a direct ground<->mid adjacency impassable is what makes the ramp the only
        # way onto a half-height island (the bottleneck property the stairs give `high`).
        mid = cells == E["mid_platform"]
        stairs_x = (
            (cells == E["stairs_right"]) | (cells == E["stairs_left"])
            | (cells == E["ramp_right"]) | (cells == E["ramp_left"])
        )   # bridge along j
        stairs_y = (
            (cells == E["stairs_up"]) | (cells == E["stairs_down"])
            | (cells == E["ramp_up"]) | (cells == E["ramp_down"])
        )   # bridge along i
        cost = self._cost[cells]

        adjacency = torch.zeros(T, H, W, 4, dtype=torch.bool, device=self.device)
        edge_weight = torch.full((T, H, W, 4), float("inf"), device=self.device)
        for d, (di, dj) in enumerate(_GEO_DIRS):
            nb_walk, valid = self._shift(walkable, di, dj, fill=False)
            nb_low, _ = self._shift(low, di, dj, fill=False)
            nb_low_platform, _ = self._shift(low_platform, di, dj, fill=False)
            nb_pit, _ = self._shift(pit, di, dj, fill=False)
            nb_high, _ = self._shift(high, di, dj, fill=False)
            nb_mid, _ = self._shift(mid, di, dj, fill=False)
            nb_sx, _ = self._shift(stairs_x, di, dj, fill=False)
            nb_sy, _ = self._shift(stairs_y, di, dj, fill=False)
            nb_cost, _ = self._shift(cost, di, dj, fill=1.0)

            axis_stairs = (stairs_x | nb_sx) if d in _GEO_J_AXIS else (stairs_y | nb_sy)
            low_pit_boundary = (low_platform & nb_pit) | (pit & nb_low_platform)
            connect = (
                (low & nb_low & ~low_pit_boundary) | (high & nb_high) | (mid & nb_mid) | axis_stairs
            )
            edge = walkable & nb_walk & valid & connect

            adjacency[..., d] = edge
            w = self.cell_size * 0.5 * (cost + nb_cost)
            edge_weight[..., d] = torch.where(edge, w, torch.full_like(w, float("inf")))

        if self.pillar_clearance > 0.0 and any(rects is not None for rects in self.pillar_rects_cpu):
            self._apply_pillar_clearance(adjacency, edge_weight)
        return adjacency, edge_weight

    def _build_pillar_rects_cpu(self, pillar_footprints) -> list[tuple[torch.Tensor, ...] | None]:
        """Convert pillar footprints into sub-terrain-local xy rectangles on CPU."""
        rects_by_terrain: list[tuple[torch.Tensor, ...] | None] = [None] * self.num_terrains
        if pillar_footprints is None:
            return rects_by_terrain

        for row in range(self.num_rows):
            for col in range(self.num_cols):
                terrain_id = row * self.num_cols + col
                fp = pillar_footprints[row][col]
                if fp is None:
                    continue
                fp = torch.as_tensor(fp, dtype=torch.float32, device="cpu").reshape(-1, 6)
                if fp.numel() == 0:
                    continue
                i = fp[:, 0]
                j = fp[:, 1]
                cx = fp[:, 2]
                cy = fp[:, 3]
                w = fp[:, 4]
                d = fp[:, 5]
                center_x = self.border + (j + 0.5) * self.cell_size - self.full_size / 2 + cx
                center_y = self.border + (self.grid_h - 1 - i + 0.5) * self.cell_size - self.full_size / 2 + cy
                rects_by_terrain[terrain_id] = (
                    center_x - 0.5 * w,
                    center_x + 0.5 * w,
                    center_y - 0.5 * d,
                    center_y + 0.5 * d,
                )
        return rects_by_terrain

    def _cell_center_xy_cpu(self, i: int, j: int) -> torch.Tensor:
        x = self.border + (float(j) + 0.5) * self.cell_size - self.full_size / 2
        y = self.border + (self.grid_h - 1 - float(i) + 0.5) * self.cell_size - self.full_size / 2
        return torch.tensor([x, y], dtype=torch.float32, device="cpu")

    def _build_pillar_safe_points_cpu(self):
        """Find a high-clearance representative point inside each pillar cell."""
        safe_by_terrain: list[torch.Tensor | None] = [None] * self.num_terrains
        passable_by_terrain: list[torch.Tensor | None] = [None] * self.num_terrains
        if self.pillar_clearance <= 0.0:
            return safe_by_terrain, passable_by_terrain

        pillar_id = TD.CELL_ENUMERATION["pillars"]
        # Sample a small local grid inside the 2m cell. Keeping a little edge margin avoids
        # selecting points exactly on cell boundaries, which tend to produce brittle segments.
        edge_margin = min(0.15, 0.25 * self.cell_size)
        local = torch.linspace(
            -0.5 * self.cell_size + edge_margin,
            0.5 * self.cell_size - edge_margin,
            7,
            device="cpu",
        )
        gx, gy = torch.meshgrid(local, local, indexing="xy")
        offsets = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=1)

        for terrain_id, rects in enumerate(self.pillar_rects_cpu):
            if rects is None:
                continue
            cells_cpu = self.cells[terrain_id].detach().cpu()
            pillar_cells = (cells_cpu == pillar_id).nonzero(as_tuple=False)
            if pillar_cells.numel() == 0:
                continue
            safe_xy = torch.zeros(self.grid_h, self.grid_w, 2, dtype=torch.float32, device="cpu")
            passable = torch.zeros(self.grid_h, self.grid_w, dtype=torch.bool, device="cpu")
            x0, x1, y0, y1 = rects
            for i_t, j_t in pillar_cells.tolist():
                center = self._cell_center_xy_cpu(i_t, j_t)
                pts = center.unsqueeze(0) + offsets
                x = pts[:, 0:1]
                y = pts[:, 1:2]
                dx = torch.maximum(x0.unsqueeze(0) - x, x - x1.unsqueeze(0)).clamp_min(0.0)
                dy = torch.maximum(y0.unsqueeze(0) - y, y - y1.unsqueeze(0)).clamp_min(0.0)
                min_dist = torch.sqrt((dx * dx + dy * dy).min(dim=1).values)
                best_idx = int(min_dist.argmax().item())
                safe_xy[i_t, j_t] = pts[best_idx]
                passable[i_t, j_t] = bool(min_dist[best_idx] >= self.pillar_clearance)
            safe_by_terrain[terrain_id] = safe_xy
            passable_by_terrain[terrain_id] = passable
        return safe_by_terrain, passable_by_terrain

    def _cell_waypoint_xy_cpu(self, terrain_id: int, i: int, j: int) -> torch.Tensor:
        safe_xy = self.pillar_safe_xy_cpu[terrain_id]
        passable = self.pillar_passable_cpu[terrain_id]
        if safe_xy is not None and passable is not None and bool(passable[i, j]):
            return safe_xy[i, j]
        return self._cell_center_xy_cpu(i, j)

    @staticmethod
    def _points_clear_rects_cpu(pts: torch.Tensor, rects: tuple[torch.Tensor, ...], clearance: float) -> bool:
        x0, x1, y0, y1 = rects
        x = pts[:, 0:1]
        y = pts[:, 1:2]
        dx = torch.maximum(x0.unsqueeze(0) - x, x - x1.unsqueeze(0)).clamp_min(0.0)
        dy = torch.maximum(y0.unsqueeze(0) - y, y - y1.unsqueeze(0)).clamp_min(0.0)
        min_dist_sq = (dx * dx + dy * dy).min()
        return bool(min_dist_sq >= clearance * clearance)

    def _edge_has_pillar_clearance(self, terrain_id: int, i: int, j: int, d: int) -> bool:
        rects = self.pillar_rects_cpu[terrain_id]
        if rects is None:
            return True
        di, dj = _GEO_STEP_FOR_EDGE_DIR[d]
        a = self._cell_waypoint_xy_cpu(terrain_id, i, j)
        b = self._cell_waypoint_xy_cpu(terrain_id, i + di, j + dj)
        step = max(0.1, min(0.25, self.pillar_clearance * 0.5))
        n = max(2, int(float(torch.norm(b - a).item()) / step) + 1)
        t = torch.linspace(0.0, 1.0, n, device="cpu").unsqueeze(1)
        pts = a.unsqueeze(0) + (b - a).unsqueeze(0) * t
        return self._points_clear_rects_cpu(pts, rects, self.pillar_clearance)

    def _apply_pillar_clearance(self, adjacency: torch.Tensor, edge_weight: torch.Tensor):
        """Remove coarse graph edges whose centre-line is too close to actual pillar boxes."""
        for terrain_id, rects in enumerate(self.pillar_rects_cpu):
            if rects is None:
                continue
            cells_cpu = self.cells[terrain_id].detach().cpu()
            passable = self.pillar_passable_cpu[terrain_id]
            pillar_id = TD.CELL_ENUMERATION["pillars"]
            clear = adjacency[terrain_id].detach().cpu().clone()
            edge_ids = clear.nonzero(as_tuple=False)
            for i, j, d in edge_ids.tolist():
                di, dj = _GEO_STEP_FOR_EDGE_DIR[d]
                ni, nj = i + di, j + dj
                if not (0 <= ni < self.grid_h and 0 <= nj < self.grid_w):
                    clear[i, j, d] = False
                    continue
                src_is_pillar = bool(cells_cpu[i, j] == pillar_id)
                dst_is_pillar = bool(cells_cpu[ni, nj] == pillar_id)
                if not src_is_pillar and not dst_is_pillar:
                    continue
                if passable is not None and (
                    (src_is_pillar and not bool(passable[i, j]))
                    or (dst_is_pillar and not bool(passable[ni, nj]))
                ):
                    clear[i, j, d] = False
                    continue
                if not self._edge_has_pillar_clearance(terrain_id, i, j, d):
                    clear[i, j, d] = False
            adjacency[terrain_id] = clear.to(device=self.device)
        edge_weight.masked_fill_(~adjacency, float("inf"))

    @staticmethod
    def _shift(x: torch.Tensor, di: int, dj: int, fill):
        """Neighbour values at offset (di, dj) + validity mask; border -> fill/invalid."""
        out = torch.full_like(x, fill)
        valid = torch.zeros(x.shape, dtype=torch.bool, device=x.device)
        H, W = x.shape[1], x.shape[2]
        si, sj = slice(max(di, 0), H + min(di, 0)), slice(max(dj, 0), W + min(dj, 0))
        gi, gj = slice(max(-di, 0), H + min(-di, 0)), slice(max(-dj, 0), W + min(-dj, 0))
        out[:, si, sj] = x[:, gi, gj]
        valid[:, si, sj] = True
        return out, valid

    def compute_field(self, terrain_ids: torch.Tensor, goal_ij: torch.Tensor) -> torch.Tensor:
        """Geodesic distance from every cell to the goal, per env. (n, H, W); unreachable
        cells stay at a large value. Weighted wavefront (Dijkstra) over the flow graph."""
        n = terrain_ids.shape[0]
        H, W = self.grid_h, self.grid_w
        w = self.edge_weight[terrain_ids]          # (n, H, W, 4)
        INF = 1.0e9
        dist = torch.full((n, H, W), INF, device=self.device)
        rows = torch.arange(n, device=self.device)
        dist[rows, goal_ij[:, 0], goal_ij[:, 1]] = 0.0
        for _ in range(self.num_iters):
            best = dist
            for d, (di, dj) in enumerate(_GEO_DIRS):
                nb_dist, _ = self._shift(dist, di, dj, fill=INF)
                best = torch.minimum(best, nb_dist + w[..., d])
            if torch.equal(best, dist):
                break
            dist = best
        return dist

    def local_xy_to_cell(self, local_xy: torch.Tensor) -> torch.Tensor:
        """Sub-terrain-local (x, y) m -> fractional cell (i, j); inverse of CellMapSampler
        (note the y-flip)."""
        x, y = local_xy[:, 0], local_xy[:, 1]
        j = (x + self.full_size / 2 - self.border) / self.cell_size - 0.5
        i = (self.grid_h - 1) - ((y + self.full_size / 2 - self.border) / self.cell_size - 0.5)
        return torch.stack([i, j], dim=1)

    def is_on_stairs(self, terrain_ids: torch.Tensor, local_xy: torch.Tensor) -> torch.Tensor:
        """Per-env bool: is the robot currently on (or adjacent to) a stairs cell?

        Maps each robot position to its cell and tests a 3x3 neighbourhood of ``stairs_mask``.
        The neighbourhood (not just the rounded cell) absorbs the coarse ``CELL_SIZE`` grid: a
        step-down happens right at the stairs<->ground boundary, where rounding can land the
        robot one cell off the stairs. Used to exempt stair descent from the drop guards.

        Args:
            terrain_ids: (n,) flat terrain ids (row * num_cols + col).
            local_xy: (n, 2) sub-terrain-local positions in metres.
        Returns:
            (n,) bool, True where the robot is on/next to a stairs cell.
        """
        n = terrain_ids.shape[0]
        ij = self.local_xy_to_cell(local_xy)
        i = ij[:, 0].round().long().clamp_(0, self.grid_h - 1)
        j = ij[:, 1].round().long().clamp_(0, self.grid_w - 1)
        sm = self.stairs_mask[terrain_ids]                 # (n, H, W)
        rows = torch.arange(n, device=self.device)
        on = torch.zeros(n, dtype=torch.bool, device=self.device)
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                ii = (i + di).clamp(0, self.grid_h - 1)
                jj = (j + dj).clamp(0, self.grid_w - 1)
                on |= sm[rows, ii, jj]
        return on

    def sample_distance(self, geo_field: torch.Tensor, local_xy: torch.Tensor) -> torch.Tensor:
        """Bilinear-interpolate a per-env geodesic field at sub-terrain-local (x, y).

        Args:
            geo_field: (N, H, W) per-env distance fields (from :meth:`compute_field`).
            local_xy: (N, 2) sub-terrain-local positions in metres.
        Returns:
            (N,) geodesic distance to the goal at each position. Interpolation is continuous,
            so the per-step delta stays smooth despite the coarse cell grid.
        """
        N, H, W = geo_field.shape
        ij = self.local_xy_to_cell(local_xy)
        i = ij[:, 0].clamp(0.0, H - 1.0)
        j = ij[:, 1].clamp(0.0, W - 1.0)
        i0 = i.floor().long(); i1 = (i0 + 1).clamp(max=H - 1)
        j0 = j.floor().long(); j1 = (j0 + 1).clamp(max=W - 1)
        fi = i - i0
        fj = j - j0
        n = torch.arange(N, device=self.device)
        # MASKED bilinear: only average over reachable corners. Unreachable cells (walls /
        # disconnected) sit at ~1e9; a naive bilinear bleeds a huge value in from any
        # adjacent obstacle corner and blows the distance up, so they are excluded and the
        # weights renormalised over the reachable corners.
        UNREACH = 1.0e5
        num = torch.zeros(N, device=self.device)
        den = torch.zeros(N, device=self.device)
        for (ii, jj, wgt) in (
            (i0, j0, (1 - fi) * (1 - fj)), (i0, j1, (1 - fi) * fj),
            (i1, j0, fi * (1 - fj)),       (i1, j1, fi * fj),
        ):
            v = geo_field[n, ii, jj]
            m = wgt * (v < UNREACH).float()
            num = num + torch.where(v < UNREACH, v, torch.zeros_like(v)) * m
            den = den + m
        # All corners unreachable (graph-disconnected goal): return a bounded "far" value
        # rather than the 1e9 sentinel, so the progress reward can't spike by ~1e9.
        far = 2.0 * self.full_size
        return torch.where(den > 0, (num / den.clamp_min(1e-9)).clamp(max=far), torch.full_like(num, far))


# =============================================================================
# Success Rate Tracker
# =============================================================================

class SuccessRateTracker:
    """Tracks navigation success rates using a rolling buffer."""

    def __init__(self, num_envs: int, device: torch.device, buffer_size: int = 10):
        self.device = device
        self.buffer_size = buffer_size
        self.buffer = torch.full((num_envs, buffer_size), -1.0, device=device)
        self.write_index = torch.zeros(num_envs, dtype=torch.long, device=device)

    def record_result(self, success: torch.Tensor, env_ids: torch.Tensor):
        indices = self.write_index[env_ids] % self.buffer_size
        self.buffer[env_ids, indices] = success[env_ids].float()
        self.write_index[env_ids] += 1

    def add(self, results: torch.Tensor, env_ids: torch.Tensor):
        """Legacy alias."""
        self.record_result(results, env_ids)

    def clear(self, env_ids: torch.Tensor):
        self.buffer[env_ids] = -1.0
        self.write_index[env_ids] = 0

    def get_success_rate(self) -> torch.Tensor:
        filled_count = (self.buffer >= 0).sum(dim=1).clamp(min=1)
        success_count = (self.buffer > 0).sum(dim=1)
        return success_count.float() / filled_count.float()


# =============================================================================
# Main Navigation Goal Command Generator
# =============================================================================

class RobotNavigationGoalCommand(CommandTerm):
    """Command generator for robot navigation goal positions.

    Samples goal and spawn positions from terrain-provided valid_mask.
    """

    cfg: RobotNavigationGoalCommandCfg

    def __init__(self, cfg: RobotNavigationGoalCommandCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)

        self.env = env
        self.robot: Articulation = env.scene[cfg.asset_name]

        # Terrain configuration
        terrain_cfg = env.scene.terrain.cfg.terrain_generator
        self.num_terrain_rows = terrain_cfg.num_rows
        self.num_terrain_cols = terrain_cfg.num_cols
        self.terrain_size = terrain_cfg.size[0]

        # Initialize buffers
        self._init_command_buffers()
        self._init_tracking_buffers()
        self._init_metrics()

        # Position sampling (lazy initialization)
        self._sampling_initialized = False
        self._position_sampler: Optional[CellMapSampler] = None

    def _init_command_buffers(self):
        """Initialize command state buffers."""
        # Goal in body frame: [direction_x, direction_y, direction_z, log_distance]
        self.goal_command_body = torch.zeros(self.num_envs, 4, device=self.device)
        self.goal_command_body_unscaled = torch.ones(self.num_envs, 3, device=self.device)

        # World frame positions
        self.goal_position_world = torch.zeros(self.num_envs, 3, device=self.device)
        self.goal_position_world[:, 2] = 0.5

        self.spawn_position_world = torch.zeros(self.num_envs, 3, device=self.device)
        self.spawn_position_world[:, 2] = 0.5
        self.spawn_position_world[:, :2] = self.env.scene.env_origins[:, :2]

        self.spawn_heading_world = torch.zeros(self.num_envs, device=self.device)

    def _init_tracking_buffers(self):
        """Initialize goal tracking buffers."""
        self.steps_at_goal = torch.zeros(self.num_envs, device=self.device)
        self.time_at_goal = torch.zeros(self.num_envs, device=self.device)
        self.required_steps_at_goal = 4.0 / self.env.step_dt

        # Per-env goal-sampling radius (grown by the goal_distance_levels curriculum).
        self.goal_radius = torch.full(
            (self.num_envs,), self.cfg.initial_goal_radius, device=self.device
        )

        self.initial_distance_to_goal = torch.zeros(self.num_envs, device=self.device)
        self.distance_to_goal = torch.zeros(self.num_envs, device=self.device)
        self.previous_distance_to_goal = torch.zeros(self.num_envs, device=self.device)
        self.closest_distance_to_goal = torch.zeros(self.num_envs, device=self.device)

        # Geodesic (path-aware) distance, maintained alongside the Euclidean one above so
        # both progress rewards can coexist. The per-env field is allocated lazily once the
        # GeodesicField (hence H, W) exists; these scalars track the geodesic distance at
        # the robot's current/previous position.
        self.geo_field = None
        self.geo_distance_to_goal = torch.zeros(self.num_envs, device=self.device)
        self.previous_geo_distance_to_goal = torch.zeros(self.num_envs, device=self.device)

        # Privileged waypoint path published by the oracle/planner. The policy still owns
        # tracking; these buffers only describe the legal route and the robot's projection on it.
        n_wp = self.cfg.path_waypoint_count
        self.path_waypoints_local = torch.zeros(self.num_envs, n_wp, 2, device=self.device)
        self.path_arclength = torch.zeros(self.num_envs, n_wp, device=self.device)
        self.path_length = torch.zeros(self.num_envs, device=self.device)
        self.path_progress = torch.zeros(self.num_envs, device=self.device)
        self.previous_path_progress = torch.zeros(self.num_envs, device=self.device)
        self.path_cross_track_error = torch.zeros(self.num_envs, device=self.device)
        self.path_tangent_world = torch.zeros(self.num_envs, 2, device=self.device)
        self.path_tangent_world[:, 0] = 1.0
        # Nearest-segment index from the previous tracking update; anchors the windowed search
        # in _update_path_tracking (continuity guard against the argmin flipping to a distant
        # part of the path where it curves back near itself).
        self.path_seg_idx = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

        # Whether each robot is currently on/next to a stairs cell. Refreshed every step in
        # ``_update_distance_tracking`` and read by the drop guards (drop_termination /
        # drop_penalty / geodesic_progress) to exempt legitimate stair descent.
        self.on_stairs = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        # --- Stair-use reward state (read by mdp.rewards.stair_traversal) -----------------
        # A reward-worthy "stair use" is one clean traversal: the robot enters a stairs region,
        # dwells on it long enough (条件1), changes height while there (条件2), then leaves
        # again (条件3: 进出各一次). The state machine in ``_update_stair_traversal`` is driven
        # every step from ``on_stairs`` and emits the one-shot ``stair_traversal_reward`` on the
        # qualifying exit step.
        self.stairs_entry_z = torch.zeros(self.num_envs, device=self.device)       # base z at entry
        self.stairs_dwell_time = torch.zeros(self.num_envs, device=self.device)    # s on stairs, this run
        self.stairs_z_change = torch.zeros(self.num_envs, device=self.device)      # |z - entry_z|, this run
        self.stairs_traversal_count = torch.zeros(self.num_envs, device=self.device)  # valid traversals so far
        self.stair_traversal_reward = torch.zeros(self.num_envs, device=self.device)  # one-shot, per step

        self.total_distance_traveled = torch.zeros(self.num_envs, device=self.device)
        self.previous_position = torch.zeros(self.num_envs, 3, device=self.device)

        self.goal_reach_count = torch.zeros(self.num_envs, device=self.device)
        self.success_tracker = SuccessRateTracker(self.num_envs, self.device, buffer_size=10)

        # Independent mastery windows for the two adaptive curricula. Decoupled from the
        # metrics `success_tracker` (so curriculum clears never distort the logged success
        # rate) and from each other (so promoting one axis never resets the other's window).
        self.distance_success = SuccessRateTracker(self.num_envs, self.device, buffer_size=3)
        self.terrain_success = SuccessRateTracker(self.num_envs, self.device, buffer_size=3)

    def _init_metrics(self):
        """Initialize performance metrics."""
        self.metrics["velocity_toward_goal"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["velocity_magnitude"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["success_rate"] = torch.zeros(self.num_envs, device=self.device)
        # Cruising speed: mean planar speed over the APPROACH phase only (before the robot
        # reaches and dwells at the goal). velocity_magnitude above is a last-step snapshot
        # dominated by the ~20-step dwell, so it understates the real travel speed.
        self.metrics["cruise_velocity"] = torch.zeros(self.num_envs, device=self.device)
        self._cruise_vel_sum = torch.zeros(self.num_envs, device=self.device)
        self._approach_steps = torch.zeros(self.num_envs, device=self.device)
        # Geodesic-field sanity metrics (logged per reset at the freshly sampled spawn->goal):
        #   geo_distance   = initial geodesic (path) distance.
        #   geo_path_ratio = geo / euclidean. Should be >= 1 always, and notably > 1 when the
        #   goal is behind an obstacle / up stairs. ~1 everywhere => field not capturing
        #   detours; < 1 => a bug (a path can't be shorter than the straight line).
        self.metrics["geo_distance"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["geo_path_ratio"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["path_progress_fraction"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["path_cross_track"] = torch.zeros(self.num_envs, device=self.device)

    # =========================================================================
    # Command Interface
    # =========================================================================

    def __str__(self) -> str:
        return f"NavigationGoalCommand:\n\tCommand dimension: {tuple(self.command.shape[1:])}\n"

    @property
    def command(self) -> torch.Tensor:
        return self.goal_command_body

    def _get_unscaled_command(self) -> torch.Tensor:
        return self.goal_command_body_unscaled

    # ----- Tracking accessors (stable public names for reward/termination/obs) -----

    @property
    def pos_command_b(self) -> torch.Tensor:
        return self.goal_command_body

    @property
    def pos_command_w(self) -> torch.Tensor:
        return self.goal_position_world

    @property
    def pos_spawn_w(self) -> torch.Tensor:
        return self.spawn_position_world

    @property
    def closes_distance_to_goal(self) -> torch.Tensor:
        return self.closest_distance_to_goal

    @property
    def time_at_goal_in_steps(self) -> torch.Tensor:
        return self.steps_at_goal

    @property
    def required_time_at_goal_in_steps(self) -> float:
        return self.required_steps_at_goal

    @property
    def goal_reached_buffer(self) -> SuccessRateTracker:
        return self.success_tracker

    @property
    def goal_reached_counter(self) -> torch.Tensor:
        return self.goal_reach_count

    @property
    def distance_traveled(self) -> torch.Tensor:
        return self.total_distance_traveled

    @property
    def previous_pos_3d(self) -> torch.Tensor:
        return self.previous_position

    # =========================================================================
    # Waypoint Path Oracle
    # =========================================================================

    def _cell_to_local_xy(self, cells_ij: torch.Tensor) -> torch.Tensor:
        """Cell indices ``(..., 2)`` -> sub-terrain-local xy metres."""
        ij = cells_ij.to(device=self.device, dtype=torch.float32)
        i, j = ij[..., 0], ij[..., 1]
        x = self._geodesic.border + (j + 0.5) * self._geodesic.cell_size - self._geodesic.full_size / 2
        y = self._geodesic.border + (self._geodesic.grid_h - 1 - i + 0.5) * self._geodesic.cell_size \
            - self._geodesic.full_size / 2
        return torch.stack([x, y], dim=-1)

    def _waypoint_cell_to_local_xy(self, terrain_id: int, cells_ij: torch.Tensor) -> torch.Tensor:
        """Cell path indices -> waypoint xy, using per-cell safe points inside pillar cells."""
        xy = self._cell_to_local_xy(cells_ij)
        safe_xy = self._geodesic.pillar_safe_xy_cpu[int(terrain_id)]
        passable = self._geodesic.pillar_passable_cpu[int(terrain_id)]
        if safe_xy is None or passable is None or cells_ij.numel() == 0:
            return xy

        cells_cpu = cells_ij.detach().cpu().long()
        use_safe = passable[cells_cpu[:, 0], cells_cpu[:, 1]]
        if bool(use_safe.any()):
            xy_cpu = xy.detach().cpu()
            xy_cpu[use_safe] = safe_xy[cells_cpu[use_safe, 0], cells_cpu[use_safe, 1]]
            xy = xy_cpu.to(device=self.device)
        return xy

    def _trace_waypoint_cells(
        self, terrain_id: int, field: torch.Tensor, start_ij: torch.Tensor, goal_ij: torch.Tensor
    ) -> torch.Tensor:
        """Trace a legal cell path by descending only along geodesic graph edges."""
        field_cpu = field.detach().cpu()
        edge_cpu = self._geodesic.edge_weight[int(terrain_id)].detach().cpu()
        H, W = field_cpu.shape
        cur = (int(start_ij[0].item()), int(start_ij[1].item()))
        goal = (int(goal_ij[0].item()), int(goal_ij[1].item()))
        path = [cur]
        visited = {cur}

        for _ in range(self.cfg.path_trace_max_len):
            if cur == goal:
                break
            best = None
            best_v = float(field_cpu[cur])
            for di, dj in _GEO_DIRS:
                ni, nj = cur[0] + di, cur[1] + dj
                if not (0 <= ni < H and 0 <= nj < W) or (ni, nj) in visited:
                    continue
                d = _GEO_EDGE_DIR_FOR_STEP.get((di, dj))
                if d is None or not torch.isfinite(edge_cpu[cur[0], cur[1], d]):
                    continue
                v = float(field_cpu[ni, nj])
                if v < best_v:
                    best = (ni, nj)
                    best_v = v
            if best is None:
                break
            path.append(best)
            visited.add(best)
            cur = best

        return torch.tensor(path, device=self.device, dtype=torch.long)

    def _local_xy_to_cell_index_cpu(self, xy: torch.Tensor) -> torch.Tensor:
        """CPU helper: local xy -> rounded/clamped cell indices."""
        x, y = xy[:, 0], xy[:, 1]
        j = (x + self._geodesic.full_size / 2 - self._geodesic.border) / self._geodesic.cell_size - 0.5
        i = (self._geodesic.grid_h - 1) - (
            (y + self._geodesic.full_size / 2 - self._geodesic.border) / self._geodesic.cell_size - 0.5
        )
        return torch.stack([
            i.round().long().clamp(0, self._geodesic.grid_h - 1),
            j.round().long().clamp(0, self._geodesic.grid_w - 1),
        ], dim=1)

    def _combine_rects(self, rect_groups: list[tuple[torch.Tensor, ...] | None]) -> tuple[torch.Tensor, ...] | None:
        rect_groups = [rects for rects in rect_groups if rects is not None and rects[0].numel() > 0]
        if not rect_groups:
            return None
        return tuple(torch.cat(parts, dim=0) for parts in zip(*rect_groups))

    def _rects_for_mask_cpu(self, mask: torch.Tensor):
        """Axis-aligned local-xy rectangles for true cells in a semantic mask."""
        ij = mask.nonzero(as_tuple=False)
        if ij.numel() == 0:
            return None

        i = ij[:, 0].float()
        j = ij[:, 1].float()
        cs = self._geodesic.cell_size
        x0 = self._geodesic.border + j * cs - self._geodesic.full_size / 2
        x1 = x0 + cs
        y0 = self._geodesic.border + (self._geodesic.grid_h - 1 - i) * cs - self._geodesic.full_size / 2
        y1 = y0 + cs
        return x0, x1, y0, y1

    def _cell_obstacle_rects_cpu(self, cells_cpu: torch.Tensor, include_pillars: bool = False):
        """Axis-aligned local-xy rectangles for full-cell semantic obstacles."""
        E = TD.CELL_ENUMERATION
        # `deep_pit` is a *negative* full-cell obstacle: it forms no flow-graph edges, so the
        # coarse route already avoids it, but shortcutting works on straight-line geometry and
        # would happily cut a chord across the hole without this.
        blocked = (
            (cells_cpu == E["wall"]) | (cells_cpu == E["furniture"]) | (cells_cpu == E["deep_pit"])
        )
        if include_pillars:
            blocked |= cells_cpu == E["pillars"]
        return self._rects_for_mask_cpu(blocked)

    def _elevation_edge_rects_cpu(self, cells_cpu: torch.Tensor, path_on_high: bool):
        """Full-cell rectangles across the current path's elevation discontinuity."""
        E = TD.CELL_ENUMERATION
        is_stairs = torch.zeros_like(cells_cpu, dtype=torch.bool)
        for stair_id in TD.STAIRS_ENUMERATION.values():
            is_stairs |= cells_cpu == stair_id
        if path_on_high:
            blocked = (cells_cpu != E["high_platform"]) & ~is_stairs
        else:
            blocked = cells_cpu == E["high_platform"]
        return self._rects_for_mask_cpu(blocked)

    def _stair_side_rects_cpu(self, cells_cpu: torch.Tensor):
        """Axis-aligned rectangles for stair side rails/edges in sub-terrain-local xy."""
        E = TD.CELL_ENUMERATION
        stairs_x = (cells_cpu == E["stairs_right"]) | (cells_cpu == E["stairs_left"])
        stairs_y = (cells_cpu == E["stairs_up"]) | (cells_cpu == E["stairs_down"])
        rail_t = max(float(getattr(TD, "STAIR_RAILING_THICKNESS", 0.05)), 1e-3)
        cs = self._geodesic.cell_size
        rects = []

        def _append_rects(mask: torch.Tensor, side_axis: str):
            ij = mask.nonzero(as_tuple=False)
            if ij.numel() == 0:
                return
            i = ij[:, 0].float()
            j = ij[:, 1].float()
            x0 = self._geodesic.border + j * cs - self._geodesic.full_size / 2
            x1 = x0 + cs
            y0 = self._geodesic.border + (self._geodesic.grid_h - 1 - i) * cs - self._geodesic.full_size / 2
            y1 = y0 + cs
            if side_axis == "y":
                rects.append((x0, x1, y0, y0 + rail_t))
                rects.append((x0, x1, y1 - rail_t, y1))
            else:
                rects.append((x0, x0 + rail_t, y0, y1))
                rects.append((x1 - rail_t, x1, y0, y1))

        _append_rects(stairs_x, "y")
        _append_rects(stairs_y, "x")
        return self._combine_rects(rects)

    def _clearance_rect_groups_for_shortcut(self, terrain_id: int, cells_cpu: torch.Tensor):
        """Obstacle rectangles used by waypoint shortcutting.

        Walls and furniture are full-cell obstacles. Pillars use the actual sampled box
        footprints for this terrain; if those runtime footprints are unavailable, fall back
        to treating pillar cells as full-cell obstacles rather than publishing an unsafe
        shortcut through unknown geometry.
        """
        groups = []
        obstacle_clearance = float(getattr(self.cfg, "path_obstacle_clearance", 0.0))
        pillar_clearance = float(getattr(self.cfg, "path_pillar_clearance", 0.0))
        stair_side_clearance = float(getattr(self.cfg, "path_stair_side_clearance", 0.0))

        pillar_rects = self._geodesic.pillar_rects_cpu[int(terrain_id)]
        cell_rects = self._cell_obstacle_rects_cpu(cells_cpu, include_pillars=pillar_rects is None)
        if cell_rects is not None and obstacle_clearance > 0.0:
            groups.append((cell_rects, obstacle_clearance))
        if pillar_rects is not None and pillar_clearance > 0.0:
            groups.append((pillar_rects, pillar_clearance))
        stair_side_rects = self._stair_side_rects_cpu(cells_cpu)
        if stair_side_rects is not None and stair_side_clearance > 0.0:
            groups.append((stair_side_rects, stair_side_clearance))
        return groups

    def _has_obstacle_clearance(self, pts: torch.Tensor, rect_groups) -> bool:
        """Continuous point-to-rectangle clearance test for a sampled segment."""
        for rects, clearance in rect_groups:
            if not self._points_clear_rects_cpu(pts, rects, clearance):
                return False
        return True

    @staticmethod
    def _points_clear_rects_cpu(pts: torch.Tensor, blocked_rects, clearance: float) -> bool:
        if blocked_rects is None or clearance <= 0.0:
            return True

        x0, x1, y0, y1 = blocked_rects
        x = pts[:, 0:1]
        y = pts[:, 1:2]
        dx = torch.maximum(x0.unsqueeze(0) - x, x - x1.unsqueeze(0)).clamp_min(0.0)
        dy = torch.maximum(y0.unsqueeze(0) - y, y - y1.unsqueeze(0)).clamp_min(0.0)
        min_dist_sq = (dx * dx + dy * dy).min()
        return bool(min_dist_sq >= clearance * clearance)

    def _segment_clear_for_shortcut(
        self,
        cells_cpu: torch.Tensor,
        rect_groups,
        a_xy: torch.Tensor,
        b_xy: torch.Tensor,
    ) -> bool:
        """Conservative line-of-sight check for waypoint shortcutting.

        Shortcuts are allowed only within one open elevation group and never across stairs,
        furniture/wall regions, or high/low boundaries. Pillars are checked against their
        actual box footprints, so shortcutting cannot turn a legal coarse route into a narrow
        squeeze along obstacle geometry. Stair approach/traversal therefore stays explicit in
        the published path.
        """
        d = float(torch.norm(b_xy - a_xy).item())
        elevation_clearance = float(getattr(self.cfg, "path_elevation_edge_clearance", 0.0))
        clearance = max([float(c) for _, c in rect_groups] + [elevation_clearance, 0.0])
        sample_step = max(0.1, min(0.25, max(clearance, 1e-6) * 0.5))
        n = max(2, int(d / sample_step) + 1)
        t = torch.linspace(0.0, 1.0, n, device="cpu").unsqueeze(1)
        pts = a_xy.detach().cpu().unsqueeze(0) + (b_xy.detach().cpu() - a_xy.detach().cpu()).unsqueeze(0) * t

        ij = self._local_xy_to_cell_index_cpu(pts)
        keep = torch.ones(ij.shape[0], dtype=torch.bool)
        keep[1:] = (ij[1:] != ij[:-1]).any(dim=1)
        ij = ij[keep]

        sem = cells_cpu[ij[:, 0], ij[:, 1]]
        E = TD.CELL_ENUMERATION
        stair_ids = {E[name] for name in TD.STAIRS_ENUMERATION}
        if bool(((sem == E["wall"]) | (sem == E["furniture"])).any()):
            return False
        if any(bool((sem == sid).any()) for sid in stair_ids):
            return False
        low_pit_boundary = ((sem[:-1] == E["low_platform"]) & (sem[1:] == E["pit"])) | (
            (sem[:-1] == E["pit"]) & (sem[1:] == E["low_platform"])
        )
        if bool(low_pit_boundary.any()):
            return False
        high = sem == E["high_platform"]
        high_all = bool(high.all())
        low_all = bool((~high).all())
        if not (high_all or low_all):
            return False
        if not self._has_obstacle_clearance(pts, rect_groups):
            return False
        if elevation_clearance > 0.0:
            elevation_rects = self._elevation_edge_rects_cpu(cells_cpu, path_on_high=high_all)
            if not self._points_clear_rects_cpu(pts, elevation_rects, elevation_clearance):
                return False
        return True

    def _shortcut_waypoint_xy(self, terrain_id: int, xy: torch.Tensor) -> torch.Tensor:
        """Greedy shortcutting on open, same-elevation terrain; keeps stairs intact."""
        if xy.shape[0] <= 2:
            return xy
        cells_cpu = self._geodesic.cells[int(terrain_id)].detach().cpu()
        rect_groups = self._clearance_rect_groups_for_shortcut(terrain_id, cells_cpu)
        out = [xy[0]]
        i = 0
        n = xy.shape[0]
        while i < n - 1:
            j = n - 1
            while j > i + 1 and not self._segment_clear_for_shortcut(cells_cpu, rect_groups, xy[i], xy[j]):
                j -= 1
            out.append(xy[j])
            i = j
        return torch.stack(out, dim=0)

    def _polyline_clear_for_shortcut(self, cells_cpu: torch.Tensor, rect_groups, xy: torch.Tensor) -> bool:
        """Check every segment of a candidate smoothed polyline with shortcut clearances."""
        for i in range(xy.shape[0] - 1):
            if not self._segment_clear_for_shortcut(cells_cpu, rect_groups, xy[i], xy[i + 1]):
                return False
        return True

    def _chaikin_corner_cut(self, xy: torch.Tensor) -> torch.Tensor:
        """One endpoint-preserving Chaikin corner-cut pass."""
        if xy.shape[0] <= 2:
            return xy
        cut = float(getattr(self.cfg, "path_smoothing_corner_cut", 0.25))
        cut = max(1e-3, min(0.49, cut))
        pts = [xy[0]]
        for i in range(xy.shape[0] - 1):
            p0 = xy[i]
            p1 = xy[i + 1]
            pts.append((1.0 - cut) * p0 + cut * p1)
            pts.append(cut * p0 + (1.0 - cut) * p1)
        pts.append(xy[-1])
        return torch.stack(pts, dim=0)

    def _smooth_open_run(self, cells_cpu: torch.Tensor, rect_groups, xy: torch.Tensor) -> torch.Tensor:
        """Smooth one same-elevation open run; reject passes that violate clearance."""
        iterations = max(0, int(getattr(self.cfg, "path_smoothing_iterations", 0)))
        if xy.shape[0] <= 2 or iterations == 0:
            return xy
        smoothed = xy
        for _ in range(iterations):
            candidate = self._chaikin_corner_cut(smoothed)
            if not self._polyline_clear_for_shortcut(cells_cpu, rect_groups, candidate):
                break
            smoothed = candidate
        return smoothed

    def _smooth_waypoint_xy(self, terrain_id: int, xy: torch.Tensor) -> torch.Tensor:
        """Collision-checked smoothing for open same-elevation path runs."""
        if xy.shape[0] <= 2 or int(getattr(self.cfg, "path_smoothing_iterations", 0)) <= 0:
            return xy

        cells_cpu = self._geodesic.cells[int(terrain_id)].detach().cpu()
        rect_groups = self._clearance_rect_groups_for_shortcut(terrain_id, cells_cpu)
        segment_clear = [
            self._segment_clear_for_shortcut(cells_cpu, rect_groups, xy[i], xy[i + 1])
            for i in range(xy.shape[0] - 1)
        ]

        out: list[torch.Tensor] = []

        def append_piece(piece: torch.Tensor):
            nonlocal out
            if piece.numel() == 0:
                return
            pts = list(piece)
            if out and pts and torch.allclose(out[-1], pts[0]):
                pts = pts[1:]
            out.extend(pts)

        run = [xy[0]]
        for i, is_clear in enumerate(segment_clear):
            if is_clear:
                run.append(xy[i + 1])
                continue
            append_piece(self._smooth_open_run(cells_cpu, rect_groups, torch.stack(run, dim=0)))
            run = [xy[i + 1]]
        append_piece(self._smooth_open_run(cells_cpu, rect_groups, torch.stack(run, dim=0)))

        if len(out) < 2:
            return xy
        return torch.stack(out, dim=0)

    def _resample_path_xy(self, xy: torch.Tensor, n_out: int) -> torch.Tensor:
        """Resample a local-xy polyline at a fixed real-world spacing, into an ``n_out``-slot buffer.

        Arc-length-normalised resampling (``linspace(0, total, n_out)``) would make backbone
        point density inversely proportional to path length: a short path gets a needlessly
        dense backbone while a long one gets a coarse one, even though this same backbone sets
        the resolution ``_update_path_tracking`` uses for cross-track-error/tangent tracking --
        so route length would silently change tracking precision. Sampling every
        ``path_waypoint_spacing`` metres instead keeps that resolution constant regardless of
        route length. ``n_out`` is a fixed buffer size (for the batched per-env tensor); paths
        shorter than ``n_out * path_waypoint_spacing`` just repeat the final point in the unused
        tail slots (zero-length segments, already handled the same way short/degenerate paths
        are elsewhere in this method).
        """
        if xy.shape[0] <= 1:
            return xy[:1].repeat(n_out, 1)
        seg_len = torch.norm(xy[1:] - xy[:-1], dim=1)
        arc = torch.cat([torch.zeros(1, device=self.device), torch.cumsum(seg_len, dim=0)])
        total = arc[-1]
        if float(total.item()) < 1e-6:
            return xy[:1].repeat(n_out, 1)
        targets = (torch.arange(n_out, device=self.device, dtype=torch.float32) * self.cfg.path_waypoint_spacing).clamp(max=float(total.item()))
        idx = torch.searchsorted(arc, targets, right=True) - 1
        idx = idx.clamp(0, xy.shape[0] - 2)
        denom = (arc[idx + 1] - arc[idx]).clamp_min(1e-6)
        u = ((targets - arc[idx]) / denom).unsqueeze(1)
        return xy[idx] + (xy[idx + 1] - xy[idx]) * u

    def _recompute_path_arclength(self, env_ids: torch.Tensor):
        wp = self.path_waypoints_local[env_ids]
        seg_len = torch.norm(wp[:, 1:] - wp[:, :-1], dim=-1)
        self.path_arclength[env_ids, 0] = 0.0
        self.path_arclength[env_ids, 1:] = torch.cumsum(seg_len, dim=1)
        self.path_length[env_ids] = self.path_arclength[env_ids, -1]

    def _build_waypoint_paths(
        self,
        env_ids: torch.Tensor,
        terrain_indices: torch.Tensor,
        start_local_xy: torch.Tensor,
        goal_local_xy: torch.Tensor,
        start_ij: torch.Tensor,
        goal_ij: torch.Tensor,
    ):
        """Publish fixed-length waypoint paths for the selected envs."""
        n_wp = self.cfg.path_waypoint_count
        for k, env_id in enumerate(env_ids.tolist()):
            terrain_id = int(terrain_indices[k].item())
            cells = self._trace_waypoint_cells(terrain_id, self.geo_field[env_id], start_ij[k], goal_ij[k])
            xy = self._waypoint_cell_to_local_xy(terrain_id, cells)
            xy[0] = start_local_xy[k]
            xy[-1] = goal_local_xy[k]
            xy = self._shortcut_waypoint_xy(terrain_id, xy)
            xy = self._smooth_waypoint_xy(terrain_id, xy)
            self.path_waypoints_local[env_id] = self._resample_path_xy(xy, n_wp)
        self._recompute_path_arclength(env_ids)

    def _update_path_tracking(self, local_xy: torch.Tensor, env_ids: torch.Tensor | None = None, seed: bool = False):
        """Project robot positions onto the published waypoint polyline.

        The nearest-segment search is windowed around the previous match (``path_seg_idx``)
        rather than a full re-scan every step: on paths that curve back near themselves
        (U-shaped detours, tight turns near stairs/pillars), an unrestricted argmin can flip to
        a distant, non-adjacent segment between two spatially-close robot positions even though
        the robot moved smoothly -- discontinuously jumping ``path_progress`` /
        ``path_tangent_world``, which feed the waypoint observation and reward terms directly.
        A full re-search still runs when ``seed=True`` (no prior match exists yet) or when the
        windowed match is implausibly far (``path_seg_relock_dist`` -- a genuine off-path/lost
        event, not ordinary tracking).
        """
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        wp = self.path_waypoints_local[env_ids]
        seg = wp[:, 1:] - wp[:, :-1]
        seg_len_sq = (seg * seg).sum(dim=-1).clamp_min(1e-9)
        rel = local_xy.unsqueeze(1) - wp[:, :-1]
        u = ((rel * seg).sum(dim=-1) / seg_len_sq).clamp(0.0, 1.0)
        proj = wp[:, :-1] + seg * u.unsqueeze(-1)
        dist_sq = ((local_xy.unsqueeze(1) - proj) ** 2).sum(dim=-1)

        rows = torch.arange(env_ids.shape[0], device=self.device)
        n_seg = dist_sq.shape[1]

        if seed:
            seg_idx = dist_sq.argmin(dim=1)
        else:
            prev_idx = self.path_seg_idx[env_ids]
            seg_range = torch.arange(n_seg, device=self.device).unsqueeze(0)
            in_window = (seg_range - prev_idx.unsqueeze(1)).abs() <= self.cfg.path_seg_search_window
            windowed_dist = torch.where(in_window, dist_sq, torch.full_like(dist_sq, float("inf")))
            windowed_idx = windowed_dist.argmin(dim=1)
            global_idx = dist_sq.argmin(dim=1)
            lost = windowed_dist[rows, windowed_idx].sqrt() > self.cfg.path_seg_relock_dist
            seg_idx = torch.where(lost, global_idx, windowed_idx)

        best_u = u[rows, seg_idx]
        best_seg = seg[rows, seg_idx]
        best_seg_len = best_seg.norm(dim=1).clamp_min(1e-6)
        progress = self.path_arclength[env_ids, seg_idx] + best_u * best_seg_len

        if not seed:
            self.previous_path_progress[env_ids] = self.path_progress[env_ids]
        self.path_progress[env_ids] = progress
        if seed:
            self.previous_path_progress[env_ids] = progress
        self.path_cross_track_error[env_ids] = dist_sq[rows, seg_idx].sqrt()
        self.path_tangent_world[env_ids] = best_seg / best_seg_len.unsqueeze(1)
        self.path_seg_idx[env_ids] = seg_idx

    def _interpolate_path_points(self, target_s: torch.Tensor) -> torch.Tensor:
        """Interpolate local-xy path points at target arc lengths. ``target_s`` is (N, K)."""
        n, k = target_s.shape
        target_s = torch.minimum(target_s, self.path_length.unsqueeze(1)).clamp_min(0.0)
        idx = (self.path_arclength.unsqueeze(1) <= target_s.unsqueeze(-1)).sum(dim=-1) - 1
        idx = idx.clamp(0, self.cfg.path_waypoint_count - 2)
        rows = torch.arange(n, device=self.device).unsqueeze(1).expand(-1, k)
        a = self.path_waypoints_local[rows, idx]
        b = self.path_waypoints_local[rows, idx + 1]
        s0 = self.path_arclength[rows, idx]
        s1 = self.path_arclength[rows, idx + 1]
        u = ((target_s - s0) / (s1 - s0).clamp_min(1e-6)).unsqueeze(-1)
        return a + (b - a) * u

    def waypoint_observation(
        self,
        num_waypoints: int | None = None,
        spacing: float | None = None,
        distance_scale: float | None = None,
        include_progress: bool = True,
    ) -> torch.Tensor:
        """Future waypoint carrots plus path-following state in the robot body frame.

        ``include_progress`` gates ``remaining`` (arc-length left to the goal) and
        ``progress_frac`` (fraction of the *whole* published path completed): both require
        knowing the full route from here to the goal, which is privileged (class-B) information
        a real student can never reconstruct from onboard depth + memory -- unlike the bounded-
        horizon carrots/tangent/cross-track terms, which only describe the path near the robot's
        current position. Set False for actor observations (e.g. the teacher's policy group);
        leave True for the critic, which may use privileged information freely.
        """
        k = num_waypoints if num_waypoints is not None else self.cfg.path_obs_waypoint_count
        ds = spacing if spacing is not None else self.cfg.path_obs_spacing
        scale = distance_scale if distance_scale is not None else self.cfg.path_obs_distance_scale
        offsets = torch.arange(1, k + 1, device=self.device, dtype=torch.float32).unsqueeze(0) * ds
        pts_local = self._interpolate_path_points(self.path_progress.unsqueeze(1) + offsets)

        terrain = self.env.scene.terrain
        origins = terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]
        pts_world = torch.zeros(self.num_envs, k, 3, device=self.device)
        pts_world[..., :2] = pts_local + origins[:, None, :2]
        pts_world[..., 2] = self.robot.data.root_pos_w[:, None, 2]

        inverse_pos, inverse_rot = subtract_frame_transforms(
            self.robot.data.root_pos_w,
            self.robot.data.root_quat_w,
        )
        pts_body = transform_points(pts_world, inverse_pos, inverse_rot)[..., :2].reshape(self.num_envs, -1) / scale

        tangent_point = self.robot.data.root_pos_w.clone()
        tangent_point[:, :2] += self.path_tangent_world
        tangent_body = transform_points(tangent_point.unsqueeze(1), inverse_pos, inverse_rot).squeeze(1)[:, :2]
        tangent_body = tangent_body / tangent_body.norm(dim=1, keepdim=True).clamp_min(1e-6)

        on_path = (self.path_cross_track_error <= self.cfg.path_corridor_width).float()
        state_terms = [self.path_cross_track_error / scale]
        if include_progress:
            remaining = (self.path_length - self.path_progress).clamp_min(0.0) / scale
            progress_frac = self.path_progress / self.path_length.clamp_min(1e-6)
            state_terms += [remaining, progress_frac.clamp(0.0, 1.0)]
        state_terms.append(on_path)
        state = torch.stack(state_terms, dim=1)
        return torch.cat([pts_body, tangent_body, state], dim=1)

    # =========================================================================
    # Position Sampling
    # =========================================================================

    def _initialize_position_sampling(self):
        """Initialize position sampling from the terrain cell map (lazy, once)."""
        if self._sampling_initialized:
            return

        terrain = self.env.scene.terrain
        cell_maps = getattr(terrain, "cell_maps", None)
        if cell_maps is None:
            raise ValueError(
                "Terrain exposes no cell_maps. Ensure the scene uses "
                "TerrainImporterWithCellMap with a cell-map sub-terrain generator."
            )

        cell_maps_t = torch.as_tensor(cell_maps, device=self.device, dtype=torch.long)
        self._position_sampler = CellMapSampler(cell_maps_t, device=self.device)
        self._geodesic = GeodesicField(
            cell_maps_t,
            device=self.device,
            pillar_footprints=getattr(terrain, "pillar_footprints", None),
            pillar_clearance=self.cfg.path_pillar_clearance,
        )
        self.geo_field = torch.zeros(
            self.num_envs, self._geodesic.grid_h, self._geodesic.grid_w, device=self.device
        )
        self._sampling_initialized = True

    # =========================================================================
    # Command Sampling and Update
    # =========================================================================

    def _resample_command(self, env_ids: Sequence[int]):
        """Sample new goal and spawn positions from the cell map.

        Goal and spawn share the same candidate mask (walkable cells minus
        stairs); they are drawn independently. Positions are cell centres
        (no intra-cell jitter) -- entering the goal cell counts as reaching it.
        """
        self._initialize_position_sampling()
        if isinstance(env_ids, torch.Tensor):
            env_ids_t = env_ids.to(device=self.device, dtype=torch.long)
        elif isinstance(env_ids, slice):
            env_ids_t = torch.arange(self.num_envs, device=self.device)[env_ids]
        else:
            env_ids_t = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)

        # Flat terrain id = row * num_cols + col (matches CellMapSampler flattening).
        terrain = self.env.scene.terrain
        levels = terrain.terrain_levels[env_ids]   # row
        types = terrain.terrain_types[env_ids]     # col
        terrain_indices = levels * self.num_terrain_cols + types

        # Reset tracking
        self._reset_tracking_state(env_ids)

        # Sample the spawn cell uniformly, then sample the goal from walkable cells
        # within the per-env radius of the spawn (keeps the goal inside the reward's
        # effective range and within one episode's reach; radius grows via curriculum).
        spawn_x, spawn_y, spawn_z = self._position_sampler.sample(terrain_indices)
        radius = self.goal_radius[env_ids]

        # Bottleneck terrains: force spawn and goal onto opposite elevation groups (one on a
        # high island, one on the ground) so the only connected route -- hence the path the
        # geodesic reward follows -- crosses the single staircase. Which side the spawn lands
        # on is randomised per env, so both ascending and descending get trained.
        paired = self._position_sampler.paired[terrain_indices]
        if bool(paired.any()):
            spawn_high = torch.rand(terrain_indices.shape[0], device=self.device) < 0.5
            on_high = paired & spawn_high
            on_ground = paired & ~spawn_high
            sxh, syh, szh = self._position_sampler.sample_group(terrain_indices, high=True)
            sxg, syg, szg = self._position_sampler.sample_group(terrain_indices, high=False)
            spawn_x = torch.where(on_high, sxh, torch.where(on_ground, sxg, spawn_x))
            spawn_y = torch.where(on_high, syh, torch.where(on_ground, syg, spawn_y))
            spawn_z = torch.where(on_high, szh, torch.where(on_ground, szg, spawn_z))

        spawn_local_xy = torch.stack([spawn_x, spawn_y], dim=1)

        # Spawn-rooted geodesic field: path-length distance from the spawn to every cell. Goal
        # candidates are filtered by their value here, so the per-env ``goal_radius`` bounds the
        # real traversal length rather than straight-line distance. This is what makes the
        # distance curriculum bite on bottleneck/island terrains -- a goal one cliff away is
        # Euclidean-near but geodesically far (it must detour to the single staircase). The
        # field is symmetric, so distance(spawn->cell) == distance(cell->spawn).
        spawn_ij = self._geodesic.local_xy_to_cell(spawn_local_xy).round().long()
        spawn_ij[:, 0].clamp_(0, self._geodesic.grid_h - 1)
        spawn_ij[:, 1].clamp_(0, self._geodesic.grid_w - 1)
        geo_from_spawn = self._geodesic.compute_field(terrain_indices, spawn_ij)

        goal_x, goal_y, goal_z = self._position_sampler.sample_near_geo(
            terrain_indices, geo_from_spawn, radius
        )

        if bool(paired.any()):
            # Goal on the opposite group from spawn (geodesically nearest within radius, via the
            # same radius-aware sampler so the goal-distance curriculum still applies). For
            # bottleneck terrains this guarantees the chosen path crosses the single staircase.
            gxh, gyh, gzh = self._position_sampler.sample_near_geo_group(terrain_indices, geo_from_spawn, radius, high=True)
            gxg, gyg, gzg = self._position_sampler.sample_near_geo_group(terrain_indices, geo_from_spawn, radius, high=False)
            goal_x = torch.where(on_high, gxg, torch.where(on_ground, gxh, goal_x))
            goal_y = torch.where(on_high, gyg, torch.where(on_ground, gyh, goal_y))
            goal_z = torch.where(on_high, gzg, torch.where(on_ground, gzh, goal_z))

        # Goal-rooted field for the path-aware progress reward (distance-to-goal from any
        # position). Geodesic selection above already restricts goals to cells with a finite
        # path from the spawn, so every goal is reachable and no disconnection re-roll is needed.
        goal_ij = self._geodesic.local_xy_to_cell(torch.stack([goal_x, goal_y], dim=1)).round().long()
        goal_ij[:, 0].clamp_(0, self._geodesic.grid_h - 1)
        goal_ij[:, 1].clamp_(0, self._geodesic.grid_w - 1)
        self.geo_field[env_ids] = self._geodesic.compute_field(terrain_indices, goal_ij)
        goal_local_xy = torch.stack([goal_x, goal_y], dim=1)
        self._build_waypoint_paths(env_ids_t, terrain_indices, spawn_local_xy, goal_local_xy, spawn_ij, goal_ij)

        # Convert to world coordinates
        terrain_origins = terrain.terrain_origins[levels, types]

        # Update goal position (cell centre + small constant height for the marker)
        self.goal_position_world[env_ids, 0] = terrain_origins[:, 0] + goal_x
        self.goal_position_world[env_ids, 1] = terrain_origins[:, 1] + goal_y
        self.goal_position_world[env_ids, 2] = goal_z + 0.5

        # Small spawn height offset to prevent clipping into terrain
        # Note: The robot's default_root_state already includes standing height (~0.5m)
        spawn_offset = 0.05

        # Update spawn/env origin
        terrain.env_origins[env_ids, 0] = terrain_origins[:, 0] + spawn_x
        terrain.env_origins[env_ids, 1] = terrain_origins[:, 1] + spawn_y
        terrain.env_origins[env_ids, 2] = spawn_z + spawn_offset

        # Track spawn position
        self.spawn_position_world[env_ids, 0] = terrain_origins[:, 0] + spawn_x
        self.spawn_position_world[env_ids, 1] = terrain_origins[:, 1] + spawn_y
        self.spawn_position_world[env_ids, 2] = spawn_z + spawn_offset

        # --- Re-place the robot at the freshly sampled spawn ----------------------------
        # _reset_idx order is: curriculum.compute() (updates terrain_levels) -> event
        # reset_base (teleports the robot using env_origins) -> ... -> command.reset()
        # (this method, which only now writes the new env_origins). So reset_base used the
        # PREVIOUS episode's env_origins: whenever the curriculum just changed this env's
        # level, the robot would sit in the OLD sub-terrain while the goal is sampled in the
        # NEW one. Command reset runs last, so we have the final say -- re-place the base
        # using the fresh env_origins, preserving the yaw the reset event randomised.
        root_pose = self.robot.data.default_root_state[env_ids_t, :7].clone()
        root_pose[:, :3] += self.env.scene.env_origins[env_ids_t]      # fresh spawn origin
        root_pose[:, 3:7] = self.robot.data.root_quat_w[env_ids_t]     # keep randomised yaw
        self.robot.write_root_pose_to_sim(root_pose, env_ids=env_ids_t)
        self.robot.write_root_velocity_to_sim(
            torch.zeros((env_ids_t.shape[0], 6), device=self.device), env_ids=env_ids_t
        )

        # Initialize distance metrics from the robot's actual (re-placed) base position, so
        # they stay consistent with _update_distance_tracking (which reads root_pos_w).
        new_base_pos = root_pose[:, :3]
        self.initial_distance_to_goal[env_ids] = torch.norm(
            new_base_pos - self.goal_position_world[env_ids], dim=1
        )
        self.closest_distance_to_goal[env_ids] = self.initial_distance_to_goal[env_ids]
        self.previous_position[env_ids] = new_base_pos
        # Seed distance trackers so the progress reward (prev - cur) is ~0 on the first
        # post-reset step instead of spiking off a stale previous-episode distance.
        self.distance_to_goal[env_ids] = self.initial_distance_to_goal[env_ids]
        self.previous_distance_to_goal[env_ids] = self.initial_distance_to_goal[env_ids]

        # Seed the geodesic distance at the (re-placed) spawn, same anti-spike reasoning.
        spawn_local_xy = new_base_pos[:, :2] - terrain_origins[:, :2]
        geo_at_spawn = self._geodesic.sample_distance(self.geo_field[env_ids], spawn_local_xy)
        self.geo_distance_to_goal[env_ids] = geo_at_spawn
        self.previous_geo_distance_to_goal[env_ids] = geo_at_spawn
        self._update_path_tracking(spawn_local_xy, env_ids_t, seed=True)

        # Sanity metrics for the geodesic field (logged at this reset).
        self.metrics["geo_distance"][env_ids] = geo_at_spawn
        self.metrics["geo_path_ratio"][env_ids] = geo_at_spawn / self.initial_distance_to_goal[env_ids].clamp_min(1e-6)

    def _reset_tracking_state(self, env_ids: Sequence[int]):
        """Reset tracking state for specified environments."""
        self.steps_at_goal[env_ids] = 0
        self.time_at_goal[env_ids] = 0
        self.total_distance_traveled[env_ids] = 0.0
        self.previous_position[env_ids] = self.robot.data.root_pos_w[env_ids].clone()
        self._cruise_vel_sum[env_ids] = 0.0
        self._approach_steps[env_ids] = 0.0
        self.path_progress[env_ids] = 0.0
        self.previous_path_progress[env_ids] = 0.0
        self.path_cross_track_error[env_ids] = 0.0

        # Reset the stair-traversal state machine. Clearing ``on_stairs`` here is what stops a
        # spurious "exit" event firing on the first post-reset step: the robot is teleported to
        # a fresh spawn, so the previous episode's on-stairs value must not be carried across.
        self.on_stairs[env_ids] = False
        self.stairs_entry_z[env_ids] = self.robot.data.root_pos_w[env_ids, 2]
        self.stairs_dwell_time[env_ids] = 0.0
        self.stairs_z_change[env_ids] = 0.0
        self.stairs_traversal_count[env_ids] = 0.0
        self.stair_traversal_reward[env_ids] = 0.0

    def _update_command(self):
        """Update command in body frame."""
        # Transform goal to body frame
        inverse_pos, inverse_rot = subtract_frame_transforms(
            self.robot.data.root_pos_w,
            self.robot.data.root_quat_w
        )
        goal_in_body = transform_points(
            self.goal_position_world.unsqueeze(1),
            inverse_pos,
            inverse_rot
        ).squeeze(1)

        self.goal_command_body_unscaled = goal_in_body.clone()

        # Normalized direction and log distance
        distance = torch.norm(goal_in_body, dim=-1, keepdim=True)
        direction = goal_in_body / torch.clamp(distance, min=1e-6)
        log_distance = torch.log(distance + 1.0)

        self.goal_command_body[:, :3] = direction
        self.goal_command_body[:, 3:] = log_distance

        self._update_distance_tracking()
        self._update_goal_dwell()

    def _update_goal_dwell(self):
        """Accumulate goal dwell counters (owned by the command).

        Runs every step inside ``_update_command`` -- i.e. before the reward and
        termination managers -- so dependents only ever *read* these buffers:

        - ``time_at_goal``: seconds spent within the goal radius this episode.
        - ``steps_at_goal``: sticky step counter; once the goal is first reached it
          keeps incrementing even if the robot drifts back out (matches the legacy
          "already at goal" behaviour previously living in the termination terms).
        """
        xy_error = torch.norm(self.goal_command_body_unscaled[:, :2], dim=1)
        at_goal = xy_error < self.cfg.at_goal_threshold
        self.time_at_goal[at_goal] += self.env.step_dt
        sticky = torch.logical_or(at_goal, self.time_at_goal > 0.0)
        self.steps_at_goal[sticky] += 1

    def _update_distance_tracking(self):
        """Update distance metrics."""
        self.previous_distance_to_goal = self.distance_to_goal.clone()
        self.distance_to_goal = torch.norm(
            self.robot.data.root_pos_w - self.goal_position_world, dim=1
        )
        self.closest_distance_to_goal = torch.min(
            self.closest_distance_to_goal, self.distance_to_goal
        )

        # Geodesic distance at the robot's current position (interpolated from its per-env
        # field). Maintained in parallel with the Euclidean distance above.
        if self.geo_field is not None:
            terrain = self.env.scene.terrain
            origins = terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]
            local_xy = self.robot.data.root_pos_w[:, :2] - origins[:, :2]
            self.previous_geo_distance_to_goal = self.geo_distance_to_goal.clone()
            self.geo_distance_to_goal = self._geodesic.sample_distance(self.geo_field, local_xy)
            self._update_path_tracking(local_xy)

            # Refresh the stairs flag from the robot's current cell so the drop guards can
            # exempt stair descent (flat terrain ids match the GeodesicField flattening).
            terrain_ids = terrain.terrain_levels * self.num_terrain_cols + terrain.terrain_types
            prev_on_stairs = self.on_stairs
            self.on_stairs = self._geodesic.is_on_stairs(terrain_ids, local_xy)
            self._update_stair_traversal(prev_on_stairs)

        step_distance = torch.norm(
            self.robot.data.root_pos_w - self.previous_position, dim=1
        )
        self.total_distance_traveled += step_distance
        self.previous_position = self.robot.data.root_pos_w.clone()

    def _update_stair_traversal(self, prev_on_stairs: torch.Tensor):
        """Drive the stair-use state machine and emit the one-shot stair-traversal reward.

        Read by :func:`~isaaclab_nav_task.navigation.mdp.rewards.stair_traversal`. Runs every
        step inside ``_update_command`` (i.e. before the reward manager), so the reward term
        only ever *reads* ``stair_traversal_reward``.

        The reward fires on the step the robot LEAVES a stairs region, gated by the three
        conditions:

          1. dwell >= ``cfg.stairs_min_dwell_time``  -- it really stayed on the stairs (停留一定时间);
          2. |Δz|  >= ``cfg.stairs_min_z_change``    -- its base height changed (z 发生变化);
          3. one clean enter -> exit (进出各一次); with ``cfg.stairs_reward_once_per_episode``
             only the first qualifying traversal pays, so pacing up/down can't farm the bonus.

        Both ascending and descending qualify (``|Δz|``). ``on_stairs`` is the 3x3-fuzzy
        region flag from :meth:`GeodesicField.is_on_stairs`, so the measured height delta spans
        entry on one elevation to exit on the other.
        """
        z = self.robot.data.root_pos_w[:, 2]
        on = self.on_stairs

        # ENTER (not -> on): start the dwell clock and latch the entry height.
        entered = on & ~prev_on_stairs
        self.stairs_entry_z = torch.where(entered, z, self.stairs_entry_z)
        self.stairs_dwell_time = torch.where(
            entered, torch.zeros_like(self.stairs_dwell_time), self.stairs_dwell_time
        )

        # WHILE ON: accumulate dwell time and height change relative to the entry point.
        self.stairs_dwell_time = torch.where(
            on, self.stairs_dwell_time + self.env.step_dt, self.stairs_dwell_time
        )
        self.stairs_z_change = torch.where(on, (z - self.stairs_entry_z).abs(), self.stairs_z_change)

        # EXIT (on -> not): a completed traversal -- gate on dwell time + height change.
        exited = ~on & prev_on_stairs
        min_dwell, min_change = self._stair_thresholds()
        valid = (
            exited
            & (self.stairs_dwell_time >= min_dwell)
            & (self.stairs_z_change >= min_change)
        )
        if self.cfg.stairs_reward_once_per_episode:
            valid = valid & (self.stairs_traversal_count < 1)
        self.stairs_traversal_count = self.stairs_traversal_count + valid.float()
        self.stair_traversal_reward = valid.float()

        # Clear the run once the robot has left the stairs so the next brush starts fresh.
        self.stairs_dwell_time = torch.where(
            exited, torch.zeros_like(self.stairs_dwell_time), self.stairs_dwell_time
        )
        self.stairs_z_change = torch.where(
            exited, torch.zeros_like(self.stairs_z_change), self.stairs_z_change
        )

    def _stair_thresholds(self):
        return self.cfg.stairs_min_dwell_time, self.cfg.stairs_min_z_change

    def _resample_spawn_positions(self, env_ids: Sequence[int]):
        """Update spawn position tracking."""
        self.spawn_position_world[env_ids, :2] = self.env.scene.env_origins[env_ids, :2]

    # =========================================================================
    # Metrics and Reset
    # =========================================================================

    def _update_metrics(self):
        """Update performance metrics."""
        position_error = self.goal_position_world - self.robot.data.root_pos_w[:, :3]
        position_error_2d = position_error[:, :2]
        velocity_2d = self.robot.data.root_state_w[:, 7:9]

        vel_mag = torch.norm(velocity_2d, dim=1)
        self.metrics["velocity_magnitude"] = vel_mag

        direction_to_goal = position_error_2d / torch.clamp(torch.norm(position_error_2d, dim=1, keepdim=True), min=1e-6)
        self.metrics["velocity_toward_goal"] = (velocity_2d * direction_to_goal).sum(dim=1)
        self.metrics["success_rate"] = self.success_tracker.get_success_rate()

        # Accumulate cruising speed over the approach phase (before dwelling at the goal).
        approaching = (self.time_at_goal == 0.0).float()
        self._cruise_vel_sum += vel_mag * approaching
        self._approach_steps += approaching
        self.metrics["cruise_velocity"] = self._cruise_vel_sum / self._approach_steps.clamp(min=1.0)
        # Snapshot, not alias: reset() reads self.metrics *after* _resample(), which reseeds
        # path_cross_track_error at the fresh spawn (~on-path) via _update_path_tracking(seed=
        # True). Without the clone, the aliased tensor gets overwritten before the episode-end
        # value is ever logged, so the metric always reports ~0 regardless of actual tracking.
        self.metrics["path_cross_track"] = self.path_cross_track_error.clone()
        self.metrics["path_progress_fraction"] = self.path_progress / self.path_length.clamp_min(1e-6)

    def reset(self, env_ids: Sequence[int] | None = None) -> dict[str, float]:
        """Reset command generator and compute episode metrics."""
        # Reset command state
        if env_ids is None:
            env_ids = slice(None)
        self.command_counter[env_ids] = 0
        self._resample(env_ids)

        # Return mean metrics
        extras = {}
        for name, value in self.metrics.items():
            extras[name] = torch.mean(value[env_ids]).item()
            value[env_ids] = 0.0

        return extras

    # =========================================================================
    # Success/Failure Tracking
    # =========================================================================

    def update_success(self, at_goal: torch.Tensor):
        self.goal_reach_count += at_goal.int()

    def update_failures(self, failed: torch.Tensor):
        self.goal_reach_count -= failed.int()

    # =========================================================================
    # Visualization
    # =========================================================================

    def _set_debug_vis_impl(self, debug_vis: bool):
        if debug_vis:
            self._setup_visualizers()
        else:
            self._hide_visualizers()

    def _setup_visualizers(self):
        """Create visualization markers."""
        if not hasattr(self, "goal_marker"):
            cfg = CUBOID_MARKER_CFG.copy()
            cfg.prim_path = "/Visuals/Command/goal_position"
            cfg.markers["cuboid"].size = (0.2, 0.2, 0.2)
            cfg.markers["cuboid"].visual_material.diffuse_color = (0.0, 0.0, 1.0)
            self.goal_marker = VisualizationMarkers(cfg)

        if not hasattr(self, "spawn_marker"):
            cfg = CUBOID_MARKER_CFG.copy()
            cfg.prim_path = "/Visuals/Command/spawn_position"
            cfg.markers["cuboid"].size = (0.2, 0.2, 0.2)
            cfg.markers["cuboid"].visual_material.diffuse_color = (1.0, 0.5, 0.0)
            self.spawn_marker = VisualizationMarkers(cfg)

        if not hasattr(self, "desired_velocity_marker"):
            cfg = GREEN_ARROW_X_MARKER_CFG.copy()
            cfg.prim_path = "/Visuals/Command/desired_velocity"
            cfg.markers["arrow"].scale = (0.5, 0.5, 0.5)
            self.desired_velocity_marker = VisualizationMarkers(cfg)

        if not hasattr(self, "current_velocity_marker"):
            cfg = RED_ARROW_X_MARKER_CFG.copy()
            cfg.prim_path = "/Visuals/Command/current_velocity"
            cfg.markers["arrow"].scale = (0.5, 0.5, 0.5)
            self.current_velocity_marker = VisualizationMarkers(cfg)

        # Planner-published waypoint path: a cyan bead per waypoint (all envs), plus a larger
        # yellow bead marking the immediate look-ahead carrot the policy is currently chasing.
        if not hasattr(self, "path_marker"):
            cfg = SPHERE_MARKER_CFG.copy()
            cfg.prim_path = "/Visuals/Command/path_waypoints"
            cfg.markers["sphere"].radius = 0.05
            cfg.markers["sphere"].visual_material.diffuse_color = (0.0, 0.8, 1.0)
            self.path_marker = VisualizationMarkers(cfg)

        if not hasattr(self, "carrot_marker"):
            cfg = SPHERE_MARKER_CFG.copy()
            cfg.prim_path = "/Visuals/Command/path_carrot"
            cfg.markers["sphere"].radius = 0.12
            cfg.markers["sphere"].visual_material.diffuse_color = (1.0, 1.0, 0.0)
            self.carrot_marker = VisualizationMarkers(cfg)

        self.goal_marker.set_visibility(True)
        self.spawn_marker.set_visibility(True)
        self.desired_velocity_marker.set_visibility(True)
        self.current_velocity_marker.set_visibility(True)
        self.path_marker.set_visibility(True)
        self.carrot_marker.set_visibility(True)

    def _hide_visualizers(self):
        for name in [
            "goal_marker",
            "spawn_marker",
            "desired_velocity_marker",
            "current_velocity_marker",
            "path_marker",
            "carrot_marker",
        ]:
            if hasattr(self, name):
                getattr(self, name).set_visibility(False)

    def _debug_vis_callback(self, event):
        """Update visualization markers."""
        self.goal_marker.visualize(self.goal_position_world)
        self.spawn_marker.visualize(self.spawn_position_world)

        arrow_position = self.robot.data.root_pos_w.clone()
        arrow_position[:, 2] += 0.5

        desired_scale, desired_quat = self._compute_velocity_arrow(
            self.command[:, :3], is_goal_direction=True
        )
        self.desired_velocity_marker.visualize(arrow_position, desired_quat, desired_scale)

        current_scale, current_quat = self._compute_velocity_arrow(
            self.robot.data.root_lin_vel_b, is_goal_direction=False
        )
        self.current_velocity_marker.visualize(arrow_position, current_quat, current_scale)

        self._visualize_path()

    def _visualize_path(self):
        """Draw the planner's waypoint polyline and the current look-ahead carrot.

        Waypoints are stored in the terrain-local frame; convert to world with the same
        per-env terrain origin used by :meth:`waypoint_observation`. Beads sit just above the
        terrain-tile origin height (paths are drawn on the ground, not the robot's z)."""
        terrain = self.env.scene.terrain
        origins = terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]

        pts = torch.zeros(self.num_envs, self.cfg.path_waypoint_count, 3, device=self.device)
        pts[..., :2] = self.path_waypoints_local + origins[:, None, :2]
        pts[..., 2] = origins[:, None, 2] + 0.15
        self.path_marker.visualize(pts.reshape(-1, 3))

        carrot_local = self._interpolate_path_points(
            (self.path_progress + self.cfg.path_obs_spacing).unsqueeze(1)
        ).squeeze(1)
        carrot = torch.zeros(self.num_envs, 3, device=self.device)
        carrot[:, :2] = carrot_local + origins[:, :2]
        carrot[:, 2] = origins[:, 2] + 0.25
        self.carrot_marker.visualize(carrot)

    def _compute_velocity_arrow(
        self,
        velocity: torch.Tensor,
        is_goal_direction: bool
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute arrow visualization parameters."""
        base_scale = torch.tensor(
            self.desired_velocity_marker.cfg.markers["arrow"].scale,
            device=self.device
        ).repeat(velocity.shape[0], 1)

        if not is_goal_direction:
            velocity = velocity.clone()
            velocity[:, 2] = 0.0

        base_scale[:, 0] *= torch.norm(velocity, dim=1) * 3.0
        quat = vec_to_quat(velocity)

        if is_goal_direction:
            quat = math_utils.quat_mul(self.robot.data.root_quat_w, quat)
        else:
            quat = math_utils.quat_mul(yaw_quat(self.robot.data.root_quat_w), quat)

        return base_scale, quat

    # =========================================================================
    # Utility Methods
    # =========================================================================

    def _is_position_in_bounds(self, position: torch.Tensor) -> torch.Tensor:
        half_side = math.ceil(self.num_envs ** 0.5) * self.env.cfg.scene.env_spacing / 2
        return (position[:, :2].abs() < half_side).all(dim=1)

    def _clamp_to_bounds(self, position: torch.Tensor) -> torch.Tensor:
        origins = self.env.scene.terrain.terrain_origins.view(-1, 3)
        bounds_max = origins.max(dim=0)[0][:2]
        bounds_min = origins.min(dim=0)[0][:2]
        position[:, 0] = position[:, 0].clamp(bounds_min[0], bounds_max[0])
        position[:, 1] = position[:, 1].clamp(bounds_min[1], bounds_max[1])
        return position
