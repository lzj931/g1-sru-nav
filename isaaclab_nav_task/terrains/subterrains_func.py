from __future__ import annotations  # defer annotation eval -> breaks the subterrain_cfg <-> subterrains_func circular import

import numpy as np

from . import subterrain_cfg as st_cfg
from . import TERRAIN_DATA as TD
from .mesh import cell_map_to_mesh  # block-optimised replacement for isaaclab's height_field_to_mesh

@cell_map_to_mesh
def generate_subterrain(
    difficulty: float,
    cfg: st_cfg.MySubTerrain1Cfg,
) -> np.ndarray:
    
    """
    This func only generates the cell map. Meshing is processed with the custom decorator 
    --------------------> x
    |                       Coordinate System
    |
    |
    |
    V  y

    """

    # Cell map covers the interior tile (20x20 for 40 m / 2 m).
    # Border cells stay ground; only interior cells get random terrain.
    num_cells  = int((TD.SUB_TERRAIN_SIZE - 2 * TD.SUB_TERRAIN_BORDER_WIDTH) / TD.CELL_SIZE)
    cell_map   = np.full((num_cells, num_cells), TD.CELL_ENUMERATION["ground"], dtype=np.int8)

    cell_choose_from = (
        'ground',
        'low_platform',
        'high_platform',
        'wall',
        'pit',
        'furniture',     # a dining set (table + chairs); realistic indoor obstacle, routed around
    )
    # Map the normalized [0, 1] difficulty into this terrain's realistic obstacle band.
    # Using `difficulty` directly as the obstacle probability degenerates near 1.0 (no
    # walkable ground left), so we cap the hard end below ~0.5 and keep a gentle easy end.
    # The resulting probability is split evenly across the five non-ground obstacle types.
    obstacle_prob = 0.05 + 0.15 * float(difficulty)   # 0.15 (easy) .. 0.50 (hard)
    cell_choose_from_prob = (
        1 - obstacle_prob,
        .2 * obstacle_prob,
        .2 * obstacle_prob,
        .2 * obstacle_prob,
        .2 * obstacle_prob,
        .2 * obstacle_prob,
    )

    high_platform_stairs_choose_from = (
        ("left",),
        ("right",),
        ("up",),
        ("down",),
        ("up","down"),
        ("right","left"),
        ("left", "up"),
        ("right", "up"),
        ("left", "down"),
        ("right", "down"),
    )
    stairs_opposite_direction = {
        "left": "right",
        "right": "left",    
        "up": "down",
        "down": "up",
    }

    for y in range(len(cell_map)):  # Random sampling for cells
        for x in range(len(cell_map[y])):
            cell_type = np.random.choice(cell_choose_from, p=cell_choose_from_prob)
            cell_map[y, x] = TD.CELL_ENUMERATION[cell_type]

    for y in range(len(cell_map)):  # Add stairs around high platforms
        for x in range(len(cell_map[y])):
            cell_type = cell_map[y, x]
            if cell_type == TD.CELL_ENUMERATION["high_platform"]:
                sides_index = np.random.randint(len(high_platform_stairs_choose_from))
                sides = high_platform_stairs_choose_from[sides_index]
                for side in sides:
                    stair_cell_type = \
                        TD.CELL_ENUMERATION[f"stairs_{stairs_opposite_direction[side]}"]
                    if   side == "left"  and x > 0:
                        cell_map[y, x-1] = stair_cell_type
                    elif side == "right" and x < num_cells - 1:
                        cell_map[y, x+1] = stair_cell_type
                    elif side == "up"    and y > 0:
                        cell_map[y-1, x] = stair_cell_type
                    elif side == "down"  and y < num_cells - 1:
                        cell_map[y+1, x] = stair_cell_type
    
    for y in range(len(cell_map)):  # Clear the lower adjacent cell of the stairs, or delete the stair if necessary.
        for x in range(len(cell_map[y])):
            cell_type = cell_map[y, x]
            _cancel = lambda: TD.CELL_ENUMERATION[np.random.choice(cell_choose_from, p=cell_choose_from_prob)]
            if cell_type == TD.CELL_ENUMERATION['stairs_right']:
                if x > 0 and cell_map[y, x-1] == TD.CELL_ENUMERATION['high_platform']:
                    cell_map[y, x] = _cancel()
                elif x > 0 and cell_map[y, x-1] != TD.CELL_ENUMERATION['ground']:
                    cell_map[y, x-1] = TD.CELL_ENUMERATION['ground']
            elif cell_type == TD.CELL_ENUMERATION['stairs_left']:
                if x < num_cells - 1 and cell_map[y, x+1] == TD.CELL_ENUMERATION['high_platform']:
                    cell_map[y, x] = _cancel()
                elif x < num_cells - 1 and cell_map[y, x+1] != TD.CELL_ENUMERATION['ground']:
                    cell_map[y, x+1] = TD.CELL_ENUMERATION['ground']
            elif cell_type == TD.CELL_ENUMERATION['stairs_up']:
                if y < num_cells - 1 and cell_map[y+1, x] == TD.CELL_ENUMERATION['high_platform']:
                    cell_map[y, x] = _cancel()
                elif y < num_cells - 1 and cell_map[y+1, x] != TD.CELL_ENUMERATION['ground']:
                    cell_map[y+1, x] = TD.CELL_ENUMERATION['ground']
            elif cell_type == TD.CELL_ENUMERATION['stairs_down']:
                if y > 0 and cell_map[y-1, x] == TD.CELL_ENUMERATION['high_platform']:
                    cell_map[y, x] = _cancel()
                elif y > 0 and cell_map[y-1, x] != TD.CELL_ENUMERATION['ground']:
                    cell_map[y-1, x] = TD.CELL_ENUMERATION['ground']
    
    """NOTE: Check whether subterrain's cell map is correctly registered here!"""
    cfg._cell_map = cell_map

    return cell_map


@cell_map_to_mesh
def generate_pillar_field(
    difficulty: float,
    cfg: st_cfg.PillarFieldSubTerrainCfg,
) -> np.ndarray:
    """A field of scattered columns: a walkable ground tile peppered with `pillars` cells.

    The robot weaves between columns toward a goal. `pillars` cells are obstacle regions
    (never spawn/goal), so the remaining ground cells are what the goal sampler draws from --
    density is capped below 1 so plenty of ground always remains. Density grows with difficulty.
    """
    num_cells = int((TD.SUB_TERRAIN_SIZE - 2 * TD.SUB_TERRAIN_BORDER_WIDTH) / TD.CELL_SIZE)
    cell_map = np.full((num_cells, num_cells), TD.CELL_ENUMERATION["ground"], dtype=np.int8)

    # Fraction of cells turned into pillar obstacles
    density = 0.1 + 0.3 * float(difficulty)
    is_pillar = np.random.random((num_cells, num_cells)) < density
    cell_map[is_pillar] = TD.CELL_ENUMERATION["pillars"]

    cfg._cell_map = cell_map
    return cell_map


def _add_island_stair(cell_map, r0, r1, c0, c1, num_cells):
    """Open a single staircase on a random edge of the high-platform island spanning rows
    [r0, r1] x cols [c0, c1]. The stair cell sits one cell OUTSIDE the island (on ground)
    and is oriented to rise toward the island; its far neighbour (the stair foot) is the
    ground the robot climbs from. Enum -> "high platform is in this direction" (matches the
    geodesic bridging axis): stairs_right -> +col, stairs_left -> -col, stairs_down -> +row,
    stairs_up -> -row. Callers guarantee a >= 2-cell ground halo so the stair + its foot are
    always in-bounds ground.
    """
    E = TD.CELL_ENUMERATION
    side = np.random.choice(["left", "right", "top", "bottom"])
    if side == "left":      # stair at col c0-1, island to its +col side
        re = int(np.random.randint(r0, r1 + 1)); cell_map[re, c0 - 1] = E["stairs_right"]
    elif side == "right":   # stair at col c1+1, island to its -col side
        re = int(np.random.randint(r0, r1 + 1)); cell_map[re, c1 + 1] = E["stairs_left"]
    elif side == "top":     # stair at row r0-1, island to its +row side
        ce = int(np.random.randint(c0, c1 + 1)); cell_map[r0 - 1, ce] = E["stairs_down"]
    else:                   # bottom: stair at row r1+1, island to its -row side
        ce = int(np.random.randint(c0, c1 + 1)); cell_map[r1 + 1, ce] = E["stairs_up"]


@cell_map_to_mesh
def generate_bottleneck(
    difficulty: float,
    cfg: st_cfg.BottleneckSubTerrainCfg,
) -> np.ndarray:
    """Continuous high-platform ISLANDS on a ground field, each reachable only via a single
    staircase -- a topological bottleneck / narrow passage.

    No walls are used: the island edge is a 1 m cliff and the geodesic flow graph treats a
    direct ground<->high adjacency as impassable (only a stair bridges the two levels), so
    the single staircase is the sole connected route on/off each island. The goal command
    pairs spawn/goal across elevation groups (one on an island, one on the ground) so every
    episode must traverse a staircase. Difficulty scales the island count and size.
    """
    E = TD.CELL_ENUMERATION
    num_cells = int((TD.SUB_TERRAIN_SIZE - 2 * TD.SUB_TERRAIN_BORDER_WIDTH) / TD.CELL_SIZE)
    cell_map = np.full((num_cells, num_cells), E["ground"], dtype=np.int8)

    d = float(difficulty)
    lo_n, hi_n = TD.BOTTLENECK_ISLANDS
    n_islands = int(round(lo_n + (hi_n - lo_n) * d))
    lo_s, hi_s = TD.BOTTLENECK_ISLAND_SIZE
    margin = 2  # >= 2 ground cells around every island: room for the stair (1 out) + its foot (2 out)

    # `blocked` marks island cells; a candidate placement is rejected if its 2-cell halo
    # overlaps an existing island, guaranteeing islands never touch and stairs never collide.
    blocked = np.zeros((num_cells, num_cells), dtype=bool)
    placed = 0
    for _ in range(max(1, n_islands) * 20):   # extra tries so dense small-island packing fills
        if placed >= n_islands:
            break
        ih = int(np.random.randint(lo_s, hi_s + 1))
        iw = int(np.random.randint(lo_s, hi_s + 1))
        # Top-left corner so the island + `margin` ring stays in-bounds.
        if num_cells - ih - margin < margin or num_cells - iw - margin < margin:
            continue
        r0 = int(np.random.randint(margin, num_cells - ih - margin + 1))
        c0 = int(np.random.randint(margin, num_cells - iw - margin + 1))
        r1, c1 = r0 + ih - 1, c0 + iw - 1
        halo = blocked[max(r0 - 2, 0):r1 + 3, max(c0 - 2, 0):c1 + 3]
        if halo.any():
            continue
        cell_map[r0:r1 + 1, c0:c1 + 1] = E["high_platform"]
        blocked[r0:r1 + 1, c0:c1 + 1] = True
        _add_island_stair(cell_map, r0, r1, c0, c1, num_cells)
        placed += 1

    cfg._cell_map = cell_map
    return cell_map


# ---------------------------------------------------------------------------
# Wheeled-robot terrains. Same blueprints as the two above, rebuilt out of the
# ramp / mid_platform cell family so every elevation change is a <=15 deg ramp.
# The G1 terrains are untouched: these are separate generators selected only by
# the OpenRobot terrain generator cfg.
# ---------------------------------------------------------------------------


@cell_map_to_mesh
def generate_wheeled_field(
    difficulty: float,
    cfg: st_cfg.WheeledFieldSubTerrainCfg,
) -> np.ndarray:
    """Random obstacle field for wheeled robots -- the ``generate_subterrain`` blueprint with a
    wheel-legal cell palette.

    Identical structure to the G1 random field (uniform per-cell draw, then a pass that opens an
    access route to every raised cell, then a pass that repairs conflicts), but the palette drops
    every cell type a wheeled base cannot legally cross:

    * ``pit`` (-0.3 m) and ``low_platform`` (+0.3 m) are gone. Both sit in the flow graph's
      ``low`` group, i.e. the planner treats them as free to cross from ground -- a lie for a
      base only 0.26 m tall, and it would route the robot straight at a 0.3 m ledge.
    * ``high_platform`` (1.0 m) is gone: its only access is a 0.15 m-riser staircase.
    * ``mid_platform`` (0.5 m) takes their place, always entered through a ramp.

    ``wall`` and ``furniture`` carry over unchanged -- they are pure obstacles at any height, and
    the flow graph already routes around them.
    """
    E = TD.CELL_ENUMERATION
    num_cells = int((TD.SUB_TERRAIN_SIZE - 2 * TD.SUB_TERRAIN_BORDER_WIDTH) / TD.CELL_SIZE)
    cell_map = np.full((num_cells, num_cells), E["ground"], dtype=np.int8)

    cell_choose_from = (
        'ground',
        'mid_platform',   # half-height, ramp-access only
        'wall',
        'furniture',      # a dining set (table + chairs); realistic indoor obstacle, routed around
        'deep_pit',       # -1.5 m hole; a negative obstacle, always routed around
    )
    # Same difficulty -> obstacle-density mapping as the G1 field, split evenly across the
    # four non-ground types.
    obstacle_prob = 0.05 + 0.15 * float(difficulty)   # 0.15 (easy) .. 0.50 (hard)
    cell_choose_from_prob = (
        1 - obstacle_prob,
        obstacle_prob / 4.0,
        obstacle_prob / 4.0,
        obstacle_prob / 4.0,
        obstacle_prob / 4.0,
    )

    mid_platform_ramps_choose_from = (
        ("left",),
        ("right",),
        ("up",),
        ("down",),
        ("up", "down"),
        ("right", "left"),
        ("left", "up"),
        ("right", "up"),
        ("left", "down"),
        ("right", "down"),
    )
    ramps_opposite_direction = {
        "left": "right",
        "right": "left",
        "up": "down",
        "down": "up",
    }

    for y in range(len(cell_map)):  # Random sampling for cells
        for x in range(len(cell_map[y])):
            cell_type = np.random.choice(cell_choose_from, p=cell_choose_from_prob)
            cell_map[y, x] = E[cell_type]

    for y in range(len(cell_map)):  # Add ramps around mid platforms
        for x in range(len(cell_map[y])):
            if cell_map[y, x] != E["mid_platform"]:
                continue
            sides_index = np.random.randint(len(mid_platform_ramps_choose_from))
            for side in mid_platform_ramps_choose_from[sides_index]:
                ramp_cell_type = E[f"ramp_{ramps_opposite_direction[side]}"]
                if   side == "left"  and x > 0:
                    cell_map[y, x - 1] = ramp_cell_type
                elif side == "right" and x < num_cells - 1:
                    cell_map[y, x + 1] = ramp_cell_type
                elif side == "up"    and y > 0:
                    cell_map[y - 1, x] = ramp_cell_type
                elif side == "down"  and y < num_cells - 1:
                    cell_map[y + 1, x] = ramp_cell_type

    # Clear the lower adjacent cell of each ramp, or delete the ramp if its foot is another
    # platform. Mirrors the stairs repair pass: a ramp is only meaningful when its low end
    # meets ground, and a ramp whose low end is itself a platform is a dead climb.
    for y in range(len(cell_map)):
        for x in range(len(cell_map[y])):
            cell_type = cell_map[y, x]
            _cancel = lambda: E[np.random.choice(cell_choose_from, p=cell_choose_from_prob)]
            if cell_type == E['ramp_right']:
                if x > 0 and cell_map[y, x - 1] == E['mid_platform']:
                    cell_map[y, x] = _cancel()
                elif x > 0 and cell_map[y, x - 1] != E['ground']:
                    cell_map[y, x - 1] = E['ground']
            elif cell_type == E['ramp_left']:
                if x < num_cells - 1 and cell_map[y, x + 1] == E['mid_platform']:
                    cell_map[y, x] = _cancel()
                elif x < num_cells - 1 and cell_map[y, x + 1] != E['ground']:
                    cell_map[y, x + 1] = E['ground']
            elif cell_type == E['ramp_up']:
                if y < num_cells - 1 and cell_map[y + 1, x] == E['mid_platform']:
                    cell_map[y, x] = _cancel()
                elif y < num_cells - 1 and cell_map[y + 1, x] != E['ground']:
                    cell_map[y + 1, x] = E['ground']
            elif cell_type == E['ramp_down']:
                if y > 0 and cell_map[y - 1, x] == E['mid_platform']:
                    cell_map[y, x] = _cancel()
                elif y > 0 and cell_map[y - 1, x] != E['ground']:
                    cell_map[y - 1, x] = E['ground']

    """NOTE: Check whether subterrain's cell map is correctly registered here!"""
    cfg._cell_map = cell_map

    return cell_map


def _add_island_ramp(cell_map, r0, r1, c0, c1, num_cells):
    """Open a single ramp on a random edge of the mid-platform island spanning rows
    [r0, r1] x cols [c0, c1]. Exact counterpart of :func:`_add_island_stair`: the ramp cell
    sits one cell OUTSIDE the island (on ground) and is oriented to rise toward it, and the
    enum name says which way the platform lies (ramp_right -> +col, ramp_left -> -col,
    ramp_down -> +row, ramp_up -> -row). Callers guarantee a >= 2-cell ground halo.
    """
    E = TD.CELL_ENUMERATION
    side = np.random.choice(["left", "right", "top", "bottom"])
    if side == "left":      # ramp at col c0-1, island to its +col side
        re = int(np.random.randint(r0, r1 + 1)); cell_map[re, c0 - 1] = E["ramp_right"]
    elif side == "right":   # ramp at col c1+1, island to its -col side
        re = int(np.random.randint(r0, r1 + 1)); cell_map[re, c1 + 1] = E["ramp_left"]
    elif side == "top":     # ramp at row r0-1, island to its +row side
        ce = int(np.random.randint(c0, c1 + 1)); cell_map[r0 - 1, ce] = E["ramp_down"]
    else:                   # bottom: ramp at row r1+1, island to its -row side
        ce = int(np.random.randint(c0, c1 + 1)); cell_map[r1 + 1, ce] = E["ramp_up"]


@cell_map_to_mesh
def generate_ramp_island(
    difficulty: float,
    cfg: st_cfg.RampIslandSubTerrainCfg,
) -> np.ndarray:
    """Half-height ISLANDS on a ground field, each reachable only via a single ramp -- the
    wheeled counterpart of :func:`generate_bottleneck`.

    The bottleneck survives the drop from 1.0 m to 0.5 m because ``mid_platform`` is a cell type
    of its own: it is deliberately absent from the flow graph's ``low`` group, so a direct
    ground<->mid adjacency is impassable exactly the way ground<->high is, and the lone ramp
    stays the sole connected route on/off each island. The goal command pairs spawn/goal across
    elevation groups, so every episode must drive the ramp. Difficulty scales island count and
    size, identical to the stairs version.
    """
    E = TD.CELL_ENUMERATION
    num_cells = int((TD.SUB_TERRAIN_SIZE - 2 * TD.SUB_TERRAIN_BORDER_WIDTH) / TD.CELL_SIZE)
    cell_map = np.full((num_cells, num_cells), E["ground"], dtype=np.int8)

    d = float(difficulty)
    lo_n, hi_n = TD.BOTTLENECK_ISLANDS
    n_islands = int(round(lo_n + (hi_n - lo_n) * d))
    lo_s, hi_s = TD.BOTTLENECK_ISLAND_SIZE
    margin = 2  # >= 2 ground cells around every island: room for the ramp (1 out) + its foot (2 out)

    blocked = np.zeros((num_cells, num_cells), dtype=bool)
    placed = 0
    for _ in range(max(1, n_islands) * 20):
        if placed >= n_islands:
            break
        ih = int(np.random.randint(lo_s, hi_s + 1))
        iw = int(np.random.randint(lo_s, hi_s + 1))
        if num_cells - ih - margin < margin or num_cells - iw - margin < margin:
            continue
        r0 = int(np.random.randint(margin, num_cells - ih - margin + 1))
        c0 = int(np.random.randint(margin, num_cells - iw - margin + 1))
        r1, c1 = r0 + ih - 1, c0 + iw - 1
        halo = blocked[max(r0 - 2, 0):r1 + 3, max(c0 - 2, 0):c1 + 3]
        if halo.any():
            continue
        cell_map[r0:r1 + 1, c0:c1 + 1] = E["mid_platform"]
        blocked[r0:r1 + 1, c0:c1 + 1] = True
        _add_island_ramp(cell_map, r0, r1, c0, c1, num_cells)
        placed += 1

    cfg._cell_map = cell_map
    return cell_map

