
""" Terrain Generator Configuration"""
TERRAIN_BORDER_WIDTH = 20.0    # Border around the terrain in meters
TERRAIN_BORDER_HEIGHT = 0.0
IS_CURRICULUM = True
USE_CACHE = False
CACHE_DIR = '/tmp/isaaclab/terrains'

""" Subterrain Configuration """
HORIZONAL_SCALE           = 0.05   # Resolution of subterrain horizontally 。5 dm per pixel
VERTICAL_SCALE            = 0.1   # Resolution of subterrain vertically 1dm per pixel
SUB_TERRAIN_BORDER_WIDTH  = 3.0   # Size of border around SubTerrain in meters
SUB_TERRAIN_SIZE          = 40.0 + 2 * SUB_TERRAIN_BORDER_WIDTH
SUB_TERRAIN_SIZE_TUPLE    = (SUB_TERRAIN_SIZE, SUB_TERRAIN_SIZE)
# NOTE: no SLOPE_THRESHOLD. The greedy mesher builds real vertical walls at every height
# jump, so it never needs the slope-threshold vertex snapping that per-pixel grid
# triangulation relied on to fake vertical faces.
CELL_SIZE                 = 2.0   # Size of Cell in meters
SUBTERRAIN_NUM_ROWS       = 20
SUBTERRAIN_NUM_COLS       = 10
DIFFICULTY_RANGE          = (0.0, 1.0)  # Difficulty range; curriculum maps row 0->easiest, last row->hardest

""" Cell Enumeration """
CELL_ENUMERATION = {
    "ground":           0,
    "low_platform":     1,
    "high_platform":    2,
    "wall":             3,
    "pit":              4,
    "stairs_right":     5,
    "stairs_left":      6,
    "stairs_up":        7,
    "stairs_down":      8,
    "pillars":          9,
    "furniture":        10,
    # --- Wheeled-robot cell family (additive; the G1 terrains never emit these) ---
    "mid_platform":     11,
    "ramp_right":       12,
    "ramp_left":        13,
    "ramp_up":          14,
    "ramp_down":        15,
    "deep_pit":         16,
}

""" Pillars cell configuration (scattered vertical columns; obstacle region, not a spawn/goal) """
PILLAR_COUNT_RANGE  = (2  , 4   )      # number of pillars per cell (inclusive range)
PILLAR_SIZE_RANGE   = (0.1, 0.3 ) # horizontal side length of each pillar (m)
PILLAR_HEIGHT_RANGE = (0.5, 1.4 )  # height of each pillar (m)
PILLAR_EDGE_MARGIN  = 0.1         # keep pillars this far from the cell edge (m)
PILLAR_MIN_SPACING  = 0.4         # minimum edge-to-edge clearance between any two pillars (m)

""" Furniture cell configuration (a dining set: one table + a few chairs around it).

A `furniture` cell is mixed into the random `terrain_1` field (see generate_subterrain) as a
realistic indoor obstacle instead of an unnatural 1 m solid platform. Like `pillars`, it is a
*walkable-ground tile with solid obstacles standing on it*, but the dining set is dense enough
that the robot routes AROUND the whole cell rather than threading through (the geodesic flow
graph treats it as an isolated obstacle -- see GeodesicField._build_flow_graph; never a
spawn/goal candidate). Geometry is built by `build_furniture`, which randomises whole-set yaw,
per-chair jitter and composition so the sets do not look stamped from a mould; the whole set is
clamped within an edge margin so it never bleeds into a neighbouring cell. Dimensions in metres
(angles in radians). """
FURNITURE_TABLE_SIZE_RANGE  = (0.6 , 0.85)  # table top side length (X and Y drawn independently -> square or oblong)
FURNITURE_TABLE_HEIGHT      = 0.72          # table top surface height
FURNITURE_TABLE_TOP_THICK   = 0.05          # table top slab thickness
FURNITURE_LEG_SIZE          = 0.06          # square leg cross-section (shared by table & chairs)
FURNITURE_CHAIR_COUNT_RANGE = (2  , 4   )   # chairs placed around the table (inclusive); at most one per cardinal side
FURNITURE_CHAIR_SEAT_SIZE   = 0.38          # chair seat side length (square)
FURNITURE_CHAIR_SEAT_HEIGHT = 0.42          # chair seat surface height
FURNITURE_CHAIR_SEAT_THICK  = 0.04          # chair seat slab thickness
FURNITURE_CHAIR_BACK_HEIGHT = 0.85          # chair backrest top height
FURNITURE_CHAIR_BACK_THICK  = 0.04          # chair backrest thickness (along its depth axis)
FURNITURE_CHAIR_GAP         = 0.04          # baseline clearance between table edge and chair seat
FURNITURE_CHAIR_SLIDE       = 0.12          # max lateral slide of a chair along the table edge (jitter)
FURNITURE_CHAIR_RADIAL      = 0.06          # max extra pull-back of a chair away from the table (jitter)
FURNITURE_CHAIR_YAW_JITTER  = 0.26          # max per-chair yaw wobble (~15 deg)
FURNITURE_BARE_TABLE_PROB   = 0.15          # chance a furniture cell is a lone table/desk (no chairs)
FURNITURE_EDGE_MARGIN       = 0.10          # keep the whole set this far from the cell edge

""" Bottleneck / narrow-passage terrain configuration (see generate_bottleneck).

A field of continuous high-platform ISLANDS on ground, each reachable only via a single
staircase. No walls: the island edge is a 1 m cliff and the geodesic graph treats a direct
ground<->high adjacency as impassable, so the staircase is the sole connected route on/off
an island -- a topological bottleneck. Difficulty scales island count and size. """
BOTTLENECK_ISLANDS      = (2, 6)    # islands per tile: easy (difficulty 0) -> 2 .. hard (1) -> 6
BOTTLENECK_ISLAND_SIZE  = (3, 5)    # per-island side length in cells (random, inclusive range)
PAIRED_MIN_HIGH_CELLS   = 8         # a terrain whose LARGEST connected reachable-high component is
                                    # >= this (and which has ground) pairs spawn<->goal across the
                                    # staircase. A 3x3 island (9 cells) clears it; the random
                                    # terrain's scattered high cells never form a component this big.

STAIRS_ENUMERATION = {
    "stairs_right":     5,
    "stairs_left":      6,
    "stairs_up":        7,
    "stairs_down":      8,
    # Ramps join this family on purpose. Despite the name, STAIRS_ENUMERATION is what
    # drives the *traversable incline* semantics: `GeodesicField._stairs_enums` feeds
    # `on_stairs`, which exempts a cell from the ledge-drop guards (`drop_penalty`,
    # `drop_termination`), from `large_pitch_angle`, and from the termination penalty.
    # Descending a ramp spikes -vz and pitches the base exactly like descending stairs,
    # so a ramp needs every one of those exemptions. G1's terrains emit no ramp cells,
    # so nothing about its behaviour changes.
    "ramp_right":       12,
    "ramp_left":        13,
    "ramp_up":          14,
    "ramp_down":        15,
}

""" Ramp cells: the wheeled-robot counterpart of the stairs family.

A ramp is a single-cell solid wedge rising from ground (z=0) to ``CELL_HEIGHT['mid_platform']``
across one CELL_SIZE of run. Direction enums follow the stairs convention exactly -- the name
says which way the *platform* lies: ``ramp_right`` -> +col, ``ramp_left`` -> -col,
``ramp_down`` -> +row, ``ramp_up`` -> -row.

With the defaults below the slope is atan(0.5 / 2.0) = 14.04 deg, inside RAMP_MAX_SLOPE_DEG.
Raising ``mid_platform`` or shrinking ``CELL_SIZE`` past that budget is a configuration error
and is asserted at import time. """
RAMP_ENUMERATION = {
    "ramp_right":       12,
    "ramp_left":        13,
    "ramp_up":          14,
    "ramp_down":        15,
}
RAMP_MAX_SLOPE_DEG = 15.0   # wheeled-platform limit; the single-cell ramp must stay under this

""" Cell Height Configuration (in meter) """
CELL_HEIGHT = {
    "ground":           0.0,
    "wall":             3.0,
    "low_platform":     0.3,
    "high_platform":    1.0,
    "pit":             -0.3,
    # Half-height platform for the wheeled-robot terrains: high enough that a direct
    # ground<->platform adjacency stays impassable in the flow graph (so a ramp is the
    # only way up, preserving the bottleneck), low enough that one CELL_SIZE of ramp run
    # clears the 15 deg slope budget.
    "mid_platform":     0.5,
    # A genuine hole, not the shallow traversable `pit` (-0.3 m) the G1 terrains use.
    # This is a *negative obstacle*: it forms no edges in the flow graph, is never a
    # spawn/goal candidate, and waypoint shortcutting treats it as a full-cell obstacle,
    # so the planner always routes around it. Matches the -1.5 m pit depth the OpenRobot
    # task used upstream. Driving in is still physically possible and is punished by
    # drop_termination / drop_penalty (a 1.5 m fall reaches ~5.4 m/s, far past the
    # 1.5 m/s threshold), which is the whole point of having it.
    "deep_pit":        -1.5,
}

""" Per-cell-type traversal cost (used by the geodesic flow field for the navigation
progress reward). Higher = the flow prefers to avoid this cell type; lower = prefers to
route through it. Connectivity (whether two cells link at all) is NOT set here -- it is
derived from cell-type semantics + stair direction in GeodesicField. `wall` is given a
huge value so the flow never routes through it even if an edge were ever proposed. """
CELL_TRAVERSAL_COST = {
    "ground":        1.0,
    "low_platform":  0.8,
    "high_platform": 0.8,
    "pit":           0.8,
    "stairs_right":  0.8,
    "stairs_left":   0.8,
    "stairs_up":     0.8,
    "stairs_down":   0.8,
    "pillars":       0.8,   # walkability is decided by pillar geometry/clearance, not a blanket cost penalty
    "furniture":     1.0,   # unused for edges: furniture is isolated in the flow graph (routed around), not threaded
    "wall":          1.0e6,
    "mid_platform":  0.8,   # same preference as the other platforms
    "ramp_right":    0.8,   # ramps mirror the stairs cost: the flow prefers them over open ground
    "ramp_left":     0.8,
    "ramp_up":       0.8,
    "ramp_down":     0.8,
    "deep_pit":      1.0e6, # belt-and-braces: it forms no edges anyway, same as `wall`
}

""" Stair step geometry: target tread depth (X width) and riser (Z height) per step (m).
The step count is no longer fixed -- build_stairs_numpy derives it per cell from these
targets so every step is ~STAIR_STEP_WIDTH wide and ~STAIR_STEP_HEIGHT tall, rounded to
an integer that still exactly spans the cell (CELL_SIZE) and platform height. With the
default 2.0 m cell / 1.0 m platform this yields 7 steps of ~0.286 m x ~0.143 m. """
STAIR_STEP_WIDTH:  float = 0.30   # target tread depth per step (X), ~30 cm
STAIR_STEP_HEIGHT: float = 0.15   # target riser height per step (Z), ~15 cm

""" Stair side railing (cheek board) configuration """
STAIR_RAILING           = True   # whether to add a sloped railing on both Y sides of stairs
STAIR_RAILING_HEIGHT    = 0.6    # vertical thickness/height of the sloped railing board (m)
STAIR_RAILING_THICKNESS = 0.05   # thickness of the railing along the Y axis (m)


def _ramp_slope_deg() -> float:
    """Slope (deg) of the single-cell ramp implied by the constants above."""
    import math

    return math.degrees(math.atan2(CELL_HEIGHT["mid_platform"], CELL_SIZE))


assert _ramp_slope_deg() <= RAMP_MAX_SLOPE_DEG, (
    f"Single-cell ramp slope {_ramp_slope_deg():.2f} deg exceeds the "
    f"{RAMP_MAX_SLOPE_DEG} deg wheeled-platform budget. Lower CELL_HEIGHT['mid_platform'] "
    f"or raise CELL_SIZE."
)

# DEPRICATED
