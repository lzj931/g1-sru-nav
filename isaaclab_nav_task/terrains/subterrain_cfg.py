from isaaclab.utils import configclass
from isaaclab.terrains import SubTerrainBaseCfg

from . import TERRAIN_DATA as TD
from . import subterrains_func as st_func

@configclass
class MySubTerrain1Cfg(SubTerrainBaseCfg):
    """Custom *mesh* sub-terrain.

    We rasterise a blocky height field and mesh it ourselves with
    ``greedy_height_field_to_mesh``, so this is deliberately a plain ``SubTerrainBaseCfg``
    (a mesh terrain) rather than an ``HfTerrainBaseCfg``. Consequences:

    * ``slope_threshold`` -- only ever needed by the per-pixel grid triangulation we
      replaced -- simply does not exist here, so there is no dead knob to misconfigure.
    * The TerrainGenerator force-pushes ``horizontal_scale``/``vertical_scale``/
      ``slope_threshold`` onto sub-terrains *only when they are ``HfTerrainBaseCfg``*
      (terrain_generator.py). Because we are not, the values declared below are
      authoritative and won't be silently overwritten.
    * ``size`` is still force-set by the generator from its own cfg, so it is not
      declared here (declaring it would be redundant/misleading).
    """

    function = st_func.generate_subterrain

    size = TD.SUB_TERRAIN_SIZE_TUPLE
    border_width: float = TD.SUB_TERRAIN_BORDER_WIDTH
    horizontal_scale: float = TD.HORIZONAL_SCALE
    vertical_scale: float = TD.VERTICAL_SCALE
    flat_patch_sampling = None


@configclass
class PillarFieldSubTerrainCfg(SubTerrainBaseCfg):
    """Cell-map sub-terrain: a field of scattered columns (see ``generate_pillar_field``).

    Same mesh/scale conventions as :class:`MySubTerrain1Cfg`; only the blueprint differs.
    """

    function = st_func.generate_pillar_field

    size = TD.SUB_TERRAIN_SIZE_TUPLE
    border_width: float = TD.SUB_TERRAIN_BORDER_WIDTH
    horizontal_scale: float = TD.HORIZONAL_SCALE
    vertical_scale: float = TD.VERTICAL_SCALE
    flat_patch_sampling = None


@configclass
class WheeledFieldSubTerrainCfg(SubTerrainBaseCfg):
    """Cell-map sub-terrain: random obstacle field on the wheel-legal cell palette
    (see ``generate_wheeled_field``).

    Same mesh/scale conventions as :class:`MySubTerrain1Cfg`; only the blueprint differs.
    """

    function = st_func.generate_wheeled_field

    size = TD.SUB_TERRAIN_SIZE_TUPLE
    border_width: float = TD.SUB_TERRAIN_BORDER_WIDTH
    horizontal_scale: float = TD.HORIZONAL_SCALE
    vertical_scale: float = TD.VERTICAL_SCALE
    flat_patch_sampling = None


@configclass
class RampIslandSubTerrainCfg(SubTerrainBaseCfg):
    """Cell-map sub-terrain: half-height islands reachable only via a single ramp
    (wheeled counterpart of the staircase bottleneck; see ``generate_ramp_island``).

    Same mesh/scale conventions as :class:`MySubTerrain1Cfg`; only the blueprint differs.
    """

    function = st_func.generate_ramp_island

    size = TD.SUB_TERRAIN_SIZE_TUPLE
    border_width: float = TD.SUB_TERRAIN_BORDER_WIDTH
    horizontal_scale: float = TD.HORIZONAL_SCALE
    vertical_scale: float = TD.VERTICAL_SCALE
    flat_patch_sampling = None


@configclass
class BottleneckSubTerrainCfg(SubTerrainBaseCfg):
    """Cell-map sub-terrain: high-platform islands reachable only via a single staircase
    (topological bottleneck / narrow passage; see ``generate_bottleneck``).

    Same mesh/scale conventions as :class:`MySubTerrain1Cfg`; only the blueprint differs.
    """

    function = st_func.generate_bottleneck

    size = TD.SUB_TERRAIN_SIZE_TUPLE
    border_width: float = TD.SUB_TERRAIN_BORDER_WIDTH
    horizontal_scale: float = TD.HORIZONAL_SCALE
    vertical_scale: float = TD.VERTICAL_SCALE
    flat_patch_sampling = None
