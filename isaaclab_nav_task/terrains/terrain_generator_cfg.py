from isaaclab.terrains import TerrainGeneratorCfg

from .terrain_generator import TerrainGeneratorWithCellMap
from .subterrain_cfg import (
    MySubTerrain1Cfg,
    PillarFieldSubTerrainCfg,
    BottleneckSubTerrainCfg,
    WheeledFieldSubTerrainCfg,
    RampIslandSubTerrainCfg,
)
from . import TERRAIN_DATA as TD

TERRAIN_GENERATOR_CFG = TerrainGeneratorCfg(
    class_type=TerrainGeneratorWithCellMap,
    seed=None,
    curriculum=TD.IS_CURRICULUM,
    size=TD.SUB_TERRAIN_SIZE_TUPLE,
    border_width=TD.TERRAIN_BORDER_WIDTH,
    border_height=TD.TERRAIN_BORDER_HEIGHT,
    num_rows=TD.SUBTERRAIN_NUM_ROWS,
    num_cols=TD.SUBTERRAIN_NUM_COLS,
    color_scheme="none",
    # These match MySubTerrain1Cfg's own values. Isaac Lab's TerrainGenerator pushes
    # horizontal_scale / vertical_scale to ALL sub-terrain cfgs (not just HfTerrainBaseCfg),
    # so setting them here ensures the push is a no-op rather than a silent override.
    horizontal_scale=TD.HORIZONAL_SCALE,
    vertical_scale=TD.VERTICAL_SCALE,
    sub_terrains={
        "terrain_1": MySubTerrain1Cfg(proportion=0.5),  # furniture (dining sets) are mixed into this random field
        "pillar_field": PillarFieldSubTerrainCfg(proportion=0.4),
        "bottleneck": BottleneckSubTerrainCfg(proportion=0.1),
    },
    difficulty_range=TD.DIFFICULTY_RANGE,
    use_cache=False,
    cache_dir=TD.CACHE_DIR if hasattr(TD, "CACHE_DIR") else "/tmp/isaaclab/terrains",
)

# Wheeled-robot terrain: the same three-way mix, rebuilt on the ramp cell family.
#
# `pillar_field` is reused verbatim -- scattered columns on flat ground are equally valid for a
# wheeled base. The other two are the wheel-legal rebuilds: every elevation change is a <=15 deg
# ramp onto a half-height platform, and no cell type the planner would wrongly call free to
# cross (`low_platform` / `pit`) is ever emitted.
OPENROBOT_TERRAIN_GENERATOR_CFG = TerrainGeneratorCfg(
    class_type=TerrainGeneratorWithCellMap,
    seed=None,
    curriculum=TD.IS_CURRICULUM,
    size=TD.SUB_TERRAIN_SIZE_TUPLE,
    border_width=TD.TERRAIN_BORDER_WIDTH,
    border_height=TD.TERRAIN_BORDER_HEIGHT,
    num_rows=TD.SUBTERRAIN_NUM_ROWS,
    num_cols=TD.SUBTERRAIN_NUM_COLS,
    color_scheme="none",
    horizontal_scale=TD.HORIZONAL_SCALE,
    vertical_scale=TD.VERTICAL_SCALE,
    sub_terrains={
        "wheeled_field": WheeledFieldSubTerrainCfg(proportion=0.5),
        "pillar_field": PillarFieldSubTerrainCfg(proportion=0.4),
        "ramp_island": RampIslandSubTerrainCfg(proportion=0.1),
    },
    difficulty_range=TD.DIFFICULTY_RANGE,
    use_cache=False,
    cache_dir=TD.CACHE_DIR if hasattr(TD, "CACHE_DIR") else "/tmp/isaaclab/terrains",
)
