"""Explicit evaluation terrain selection; original training terrain remains the default."""

from isaaclab.terrains import SubTerrainBaseCfg, TerrainGeneratorCfg
from isaaclab.utils import configclass

from isaaclab_nav_task.terrains.terrain_generator import TerrainGeneratorWithCellMap
from isaaclab_nav_task.terrains.rough_preview import generate_rough_preview, generate_rough_training
from isaaclab_nav_task.navigation.mdp.navigation.rough_preview_commands import RoughPreviewNavigationGoalCommand


@configclass
class RoughPreviewTerrainCfg(SubTerrainBaseCfg):
    function = generate_rough_preview
    proportion: float = 1.0
    stair_sides: str = "default"


@configclass
class RoughTrainingTerrainCfg(SubTerrainBaseCfg):
    function = generate_rough_training
    proportion: float = 3.0 / 13.0
    randomize_per_tile: bool = True


def apply_g1_terrain_profile(
    env_cfg, profile: str, *, route: str = "all", overview: bool = False, stair_sides: str = "default",
    evaluation: bool = False,
):
    """Select the one-tile geometry preview, without changing policy or command scaling."""
    if profile == "room_avoidance_simple7":
        if route != "all" or overview or stair_sides != "default":
            raise ValueError("simple7 does not accept rough-preview flags")
        from .simple_navigation_profile import apply_simple_navigation_profile
        apply_simple_navigation_profile(env_cfg, evaluation=evaluation)
        return
    if stair_sides not in ("default", "none"):
        raise ValueError(f"Unknown preview stair sides: {stair_sides}")
    if profile in ("room_avoidance", "room_avoidance_deploy",
                   "room_avoidance_lowstep_focus", "room_avoidance_lowstep_focus_soft"):
        if route != "all" or overview or stair_sides != "default":
            raise ValueError("Room avoidance does not use rough-preview route flags.")
        from .avoidance_profile import (apply_room_avoidance_profile,
            apply_room_avoidance_deploy_profile, apply_room_lowstep_focus_profile)
        if profile.startswith("room_avoidance_lowstep_focus"):
            apply_room_lowstep_focus_profile(env_cfg, evaluation=evaluation,
                soft_clearance=0.20 if profile.endswith("_soft") else 0.12)
            return
        apply = apply_room_avoidance_deploy_profile if profile == "room_avoidance_deploy" else apply_room_avoidance_profile
        apply(env_cfg, evaluation=evaluation)
        return
    if profile in ("room", "room_low_obstacles", "room_low_obstacles_v2"):
        if route != "all" or overview or stair_sides != "default":
            raise ValueError("Room profile does not use rough-preview route flags.")
        from .room_profile import apply_lab_room_profile
        apply_lab_room_profile(env_cfg, low_obstacles=profile != "room",
                              reward_version="v2" if profile == "room_low_obstacles_v2" else "v1")
        return
    if profile == "legacy":
        if route != "all" or overview or stair_sides != "default":
            raise ValueError("Preview route, stair sides and overview require --terrain rough_preview.")
        return
    if profile == "mixed_rough":
        if route != "all" or overview or stair_sides != "default":
            raise ValueError("Preview route, stair sides and overview require --terrain rough_preview.")
        from isaaclab_nav_task.terrains.terrain_generator_cfg import TERRAIN_GENERATOR_CFG
        from isaaclab_nav_task.navigation.mdp.navigation.mixed_terrain_commands import MixedTerrainNavigationGoalCommand
        generator = TERRAIN_GENERATOR_CFG.copy()
        generator.seed = env_cfg.seed
        generator.num_rows = env_cfg.scene.terrain.terrain_generator.num_rows
        generator.num_cols = 13
        generator.sub_terrains["terrain_1"].proportion = 5.0 / 13.0
        generator.sub_terrains["pillar_field"].proportion = 4.0 / 13.0
        generator.sub_terrains["bottleneck"].proportion = 1.0 / 13.0
        generator.sub_terrains["rough_modules"] = RoughTrainingTerrainCfg()
        # Geometry columns and rollout quotas are distinct. Keep all ten old
        # columns, add three new variants, but allocate exactly ~70/30% of envs.
        generator.environment_column_weights = (0.07,) * 10 + (0.10,) * 3
        env_cfg.scene.terrain.terrain_generator = generator
        env_cfg.commands.robot_goal.class_type = MixedTerrainNavigationGoalCommand
        env_cfg.commands.robot_goal.rough_field_cache_limit = 1024
        env_cfg.commands.robot_goal.rough_task_weights = (0.5, 1/6, 1/6, 1/6)
        print("[G1] mixed_rough: legacy 70% (35/28/7), new ROUGH 30%; "
              "46m maps, 1.2-1.6m clear stair width; existing distance curriculum retained.")
        return
    if profile != "rough_preview":
        raise ValueError(f"Unknown terrain profile: {profile}")
    if not hasattr(env_cfg, "use_low_level_depth_latent"):
        raise ValueError("rough_preview currently supports the G1 play task only.")

    env_cfg.scene.terrain.terrain_generator = TerrainGeneratorCfg(
        class_type=TerrainGeneratorWithCellMap,
        seed=env_cfg.seed,
        size=(46.0, 46.0),
        border_width=3.0,
        num_rows=1,
        num_cols=1,
        curriculum=False,
        difficulty_range=(0.5, 0.5),
        color_scheme="height",
        use_cache=False,
        sub_terrains={"rough_preview": RoughPreviewTerrainCfg(stair_sides=stair_sides)},
    )
    env_cfg.scene.terrain.max_init_terrain_level = 0
    command = env_cfg.commands.robot_goal
    command.class_type = RoughPreviewNavigationGoalCommand
    command.rough_preview_route = route
    # A 15 cm single step is meaningful in this profile. Keep the legacy gate
    # intact elsewhere; the preview region mask follows the actual new surfaces.
    command.stairs_min_z_change = 0.10
    command.stairs_min_dwell_time = 0.2
    command.path_trace_max_len = 2000
    env_cfg.curriculum.terrain_levels = None
    env_cfg.curriculum.goal_distance = None
    if overview:
        env_cfg.viewer.origin_type = "world"
        env_cfg.viewer.eye = (34.0, 34.0, 34.0)
        env_cfg.viewer.lookat = (0.0, 0.0, 0.0)
    else:
        env_cfg.viewer.origin_type = "asset_root"
        env_cfg.viewer.asset_name = "robot"
        env_cfg.viewer.env_index = 0
        # The first flight has its solid wall on +Y; view from the open side.
        env_cfg.viewer.eye = (4.0, -6.0, 4.0)
        env_cfg.viewer.lookat = (0.0, 0.0, 0.0)
    print("[G1] rough_preview: 46x46m map, original-scale locomotion terrain modules; "
          "evaluation only, existing NAV/controller weights are unchanged.")
    print(f"[G1] preview stair sides: {stair_sides}")
