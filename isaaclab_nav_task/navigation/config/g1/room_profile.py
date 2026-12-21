"""Geometry-checked training profile for the packaged laboratory USD scene."""
from isaaclab.terrains import SubTerrainBaseCfg, TerrainGeneratorCfg
from isaaclab.utils import configclass
from isaaclab_nav_task.terrains.terrain_generator import TerrainGeneratorWithCellMap
from isaaclab_nav_task.terrains.room_terrain import generate_lab_room
from isaaclab_nav_task.navigation.mdp.navigation.room_commands import RoomNavigationGoalCommand
from isaaclab_nav_task.navigation.mdp.navigation.room_stair_regions import room_stair_regions

@configclass
class LabRoomTerrainCfg(SubTerrainBaseCfg):
    function = generate_lab_room
    proportion: float = 1.0
    low_obstacle_navigation: bool = False


def apply_lab_room_profile(env_cfg, *, low_obstacles=False, reward_version="v1", announce=True):
    if reward_version not in ("v1", "v2") or (reward_version == "v2" and not low_obstacles):
        raise ValueError("Low-obstacle reward v2 requires the low-obstacle navigation profile.")
    if not hasattr(env_cfg, 'use_low_level_depth_latent'):
        raise ValueError('room profile requires the G1 navigation task.')
    if env_cfg.use_low_level_depth_latent:
        raise ValueError('room profile uses the latest 2573-D NAV layout; use --loco_latent off.')
    action = env_cfg.actions.velocity_command
    dd_avoidance = (getattr(action, 'locomotion_profile', None) == 'dd_gait'
                    and getattr(env_cfg, 'simple_navigation_enabled', False))
    if getattr(action, 'locomotion_profile', None) != 'waist' and not dd_avoidance:
        raise ValueError('room profile requires --g1_locomotion waist.')
    env_cfg.scene.terrain.terrain_generator = TerrainGeneratorCfg(
        class_type=TerrainGeneratorWithCellMap, seed=env_cfg.seed,
        size=(24., 24.), border_width=0., num_rows=1, num_cols=env_cfg.scene.num_envs,
        curriculum=False, difficulty_range=(.5,.5), color_scheme='none', use_cache=False,
        sub_terrains={'lab_room': LabRoomTerrainCfg(low_obstacle_navigation=low_obstacles)},
    )
    env_cfg.scene.terrain.max_init_terrain_level = 0
    # Keep baked face colors and avoid a remote marble material overriding them.
    env_cfg.scene.terrain.visual_material = None
    command = env_cfg.commands.robot_goal
    command.class_type = RoomNavigationGoalCommand
    command.initial_goal_radius = 4.
    command.max_goal_radius = 12.
    command.at_goal_threshold = .25
    command.stairs_min_z_change = .10
    command.stairs_min_dwell_time = .2
    command.path_trace_max_len = 2000
    command.room_stair_probability = .3
    command.room_low_obstacle_probability = (.45 if reward_version == "v2" else .4) if low_obstacles else 0.
    command.room_low_obstacle_route_variants = 6
    command.room_eval_task = "mixed"
    command.room_endpoint_bank_size = 192
    command.room_stair_route_variants = 6
    command.room_random_ground_only = True
    command.room_goal_height_tolerance = .25
    env_cfg.curriculum.terrain_levels = None
    if low_obstacles:
        from isaaclab.managers import RewardTermCfg
        from isaaclab_nav_task.navigation.mdp.navigation.room_low_obstacle_rewards import (
            room_low_obstacle_leg_contact, room_low_obstacle_clearance,
        )
        env_cfg.rewards.low_obstacle_leg_contact = RewardTermCfg(
            func=room_low_obstacle_leg_contact, weight=-2.0,
        )
        env_cfg.rewards.low_obstacle_clearance = RewardTermCfg(
            func=room_low_obstacle_clearance, weight=-0.5,
        )
        if reward_version == "v2":
            from isaaclab_nav_task.navigation.mdp.navigation.room_low_obstacle_rewards_v2 import (
                room_low_obstacle_v2_clearance, room_low_obstacle_v2_intrusion,
                room_low_obstacle_v2_safe_goal, room_low_obstacle_v2_safe_progress,
            )
            # Keep the original non-foot force feedback. Replace only the old
            # root-distance term with actual link-pose geometric envelopes.
            env_cfg.rewards.low_obstacle_clearance = RewardTermCfg(
                func=room_low_obstacle_v2_clearance, weight=-2.0,
            )
            env_cfg.rewards.low_obstacle_intrusion = RewardTermCfg(
                func=room_low_obstacle_v2_intrusion, weight=-6.0,
            )
            env_cfg.rewards.reach_goal_xy_tight.func = room_low_obstacle_v2_safe_goal
            # The 2573-D deployable student uses geodesic progress (+5), while
            # its privileged waypoint-path progress stays disabled (weight 0).
            env_cfg.rewards.geodesic_progress.func = room_low_obstacle_v2_safe_progress
            env_cfg.low_obstacle_reward_version = "v2"

    action.stair_velocity_enabled = True
    action.stair_velocity_target_vx = .5
    action.stair_velocity_max_accel_vx = .5
    action.stair_velocity_exit_confirm_steps = 2
    action.stair_velocity_max_abs_vy = .03
    action.stair_velocity_max_abs_wz = .2
    action.stair_velocity_region_provider = room_stair_regions
    env_cfg.viewer.origin_type = 'asset_root'
    env_cfg.viewer.asset_name = 'robot'
    env_cfg.viewer.env_index = 0
    env_cfg.viewer.eye = (4.,-6.,4.)
    env_cfg.viewer.lookat = (0.,0.,0.)
    if announce and low_obstacles and reward_version == "v1":
        print('[G1] room_low_obstacles: exact polygon clearance .375m for low obstacles, '
              '.275m for other obstacles; 40% gate bypass / 30% random floor / 30% stairs; '
              'soft non-foot leg contact -2 and clearance -.5; geometry and cameras unchanged.')
    elif announce and low_obstacles:
        print('[G1] room_low_obstacles_v2: original USD and graph; task mix low/ground/stairs=45/25/30; '
              'non-foot contact -2, swept foot/body clearance -2 (12cm soft margin), '
              'geometric intrusion -6; target-gate root corridor .275m; '
              'unsafe episode goal bonus and unsafe-interval positive geodesic progress suppressed. '
              'Weights/margins are candidate training parameters, not a safety certificate.')
    if announce:
        print('[G1] room: authored 19x11m, scale unchanged; exact static USD triangles, '
              'goal distance 4->12m; '
              'stair target .5m/s (candidate), 2573-D NAV + frozen waist locomotion.')
