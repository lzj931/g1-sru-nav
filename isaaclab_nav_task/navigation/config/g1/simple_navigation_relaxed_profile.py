"""Explicit warm-start variant for the compact room; baseline remains reproducible."""
from dataclasses import asdict
import math
from pathlib import Path


FOCUS_DISTANCE_RANGE = (2.0, 5.0)


def checkpoint_uses_relaxed_profile(checkpoint):
    if checkpoint is None:
        return False
    params = Path(checkpoint).parent / 'params/env.yaml'
    if not params.is_file():
        return False
    import yaml
    saved = yaml.load(params.read_text(), Loader=yaml.BaseLoader)
    return str(saved.get('simple_navigation_relaxed', 'false')).lower() == 'true'


def apply_simple_navigation_relaxed_profile(env_cfg):
    if not getattr(env_cfg, 'simple_navigation_enabled', False):
        raise ValueError('The relaxed variant requires the simple7 base profile.')
    from isaaclab_nav_task.navigation.mdp.navigation.navigation_contract import NavigationContractConfig
    action = env_cfg.actions.velocity_command
    values = dict(action.simple_navigation_contract)
    values.update(final_yaw_required=False, terminal_yaw_soft_timeout=2.,
                  terminal_yaw_stop_tolerance=math.radians(8.),
                  terminal_yaw_restart_tolerance=math.radians(12.), settle_time=.3)
    action.simple_navigation_contract = asdict(NavigationContractConfig(**values))
    env_cfg.simple_navigation_relaxed = True
    env_cfg.room_avoidance_soft_clearance = .12
    env_cfg.room_avoidance_goal_dwell_s = .3
    command = env_cfg.commands.robot_goal
    command.room_focus_distance_range = FOCUS_DISTANCE_RANGE
    command.room_ground_distance_range = FOCUS_DISTANCE_RANGE
    command.initial_goal_radius = FOCUS_DISTANCE_RANGE[1]
    command.max_goal_radius = FOCUS_DISTANCE_RANGE[1]
    print('[G1] simple7 relaxed: safe position arrival + stopped motion succeeds; '
          'final yaw is best effort for at most 2s, not a success requirement; '
          '8/12deg turn hysteresis, .3s settle, .12m extra soft clearance. '
          'Hard body/foot/root and collision criteria retained. '
          f'Ground geodesic paths {FOCUS_DISTANCE_RANGE[0]:g}..{FOCUS_DISTANCE_RANGE[1]:g}m; '
          f'obstacle geodesic paths <= {FOCUS_DISTANCE_RANGE[1]:g}m.')
