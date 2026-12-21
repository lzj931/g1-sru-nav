"""Position arrival with no detected episode collision; explicitly versioned."""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path


def apply_collision_free_arrival_profile(env_cfg):
    if not getattr(env_cfg, "simple_navigation_enabled", False):
        raise ValueError("Collision-free arrival requires room_avoidance_simple7.")
    from .collision_failure_profile import apply_collision_failure_profile
    from isaaclab_nav_task.navigation.mdp.navigation.navigation_contract import NavigationContractConfig
    from isaaclab_nav_task.navigation.mdp.navigation.room_avoidance import room_navigation_outside_bounds

    collision = getattr(env_cfg, "navigation_collision_failure", {})
    if not collision.get("enabled", False):
        apply_collision_failure_profile(env_cfg)
    values = dict(env_cfg.actions.velocity_command.simple_navigation_contract)
    values.update(position_arrival_only=True, final_yaw_required=False, settle_time=0.0,
                  goal_radius=float(env_cfg.commands.robot_goal.at_goal_threshold))
    env_cfg.actions.velocity_command.simple_navigation_contract = asdict(NavigationContractConfig(**values))
    env_cfg.commands.robot_goal.simple7_goal_yaw_probability = 0.0
    env_cfg.room_avoidance_goal_dwell_s = 0.0
    env_cfg.terminations.avoidance_unsafe_goal = None
    # The old term also banned entering stair/platform grid cells without any
    # collision. Only invalid/outside-tile positions remain terminal here.
    env_cfg.terminations.avoidance_nonfloor.func = room_navigation_outside_bounds
    env_cfg.terminations.avoidance_nonfloor.params = {}
    env_cfg.navigation_success_criteria = {
        "version": 1, "mode": "collision_free_arrival",
        "goal_radius_m": values["goal_radius"],
        "goal_height_tolerance_m": float(env_cfg.commands.robot_goal.room_goal_height_tolerance),
        "stopped_motion_required": False, "final_yaw_required": False, "dwell_time_s": 0.0,
        "whole_episode_collision_free": True,
        "collision_definition": "existing non-foot leg, upper-limb and trunk contact-force detector; normal foot support excluded",
        "geometry_invalidates_success": False, "root_reserve_invalidates_success": False,
        "stair_region_invalidates_success": False,
        "other_failures": ["fall", "drop", "timeout", "outside_bounds"],
        "simultaneous_priority": "collision/failure before arrival",
    }
    print(f"[G1] Success: enter {values['goal_radius']:g}m goal radius at correct floor height, "
          "no detected episode collision; no stop/yaw/dwell requirement. "
          "Geometry/root margins guide rewards and diagnostics only.", flush=True)


def restore_collision_free_arrival_profile(env_cfg, checkpoint):
    """Old checkpoints retain their saved rules unless play explicitly opts in."""
    if checkpoint is None:
        return False
    path = Path(checkpoint).parent / "params/env.yaml"
    if not path.is_file():
        return False
    import yaml
    config = yaml.load(path.read_text(), Loader=yaml.BaseLoader) or {}
    criteria = config.get("navigation_success_criteria", {}) or {}
    if criteria.get("mode") != "collision_free_arrival":
        return False
    if str(criteria.get("version")) != "1":
        raise ValueError("Unsupported collision-free arrival criteria version.")
    env_cfg.commands.robot_goal.at_goal_threshold = float(criteria["goal_radius_m"])
    env_cfg.commands.robot_goal.room_goal_height_tolerance = float(criteria["goal_height_tolerance_m"])
    apply_collision_free_arrival_profile(env_cfg)
    return True
