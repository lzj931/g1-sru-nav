"""Opt-in simple7 rewards; old profiles are untouched."""
from pathlib import Path

from isaaclab.managers import RewardTermCfg
from .avoidance_profile import AvoidanceRoomTerrainCfg, apply_room_lowstep_focus_profile
from isaaclab_nav_task.navigation.mdp.navigation import simple_navigation_rewards as rewards


REWARD_WEIGHTS = {
    "simple_distance": 4.0,
    "simple_heading": 0.30,
    "simple_safety": -1.0,
    "simple_near_obstacle": -3.0,
    "simple_front_obstacle_brake": -8.0,
    "simple_upper_contact_warning": -5.0,
    "simple_time": -0.05,
    "simple_nonforward": -14.0,
    "simple_success": 400.0,
    "simple_smoothness": -0.004,
    "simple_fall": -200.0,
}


def apply_spread4e_safety_profile(env_cfg, stage):
    """Opt-in fine-tuning after the normal simple7 profile has been configured."""
    if stage not in (1, 2) or not getattr(env_cfg, "simple_navigation_enabled", False):
        raise ValueError("Spread4e safety stages 1 and 2 require simple7")
    env_cfg.spread4e_safety_stage = stage
    env_cfg.room_avoidance_front_half_width = 0.40
    env_cfg.room_avoidance_front_all_obstacles = True
    env_cfg.rewards.simple_arm_ttc = RewardTermCfg(
        func=rewards.arm_ttc_cost, weight=-12.0, params={"warning_distance": 0.30, "horizon_s": 0.40})
    push = env_cfg.events.push_robot
    if stage == 2:
        push.params["velocity_range"] = {"x": (-0.2, 0.2), "y": (-0.2, 0.2)}
        push.interval_range_s = (2.0, 6.0)
    print(f"[TRAIN spread4e] safety stage={stage}, arm TTC={env_cfg.rewards.simple_arm_ttc.weight}, "
          f"front half width={env_cfg.room_avoidance_front_half_width}m, full obstacle table, "
          f"push={push.params['velocity_range']}, interval={push.interval_range_s}s", flush=True)


def apply_simple_navigation_profile(env_cfg, *, evaluation=False):
    env_cfg.simple_navigation_enabled = True
    env_cfg.navigation_failure_diagnostics = not evaluation
    env_cfg.navigation_clean_metrics = not evaluation
    env_cfg.navigation_metrics_window = 2048
    apply_room_lowstep_focus_profile(env_cfg, evaluation=evaluation)
    scene_dir = Path(__file__).resolve().parents[4] / "scenes/lab_room_compact"
    env_cfg.scene.terrain.terrain_generator.sub_terrains = {
        "lab_room_compact": AvoidanceRoomTerrainCfg(lab_room_dir=str(scene_dir)),
    }
    env_cfg.room_avoidance_scene_dir = str(scene_dir)
    env_cfg.room_furniture_enabled = True
    env_cfg.room_avoidance_goal_dwell_s = 0.5
    command = env_cfg.commands.robot_goal
    command.class_type = rewards.SimpleNavigationGoalCommand
    command.at_goal_threshold = 0.3
    command.simple7_goal_yaw_probability = 0.5
    action = env_cfg.actions.velocity_command
    from dataclasses import asdict
    from isaaclab_nav_task.navigation.mdp.navigation.navigation_contract import NavigationContractConfig
    action.simple_navigation_enabled = True
    action.simple_navigation_contract = asdict(NavigationContractConfig())
    # Fixed nominal mapping/filter are identical to deployment. Randomization of
    # these terms is disabled only in this profile, not in legacy training.
    for name in ("randomize_action_scale", "randomize_low_pass_filter_alpha"):
        if hasattr(env_cfg.events, name):
            setattr(env_cfg.events, name, None)
    action.policy_scaling = [0.5, 0.25, 1.57]
    action.policy_offset = [0.5, 0.0, 0.0]
    action.low_pass_filter_alpha = 0.5
    action.enable_low_pass_filter = True
    action.stair_velocity_enabled = False
    # Remove inherited terms in this opt-in profile so RewardManager exposes
    # exactly the configured terms below, including in metrics and serialized config.
    for name, term in list(vars(env_cfg.rewards).items()):
        if isinstance(term, RewardTermCfg):
            setattr(env_cfg.rewards, name, None)
    functions = (rewards.distance_progress, rewards.heading_progress, rewards.safety_cost,
                 rewards.near_obstacle_cost, rewards.front_obstacle_brake_cost,
                 rewards.upper_contact_warning_cost,
                 rewards.time_cost, rewards.nonforward_cost, rewards.success_bonus,
                 rewards.command_smoothness, rewards.fall_cost)
    for (name, weight), function in zip(REWARD_WEIGHTS.items(), functions):
        setattr(env_cfg.rewards, name, RewardTermCfg(func=function, weight=weight))
    env_cfg.rewards.simple_front_obstacle_brake.params = {
        "warning_distance": rewards.FRONT_BRAKE_WARNING_DISTANCE_M,
    }
    env_cfg.terminations.early_termination.func = rewards.goal_reached
    env_cfg.terminations.early_termination.params = {}
    env_cfg.terminations.avoidance_unsafe_goal.func = rewards.unsafe_goal
    env_cfg.terminations.avoidance_unsafe_goal.params = {}
    if not evaluation:
        from .collision_failure_profile import apply_collision_failure_profile
        apply_collision_failure_profile(env_cfg)
    print("[G1] simple7: lab_room_compact 14x9m compact, 11 base rewards (+ collision reward when enabled); XY command norm <=0.8m/s; "
          "0.3m brake/optional yaw/0.5s settle; actor layout follows the selected arm/camera observations; "
          "fixed stage1 50/20/30 sampling; runner uses its default SRU PPO learning rate.")
