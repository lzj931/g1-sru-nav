"""Flat-floor obstacle avoidance, isolated from the existing room/stair profiles."""

from pathlib import Path

from isaaclab.envs.mdp import is_terminated
from isaaclab.managers import CurriculumTermCfg, TerminationTermCfg
from isaaclab.utils import configclass

from .room_profile import LabRoomTerrainCfg, apply_lab_room_profile
from isaaclab_nav_task.navigation.mdp.navigation.room_avoidance import (
    room_avoidance_curriculum, room_avoidance_goal_reached,
    room_avoidance_outside_floor, room_avoidance_safe_goal, room_avoidance_unsafe_goal,
    room_avoidance_time_out,
)


@configclass
class AvoidanceRoomTerrainCfg(LabRoomTerrainCfg):
    """Same measured geometry; only the planner and task distribution change."""

    low_obstacle_navigation: bool = True
    avoidance_only: bool = True
    lab_room_dir: str | None = None


def apply_room_avoidance_profile(env_cfg, *, evaluation=False):
    """Retain frozen waist walking and the 2573-D head-camera navigation input.

    Validation is fixed at the final difficulty. Training advances only after
    enough completed, geometrically compliant episodes, never by PPO iteration.
    """
    apply_lab_room_profile(env_cfg, low_obstacles=True, reward_version="v2", announce=False)
    env_cfg.room_avoidance_only = True
    env_cfg.room_avoidance_evaluation = bool(evaluation)
    env_cfg.scene.terrain.terrain_generator.sub_terrains = {
        "lab_room": AvoidanceRoomTerrainCfg(),
    }
    command = env_cfg.commands.robot_goal
    command.room_avoidance_only = True
    command.room_avoidance_evaluation = bool(evaluation)
    command.room_curriculum_stage = 2 if evaluation else 0
    command.room_stair_probability = 0.0
    command.room_low_obstacle_probability = 0.60 if evaluation else 0.30
    command.room_hard_pool_probability = 0.20 if evaluation else 0.0
    command.room_ground_distance_range = (2.0, 8.0 if evaluation else 4.0)
    command.initial_goal_radius = 8.0 if evaluation else 4.0
    command.max_goal_radius = 8.0
    # This profile must never replace a learned navigation command with a
    # staircase command; the frozen walking policy itself remains unchanged.
    env_cfg.actions.velocity_command.stair_velocity_enabled = False
    env_cfg.rewards.stair_climb_progress.weight = 0.0
    env_cfg.rewards.episode_termination.func = is_terminated
    env_cfg.rewards.episode_termination.params = {}
    env_cfg.rewards.reach_goal_xy_tight.func = room_avoidance_safe_goal
    env_cfg.terminations.early_termination.func = room_avoidance_goal_reached
    env_cfg.terminations.early_termination.params = {}
    env_cfg.terminations.time_out.func = room_avoidance_time_out
    env_cfg.terminations.time_out.params = {}
    env_cfg.terminations.avoidance_nonfloor = TerminationTermCfg(
        func=room_avoidance_outside_floor, time_out=False,
    )
    env_cfg.terminations.avoidance_unsafe_goal = TerminationTermCfg(
        func=room_avoidance_unsafe_goal, time_out=False,
    )
    env_cfg.curriculum.terrain_levels = None
    env_cfg.curriculum.goal_distance = None if evaluation else CurriculumTermCfg(
        func=room_avoidance_curriculum,
        params={"window_size": 128, "min_low_episodes": 32,
                "promote_success_rate": 0.80, "promote_low_success_rate": 0.70},
    )
    print("[G1] room_avoidance: original scene and frozen waist locomotion; "
          "stairs 0%, stair command governor disabled, no climb reward. "
          + ("Evaluation fixed at stage 2: low/ground=60/40, ground goals 2..8m."
             if evaluation else
             "Start stage 0: low/ground=30/70, ground goals 2..4m; "
             "promote by compliant completed episodes to 60/40 and 2..8m."))


def apply_room_avoidance_deploy_profile(env_cfg, *, evaluation=False):
    """Warm-start avoidance with every <=30 cm scene obstacle in the bypass rule.

    The existing flat-floor curriculum, visual inputs and frozen locomotion
    remain in force. Goal arrival does not require a standing dwell here.
    """
    apply_room_avoidance_profile(env_cfg, evaluation=evaluation)
    scene_dir = Path(__file__).resolve().parents[4] / "scenes" / "lab_room_avoidance"
    env_cfg.scene.terrain.terrain_generator.sub_terrains = {
        "lab_room_avoidance": AvoidanceRoomTerrainCfg(lab_room_dir=str(scene_dir)),
    }
    env_cfg.room_avoidance_scene_dir = str(scene_dir)
    env_cfg.room_avoidance_forced_bypass_groups = ("stair_platform_ramp", "main_staircase")
    env_cfg.room_avoidance_forbid_all_low = True
    env_cfg.room_avoidance_low_height_limit = 0.30
    env_cfg.room_avoidance_root_reserve = 0.275
    env_cfg.room_avoidance_goal_dwell_s = 0.0
    env_cfg.commands.robot_goal.room_allow_partial_gate_routes = True
    print("[G1] room_avoidance_deploy: derived lab_room_avoidance scene; three wheeled "
          "stands and two gates removed. Both complete "
          "stair modules are physical obstacles to bypass, with all platforms included. "
          "Bypass every scene low obstacle <=0.30m "
          "with a 0.275m root XY reserve; all stair-module parts are forced bypass obstacles. "
          "Safe arrival requires correct XY/height, no standing dwell; "
          "geometry/contact attribution is a proxy, not physical collision ground truth.")


def apply_room_lowstep_focus_profile(env_cfg, *, evaluation=False, soft_clearance=0.12):
    """Stage-1 low-step practice with the deployed visual/walking contracts.

    Weight groups before route families so the requested 50/20/30 task mix
    does not depend on the number of feasible endpoint variants per object.
    Curriculum accounting remains active during training; promotion is frozen.
    """
    apply_room_avoidance_deploy_profile(env_cfg, evaluation=evaluation)
    env_cfg.room_avoidance_focus = True
    env_cfg.room_avoidance_soft_clearance = float(soft_clearance)
    command = env_cfg.commands.robot_goal
    command.room_avoidance_focus = True
    command.room_curriculum_stage = 1
    command.room_low_obstacle_probability = 0.70
    command.room_low_obstacle_group_weights = {
        "stair_platform_ramp": 5.0, "main_staircase": 2.0,
    }
    command.room_hard_pool_probability = 0.0
    command.room_ground_distance_range = (2.0, 6.0)
    command.initial_goal_radius = 6.0
    command.max_goal_radius = 6.0
    print("[G1] lowstep_focus: fixed stage 1 / 6m; reset tasks "
          "low-step platform 50%, main stairs 20%, ground 30%; "
          f"soft clearance {soft_clearance:g}m, strict root reserve 0.275m. "
          "2573-D navigation and frozen waist locomotion retained.")
