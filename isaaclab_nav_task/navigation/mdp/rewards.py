# Copyright (c) 2022-2025, Fan Yang and Per Frivik, ETH Zurich.
# All rights reserved.
#
# SPDX-License-Identifier: MIT

"""Reward functions for navigation tasks.

These functions can be passed to :class:`isaaclab.managers.RewardTermCfg`
to specify the reward function and its parameters.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg

from isaaclab_nav_task.navigation.mdp.navigation.goal_commands import RobotNavigationGoalCommand

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def action_rate_l1(env: "ManagerBasedRLEnv") -> torch.Tensor:
    """Penalize the rate of change of the actions using L1 kernel."""
    return torch.sum(torch.abs(env.action_manager.action - env.action_manager.prev_action), dim=1)


def lateral_movement(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Reward the agent for moving laterally using L1-Kernel.

    Args:
        env: The learning environment.
        asset_cfg: The name of the robot asset.

    Returns:
        Dense reward [0, +1] based on the lateral velocity.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    # compute the reward
    lateral_velocity = asset.data.root_lin_vel_b[:, 1]
    reward = torch.abs(lateral_velocity)
    return reward


def velocity_heading_alignment(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    speed_threshold: float = 0.1,
    command_name: str = "robot_goal",
    require_progress: bool = True,
) -> torch.Tensor:
    """Reward moving in the direction the robot faces -- cos of the course angle (positive weight).

    In the base frame the planar velocity is ``(vx, vy)`` and the forward axis is ``+x``, so
    ``vx / ||(vx, vy)||`` is the cosine of the angle between "where I face" and "where I am
    actually moving": ``+1`` driving straight forward, ``0`` pure side-walking, ``-1`` walking
    backward.

    This says nothing about the *goal* direction -- only "move the way you face". So in complex
    terrain the robot is free to head wherever the path requires (around an obstacle, along a
    curving route, up a staircase that points away from the goal); it is penalised only for crabbing
    sideways relative to its own body. That is the difference from a face-the-goal reward, which
    wrongly forces the heading toward the straight-line goal direction even when the traversable
    path leads elsewhere. As a bonus it keeps the forward-mounted depth camera pointed along the
    travel direction (a strafing robot is blind to what it walks into).

    Gated by planar speed (``> speed_threshold``) so a near-stationary robot, whose course angle is
    ill-defined and noisy, contributes 0 rather than a random +/-1.

    PROGRESS GATE (``require_progress``): additionally paid only on steps that *reduce* the geodesic
    distance to the goal. Without this gate the term is a flat ``+w`` per forward step regardless of
    where that step leads, so it accumulates over time and -- being ~10x the ``time_penalty`` -- made
    the total episode return grow with path length (a longer forward-walking detour outscored the
    direct route). Gating on ``previous_geo - current_geo > 0`` keeps the anti-crab shaping exactly
    where it matters (while the robot is productively advancing along the path) but stops it from
    paying for aimless forward wandering, removing the path-length/score positive correlation. The
    geodesic delta (not straight-line) is used so heading along a curving/around-obstacle route still
    counts as progress; set ``require_progress=False`` to restore the old ungated behaviour.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    v_xy = asset.data.root_lin_vel_b[:, :2]
    speed = torch.norm(v_xy, dim=1)
    cos_course = v_xy[:, 0] / speed.clamp_min(1e-6)
    gate = speed > speed_threshold
    if require_progress:
        cmd: RobotNavigationGoalCommand = env.command_manager._terms[command_name]
        making_progress = (cmd.previous_geo_distance_to_goal - cmd.geo_distance_to_goal) > 0.0
        gate = gate & making_progress
    return torch.where(gate, cos_course, torch.zeros_like(cos_course))


def rot_movement(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Reward the agent for rotating around the z-axis using an L2-Kernel.

    Args:
        env: The learning environment.
        asset_cfg: The name of the robot asset.

    Returns:
        Dense reward [0, +1] based on the rotational velocity.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    rot_vel_norm = torch.norm(asset.data.root_ang_vel_b, dim=1)
    return rot_vel_norm


def reach_goal_xyz(
    env: ManagerBasedRLEnv,
    command_name: str,
    sigmoid: float,
    T_r: float,
    probability: float,
    flat: bool,
    ratio: bool,
) -> torch.Tensor:
    """Reward goal reaching with configurable sigmoid shaping.

    Args:
        env: The learning environment.
        command_name: Name of the goal command.
        sigmoid: Sigmoid parameter for shaping.
        T_r: Time reward scaling factor.
        probability: Probability of random sampling.
        flat: Whether to only consider xy error (ignore z).
        ratio: Whether to scale by travel distance ratio.

    Returns:
        Dense reward based on distance to goal.
    """
    goal_cmd_generator: RobotNavigationGoalCommand = env.command_manager._terms[command_name]

    t = env.episode_length_buf
    T = env.max_episode_length

    if flat:
        xyz_error = torch.norm(goal_cmd_generator._get_unscaled_command()[:, :2], dim=1)
    else:
        xyz_error = torch.norm(goal_cmd_generator._get_unscaled_command(), dim=1)

    reward = 1 / (1 + torch.square(xyz_error / sigmoid)) / T_r

    timeup_mask = t > (T - goal_cmd_generator.required_time_at_goal_in_steps)
    random_mask = torch.rand_like(t.float()) < probability
    timeup_mask = torch.logical_or(timeup_mask, random_mask)

    arrive_mask = goal_cmd_generator.time_at_goal > 0.0
    reward_mask = torch.logical_or(timeup_mask, arrive_mask)

    if ratio:
        # Calculate the travel distance ratio relative to the initial goal distance
        travel_distance = torch.max(
            goal_cmd_generator.distance_traveled, goal_cmd_generator.initial_distance_to_goal
        )
        travel_distance_ratio = goal_cmd_generator.initial_distance_to_goal / (travel_distance + 1e-6)
    else:
        travel_distance_ratio = torch.ones_like(reward)

    reward = reward * reward_mask.float() * travel_distance_ratio

    return reward


def progress_to_goal(env: ManagerBasedRLEnv, command_name: str = "robot_goal") -> torch.Tensor:
    """Dense reward for closing distance to the goal this step.

    Returns ``previous_distance - current_distance`` (metres of goal distance closed
    since the last step; negative when moving away). Unlike the proximity-shaped
    ``reach_goal_xyz`` it does not saturate, so it gives a usable gradient at any
    distance and rewards closing distance *faster* -- the missing speed incentive that
    lets the policy push toward its top speed instead of ambling. It telescopes over an
    episode (sum = initial - final distance), so dithering back and forth nets ~0.
    """
    cmd: RobotNavigationGoalCommand = env.command_manager._terms[command_name]
    return cmd.previous_distance_to_goal - cmd.distance_to_goal


def geodesic_progress(
    env: ManagerBasedRLEnv,
    command_name: str = "robot_goal",
    drop_speed_threshold: float = 1.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Dense reward for closing *geodesic* (path) distance to the goal this step.

    Same form as :func:`progress_to_goal` -- ``previous - current`` distance closed -- but
    measured along the traversable path (the cell-map flow graph) instead of straight-line.

    The cell map is 2D, so jumping off a high platform moves the robot from a high-platform
    cell (geodesically far, via stairs) to an adjacent ground cell (geodesically near). The
    graph forbids that *edge*, but the physical jump still lands somewhere closer and would
    otherwise be rewarded. So while the robot is dropping (downward speed >
    ``drop_speed_threshold`` and not on stairs) this term is zeroed: the ledge shortcut earns
    nothing, while the stairs path -- walked in contact -- gets the full reward. This removes
    the incentive to jump at the source.

    The drop is detected from the base's downward velocity, NOT from ``abs(progress) > 2.0``:
    with ``CELL_SIZE = 2 m`` a single legitimate cell crossing (e.g. stepping up/down stairs)
    closes ~2 m of geodesic distance in one step, so the magnitude guard mis-fired on real
    stair traversal and zeroed its reward -- removing the incentive to use stairs at all.
    """
    cmd: RobotNavigationGoalCommand = env.command_manager._terms[command_name]
    # Clamp to a physically reachable per-step delta (also tames the rare unreachable-goal
    # spike). Real progress is < ~0.2 m/step.
    progress = (cmd.previous_geo_distance_to_goal - cmd.geo_distance_to_goal).clamp(-2.0, 2.0)
    vz = env.scene[asset_cfg.name].data.root_lin_vel_w[:, 2]  # world-frame vertical velocity
    dropping = (-vz > drop_speed_threshold) & ~cmd.on_stairs
    return torch.where(dropping, torch.zeros_like(progress), progress)


def waypoint_path_progress(
    env: ManagerBasedRLEnv,
    command_name: str = "robot_goal",
    drop_speed_threshold: float = 1.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Dense reward for advancing along the planner-published waypoint polyline.

    This is the waypoint analogue of ``geodesic_progress``: the oracle publishes geometry,
    and the teacher/policy is rewarded for increasing its arc-length projection on that path.
    Ledge drops are zeroed with the same stair exemption used by the geodesic reward.
    """
    cmd: RobotNavigationGoalCommand = env.command_manager._terms[command_name]
    progress = (cmd.path_progress - cmd.previous_path_progress).clamp(-2.0, 2.0)
    vz = env.scene[asset_cfg.name].data.root_lin_vel_w[:, 2]
    dropping = (-vz > drop_speed_threshold) & ~cmd.on_stairs
    return torch.where(dropping, torch.zeros_like(progress), progress)


def waypoint_path_corridor_penalty(
    env: ManagerBasedRLEnv,
    command_name: str = "robot_goal",
    corridor_width: float | None = None,
) -> torch.Tensor:
    """Penalty magnitude for leaving the waypoint corridor."""
    cmd: RobotNavigationGoalCommand = env.command_manager._terms[command_name]
    width = cmd.cfg.path_corridor_width if corridor_width is None else corridor_width
    return (cmd.path_cross_track_error - width).clamp_min(0.0)


def waypoint_path_direction_alignment(
    env: ManagerBasedRLEnv,
    command_name: str = "robot_goal",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    speed_threshold: float = 0.1,
    require_progress: bool = True,
) -> torch.Tensor:
    """Reward moving in the waypoint path tangent direction."""
    cmd: RobotNavigationGoalCommand = env.command_manager._terms[command_name]
    v_xy = env.scene[asset_cfg.name].data.root_lin_vel_w[:, :2]
    speed = torch.norm(v_xy, dim=1)
    v_dir = v_xy / speed.unsqueeze(1).clamp_min(1e-6)
    align = (v_dir * cmd.path_tangent_world).sum(dim=1)
    gate = speed > speed_threshold
    if require_progress:
        gate = gate & ((cmd.path_progress - cmd.previous_path_progress) > 0.0)
    return torch.where(gate, align, torch.zeros_like(align))


def drop_penalty(
    env: ManagerBasedRLEnv,
    speed_threshold: float = 1.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    command_name: str = "robot_goal",
) -> torch.Tensor:
    """One-shot penalty for dropping off a ledge (use with a large negative weight).

    Returns 1.0 on any step where the base's downward (world-frame -z) speed exceeds
    ``speed_threshold`` (m/s) *and the robot is not on stairs*, else 0. A free-fall off a
    platform spikes well above the threshold; a stair step-down can spike just as high, so it
    is exempted by cell type (``on_stairs``) rather than relying on the speed alone -- otherwise
    descending stairs is penalised like a drop and the policy refuses stairs.

    Uses vertical speed, NOT a geodesic-distance spike: the geodesic field is 2D (xy only)
    and bilinearly interpolated, but a drop moves the robot mostly in z with little per-step
    xy change, so the geodesic distance never spikes hard enough to detect the fall. This is
    the same signal as :func:`~isaaclab_nav_task.navigation.mdp.terminations.drop_termination`.
    """
    cmd: RobotNavigationGoalCommand = env.command_manager._terms[command_name]
    vz = env.scene[asset_cfg.name].data.root_lin_vel_w[:, 2]  # world-frame vertical velocity
    return ((-vz > speed_threshold) & ~cmd.on_stairs).float()


def stair_traversal(env: ManagerBasedRLEnv, command_name: str = "robot_goal") -> torch.Tensor:
    """One-shot reward for *completing* a stair traversal (use with a positive weight).

    Returns 1.0 on the single step the robot finishes using a staircase -- it entered a stairs
    region, dwelt there, changed height, and left again -- else 0. This rewards the behaviour of
    actually committing to the stairs, the three conditions being:

      1. it dwelt on the stairs for at least ``stairs_min_dwell_time`` s (停留一定时间);
      2. its base height changed by at least ``stairs_min_z_change`` m (z 发生变化);
      3. a single clean enter -> exit, by default only the first per episode (进出各一次).

    The full state machine and gating live in the goal command's ``_update_stair_traversal``;
    the thresholds are configured on ``RobotNavigationGoalCommandCfg`` (``stairs_min_dwell_time``
    / ``stairs_min_z_change`` / ``stairs_reward_once_per_episode``). This term just reads the
    resulting one-shot signal, refreshed before the reward manager runs.

    Complements ``geodesic_progress`` (dense path-distance reward already pulling the robot
    up/down stairs toward the goal) and ``drop_penalty`` (which punishes the ledge-jump
    shortcut) with an explicit bonus for genuinely traversing the staircase.
    """
    cmd: RobotNavigationGoalCommand = env.command_manager._terms[command_name]
    return cmd.stair_traversal_reward


def stair_climb_progress(
    env: ManagerBasedRLEnv,
    command_name: str = "robot_goal",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    max_step_gain: float = 0.5,
) -> torch.Tensor:
    """EXPERIMENT(stairs-EV): dense per-step *upward* height gain while on stairs.

    Replaces the one-shot ``stair_traversal`` bonus (paid only after a full enter->dwell->
    Delta z->exit) with a dense, per-planning-step signal: ``max(0, z_t - z_{t-1})`` metres of
    base height climbed, gated on ``on_stairs``. Telescopes to the total height climbed, so a
    full 1 m staircase yields ~+1.0 * weight spread across the climb -- a usable gradient on
    every step of the ascent, unlike the sparse one-shot. Only the upward part is rewarded
    (descent is already pulled by ``geodesic_progress``), so it cannot be farmed by hopping.

    The per-step delta is clamped to ``max_step_gain`` to swallow the teleport spike at
    episode reset (also harmless because the robot never spawns on stairs, so ``on_stairs`` is
    False on the reset step).

    RATCHET (anti-oscillation): only height *above the episode's running maximum* is paid, so a
    step counts only when it reaches genuinely-new altitude. Without this, "only-up is rewarded"
    could still be farmed by oscillating up<->down on the same staircase (each up leg pays, the
    down leg is not penalised here and only nets ~0 via ``geodesic_progress``), which rewards a
    longer path on stairs. With the ratchet the per-episode sum telescopes to
    ``final_max_z - spawn_z`` -- the net height genuinely climbed -- regardless of how much the
    robot bounces. ``_stair_climb_max_z`` is reset to the current height on the first post-reset
    step (``episode_length_buf <= 1``) so each episode's climb is measured from its own spawn.
    """
    cmd: RobotNavigationGoalCommand = env.command_manager._terms[command_name]
    z = env.scene[asset_cfg.name].data.root_pos_w[:, 2]
    prev_z = getattr(env, "_stair_climb_prev_z", None)
    max_z = getattr(env, "_stair_climb_max_z", None)
    if prev_z is None or prev_z.shape != z.shape:
        prev_z = z.clone()
        max_z = z.clone()
    # Reset both trackers for envs that just reset (teleported to a fresh spawn).
    just_reset = env.episode_length_buf <= 1
    prev_z = torch.where(just_reset, z, prev_z)
    max_z = torch.where(just_reset, z, max_z)
    # Climb this step, and how much of it lands above every height seen so far this episode.
    dz = (z - prev_z).clamp(min=0.0, max=max_step_gain)
    new_height = (z - max_z).clamp(min=0.0)
    gained = torch.minimum(dz, new_height)  # reward only genuinely-new altitude, bounded by this step
    env._stair_climb_prev_z = z.detach().clone()
    env._stair_climb_max_z = torch.maximum(max_z, z).detach().clone()
    return torch.where(cmd.on_stairs, gained, torch.zeros_like(gained))


def is_terminated_off_stairs(
    env: ManagerBasedRLEnv, command_name: str = "robot_goal"
) -> torch.Tensor:
    """EXPERIMENT(stairs-EV): ``is_terminated`` penalty, exempted while on stairs.

    Same as the stock ``is_terminated`` reward (non-timeout terminations, used with a large
    negative weight) but zeroed for envs that were ``on_stairs`` on the terminating step. This
    removes the catastrophic -100 hammer from a *failed climb* (trunk contact / pitch on the
    stairs), so attempting a staircase is no longer dominated by the fall-risk x (-100) term.
    A fall on stairs still ends the episode (losing the reach-goal bonus + future progress) --
    we only drop the explicit termination penalty, to test whether the EV barrier is what
    makes the policy refuse frontal stairs.
    """
    cmd: RobotNavigationGoalCommand = env.command_manager._terms[command_name]
    terminated = env.termination_manager.terminated.float()
    return terminated * (~cmd.on_stairs).float()


def time_penalty(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Constant per-step cost (use with a negative weight).

    Penalises elapsed time. Reaching the goal ends the episode early (the at-goal
    termination), so the accumulated cost is minimised by reaching *sooner* -- i.e. by
    moving faster. This is the direct "minimise time-to-goal" speed incentive that the
    telescoping ``progress_to_goal`` (whose episode total is speed-independent) cannot
    provide on its own. Keep |weight x max_episode_length| below the fall penalty so
    enduring a hard episode never becomes worse than terminating by falling.
    """
    return torch.ones(env.num_envs, device=env.device)


def backward_movement_penalty(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Small penalty for backward movement as a regularization term.

    Args:
        env: The learning environment.
        asset_cfg: The name of the robot asset.

    Returns:
        Penalty [0, +1] based on backward velocity (to be used with negative weight).
    """
    asset: Articulation = env.scene[asset_cfg.name]
    # compute the penalty
    forward_velocity = asset.data.root_lin_vel_b[:, 0]
    # Only penalize negative forward velocity (backward movement)
    backward_velocity = torch.clamp(-forward_velocity, min=0.0, max=1.0)
    return backward_velocity
