# Copyright (c) 2022-2025, Fan Yang and Per Frivik, ETH Zurich.
# All rights reserved.
#
# SPDX-License-Identifier: MIT

"""Curriculum functions for navigation tasks.

The functions can be passed to the :class:`isaaclab.managers.CurriculumTermCfg` object to enable
the curriculum introduced by the function.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def _mastery_gate(tracker, reached_full, env_ids, progress, min_progress, promote_success_rate):
    """Shared promotion gate for the adaptive curricula (one ``tracker`` per axis).

    Records the just-finished episode's reach outcome into ``tracker``, then decides per
    env whether the difficulty should step up or down:

    - up   if a full window of episodes since the last promotion has been mastered
      (rolling success >= ``promote_success_rate``). The window is then cleared so the
      next step must be re-earned (~``buffer_size`` episodes per +1).
    - down if the episode did not reach and closed < ``min_progress`` of the initial dist.

    Args:
        tracker: The axis' own ``SuccessRateTracker`` (decoupled from other axes/metrics).
        reached_full: Bool tensor over *all* envs (``time_at_goal > 0``).
        env_ids: Environments being reset this step.
        progress: Fraction of initial distance closed, aligned with ``env_ids``.
        min_progress: Demotion threshold.
        promote_success_rate: Rolling success needed over a full window to promote.

    Returns:
        ``(move_up, move_down)`` bool masks aligned with ``env_ids``.
    """
    tracker.record_result(reached_full.float(), env_ids)
    success_rate = tracker.get_success_rate()[env_ids]
    window_full = tracker.write_index[env_ids] >= tracker.buffer_size
    reached = reached_full[env_ids]

    move_up = window_full & (success_rate >= promote_success_rate)
    move_down = (~reached) & (progress < min_progress)

    if isinstance(env_ids, torch.Tensor):
        promoted = env_ids[move_up]
        if promoted.numel() > 0:
            tracker.clear(promoted)
    return move_up, move_down


def terrain_levels_goal(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    command_name: str = "robot_goal",
    min_progress: float = 0.5,
    promote_success_rate: float = 0.8,
    warmup_steps: int = 0,
) -> torch.Tensor:
    """Adaptive terrain-level curriculum for goal-reaching navigation.

    Promotes/demotes each resetting environment one terrain row based on how the episode
    that just ended went. Runs first in ``_reset_idx`` (before the command manager
    resets), so the goal-command buffers still hold the finished episode's values and the
    updated level takes effect on the same reset.

    Promotion is gated on mastery (see :func:`_mastery_gate`) using this axis' own
    ``terrain_success`` window, so it is paced to the policy and decoupled from the
    goal-distance curriculum. Demotion is per-episode (``progress < min_progress``).

    Args:
        env: The learning environment.
        env_ids: Environments being reset this step.
        command_name: Name of the goal command term in ``CommandsCfg``.
        min_progress: Progress threshold below which a non-reaching env is demoted.
        promote_success_rate: Rolling success needed over a full window to promote.
        warmup_steps: Skip level changes until this many global steps have elapsed.

    Returns:
        Mean terrain level across all environments (logged by the curriculum manager).
    """
    terrain = env.scene.terrain

    # No-op for flat / single-row setups (e.g. PLAY/DEV) where there is nothing to climb.
    if terrain.terrain_origins is None or terrain.max_terrain_level <= 1:
        return torch.tensor(0.0, device=env.device)

    if env.common_step_counter < warmup_steps:
        return torch.mean(terrain.terrain_levels.float())

    command = env.command_manager._terms[command_name]
    reached_full = command.time_at_goal > 0.0
    initial = command.initial_distance_to_goal[env_ids].clamp_min(1e-6)
    progress = (initial - command.closest_distance_to_goal[env_ids]) / initial

    move_up, move_down = _mastery_gate(
        command.terrain_success, reached_full, env_ids, progress, min_progress, promote_success_rate
    )

    levels = terrain.terrain_levels
    levels[env_ids] += move_up.long() - move_down.long()
    levels[env_ids] = torch.where(
        levels[env_ids] >= terrain.max_terrain_level,
        torch.randint_like(levels[env_ids], terrain.max_terrain_level),
        levels[env_ids].clip(min=0),
    )

    return torch.mean(terrain.terrain_levels.float())


def goal_distance_levels(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    command_name: str = "robot_goal",
    min_progress: float = 0.5,
    promote_success_rate: float = 0.8,
    warmup_steps: int = 0,
) -> torch.Tensor:
    """Adaptive goal-distance curriculum: grow the per-env goal-sampling radius.

    Mirrors :func:`terrain_levels_goal`, but moves the goal command's ``goal_radius``
    instead of the terrain row. The radius is GEODESIC (path-length): goals are sampled
    from cells whose traversable-path distance from the spawn is within it, so on
    bottleneck/island terrains this curriculum grows the real crossing distance (e.g. how
    far past the single staircase the goal sits), not just straight-line distance. Runs in
    ``_reset_idx`` before the command manager resamples, so the finished episode's buffers
    are still valid and the updated radius takes effect on the same reset.

    Promotion is gated on a rolling success rate so the radius only grows once the policy
    has *mastered* the current distance, which paces the curriculum to the policy's
    learning (and to its self-selected speed) instead of racing ahead of it:

    - move up   if the env's rolling ``success_rate >= promote_success_rate`` over a full
      window of episodes at the current radius. The success window is then cleared so the
      env must re-earn the next step at the new (harder) radius (~``buffer_size`` episodes
      per +1 step).
    - move down if the finished episode did not reach and closed < ``min_progress`` of the
      initial distance.
    - stay otherwise.

    Radius is clamped to ``[initial_goal_radius, max_goal_radius]``.

    Returns:
        Mean goal radius across all environments (logged by the curriculum manager).
    """
    command = env.command_manager._terms[command_name]

    if env.common_step_counter < warmup_steps:
        return torch.mean(command.goal_radius)

    reached_full = command.time_at_goal > 0.0
    initial = command.initial_distance_to_goal[env_ids].clamp_min(1e-6)
    progress = (initial - command.closest_distance_to_goal[env_ids]) / initial

    move_up, move_down = _mastery_gate(
        command.distance_success, reached_full, env_ids, progress, min_progress, promote_success_rate
    )

    step = command.cfg.goal_radius_step
    r = command.goal_radius
    r[env_ids] = (r[env_ids] + step * (move_up.float() - move_down.float())).clamp(
        min=command.cfg.initial_goal_radius, max=command.cfg.max_goal_radius
    )
    return torch.mean(command.goal_radius)


def disable_backward_penalty_after_steps(
    env: ManagerBasedRLEnv, 
    env_ids: Sequence[int], 
    term_name: str = "backward_movement_penalty", 
    num_steps: int = 1000
) -> torch.Tensor:
    """Curriculum that disables the backward movement penalty after a certain number of steps.
    
    This helps with early training by preventing backward movement, but removes the constraint
    later to allow more natural movement patterns.

    Args:
        env: The learning environment.
        env_ids: Not used since all environments are affected.
        term_name: The name of the backward movement penalty term.
        num_steps: The number of steps after which the penalty should be disabled.
        
    Returns:
        Current step counter as float for logging purposes.
    """
    if env.common_step_counter > num_steps:
        # Check if the term exists and has a non-zero weight
        if hasattr(env.reward_manager, 'get_term_cfg'):
            try:
                term_cfg = env.reward_manager.get_term_cfg(term_name)
                if term_cfg.weight != 0.0:
                    # Disable the penalty by setting weight to 0
                    term_cfg.weight = 0.0
                    env.reward_manager.set_term_cfg(term_name, term_cfg)
                    print(f"Disabled backward movement penalty at step {env.common_step_counter}")
            except KeyError:
                # Term doesn't exist, which is fine
                pass
    
    return torch.tensor(float(env.common_step_counter))
