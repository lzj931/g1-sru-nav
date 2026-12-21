# Copyright (c) 2022-2025, Fan Yang and Per Frivik, ETH Zurich.
# All rights reserved.
#
# SPDX-License-Identifier: MIT


from __future__ import annotations

import math
from dataclasses import MISSING
from typing import TYPE_CHECKING, Literal

from isaaclab.managers import CommandTermCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg
from .goal_commands import RobotNavigationGoalCommand


"""
Base command generator.
"""

@configclass
class RobotNavigationGoalCommandCfg(CommandTermCfg):
    """Configuration for the robot goal command generator."""

    class_type: type = RobotNavigationGoalCommand

    asset_name: str = MISSING
    """Name of the asset in the environment for which the commands are generated."""

    robot_to_goal_line_vis: bool = True
    """If true, visualize the line from the robot to the goal."""

    at_goal_threshold: float = 0.5
    """Body-frame XY distance (m) below which the robot counts as being at the goal.

    Single source of truth for the goal radius used by the dwell counters
    (``time_at_goal`` / ``steps_at_goal``); reward and termination terms read those
    counters rather than re-deriving the threshold."""

    initial_goal_radius: float = 4.0
    """Initial max GEODESIC (path-length) distance (m) at which goals are sampled from the
    spawn cell.

    Goals are drawn from walkable cells whose distance *along the traversable path* from the
    spawn is within this radius (NOT straight-line distance). This is what makes the distance
    curriculum meaningful for bottleneck/island terrains: a goal one cliff away is Euclidean-
    near but geodesically far (it must detour to the single staircase), so a geodesic radius
    directly bounds the real task difficulty. Starts small (~one short crossing) so the early
    task stays within one episode's reach, and grows per-env via ``goal_distance_levels``."""

    goal_radius_step: float = 1.0
    """Metres the per-env goal (geodesic) radius moves up/down on each curriculum update."""

    max_goal_radius: float = 40.0
    """Upper bound for the per-env goal geodesic radius (~ the walkable sub-terrain extent)."""

    # --- Waypoint path oracle -------------------------------------------------------------
    path_waypoint_spacing: float = 1.0
    """Target real-world spacing (m) between backbone waypoints in the published path.

    Waypoints are sampled every ``path_waypoint_spacing`` metres along the (shortcut +
    smoothed) route, NOT as a fixed count spread evenly across however long the route happens
    to be -- the latter makes backbone density (hence the resolution ``_update_path_tracking``
    tracks cross-track-error/tangent at) inversely proportional to path length, silently
    coarsening tracking on long routes. Keep ``path_waypoint_count * path_waypoint_spacing``
    comfortably above ``max_goal_radius`` (with margin -- shortcut/smoothed paths can run a bit
    longer than the raw geodesic distance) or long routes get truncated before the goal."""

    path_waypoint_count: int = 48
    """Fixed buffer size (slots) for the per-episode waypoint path tensor.

    This is a capacity bound, not a target count: :meth:`RobotNavigationGoalCommand._resample_path_xy`
    fills it front-to-back at ``path_waypoint_spacing`` and repeats the goal point in any
    unused tail slots for routes shorter than the full buffer. The planner is goal-rooted
    geodesic Dijkstra plus graph-constrained descent; it publishes path geometry only, no
    velocity commands."""

    path_trace_max_len: int = 400
    """Maximum number of coarse cells followed while tracing a geodesic path."""

    path_smoothing_iterations: int = 2
    """Number of collision-checked corner-cutting passes applied to open same-elevation path segments."""

    path_smoothing_corner_cut: float = 0.25
    """Chaikin corner-cut fraction used by waypoint smoothing.

    Values in (0, 0.5) round corners more gently as they approach 0.5. Smoothing is accepted
    only when every generated segment passes the same clearance checks as shortcutting."""

    path_obs_waypoint_count: int = 5
    """Number of future waypoint/carrot points exposed in the teacher observation."""

    path_obs_spacing: float = 1.0
    """Arc-length spacing (m) between future waypoint observation points."""

    path_obs_distance_scale: float = 10.0
    """Scale used to normalize body-frame waypoint coordinates in the teacher observation."""

    path_corridor_width: float = 1.0
    """Distance (m) from the waypoint polyline treated as still following the path."""

    path_seg_search_window: int = 5
    """Half-width (in segments) of the neighbourhood searched around the previous step's
    nearest segment when projecting the robot onto the waypoint path.

    Without this, the nearest-segment search re-scans the *entire* polyline every step, which
    is unstable wherever the smoothed/shortcut path curves back near itself (U-shaped detours
    around obstacles, tight turns near stairs/pillars): the true nearest segment can flip to a
    distant, non-adjacent part of the path between two consecutive (spatially close) robot
    positions, even though the robot moved smoothly. That flip discontinuously jumps
    ``path_progress`` / ``path_tangent_world`` -- which feed both the waypoint observation and
    the ``waypoint_path_progress`` / ``waypoint_path_direction_alignment`` rewards directly --
    injecting a noisy, non-Markovian signal into training. Restricting the search to a small
    window around the previous match gives temporal continuity; see ``path_seg_relock_dist``
    for the escape hatch when the robot is genuinely off the windowed neighbourhood."""

    path_seg_relock_dist: float = 2.0
    """Cross-track distance (m) beyond which the windowed segment search (see
    ``path_seg_search_window``) is abandoned in favour of a full re-search across the whole
    path.

    Kept larger than ``path_corridor_width`` so ordinary in-corridor tracking never triggers a
    full re-search -- only a genuine "lost" event (having drifted far off the published path)
    does."""

    path_obstacle_clearance: float = 0.6
    """Minimum centre-line clearance (m) from full-cell obstacles when shortcutting paths.

    Applies to wall/furniture cells, whose cell semantics represent an occupied region."""

    path_pillar_clearance: float = 0.25
    """Minimum centre-line clearance (m) from actual sampled pillar box footprints.

    Pillar cells are not blanket obstacles: their real geometry decides whether a segment has
    enough room. This blocks narrow squeezes while still allowing genuinely open gaps through
    pillar fields."""

    path_stair_side_clearance: float = 0.45
    """Minimum centre-line clearance (m) from stair side rail/edge geometry during shortcutting."""

    path_elevation_edge_clearance: float = 0.6
    """Minimum centre-line clearance (m) from high/low elevation discontinuities.

    Low-ground shortcuts must stay clear of high-platform vertical faces/corners; high-platform
    shortcuts likewise stay away from cliff edges. Stair cells remain the only legal transition
    between the two elevation groups."""

    # --- Stair-use reward gating (mdp.rewards.stair_traversal) -----------------------------
    stairs_min_dwell_time: float = 1.0
    """Minimum continuous time (s) the robot must dwell in a stairs region for a traversal to
    count toward the stair-use reward. Rules out clipping the corner of a stair cell (条件1:
    停留一定时间)."""

    stairs_min_z_change: float = 0.2
    """Minimum base-height change (m) over an on-stairs episode for it to count as a real
    traversal -- proves it actually went up/down rather than skirting the edge. Default catches
    both the 0.3 m low-platform and the 1.0 m high-platform steps (条件2: z 发生变化)."""

    stairs_reward_once_per_episode: bool = True
    """If true, only the FIRST valid stair traversal in an episode earns the reward (条件3:
    进出各一次 -- one clean enter+exit), so pacing up and down a staircase cannot farm the
    bonus. Set false to reward every completed traversal."""
