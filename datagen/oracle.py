"""Geodesic-gradient oracle controller: privileged state -> SE2 velocity command.

This is the免-training "expert" that generates command labels for the data pipeline. It
plans nothing extra beyond the geodesic distance field (Dijkstra over the traversability
flow graph, :class:`~datagen.geodesic.GeodesicField`) -- the negative spatial gradient of
that field is the locally-optimal direction that already routes around obstacles and up
staircases. A carrot/heading tracker turns that direction into ``[vx, vy, omega]``:

* ``omega`` turns the robot to face the geodesic descent direction;
* ``vx`` drives forward, gated by ``max(cos theta, 0)`` so a large heading error becomes a
  turn-in-place rather than walking sideways into a wall;
* ``vy`` adds a modest holonomic strafe to correct lateral error (the G1 SE2 action is
  ``[vx, vy, omega]`` -- lateral velocity is available and worth using for smoothness);
* on stairs the strafe is disabled and forward is gated on heading alignment with the
  stair axis (the frozen locomotion walks stairs best facing its direction of travel).

Velocities are **physical** (m/s, rad/s). Converting to the env's raw action space (invert
the action term's scale/offset) happens when this is wired into a sim rollout; the offline
controller and its idealised kinematic rollout stay in physical units.

The ``rollout`` here integrates an *idealised holonomic point* to validate the guidance
direction only. Whether the real frozen locomotion can execute it is decided later by the
execution-in-sim + success filter (validation stage), not here.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geodesic import GeodesicField
from .terrain_cache import TerrainCache


def wrap_angle(a):
    """Wrap angle(s) to (-pi, pi]."""
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


@dataclass
class ControllerParams:
    v_max: float = 1.0            # max forward speed (m/s)
    vy_max: float = 0.25          # max lateral (strafe) speed (m/s); matches action envelope
    omega_max: float = 1.5        # max yaw rate (rad/s)
    k_yaw: float = 2.0            # heading P-gain (rad/s per rad)
    lateral_gain: float = 0.4     # fraction of v_max used for holonomic cross-track strafe
    grad_eps: float = 0.5         # geodesic-gradient finite-diff step (m); ~quarter cell
    homing_radius: float = 2.5    # within this of the goal POINT, home on it directly (bypass the
                                  # coarse cell-centre geodesic field, which can sit ~1.4 m off)
    slowdown_dist: float = 1.0    # start easing off speed within this of the goal (m)
    stop_radius: float = 0.3      # stop & let the goal dwell accrue (< env at_goal_threshold 0.5)
    stair_align_deg: float = 25.0 # on stairs, forward only once |heading error| below this


@dataclass
class OracleCommand:
    vx: float
    vy: float
    omega: float
    theta: float          # heading error to the geodesic descent direction (rad)
    dist: float           # geodesic distance to goal at the current position (m)
    on_stairs: bool
    reached: bool
    stuck: bool           # gradient vanished away from the goal (disconnected / flat trap)

    def as_vec(self) -> np.ndarray:
        return np.array([self.vx, self.vy, self.omega], dtype=np.float64)


class GeodesicOracle:
    """Bundles a sub-terrain + goal geodesic field and emits SE2 commands along its gradient."""

    def __init__(self, cache: TerrainCache, row: int, col: int, goal_xy, params: ControllerParams | None = None):
        self.cache = cache
        self.row, self.col = row, col
        self.meta = cache.meta
        self.params = params or ControllerParams()
        self.geo = GeodesicField(cache.cell_map_of(row, col), cache.meta)

        gi, gj = cache.local_xy_to_cell(np.asarray(goal_xy[0]), np.asarray(goal_xy[1]))
        self.goal_ij = (int(round(float(gi))), int(round(float(gj))))
        self.field = self.geo.compute(self.goal_ij)
        self.goal_xy = np.asarray(goal_xy, dtype=np.float64)
        self._stair_ids = set(self.meta.stairs_axis_x_ids.tolist()) | set(self.meta.stairs_axis_y_ids.tolist())

    # ---- geodesic queries ----------------------------------------------------
    def dist_at(self, x, y):
        i, j = self.cache.local_xy_to_cell(np.asarray(x), np.asarray(y))
        return self.geo.sample_distance(self.field, i, j)

    def descent_dir(self, x, y):
        """Unit steepest-descent direction of the geodesic field at local (x, y), or None if flat."""
        e = self.params.grad_eps
        gx = float(self.dist_at(x + e, y)) - float(self.dist_at(x - e, y))
        gy = float(self.dist_at(x, y + e)) - float(self.dist_at(x, y - e))
        g = np.array([gx, gy])
        n = np.linalg.norm(g)
        if n < 1e-6:
            return None
        return -g / n

    def is_on_stairs(self, x, y) -> bool:
        sem = int(self.cache.sample(self.row, self.col, np.asarray(x), np.asarray(y), channel="semantic"))
        return sem in self._stair_ids

    # ---- command -------------------------------------------------------------
    def command(self, x: float, y: float, yaw: float) -> OracleCommand:
        p = self.params
        dist = float(self.dist_at(x, y))
        on_stairs = self.is_on_stairs(x, y)
        d_goal = float(np.hypot(self.goal_xy[0] - x, self.goal_xy[1] - y))

        # Within stop_radius of the actual goal point: stop and let the sticky dwell counter
        # accrue to a success. Must be < the env's at_goal_threshold (0.5 m).
        if d_goal < p.stop_radius:
            return OracleCommand(0.0, 0.0, 0.0, 0.0, dist, on_stairs, reached=True, stuck=False)

        # Near the goal: home on the true goal POINT directly. The geodesic field only routes to
        # the rounded goal *cell centre* (up to ~1.4 m off), which orbits and never enters the
        # 0.5 m success radius; Euclidean homing closes that last gap and settles the robot.
        speed = p.v_max
        if d_goal < p.homing_radius:
            direction = np.array([self.goal_xy[0] - x, self.goal_xy[1] - y]) / max(d_goal, 1e-6)
            speed = p.v_max * float(np.clip(d_goal / p.slowdown_dist, 0.25, 1.0))
        else:
            direction = self.descent_dir(x, y)
            if direction is None:  # gradient vanished away from the goal -> trapped / disconnected
                return OracleCommand(0.0, 0.0, 0.0, 0.0, dist, on_stairs, reached=False, stuck=True)

        theta = float(wrap_angle(np.arctan2(direction[1], direction[0]) - yaw))
        omega = float(np.clip(p.k_yaw * theta, -p.omega_max, p.omega_max))
        forward_gate = max(np.cos(theta), 0.0)  # -> turn in place when facing away

        if on_stairs:
            align = abs(theta)  # heading error magnitude in [0, pi]
            a0 = np.deg2rad(p.stair_align_deg)   # full speed when aligned within this
            a1 = np.pi / 2                        # zero forward by perpendicular
            gate = float(np.clip(1.0 - (align - a0) / (a1 - a0), 0.0, 1.0))
            vx = speed * forward_gate * gate      # conservative on stairs: turn to axis first
            vy = 0.0                              # no strafing on stairs
        else:
            vx = speed * forward_gate
            vy = float(np.clip(speed * p.lateral_gain * np.sin(theta), -p.vy_max, p.vy_max))

        return OracleCommand(float(vx), float(vy), omega, theta, dist, on_stairs, reached=False, stuck=False)

    # ---- idealised kinematic rollout (guidance validation / viz only) --------
    def rollout(self, start_xy, start_yaw: float, dt: float = 0.1, max_steps: int = 600,
                stall_steps: int = 40):
        """Integrate an idealised holonomic point under the oracle command.

        Returns ``(traj (N,3) [x,y,yaw], commands (N,3) [vx,vy,omega], status)`` where status
        is ``'reached' | 'stuck' | 'timeout'``. A progress watchdog on the geodesic distance
        aborts as ``'stuck'`` -- the same signal the sim validation stage will use.
        """
        pos = np.asarray(start_xy, dtype=np.float64).copy()
        yaw = float(start_yaw)
        traj, cmds = [], []
        best = np.inf
        stall = 0
        status = "timeout"
        for _ in range(max_steps):
            cmd = self.command(pos[0], pos[1], yaw)
            traj.append((pos[0], pos[1], yaw))
            cmds.append((cmd.vx, cmd.vy, cmd.omega))
            if cmd.reached:
                status = "reached"
                break
            if cmd.stuck:
                status = "stuck"
                break
            c, s = np.cos(yaw), np.sin(yaw)
            pos[0] += (cmd.vx * c - cmd.vy * s) * dt
            pos[1] += (cmd.vx * s + cmd.vy * c) * dt
            yaw = float(wrap_angle(yaw + cmd.omega * dt))
            if cmd.dist < best - 1e-3:
                best = cmd.dist
                stall = 0
            else:
                stall += 1
                if stall > stall_steps:
                    status = "stuck"
                    break
        return np.asarray(traj), np.asarray(cmds), status
