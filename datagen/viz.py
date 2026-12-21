"""Matplotlib visualisation of the geodesic oracle (offline, no Isaac Sim).

Renders, for one sub-terrain + goal:
  * left  -- the semantic cell map (discrete colours) with the oracle's rollout path,
             start (o) and goal (*) markers;
  * right -- the geodesic distance field (masked heatmap) with the same path and the SE2
             velocity command drawn as world-frame arrows.

Use it while developing the oracle to eyeball that the field routes around obstacles / up
stairs and that the commands follow the descent direction, before ever touching the sim.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import BoundaryNorm, ListedColormap  # noqa: E402

# Colour per cell-type id (indices match TERRAIN_DATA.CELL_ENUMERATION).
_CELL_COLORS = {
    0: "#d9d9d9",   # ground
    1: "#a1d99b",   # low_platform
    2: "#31a354",   # high_platform
    3: "#252525",   # wall
    4: "#6baed6",   # pit
    5: "#fdae6b",   # stairs_right
    6: "#fdae6b",   # stairs_left
    7: "#e6550d",   # stairs_up
    8: "#e6550d",   # stairs_down
    9: "#9e9ac8",   # pillars
    10: "#de2d26",  # furniture
}
_CELL_LABELS = {
    0: "ground", 1: "low_plat", 2: "high_plat", 3: "wall", 4: "pit",
    5: "stairs_r", 6: "stairs_l", 7: "stairs_up", 8: "stairs_dn", 9: "pillars", 10: "furniture",
}


def _extent(meta):
    lo = meta.x0
    hi = meta.x0 + meta.inner_size
    return [lo, hi, lo, hi]


def render_oracle(cache, row, col, oracle, traj, status, out_path, start_xy=None,
                  res: float = 0.2, title: str | None = None, arrow_every: int = 12):
    """Render a two-panel figure of the oracle on ``(row, col)`` to ``out_path`` (PNG)."""
    meta = cache.meta
    extent = _extent(meta)

    sem = cache.rasterize(row, col, res, channels=("semantic",))["semantic"]
    ids = sorted(_CELL_COLORS)
    cmap = ListedColormap([_CELL_COLORS[i] for i in ids])
    norm = BoundaryNorm([i - 0.5 for i in ids] + [ids[-1] + 0.5], cmap.N)

    field = oracle.field.copy()
    field_masked = np.ma.masked_greater_equal(field, 1.0e8)

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(13, 6.2))

    # ---- left: semantic + path ----
    ax0.imshow(sem, origin="upper", extent=extent, cmap=cmap, norm=norm, interpolation="nearest")
    _draw_path(ax0, traj, start_xy, oracle.goal_xy)
    ax0.set_title("semantic + oracle path")
    ax0.set_xlabel("x (m)"); ax0.set_ylabel("y (m)")
    present = sorted(set(np.unique(sem).tolist()))
    handles = [plt.Line2D([0], [0], marker="s", linestyle="", markersize=9,
                          markerfacecolor=_CELL_COLORS[i], markeredgecolor="none",
                          label=_CELL_LABELS[i]) for i in present]
    ax0.legend(handles=handles, loc="upper left", fontsize=7, framealpha=0.9, ncol=2)

    # ---- right: geodesic field + path + command arrows ----
    im = ax1.imshow(field_masked, origin="upper", extent=extent, cmap="viridis", interpolation="nearest")
    fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04, label="geodesic distance to goal (m)")
    _draw_path(ax1, traj, start_xy, oracle.goal_xy)
    _draw_commands(ax1, traj, oracle, arrow_every)
    ax1.set_title("geodesic field + SE2 command")
    ax1.set_xlabel("x (m)"); ax1.set_ylabel("y (m)")

    sup = title or f"oracle rollout  [{status}]  sub-terrain ({row},{col})"
    fig.suptitle(sup, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    return out_path


def render_waypoints(cache, row, col, field, start_xy, goal_xy, plan, out_path, title=None, res: float = 0.2):
    """Two-panel render of a waypoint plan: semantic + raw cell-path vs smoothed waypoints,
    and the geodesic field with the smoothed waypoints overlaid."""
    meta = cache.meta
    extent = _extent(meta)
    sem = cache.rasterize(row, col, res, channels=("semantic",))["semantic"]
    ids = sorted(_CELL_COLORS)
    cmap = ListedColormap([_CELL_COLORS[i] for i in ids])
    norm = BoundaryNorm([i - 0.5 for i in ids] + [ids[-1] + 0.5], cmap.N)
    field_masked = np.ma.masked_greater_equal(field, 1.0e8)
    raw, wp = plan["raw"], plan["waypoints"]

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(13, 6.2))
    ax0.imshow(sem, origin="upper", extent=extent, cmap=cmap, norm=norm, interpolation="nearest")
    ax0.plot(raw[:, 0], raw[:, 1], "--", color="#888888", lw=1.3, label="raw geodesic path")
    ax0.plot(wp[:, 0], wp[:, 1], "-", color="#111111", lw=2.0, label="smoothed waypoints")
    ax0.plot(wp[:, 0], wp[:, 1], "o", color="#1f77b4", ms=4)
    _draw_path(ax0, None, start_xy, goal_xy)
    ax0.legend(loc="upper left", fontsize=8, framealpha=0.9)
    ax0.set_title("semantic + waypoints"); ax0.set_xlabel("x (m)"); ax0.set_ylabel("y (m)")

    im = ax1.imshow(field_masked, origin="upper", extent=extent, cmap="viridis", interpolation="nearest")
    fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04, label="geodesic distance (m)")
    ax1.plot(wp[:, 0], wp[:, 1], "-o", color="#d62728", lw=2.0, ms=3)
    _draw_path(ax1, None, start_xy, goal_xy)
    ax1.set_title("geodesic field + waypoints"); ax1.set_xlabel("x (m)"); ax1.set_ylabel("y (m)")

    fig.suptitle(title or f"waypoint plan  sub-terrain ({row},{col})  N={len(wp)}", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    return out_path


def _draw_path(ax, traj, start_xy, goal_xy):
    if traj is not None and len(traj):
        ax.plot(traj[:, 0], traj[:, 1], "-", color="#111111", lw=1.8, alpha=0.9)
    if start_xy is not None:
        ax.plot([start_xy[0]], [start_xy[1]], "o", color="white", markeredgecolor="black", markersize=9, label="start")
    ax.plot([goal_xy[0]], [goal_xy[1]], "*", color="gold", markeredgecolor="black", markersize=16, label="goal")


def _draw_commands(ax, traj, oracle, every: int):
    """Draw world-frame velocity arrows (R(yaw)@[vx,vy]) sampled along the path."""
    if traj is None or len(traj) == 0:
        return
    xs, ys, us, vs = [], [], [], []
    for k in range(0, len(traj), max(1, every)):
        x, y, yaw = traj[k]
        cmd = oracle.command(float(x), float(y), float(yaw))
        c, s = np.cos(yaw), np.sin(yaw)
        us.append(cmd.vx * c - cmd.vy * s)
        vs.append(cmd.vx * s + cmd.vy * c)
        xs.append(x); ys.append(y)
    ax.quiver(xs, ys, us, vs, color="#d62728", angles="xy", scale_units="xy",
              scale=1.4, width=0.006, alpha=0.9)
