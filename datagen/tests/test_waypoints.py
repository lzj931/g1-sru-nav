"""Offline tests + demo renders for the waypoint planner (no Isaac Sim).

Run:        python datagen/tests/test_waypoints.py
With demos: python datagen/tests/test_waypoints.py --demo /path/to/out_dir
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.path.insert(0, os.path.dirname(__file__))

from datagen.geodesic import GeodesicField  # noqa: E402
from datagen.waypoints import _has_geodesic_edge, _polyline_clear, plan_waypoints  # noqa: E402
from test_oracle import E, _cache, _cell_xy, _open_field, _stair_island, _wall_barrier  # noqa: E402


def _plan(cm, start_ij, goal_ij, **kw):
    cache = _cache(cm)
    geo = GeodesicField(cache.cell_map_of(0, 0), cache.meta)
    start = _cell_xy(cache, *start_ij)
    goal = _cell_xy(cache, *goal_ij)
    field = geo.compute((int(round(cache.local_xy_to_cell(np.asarray(goal[0]), np.asarray(goal[1]))[0])),
                         int(round(cache.local_xy_to_cell(np.asarray(goal[0]), np.asarray(goal[1]))[1]))))
    plan = plan_waypoints(cache, 0, 0, geo, field, start, goal, **kw)
    return cache, geo, field, start, goal, plan


def test_endpoints_pinned():
    _, _, _, start, goal, plan = _plan(_open_field(), (18, 2), (10, 10))
    wp = plan["waypoints"]
    assert np.allclose(wp[0], start, atol=1e-6)
    assert np.allclose(wp[-1], goal, atol=1e-6)


def test_shortcut_reduces_points_open_field():
    _, _, _, _, _, plan = _plan(_open_field(), (18, 2), (2, 18))
    # A near-diagonal open-field route: the shortcut should collapse the staircase of cells
    # to a near-straight line (few control points before smoothing).
    assert len(plan["shortcut"]) < len(plan["raw"])
    assert len(plan["shortcut"]) <= 4


def test_waypoints_on_walkable_wall_barrier():
    cache, _, _, _, _, plan = _plan(_wall_barrier(), (10, 3), (10, 16))
    sem = np.asarray(cache.sample(0, 0, plan["waypoints"][:, 0], plan["waypoints"][:, 1], channel="semantic"))
    assert not np.any(sem == E["wall"]), "a smoothed waypoint cut through the wall"


def test_waypoints_progress_monotone():
    # Geodesic distance sampled along the waypoints should be (weakly) decreasing toward goal.
    cache, geo, field, _, _, plan = _plan(_wall_barrier(), (10, 3), (10, 16))
    wp = plan["waypoints"]
    ij = cache.local_xy_to_cell(wp[:, 0], wp[:, 1])
    d = np.asarray(geo.sample_distance(field, ij[0], ij[1]))
    # allow tiny non-monotonic wiggles from smoothing, but the trend must be downhill
    assert d[0] > d[-1]
    assert np.mean(np.diff(d) <= 1e-6) > 0.8


def test_stair_island_routes_through_stairs():
    cache, _, _, _, _, plan = _plan(_stair_island(), (18, 10), (10, 10))
    wp = plan["waypoints"]
    stair_xy = _cell_xy(cache, 13, 10)
    dmin = np.min(np.hypot(wp[:, 0] - stair_xy[0], wp[:, 1] - stair_xy[1]))
    assert dmin < 2.0, dmin


def test_descending_from_platform_uses_stair_edges():
    cache, geo, _, _, _, plan = _plan(_stair_island(), (12, 8), (18, 8))
    raw_ij = np.stack(cache.local_xy_to_cell(plan["raw"][:, 0], plan["raw"][:, 1]), axis=1).round().astype(int)
    assert any(np.array_equal(c, [13, 10]) for c in raw_ij), raw_ij.tolist()
    for a, b in zip(raw_ij[:-1], raw_ij[1:]):
        assert _has_geodesic_edge(geo, a, b), (a.tolist(), b.tolist())

    stair_ids = set(cache.meta.stairs_axis_x_ids.tolist()) | set(cache.meta.stairs_axis_y_ids.tolist())
    assert _polyline_clear(cache, 0, 0, geo, plan["shortcut"], stair_ids, allow_stairs=True)
    assert _polyline_clear(cache, 0, 0, geo, plan["waypoints"], stair_ids, allow_stairs=True)


def test_waypoint_smoothing_does_not_restore_low_platform_pit_crossing():
    cm = _open_field()
    cm[8:13, 7:10] = E["low_platform"]
    cm[8:13, 10:13] = E["pit"]
    cache, _, _, _, _, plan = _plan(cm, (10, 8), (10, 11))

    sampled_semantics = []
    for a, b in zip(plan["waypoints"][:-1], plan["waypoints"][1:]):
        distance = float(np.linalg.norm(b - a))
        count = max(2, int(distance / 0.1) + 1)
        t = np.linspace(0.0, 1.0, count)
        points = a[None] + (b - a)[None] * t[:, None]
        sampled_semantics.extend(
            np.asarray(cache.sample(0, 0, points[:, 0], points[:, 1], channel="semantic")).tolist()
        )

    pairs = zip(sampled_semantics[:-1], sampled_semantics[1:])
    assert not any(
        {int(a), int(b)} == {E["low_platform"], E["pit"]}
        for a, b in pairs
    )


def render_demos(out_dir: str):
    from datagen.viz import render_waypoints

    os.makedirs(out_dir, exist_ok=True)
    cases = [
        ("wp_open", _open_field(), (18, 2), (2, 18)),
        ("wp_wall", _wall_barrier(), (10, 3), (10, 16)),
        ("wp_stair", _stair_island(), (18, 10), (10, 10)),
    ]
    for name, cm, s_ij, g_ij in cases:
        cache, geo, field, start, goal, plan = _plan(cm, s_ij, g_ij)
        p = os.path.join(out_dir, f"{name}.png")
        render_waypoints(cache, 0, 0, field, start, goal, plan, p,
                         title=f"{name}  raw={len(plan['raw'])} -> shortcut={len(plan['shortcut'])} -> wp={len(plan['waypoints'])}")
        print(f"  {name}: raw={len(plan['raw'])} shortcut={len(plan['shortcut'])} wp={len(plan['waypoints'])} -> {p}")


def _run_tests():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in fns:
        try:
            fn(); print(f"PASS {fn.__name__}")
        except Exception as e:  # noqa: BLE001
            failed += 1; print(f"FAIL {fn.__name__}: {type(e).__name__}: {e}")
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    return failed


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", type=str, default=None)
    args = ap.parse_args()
    rc = _run_tests()
    if args.demo:
        print("\nrendering demos:")
        render_demos(args.demo)
    sys.exit(1 if rc else 0)
