"""Offline tests + demo renders for the geodesic oracle (no Isaac Sim).

Run tests:  python datagen/tests/test_oracle.py
Render demos too (PNGs -> --out dir):
            python datagen/tests/test_oracle.py --demo /path/to/out_dir
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from datagen.geodesic import GeodesicField  # noqa: E402
from datagen.oracle import ControllerParams, GeodesicOracle  # noqa: E402
from datagen.terrain_cache import TerrainCache, TerrainMeta, hash_cell_maps  # noqa: E402

E = {"ground": 0, "low_platform": 1, "high_platform": 2, "wall": 3, "pit": 4,
     "stairs_right": 5, "stairs_left": 6, "stairs_up": 7, "stairs_down": 8, "pillars": 9, "furniture": 10}
N = 20  # cells per sub-terrain edge


def _meta() -> TerrainMeta:
    cost = np.full(11, 0.8, np.float32); cost[E["ground"]] = 1.0; cost[E["furniture"]] = 1.0; cost[E["wall"]] = 1e6
    hgt = np.zeros(11, np.float32); hgt[E["low_platform"]] = 0.3; hgt[E["high_platform"]] = 1.0
    hgt[E["pit"]] = -0.3; hgt[E["wall"]] = 3.0
    return TerrainMeta(2.0, N * 2.0 + 2 * 3.0, 3.0, N, 0.05, cost, hgt,
                       E["wall"], E["furniture"], E["high_platform"], 1.0,
                       [E["stairs_right"], E["stairs_left"]], [E["stairs_up"], E["stairs_down"]])


def _cache(cell_map: np.ndarray) -> TerrainCache:
    cm = cell_map[None, None]
    return TerrainCache(cm, _meta(), seed=0, terrain_origins=np.zeros((1, 1, 3), np.float32),
                        cell_map_hash=hash_cell_maps(cm))


def _open_field():
    return np.full((N, N), E["ground"], np.int16)


def _wall_barrier():
    cm = np.full((N, N), E["ground"], np.int16)
    cm[3:17, 10] = E["wall"]      # vertical wall with gaps at the top/bottom rows
    return cm


def _stair_island():
    cm = np.full((N, N), E["ground"], np.int16)
    cm[8:13, 8:13] = E["high_platform"]   # 5x5 raised island
    cm[13, 10] = E["stairs_up"]           # single staircase bridging ground(row14) <-> high(row12)
    return cm


def _cell_xy(cache, i, j):
    x, y = cache.cell_to_local_xy(np.asarray(float(i)), np.asarray(float(j)))
    return np.array([float(x), float(y)])


# --------------------------------------------------------------------------- tests
def test_geodesic_monotone_open_field():
    cache = _cache(_open_field())
    geo = GeodesicField(cache.cell_map_of(0, 0), cache.meta)
    field = geo.compute((10, 10))
    assert field[10, 10] == 0.0
    assert field[10, 0] > field[10, 5] > 0.0            # farther cell -> larger distance
    assert np.isfinite(field[0, 0])                     # all ground is reachable


def test_oracle_reaches_open_field():
    cache = _cache(_open_field())
    goal = _cell_xy(cache, 10, 10)
    orc = GeodesicOracle(cache, 0, 0, goal)
    traj, cmds, status = orc.rollout(_cell_xy(cache, 18, 2), start_yaw=0.0)
    assert status == "reached", status
    assert len(traj) < 400                              # roughly direct, not wandering


def test_oracle_never_enters_wall():
    cache = _cache(_wall_barrier())
    goal = _cell_xy(cache, 10, 16)                      # right of the wall
    orc = GeodesicOracle(cache, 0, 0, goal)
    traj, cmds, status = orc.rollout(_cell_xy(cache, 10, 3), start_yaw=0.0)   # left of the wall
    assert status == "reached", status
    # Every visited point sits on a walkable (non-wall) cell -> it routed through a gap.
    sem = cache.sample(0, 0, traj[:, 0], traj[:, 1], channel="semantic")
    assert not np.any(np.asarray(sem) == E["wall"])


def test_oracle_climbs_stair_island():
    cache = _cache(_stair_island())
    goal = _cell_xy(cache, 10, 10)                      # centre of the high island
    orc = GeodesicOracle(cache, 0, 0, goal)
    traj, cmds, status = orc.rollout(_cell_xy(cache, 18, 10), start_yaw=0.0)
    assert status == "reached", status
    # The path must pass close to the sole staircase cell (the only route up).
    stair_xy = _cell_xy(cache, 13, 10)
    dmin = np.min(np.hypot(traj[:, 0] - stair_xy[0], traj[:, 1] - stair_xy[1]))
    assert dmin < 2.0, dmin


def test_low_platform_and_pit_have_no_direct_geodesic_edge():
    cm = _open_field()
    cm[10, 10] = E["low_platform"]
    cm[10, 11] = E["pit"]
    geo = GeodesicField(cm, _meta())

    assert not np.isfinite(geo.edge_weight[10, 10, 2])
    assert not np.isfinite(geo.edge_weight[10, 11, 3])
    # Both remain reachable through ordinary ground; only the unsafe direct drop is removed.
    field = geo.compute((10, 11))
    assert np.isfinite(field[10, 10])


def test_oracle_stuck_when_goal_walled_off():
    cm = _open_field()
    cm[7:14, 7] = cm[7:14, 13] = E["wall"]
    cm[7, 7:14] = cm[13, 7:14] = E["wall"]             # fully enclose an interior box
    cache = _cache(cm)
    goal = _cell_xy(cache, 10, 10)                      # inside the box
    orc = GeodesicOracle(cache, 0, 0, goal)
    _, _, status = orc.rollout(_cell_xy(cache, 2, 2), start_yaw=0.0)  # outside
    assert status == "stuck", status


# --------------------------------------------------------------------------- demos
def render_demos(out_dir: str):
    from datagen.viz import render_oracle

    os.makedirs(out_dir, exist_ok=True)
    cases = [
        ("open_field", _open_field(), (18, 2), (10, 10)),
        ("wall_barrier", _wall_barrier(), (10, 3), (10, 16)),
        ("stair_island", _stair_island(), (18, 10), (10, 10)),
    ]
    paths = []
    for name, cm, start_ij, goal_ij in cases:
        cache = _cache(cm)
        start = _cell_xy(cache, *start_ij)
        goal = _cell_xy(cache, *goal_ij)
        orc = GeodesicOracle(cache, 0, 0, goal, ControllerParams())
        traj, cmds, status = orc.rollout(start, start_yaw=0.0)
        p = os.path.join(out_dir, f"oracle_{name}.png")
        render_oracle(cache, 0, 0, orc, traj, status, p, start_xy=start,
                      title=f"{name}  [{status}]  steps={len(traj)}")
        paths.append(p)
        print(f"  rendered {name}: status={status} steps={len(traj)} -> {p}")
    return paths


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
    ap.add_argument("--demo", type=str, default=None, help="dir to render demo PNGs into")
    args = ap.parse_args()
    rc = _run_tests()
    if args.demo:
        print("\nrendering demos:")
        render_demos(args.demo)
    sys.exit(1 if rc else 0)
