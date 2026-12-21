"""Offline unit tests for datagen.terrain_cache (no Isaac Sim required).

Run: python -m pytest datagen/tests/test_terrain_cache.py -q
 or: python datagen/tests/test_terrain_cache.py   (falls back to a plain runner)
"""

from __future__ import annotations

import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from datagen.terrain_cache import (  # noqa: E402
    TerrainCache,
    TerrainMeta,
    hash_cell_maps,
    height_raster,
    semantic_raster,
    walkable_raster,
)

# --- synthetic constants mirroring TERRAIN_DATA (kept local so tests need no sim) -----
E = {
    "ground": 0, "low_platform": 1, "high_platform": 2, "wall": 3, "pit": 4,
    "stairs_right": 5, "stairs_left": 6, "stairs_up": 7, "stairs_down": 8,
    "pillars": 9, "furniture": 10,
}
N_TYPES = 11
COST = np.ones(N_TYPES, dtype=np.float32) * 0.8
COST[E["ground"]] = 1.0
COST[E["furniture"]] = 1.0
COST[E["wall"]] = 1.0e6
HEIGHT = np.zeros(N_TYPES, dtype=np.float32)
HEIGHT[E["low_platform"]] = 0.3
HEIGHT[E["high_platform"]] = 1.0
HEIGHT[E["pit"]] = -0.3
HEIGHT[E["wall"]] = 3.0


def make_meta(num_cells: int) -> TerrainMeta:
    return TerrainMeta(
        cell_size=2.0,
        sub_terrain_size=num_cells * 2.0 + 2 * 3.0,   # inner + 2*border
        border_width=3.0,
        num_cells=num_cells,
        horizontal_scale=0.05,
        cost_by_id=COST,
        height_by_id=HEIGHT,
        wall_id=E["wall"],
        furniture_id=E["furniture"],
        high_platform_id=E["high_platform"],
        high_platform_height=1.0,
        stairs_axis_x_ids=[E["stairs_right"], E["stairs_left"]],
        stairs_axis_y_ids=[E["stairs_up"], E["stairs_down"]],
    )


def make_cache(cell_maps: np.ndarray, origins=None) -> TerrainCache:
    meta = make_meta(cell_maps.shape[-1])
    return TerrainCache(cell_maps=cell_maps, meta=meta, seed=7,
                        terrain_origins=origins, cell_map_hash=hash_cell_maps(cell_maps))


def _demo_cell_map() -> np.ndarray:
    # 3x3: a vertical staircase (high at top, ground at bottom) plus a wall and furniture.
    cm = np.full((3, 3), E["ground"], dtype=np.int16)
    cm[0, 1] = E["high_platform"]
    cm[1, 1] = E["stairs_up"]      # bridges rows; high neighbour at i-1 -> top of block high
    cm[2, 1] = E["ground"]
    cm[0, 0] = E["wall"]
    cm[2, 2] = E["furniture"]
    return cm


def test_semantic_and_cost_upsample():
    cm = _demo_cell_map()
    cache = make_cache(cm[None, None])       # (1,1,3,3)
    r = cache.rasterize(0, 0, res=0.2)       # s = 10
    s = 10
    assert r["semantic"].shape == (3 * s, 3 * s)
    # Each cell block is constant and equals the cell id.
    for i in range(3):
        for j in range(3):
            block = r["semantic"][i * s:(i + 1) * s, j * s:(j + 1) * s]
            assert (block == cm[i, j]).all()
    # Cost is the table lookup of semantic.
    assert np.allclose(r["cost"], COST[r["semantic"]])


def test_walkable_excludes_wall_and_furniture():
    cm = _demo_cell_map()
    cache = make_cache(cm[None, None])
    w = cache.rasterize(0, 0, res=0.5, channels=("walkable",))["walkable"]
    s = 4
    assert not w[0:s, 0:s].any()             # wall cell (0,0)
    assert not w[2 * s:3 * s, 2 * s:3 * s].any()  # furniture cell (2,2)
    assert w[2 * s:3 * s, 0:s].all()         # ground cell (2,0)


def test_stair_ramp_polarity():
    cm = _demo_cell_map()
    cache = make_cache(cm[None, None])
    h = cache.rasterize(0, 0, res=0.1, channels=("height",))["height"]
    s = 20
    stair_block = h[1 * s:2 * s, 1 * s:2 * s]  # cell (1,1) stairs_up, high neighbour above
    top_row = stair_block[0].mean()
    bot_row = stair_block[-1].mean()
    assert top_row > bot_row                    # high at small i (top)
    assert top_row > 0.9 and bot_row < 0.1      # ramps ~1.0 -> ~0.0
    # Flat cells keep their table height.
    assert np.allclose(h[0 * s:1 * s, 1 * s:2 * s], 1.0)   # high_platform
    assert np.allclose(h[2 * s:3 * s, 0 * s:1 * s], 0.0)   # ground


def test_coordinate_roundtrip():
    cm = np.zeros((1, 1, 20, 20), dtype=np.int16)
    cache = make_cache(cm)
    rng = np.random.default_rng(0)
    i = rng.uniform(0, 19, 200); j = rng.uniform(0, 19, 200)
    x, y = cache.cell_to_local_xy(i, j)
    i2, j2 = cache.local_xy_to_cell(x, y)
    assert np.allclose(i, i2, atol=1e-9) and np.allclose(j, j2, atol=1e-9)
    # Cell centres land at integer cell coords and inside the symmetric inner region.
    xc, yc = cache.cell_to_local_xy(0, 0)
    inner = cache.meta.inner_size / 2.0
    assert -inner <= xc <= inner and -inner <= yc <= inner


def test_sample_matches_cellmap_center():
    cm = _demo_cell_map()
    cache = make_cache(cm[None, None])
    for i in range(3):
        for j in range(3):
            x, y = cache.cell_to_local_xy(np.array([i]), np.array([j]))
            sem = cache.sample(0, 0, x, y, channel="semantic")
            assert int(sem[0]) == cm[i, j], (i, j, sem)


def test_crop_bev_zero_yaw_center():
    # Uniform low_platform field -> crop should be all that class / its height.
    cm = np.full((1, 1, 10, 10), E["low_platform"], dtype=np.int16)
    cache = make_cache(cm)
    out = cache.crop_bev(0, 0, center_xy=(0.0, 0.0), yaw=0.0, out_size=16, out_res=0.1)
    assert out["semantic"].shape == (16, 16)
    assert (out["semantic"] == E["low_platform"]).all()
    assert np.allclose(out["height"], 0.3)
    assert out["walkable"].all()


def test_crop_bev_yaw_rotates():
    # Half ground / half high_platform split along local x; a 90deg yaw swaps the axis
    # the boundary runs along, so the crop must differ from yaw=0.
    cm = np.full((1, 1, 20, 20), E["ground"], dtype=np.int16)
    cm[0, 0, :, 10:] = E["high_platform"]        # right half (large x) is high
    cache = make_cache(cm)
    a = cache.crop_bev(0, 0, (0.0, 0.0), yaw=0.0, out_size=20, out_res=0.2)["height"]
    b = cache.crop_bev(0, 0, (0.0, 0.0), yaw=np.pi / 2, out_size=20, out_res=0.2)["height"]
    assert not np.allclose(a, b)


def test_crop_bev_arbitrary_resolution():
    # out_res need NOT divide cell_size: the internal raster snaps to an exact cell divisor.
    cm = np.full((1, 1, 12, 12), E["ground"], dtype=np.int16)
    cm[0, 0, :, 6:] = E["high_platform"]
    cache = make_cache(cm)
    for out_res in (0.15, 0.25, 0.33):
        out = cache.crop_bev(0, 0, (0.0, 0.0), yaw=0.0, out_size=24, out_res=out_res)
        assert out["height"].shape == (24, 24)
        assert set(np.unique(out["semantic"]).tolist()) <= {E["ground"], E["high_platform"]}


def test_save_load_roundtrip():
    cm = _demo_cell_map()[None, None]
    origins = np.zeros((1, 1, 3), dtype=np.float32)
    cache = make_cache(cm, origins=origins)
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "cache.npz")
        cache.save(p)
        back = TerrainCache.load(p)
    assert np.array_equal(back.cell_maps, cm)
    assert back.seed == 7
    assert back.cell_map_hash == cache.cell_map_hash
    assert back.meta.cell_size == cache.meta.cell_size
    assert np.allclose(back.meta.cost_by_id, COST)
    r0 = cache.rasterize(0, 0, 0.2); r1 = back.rasterize(0, 0, 0.2)
    for k in r0:
        assert np.array_equal(r0[k], r1[k])


def _run_all():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL {fn.__name__}: {type(e).__name__}: {e}")
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    return failed


if __name__ == "__main__":
    sys.exit(1 if _run_all() else 0)
