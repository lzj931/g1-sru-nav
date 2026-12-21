# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# Copyright (c) 2025-2026, The Legged Lab Project Developers.
# Copyright (c) 2025-2026, The TienKung-Lab Project Developers.
# All rights reserved.
#
# Portions adapt the straight stair / open railing construction in TienKung-Lab.
# Redistribution and use in source and binary forms, with or without modification,
# are permitted provided that the following conditions are met:
# 1. Redistributions of source code must retain the above copyright notice, this
#    list of conditions and the following disclaimer.
# 2. Redistributions in binary form must reproduce the above copyright notice,
#    this list of conditions and the following disclaimer in the documentation
#    and/or other materials provided with the distribution.
# 3. Neither the name of the copyright holder nor the names of its contributors
#    may be used to endorse or promote products derived from this software without
#    specific prior written permission.
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
# ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
# WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

"""A 46 m navigation preview containing human-scale ROUGH terrain modules.

This is deliberately a separate preview profile: no training default is changed.
Geometry and navigation heights are built from the same box/ramp descriptions.
Mesh coordinates are [0, 46]; metadata and named routes are centered at (0, 0).
The raw walkability grid contains no robot-radius inflation: the preview planner
owns obstacle and cliff clearance. Rows run from +Y to -Y, as in the legacy map.
"""

from __future__ import annotations

import math

import numpy as np
import trimesh


CELL_SIZE = 0.1
BORDER = 3.0
FULL_SIZE = 46.0
INTERIOR_SIZE = FULL_SIZE - 2 * BORDER


def _box(bounds, bottom, top):
    x0, x1, y0, y1 = bounds
    return trimesh.creation.box(
        (x1 - x0, y1 - y0, top - bottom),
        trimesh.transformations.translation_matrix(((x0 + x1) / 2, (y0 + y1) / 2, (bottom + top) / 2)),
    )


class _Scene:
    def __init__(self):
        centers = np.arange(int(round(INTERIOR_SIZE / CELL_SIZE))) * CELL_SIZE + CELL_SIZE / 2
        self.x, self.y = np.meshgrid(centers - INTERIOR_SIZE / 2, INTERIOR_SIZE / 2 - centers)
        self.heights = np.zeros_like(self.x, dtype=np.float32)
        self.walkable = np.ones_like(self.x, dtype=bool)
        self.stairs_mask = np.zeros_like(self.x, dtype=bool)
        self.transition_axis = np.zeros_like(self.x, dtype=np.uint8)
        self.meshes = []
        self.holes = []
        self.obstacle_rects = []
        self.module_bounds = []
        self.routes = []

    def mask(self, bounds):
        x0, x1, y0, y1 = bounds
        # Closed boxes share their riser edges. At an exactly coincident grid
        # center the upper face is the first vertical collision/ray hit.
        eps = 1e-8
        return (self.x >= x0 - eps) & (self.x <= x1 + eps) & (self.y >= y0 - eps) & (self.y <= y1 + eps)

    def hole(self, bounds):
        self.holes.append(bounds)
        x0, x1, y0, y1 = bounds
        # Boundary points retain the surrounding ground's z=0 surface. The
        # interior will be filled by the negative stair/ramp surfaces below.
        eps = 1e-8
        interior = (self.x > x0 + eps) & (self.x < x1 - eps) & (self.y > y0 + eps) & (self.y < y1 - eps)
        self.heights[interior] = -np.inf

    def surface(self, bounds, height, *, bottom=-0.1, stairs=True, axis=0):
        """Add one solid surface, and sample its exact top into the navigation grid."""
        self.meshes.append(_box(bounds, min(bottom, height - 0.1), height))
        mask = self.mask(bounds)
        self.heights[mask] = np.maximum(self.heights[mask], height)
        self.stairs_mask[mask] = stairs
        self.transition_axis[mask] = axis

    def obstacle(self, bounds, bottom, top, **metadata):
        mesh = _box(bounds, bottom, top)
        mesh.metadata.update(metadata)
        self.meshes.append(mesh)
        self.walkable[self.mask(bounds)] = False
        self.obstacle_rects.append(tuple(float(v) for v in bounds))

    def route(self, name, start, end):
        self.routes.append({"name": name, "spawn_xy": tuple(start), "goal_xy": tuple(end)})

    def module(self, name, cx, cy, **parameters):
        self.module_bounds.append({"name": name, "bounds": (cx - 4, cx + 4, cy - 4, cy + 4), **parameters})

    def finish_ground(self):
        """Tile the ground around negative-height modules; never cover their pits."""
        xs = sorted({-FULL_SIZE / 2, FULL_SIZE / 2, *(v for h in self.holes for v in h[:2])})
        ys = sorted({-FULL_SIZE / 2, FULL_SIZE / 2, *(v for h in self.holes for v in h[2:])})
        for x0, x1 in zip(xs[:-1], xs[1:]):
            for y0, y1 in zip(ys[:-1], ys[1:]):
                x, y = (x0 + x1) / 2, (y0 + y1) / 2
                if not any(a <= x <= b and c <= y <= d for a, b, c, d in self.holes):
                    self.meshes.append(_box((x0, x1, y0, y1), -0.1, 0.0))


def _ring(scene, cx, cy, outer, inner, top, bottom):
    """Four non-overlapping solid rectangles forming a square annulus."""
    a, b = outer / 2, inner / 2
    for rect in ((cx - a, cx + a, cy + b, cy + a), (cx - a, cx + a, cy - a, cy - b),
                 (cx - a, cx - b, cy - b, cy + b), (cx + b, cx + a, cy - b, cy + b)):
        scene.surface(rect, top, bottom=bottom)


def _pyramid(scene, name, cx, cy, tread, riser, *, inverse=False, levels=6, platform=2.5):
    """Concentric stairs at exact tread/riser dimensions, including inverted stairs."""
    # `levels` includes the riser onto the central landing: only levels-1
    # ordinary treads surround it, so the actual top is exactly `platform` wide.
    outer = platform + 2 * (levels - 1) * tread
    bottom = -(levels * riser) - 0.1 if inverse else -0.1
    if inverse:
        scene.hole((cx - outer / 2, cx + outer / 2, cy - outer / 2, cy + outer / 2))
    for k in range(levels - 1):
        width = outer - 2 * k * tread
        top = (k + 1) * riser * (-1 if inverse else 1)
        _ring(scene, cx, cy, width, width - 2 * tread, top, bottom)
    top = -levels * riser if inverse else levels * riser
    scene.surface((cx - platform / 2, cx + platform / 2, cy - platform / 2, cy + platform / 2), top, bottom=bottom)
    scene.module(name, cx, cy, kind="inverted_pyramid" if inverse else "pyramid", tread=tread,
                 riser=riser, levels=levels, platform=platform, outer_width=outer)
    foot = (cx - outer / 2 - 0.65, cy)
    scene.route(name, foot, (cx, cy))
    scene.route(name + "_return", (cx, cy), foot)


def _rail(scene, x0, x1, z0, z1, y, thickness):
    """A solid bar along one sloped segment; empty space remains between bars."""
    length = math.hypot(x1 - x0, z1 - z0)
    dx, dz = (x1 - x0) / length, (z1 - z0) / length
    transform = np.array([[dx, 0, -dz, (x0 + x1) / 2], [0, 1, 0, y],
                          [dz, 0, dx, (z0 + z1) / 2], [0, 0, 0, 1]], dtype=float)
    scene.meshes.append(trimesh.creation.box((length, thickness, thickness), transform))


def _straight(scene, name, cx, cy, tread, riser, width, kinds, rng, training=False, *, omit_sides=False):
    levels, landing = (7 if tread < 0.29 else 6), 2.5
    run = (levels - 1) * tread
    start, left, right, end = cx - landing / 2 - run, cx - landing / 2, cx + landing / 2, cx + landing / 2 + run
    y0, y1 = cy - width / 2, cy + width / 2
    for k in range(1, levels):
        scene.surface((start + (k - 1) * tread, start + k * tread, y0, y1), k * riser, axis=1)
        scene.surface((end - k * tread, end - (k - 1) * tread, y0, y1), k * riser, axis=1)
    scene.surface((left, right, y0, y1), levels * riser, axis=1)
    xs = np.array([start - 0.3, start, left, right, end, end + 0.3])
    zs = np.array([0, riser, levels * riser, levels * riser, riser, 0])
    # Still sample side dimensions when omitted so the same seed keeps all
    # other geometry, including the next staircase's width, unchanged.
    for sign, kind in zip((-1, 1), kinds):
        if kind == "none":
            continue
        thickness = 0.12 if kind == "wall" else float(rng.uniform(0.025, 0.05))
        y = cy + sign * (width / 2 + thickness / 2)
        bounds = (float(xs[0]), float(xs[-1]), y - thickness / 2, y + thickness / 2)
        if kind == "wall":
            top = levels * riser + rng.uniform(1.2, 2.0)
            if not omit_sides:
                scene.obstacle(bounds, -0.1, top, side_type=kind)
            continue
        # Treat the railing plane as blocked to body passage, even between the posts.
        if not omit_sides:
            scene.walkable[scene.mask(bounds)] = False
            scene.obstacle_rects.append(bounds)
        height, spacing = rng.uniform(0.8, 1.15), rng.uniform(0.18, 0.45)
        posts = np.concatenate([np.linspace(a, b, math.ceil((b - a) / spacing) + 1)[:-1]
                                for a, b in zip(xs[:-1], xs[1:])] + [xs[-1:]])
        for x, z in zip(posts, np.interp(posts, xs, zs)):
            if not omit_sides:
                scene.obstacle((x - thickness / 2, x + thickness / 2, y - thickness / 2, y + thickness / 2),
                               -0.1, z + height + thickness / 2, side_type="railing")
        fractions = (0.5, 1.0) if rng.random() < 0.5 else (1.0,)
        if not omit_sides:
            for fraction in fractions:
                for a, b, za, zb in zip(xs[:-1], xs[1:], zs[:-1], zs[1:]):
                    _rail(scene, a, b, za + fraction * height, zb + fraction * height, y, thickness)
    scene.module(name, cx, cy, kind="straight_stairs", tread=tread, riser=riser, clear_width=width,
                 levels=levels, landing_length=landing,
                 sides=("none", "none") if omit_sides else tuple(str(k) for k in kinds))
    before, after = (start - 0.65, cy), (end + 0.65, cy)
    scene.route(name, before, (cx, cy))
    scene.route(name + "_down", (cx, cy), after)
    scene.route(name + "_cross", before, after)
    if training:
        # Short entrance/exit tasks fit the unchanged initial 4 m curriculum.
        scene.route(name + "_near_up", before, (left + 0.4, cy))
        scene.route(name + "_near_down", (right - 0.4, cy), after)


def _small_steps(scene, cx, cy):
    for name, y, levels, riser in (("single_step_15", cy - 1.6, 1, 0.15), ("two_steps_18", cy + 1.6, 2, 0.18)):
        width, landing, tread = 1.3, 1.6, 0.30
        a, b = cx - landing / 2, cx + landing / 2
        for k in range(levels - 1):
            scene.surface((a - (levels - 1 - k) * tread, a - (levels - 2 - k) * tread,
                           y - width / 2, y + width / 2), (k + 1) * riser, axis=1)
            scene.surface((b + (levels - 2 - k) * tread, b + (levels - 1 - k) * tread,
                           y - width / 2, y + width / 2), (k + 1) * riser, axis=1)
        scene.surface((a, b, y - width / 2, y + width / 2), levels * riser, axis=1 if levels > 1 else 0)
        scene.route(name, (cx - 2, y), (cx, y))
        scene.route(name + "_down", (cx, y), (cx + 2, y))
    scene.module("single_and_two_steps", cx, cy, kind="short_steps", risers=(0.15, 0.18), clear_width=1.3)


def _slope(scene, name, cx, cy, *, inverse=False, degrees=15.0):
    """Closed square hill/pit mesh with four planar ramps and a central landing."""
    outer, inner, angle = 6.0, 2.0, math.radians(degrees)
    a, b = outer / 2, inner / 2
    top = (a - b) * math.tan(angle) * (-1 if inverse else 1)
    bottom = min(0, top) - 0.1
    corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], dtype=float)
    vertices = np.vstack([np.column_stack((corners * a + [cx, cy], np.zeros(4))),
                          np.column_stack((corners * b + [cx, cy], np.full(4, top))),
                          np.column_stack((corners * a + [cx, cy], np.full(4, bottom)))])
    faces = [[4, 5, 6], [4, 6, 7], [8, 10, 9], [8, 11, 10]]
    for k in range(4):
        n = (k + 1) % 4
        faces.extend([[k, n, n + 4], [k, n + 4, k + 4], [k, k + 8, n + 8], [k, n + 8, n]])
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=True)
    mesh.fix_normals()
    scene.meshes.append(mesh)
    bounds = (cx - a, cx + a, cy - a, cy + a)
    if inverse:
        scene.hole(bounds)
    mask = scene.mask(bounds)
    radius = np.maximum(np.abs(scene.x - cx), np.abs(scene.y - cy))
    surface = np.minimum(np.maximum(a - radius, 0), a - b) * math.tan(angle) * (-1 if inverse else 1)
    scene.heights[mask] = surface[mask]
    scene.stairs_mask[mask] = True
    scene.module(name, cx, cy, kind="inverted_slope" if inverse else "slope", slope_degrees=degrees,
                 platform=inner, outer_width=outer)
    scene.route(name, (cx - a - 0.65, cy), (cx, cy))
    scene.route(name + "_return", (cx, cy), (cx + a + 0.65, cy))


def _obstacles(scene, cx, cy, rng):
    # Two clear rows leave a navigable center aisle. Some objects are genuinely
    # thin columns; boxes use furniture/crate dimensions rather than a 2 m cell.
    for side in (-1, 1):
        for i in range(5):
            x, y = cx - 2.8 + 1.4 * i, cy + side * rng.uniform(1.0, 2.3)
            if i % 2 == 0:
                sx = sy = rng.uniform(0.15, 0.35)
                height = rng.uniform(0.8, 1.8)
            else:
                sx, sy = rng.uniform(0.35, 0.8, size=2)
                height = rng.uniform(0.25, 0.8)
            scene.obstacle((x - sx / 2, x + sx / 2, y - sy / 2, y + sy / 2), 0, height)
    scene.module("columns_and_boxes", cx, cy, kind="obstacles", pillar_width=(0.15, 0.35), box_width=(0.35, 0.8))
    scene.route("columns_and_boxes", (cx - 3.7, cy), (cx + 3.7, cy))


def generate_rough_preview(difficulty, cfg):
    """Isaac Lab subterrain callback; publish geometry and navigation metadata."""
    return _generate_rough_layout(difficulty, cfg, training=False)


def generate_rough_training(difficulty, cfg):
    """Randomized module layout with authoritative fine-grid navigation metadata."""
    meshes, origin = _generate_rough_layout(difficulty, cfg, training=True)
    # Mixed atlas keeps legacy coarse maps unchanged. This unused auxiliary map
    # only satisfies their packed shape; new terrain routing uses its metadata.
    cfg._cell_map = np.zeros((20, 20), dtype=np.int8)
    return meshes, origin


def _generate_rough_layout(difficulty, cfg, *, training):
    if not np.allclose(cfg.size, (FULL_SIZE, FULL_SIZE)):
        raise ValueError("The ROUGH preview has a fixed 46 x 46 m layout; do not scale its human-sized modules.")
    if not 0 <= difficulty <= 1:
        raise ValueError("difficulty must be in [0, 1]")
    stair_sides = getattr(cfg, "stair_sides", "default")
    if stair_sides not in ("default", "none"):
        raise ValueError(f"Unknown preview stair sides: {stair_sides}")
    if training and stair_sides != "default":
        raise ValueError("Stair side overrides are only supported in rough_preview.")
    omit_stair_sides = stair_sides == "none"
    seed = getattr(cfg, "seed", None)
    rng = np.random.default_rng(42 if seed is None else seed)
    scene = _Scene()
    # This single-tile exhibit deliberately shows every side geometry. It is NOT
    # a draw from the proposed training distribution (none=.5, wall=.25,
    # railing=.25). Widths and the dimensions of posts/rails still use the seed.
    side_kinds = (("none", "wall"), ("railing", "none"))
    if training:
        side_kinds = rng.choice(("none", "wall", "railing"), size=(2, 2), p=(0.5, 0.25, 0.25))
    riser = 0.15 + 0.03 * float(difficulty)
    positions = np.array([(x, y) for y in (13., 0., -13.) for x in (-15., -5., 5., 15.)])
    if training:
        rng.shuffle(positions)
        positions += rng.uniform(-0.4, 0.4, positions.shape)
    _straight(scene, "straight_stairs_28", *positions[0], 0.28, riser if training else 0.15,
              float(rng.uniform(1.2, 1.6)), side_kinds[0], rng, training, omit_sides=omit_stair_sides)
    _straight(scene, "straight_stairs_30", *positions[1], 0.30, riser if training else 0.18,
              float(rng.uniform(1.2, 1.6)), side_kinds[1], rng, training, omit_sides=omit_stair_sides)
    _pyramid(scene, "pyramid_stairs_28", *positions[2], 0.28, riser)
    _pyramid(scene, "inverted_pyramid_stairs_28", *positions[3], 0.28, riser if training else 0.18, inverse=True)
    _pyramid(scene, "pyramid_stairs_30", *positions[4], 0.30, riser if training else 0.15)
    _pyramid(scene, "inverted_pyramid_stairs_30", *positions[5], 0.30, riser if training else 0.18, inverse=True)
    _small_steps(scene, *positions[6])
    _pyramid(scene, "double_platform_18", *positions[7], 1.5, 0.18, levels=2, platform=2.0)
    _pyramid(scene, "double_pit_18", *positions[8], 1.5, 0.18, inverse=True, levels=2, platform=2.0)
    angle = 10.0 + 10.0 * float(difficulty) if training else 15.0
    _slope(scene, "pyramid_slope", *positions[9], degrees=angle)
    _slope(scene, "inverted_pyramid_slope", *positions[10], inverse=True, degrees=angle)
    _obstacles(scene, *positions[11], rng)
    scene.route("long_navigation", (-18, -18), (18, -18))
    scene.finish_ground()
    # Grid values are auxiliary legacy semantics only; the preview planner uses
    # the precise height/axis/mask metadata rather than the old fixed-height enum.
    cells = np.zeros_like(scene.heights, dtype=np.int8)
    cells[scene.stairs_mask] = 5  # stairs_right: generic traversable height change
    cells[~scene.walkable] = 3   # wall: an occupied footprint
    cfg._cell_map = cells
    cfg._navigation_metadata = {
        "cell_size": CELL_SIZE, "border": BORDER, "full_size": FULL_SIZE,
        "heights": scene.heights, "walkable": scene.walkable, "stairs_mask": scene.stairs_mask,
        "transition_axis": scene.transition_axis, "routes": scene.routes,
        "module_bounds": scene.module_bounds, "obstacle_rects": scene.obstacle_rects,
        "side_sampling": "preview_none" if omit_stair_sides else (
            "independent_50_25_25" if training else "preview_coverage"
        ),
        "training": training,
    }
    # TerrainGeneratorWithCellMap subsequently centers this [0, 46] mesh once.
    for mesh in scene.meshes:
        mesh.apply_translation((FULL_SIZE / 2, FULL_SIZE / 2, 0))
    return scene.meshes, np.array((FULL_SIZE / 2, FULL_SIZE / 2, 0.0))
