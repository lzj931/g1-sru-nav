"""Static terrain built from the verified, composed laboratory USD geometry.

The source is preserved in ``scenes/lab_room/source``. The generated triangle
mesh and navigation grid live in ``scenes/lab_room/baked``. This module reads
those artifacts; it never rescales or edits the original USD scene.
"""
from __future__ import annotations

from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np
import trimesh

from .room_obstacles import (
    build_low_obstacle_groups, build_obstacle_clearance_mask, build_obstacle_polygons,
    build_stair_obstacle_groups,
)


FULL_SIZE = 24.0
BORDER = 1.0
CELL_SIZE = 0.05


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _validate_navigation(navigation):
    """Empty climb routes are valid only for an explicit avoidance-only scene."""
    mode = navigation.get("task_mode")
    routes = navigation.get("routes")
    flights = navigation.get("stair_flights")
    if not isinstance(routes, list) or not isinstance(flights, list):
        raise ValueError("Lab-room navigation.json must define routes and stair_flights lists")
    if mode == "avoidance_only":
        if routes or flights:
            raise ValueError("Avoidance-only scene must not advertise stair routes or stair_flights")
        forced = navigation.get("force_bypass_prims")
        definitions = navigation.get("avoidance_obstacle_groups")
        if (not isinstance(forced, list) or not forced
                or any(not isinstance(prim, str) or not prim.startswith("/") for prim in forced)
                or len(set(forced)) != len(forced)):
            raise ValueError("Avoidance-only scene requires unique explicit force_bypass_prims")
        if not isinstance(definitions, list) or not definitions:
            raise ValueError("Avoidance-only scene requires explicit physical obstacle groups")
        if any(not isinstance(group, dict) or not isinstance(group.get("prims"), list)
               for group in definitions):
            raise ValueError("Avoidance physical obstacle groups must define primitive lists")
        members = [prim for group in definitions for prim in group.get("prims", ())]
        if set(members) != set(forced) or len(members) != len(forced):
            raise ValueError("Avoidance physical groups must cover every forced primitive exactly once")
    elif mode is not None:
        raise ValueError(f"Unsupported lab-room navigation task_mode: {mode!r}")
    elif navigation.get("force_bypass_prims") or navigation.get("avoidance_obstacle_groups"):
        raise ValueError("Forced obstacle groups require explicit avoidance_only task_mode")
    elif not routes:
        raise ValueError("Lab-room navigation.json must contain validated routes")


@lru_cache(maxsize=2)
def _load_room(room_dir):
    """Load one immutable copy; meshes returned to the generator are fresh."""
    room_dir = Path(room_dir)
    baked = room_dir / "baked"
    manifest = _read_json(baked / "manifest.json")
    metadata = _read_json(baked / "metadata.json")
    for filename, key in (("geometry.npz", "geometry_sha256"), ("grid.npz", "grid_sha256")):
        actual = _digest(baked / filename)
        if actual != manifest.get(key):
            raise ValueError(f"Lab-room artifact checksum mismatch: {filename}")
    # Manifest paths identify the original extraction location; installation may
    # move the whole scene. Resolve the preserved assets inside final source/ by
    # filename and content hash, never by the staging machine's absolute path.
    source = room_dir / "source"
    dependencies = list(manifest.get("dependencies", []))
    dependencies.append(dict(path=manifest["source"], sha256=manifest["source_sha256"]))
    for dependency in dependencies:
        filename = Path(dependency["path"]).name
        candidates = source.rglob(filename) if source.is_dir() else ()
        if not any(path.is_file() and _digest(path) == dependency["sha256"] for path in candidates):
            raise ValueError(f"Lab-room source asset missing or checksum mismatch: {filename}")
    if manifest.get("unresolved_assets"):
        raise ValueError("Lab-room USD composition has unresolved assets")
    if not manifest.get("render_collision_share_identical_triangles"):
        raise ValueError("Lab-room rendering and collision must use identical triangles")
    params = metadata["grid"]
    expected = {"full_size_m": FULL_SIZE, "border_m": BORDER, "cell_size_m": CELL_SIZE}
    for key, value in expected.items():
        if not np.isclose(params[key], value):
            raise ValueError(f"Unsupported lab-room grid {key}: {params[key]}")
    if params["row_direction"] != "-Y" or params["column_direction"] != "+X":
        raise ValueError("Lab-room grid axis convention differs from TerrainGeneratorWithCellMap")
    if not params.get("grid_is_cell_centered") or params.get("erosion_applied"):
        raise ValueError("Lab-room grid must use cell centers without pre-applied body clearance")
    with np.load(baked / "geometry.npz", allow_pickle=False) as data:
        vertices, faces = data["vertices"], data["faces"]
        owners = data["face_prim_indices"]
    with np.load(baked / "grid.npz", allow_pickle=False) as data:
        grid = {key: data[key] for key in ("heights", "walkable", "stairs_mask", "transition_axis")}
    n = round((FULL_SIZE - 2 * BORDER) / CELL_SIZE)
    if vertices.dtype != np.float32 or faces.dtype != np.int32 or vertices.shape[1:] != (3,) or faces.shape[1:] != (3,):
        raise ValueError("Lab-room triangle data must be float32 vertices and int32 triangle faces")
    if not np.isfinite(vertices).all() or faces.min() < 0 or faces.max() >= len(vertices):
        raise ValueError("Invalid lab-room triangle vertices/indices")
    if (np.abs(vertices[:, :2]) > FULL_SIZE / 2 + 1e-6).any():
        raise ValueError("Lab-room geometry extends beyond the configured terrain tile")
    if any(array.shape != (n, n) for array in grid.values()):
        raise ValueError(f"Lab-room grid shape must be {(n, n)}")
    if grid["walkable"].dtype != bool or grid["stairs_mask"].dtype != bool or not np.isfinite(grid["heights"]).all():
        raise ValueError("Invalid lab-room navigation grid types or heights")
    if np.any(grid["stairs_mask"] & ~grid["walkable"]):
        raise ValueError("Lab-room stairs mask includes blocked cells")
    if not np.array_equal(grid["transition_axis"] > 0, grid["stairs_mask"]):
        raise ValueError("Lab-room transition axes disagree with stair transition cells")
    navigation_path = room_dir / "navigation.json"
    if not navigation_path.is_file():
        navigation_path = baked / "navigation.json"
    navigation = _read_json(navigation_path)
    _validate_navigation(navigation)
    primitive_colors = np.asarray([r.get("display_color", [0.6, 0.6, 0.6]) for r in manifest["geometry"]])
    if owners.shape != (len(faces),) or owners.min() < 0 or owners.max() >= len(primitive_colors):
        raise ValueError("Invalid lab-room triangle primitive ownership")
    rgb = np.round(np.clip(primitive_colors[owners], 0, 1) * 255).astype(np.uint8)
    colors = np.column_stack((rgb, np.full(len(rgb), 255, dtype=np.uint8)))
    cells = np.zeros((n, n), dtype=np.int8)
    cells[grid["stairs_mask"]] = 5
    cells[~grid["walkable"]] = 3
    for array in (vertices, faces, colors, cells, *grid.values()):
        array.setflags(write=False)
    return vertices, faces, colors, cells, grid, navigation, metadata


@lru_cache(maxsize=2)
def _load_obstacle_navigation(room_dir, include_non_gate=False):
    """Cache optional planning constraints, without changing geometry or raw grids."""
    vertices, _, _, _, grid, navigation, _ = _load_room(room_dir)
    records = _read_json(Path(room_dir) / "baked" / "manifest.json")["geometry"]
    polygons = build_obstacle_polygons(vertices, records)
    forced = set(navigation.get("force_bypass_prims", ()))
    if forced:
        missing = forced - {polygon["prim"] for polygon in polygons}
        if missing:
            raise ValueError(f"Forced bypass primitives must be actual obstacle polygons: {sorted(missing)}")
        polygons = tuple(dict(polygon, forced_bypass=True, clearance=0.375)
                         if polygon["prim"] in forced else polygon for polygon in polygons)
    low_polygons = tuple(polygon for polygon in polygons if polygon["low"] or polygon.get("forced_bypass", False))
    groups = build_low_obstacle_groups(polygons, records, include_non_gate=include_non_gate)
    if navigation.get("task_mode") == "avoidance_only":
        groups += build_stair_obstacle_groups(
            polygons, records, navigation["avoidance_obstacle_groups"])
    mask = build_obstacle_clearance_mask(
        grid["walkable"].shape, cell_size=CELL_SIZE, border=BORDER, full_size=FULL_SIZE,
        polygons=polygons, protect_cell=True,
    )
    return polygons, low_polygons, groups, mask


def generate_lab_room(difficulty, cfg):
    """Return precise static triangles and publish the matching navigation data.

    ``difficulty`` does not change this measured room. ``cfg.lab_room_dir`` may
    override the artifact directory for tools/tests; normal runtime uses the
    repository's ``scenes/lab_room``. The outer terrain generator removes the
    +12 m XY offset exactly once after this function returns.
    """
    del difficulty
    if not np.allclose(getattr(cfg, "size", (FULL_SIZE, FULL_SIZE)), (FULL_SIZE, FULL_SIZE)):
        raise ValueError("The laboratory room requires a 24 x 24 m terrain tile")
    room_dir = Path(getattr(cfg, "lab_room_dir", None) or Path(__file__).resolve().parents[2] / "scenes/lab_room").resolve()
    vertices, faces, colors, cells, grid, navigation, metadata = _load_room(str(room_dir))
    avoidance_scene = navigation.get("task_mode") == "avoidance_only"
    if avoidance_scene and not getattr(cfg, "avoidance_only", False):
        raise ValueError("The derived avoidance-only scene cannot be used by a climbing room profile")
    if avoidance_scene and not getattr(cfg, "low_obstacle_navigation", False):
        raise ValueError("The derived avoidance-only scene requires obstacle navigation constraints")
    translated = vertices.copy()
    translated[:, :2] += FULL_SIZE / 2
    mesh = trimesh.Trimesh(vertices=translated, faces=faces.copy(), process=False,
                           face_colors=colors.copy())
    scene_id = navigation.get("scene_id", "lab_room_avoidance") if avoidance_scene else "lab_room"
    mesh.metadata.update(source=scene_id, static_collision=True,
                         geometry_and_collision_identical=True)
    cfg._cell_map = cells
    cfg._navigation_metadata = {
        "cell_size": CELL_SIZE, "border": BORDER, "full_size": FULL_SIZE,
        **grid,
        "stair_flights": navigation["stair_flights"], "routes": navigation["routes"],
        "module_bounds": [dict(name=name, bounds=(group["min_m"][0], group["max_m"][0],
                                                  group["min_m"][1], group["max_m"][1]))
                          for name, group in metadata.get("stair_groups", {}).items()],
        "scene_id": scene_id, "training": True,
    }
    if avoidance_scene:
        cfg._navigation_metadata.update(
            task_mode="avoidance_only",
            force_bypass_prims=tuple(navigation["force_bypass_prims"]),
            avoidance_obstacle_groups=navigation["avoidance_obstacle_groups"],
            forced_bypass_obstacle_groups=tuple(group["id"] for group in navigation["avoidance_obstacle_groups"]),
        )
    if getattr(cfg, "low_obstacle_navigation", False):
        polygons, low_polygons, groups, clearance_mask = _load_obstacle_navigation(
            str(room_dir), include_non_gate=bool(getattr(cfg, "avoidance_only", False)))
        cfg._navigation_metadata.update(
            obstacle_polygons=polygons, low_obstacle_polygons=low_polygons,
            low_obstacle_groups=groups, obstacle_clearance_mask=clearance_mask,
            obstacle_clearance_parameters=dict(
                low_height_limit_m=0.35, low_clearance_m=0.375, other_clearance_m=0.275,
                cell_circumradius_m=CELL_SIZE * np.sqrt(2) / 2,
                clearance_applied_to="graph_safe_mask_once",
            ),
        )
        if avoidance_scene:
            cfg._navigation_metadata["obstacle_clearance_parameters"].update(
                forced_bypass_clearance_m=0.375,
                forced_bypass_primitive_count=len(navigation["force_bypass_prims"]),
            )
    cfg._pillar_footprints = np.empty((0, 6), dtype=np.float32)
    return [mesh], np.array((FULL_SIZE / 2, FULL_SIZE / 2, 0.0))
