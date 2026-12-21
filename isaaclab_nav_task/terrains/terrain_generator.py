"""Cell-map aware TerrainGenerator.

Standard Isaac Lab ``TerrainGenerator`` throws away the per-sub-terrain cfg copy
after meshing, so the ``_cell_map`` that ``generate_subterrain`` stashes on it is
lost. This subclass captures that cell map for each ``(row, col)`` and packs them
directly into a single ``(num_rows, num_cols, H, W)`` array, surfaced on the
*shared* terrain-generator cfg as ``cell_maps`` for the importer to lift.

Why on the cfg object (option b, no global state): Isaac Lab's ``TerrainImporter``
constructs ``cfg.terrain_generator.class_type`` as a local variable in
``__init__`` and does not keep a reference to it -- but it *does* hold the same
cfg object via ``importer.cfg.terrain_generator``. Because ``generator.cfg is
importer.cfg.terrain_generator``, writing the packed array onto ``self.cfg`` here
makes it readable from :class:`TerrainImporterWithCellMap` without any
module-level shared storage or monkey-patching. The importer lifts it and
immediately strips it back off the cfg (it is runtime data, not config).
"""

import numpy as np
import trimesh

from isaaclab.terrains import TerrainGenerator


class TerrainGeneratorWithCellMap(TerrainGenerator):
    def __init__(self, cfg, device="cpu"):
        self._pending_cell_map = None  # cell map of the sub-terrain currently being meshed
        self._pending_pillar_footprints = None
        self._pending_navigation_metadata = None
        self._rough_preview_metadata = None
        self._cell_maps = None  # (num_rows, num_cols, H, W), allocated on first cell map
        self._pillar_footprints = None  # per-(row,col) arrays of pillar boxes: (cell_i, cell_j, cx, cy, w, d)
        super().__init__(cfg, device)
        # Surface the packed array on the shared cfg for the importer to lift.
        self.cfg.cell_maps = self._cell_maps
        self.cfg.pillar_footprints = self._pillar_footprints
        self.cfg.rough_preview_metadata = self._rough_preview_metadata

    def _get_terrain_mesh(self, difficulty, cfg):
        # Mirror Isaac Lab's _get_terrain_mesh, but grab cfg._cell_map off the copy
        # that the sub-terrain function writes to (the base impl discards this copy).
        # NOTE: deliberately omits the base impl's disk-cache / rng-spawn branches;
        # the active cfg runs with use_cache=False and seed=None, and the sub-terrain
        # function samples from np.random rather than cfg.rng.
        cfg = cfg.copy()
        cfg.difficulty = float(difficulty)
        cfg.seed = self.cfg.seed
        if getattr(cfg, "randomize_per_tile", False):
            cfg.seed = int(self.np_rng.integers(0, 2**31 - 1))

        meshes, origin = cfg.function(difficulty, cfg)
        self._pending_cell_map = getattr(cfg, "_cell_map", None)
        self._pending_pillar_footprints = getattr(cfg, "_pillar_footprints", None)
        self._pending_navigation_metadata = getattr(cfg, "_navigation_metadata", None)
        # All sub-terrains in this pipeline are cell-map based: the function must publish its
        # blueprint via `cfg._cell_map = cell_map` (that is what the goal sampler reads). Fail
        # loudly here rather than silently dropping the tile's cell map downstream.
        if self._pending_cell_map is None:
            fn_name = getattr(cfg.function, "__name__", repr(cfg.function))
            raise ValueError(
                f"Sub-terrain function {fn_name!r} produced no cell map: it must set "
                "`cfg._cell_map = cell_map` before returning."
            )

        if not isinstance(meshes, list):
            meshes = [meshes]
        mesh = trimesh.util.concatenate(meshes)

        # Center the sub-terrain mesh on its own origin (matches base behaviour).
        transform = np.eye(4)
        transform[0:2, -1] = -cfg.size[0] * 0.5, -cfg.size[1] * 0.5
        mesh.apply_transform(transform)
        return mesh, origin + transform[0:3, -1]

    def _add_sub_terrain(self, mesh, origin, row, col, sub_cfg):
        cell_map = self._pending_cell_map
        pillar_footprints = self._pending_pillar_footprints
        navigation_metadata = self._pending_navigation_metadata
        self._pending_cell_map = None
        self._pending_pillar_footprints = None
        self._pending_navigation_metadata = None
        if navigation_metadata is not None:
            if self._rough_preview_metadata is None:
                self._rough_preview_metadata = [None] * (self.cfg.num_rows * self.cfg.num_cols)
            self._rough_preview_metadata[row * self.cfg.num_cols + col] = navigation_metadata
        if cell_map is not None:
            if self._cell_maps is None:
                self._cell_maps = np.full(
                    (self.cfg.num_rows, self.cfg.num_cols, *cell_map.shape), -1, dtype=cell_map.dtype
                )
            self._cell_maps[row, col] = cell_map
            if self._pillar_footprints is None:
                self._pillar_footprints = [
                    [np.empty((0, 6), dtype=np.float32) for _ in range(self.cfg.num_cols)]
                    for _ in range(self.cfg.num_rows)
                ]
            if pillar_footprints is not None:
                self._pillar_footprints[row][col] = np.asarray(pillar_footprints, dtype=np.float32).reshape(-1, 6)
        super()._add_sub_terrain(mesh, origin, row, col, sub_cfg)
