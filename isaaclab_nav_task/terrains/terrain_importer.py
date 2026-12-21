"""Terrain importer glue for cell-map terrains."""

from __future__ import annotations

import torch
from isaaclab.terrains import TerrainImporter


class TerrainImporterWithCellMap(TerrainImporter):
    """TerrainImporter that exposes generated cell maps."""

    def _compute_env_origins_curriculum(self, num_envs, origins):
        result = super()._compute_env_origins_curriculum(num_envs, origins)
        weights = getattr(self.cfg.terrain_generator, "environment_column_weights", None)
        if weights is not None:
            weights = torch.as_tensor(weights, dtype=torch.float64, device=self.device)
            if len(weights) != origins.shape[1] or bool((weights < 0).any()) or weights.sum() <= 0:
                raise ValueError("Invalid mixed-terrain environment column weights.")
            boundaries = torch.cat((weights.new_zeros(1), (weights / weights.sum()).cumsum(0)))
            counts = (boundaries * num_envs).round().long().diff()
            self.terrain_types = torch.repeat_interleave(torch.arange(len(weights), device=self.device), counts)
            result[:] = origins[self.terrain_levels, self.terrain_types]
            print(f"[Terrain mix] environments per atlas column: {counts.cpu().tolist()}")
        return result

    def __init__(self, cfg):
        self._cell_maps = None
        self._pillar_footprints = None
        self._rough_preview_metadata = None
        super().__init__(cfg)

        if self.cfg.terrain_type == "generator" and self.cfg.terrain_generator is not None:
            # The generator packs the per-(row,col) cell maps into a single array and stashes
            # it on the cfg purely as a transport channel. Lift it onto this instance and strip
            # it back off the cfg -- it is runtime data, not config, and leaving a raw ndarray
            # on the cfg would bloat/break cfg serialization.
            self._cell_maps = getattr(self.cfg.terrain_generator, "cell_maps", None)
            self._pillar_footprints = getattr(self.cfg.terrain_generator, "pillar_footprints", None)
            self._rough_preview_metadata = getattr(self.cfg.terrain_generator, "rough_preview_metadata", None)
            if hasattr(self.cfg.terrain_generator, "cell_maps"):
                delattr(self.cfg.terrain_generator, "cell_maps")
            if hasattr(self.cfg.terrain_generator, "pillar_footprints"):
                delattr(self.cfg.terrain_generator, "pillar_footprints")
            if hasattr(self.cfg.terrain_generator, "rough_preview_metadata"):
                delattr(self.cfg.terrain_generator, "rough_preview_metadata")

    @property
    def rough_preview_metadata(self):
        """Optional preview-only surface/route metadata, in row-major tile order."""
        return self._rough_preview_metadata

    @property
    def cell_maps(self):
        """Packed per-sub-terrain cell maps.

        Shape ``(num_rows, num_cols, H, W)`` of cell-type enumerations
        (see :data:`TERRAIN_DATA.CELL_ENUMERATION`), or ``None`` when no
        cell-map terrain was generated.
        """
        return self._cell_maps

    @property
    def pillar_footprints(self):
        """Per-sub-terrain pillar box footprints, or ``None`` when unavailable.

        Each populated entry is an ``(N, 6)`` array with rows
        ``(cell_i, cell_j, cx, cy, w, d)``. ``cx/cy/w/d`` are metres in the pillar cell's
        local frame, before the cell is placed into sub-terrain-local coordinates.
        """
        return self._pillar_footprints
