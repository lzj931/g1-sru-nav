"""Reproducible seeding for the data-generation pipeline.

The nav terrain's sub-terrain functions draw from the **global** ``np.random`` stream
(Isaac Lab's ``TerrainGenerator`` only seeds a private ``np_rng`` that these functions
don't use -- see ``terrain_generator.py``). So the lever that actually makes the
generated ``cell_maps`` reproducible is seeding global ``np.random`` *before* the env is
built. Both the bake script and any data-generation rollout must call :func:`seed_everything`
with the **same** seed right before ``gym.make`` so the cache lines up with the terrain the
robot actually walks on.

Deliberately NOT changing ``TERRAIN_GENERATOR_CFG.seed`` (still ``None``): that is shared
with training, which wants terrain variety. Determinism is opt-in, per script.
"""

from __future__ import annotations

import random

import numpy as np


def seed_everything(seed: int) -> None:
    """Seed ``random`` / ``numpy`` / ``torch`` for a reproducible terrain + rollout."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
