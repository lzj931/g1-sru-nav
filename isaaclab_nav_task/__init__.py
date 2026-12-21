# Copyright (c) 2022-2025, Fan Yang and Per Frivik, ETH Zurich.
# All rights reserved.
#
# SPDX-License-Identifier: MIT

"""
Isaac Lab Navigation Tasks extension.

This extension provides navigation tasks for robot learning with visual perception.

On import, this module:
1. Registers navigation task environments

Terrain cell maps are captured via the ``TerrainGeneratorWithCellMap`` /
``TerrainImporterWithCellMap`` subclasses (see :mod:`.terrains`), so no
monkey-patching of Isaac Lab's terrain system is required.
"""

import os
import tomllib

# Conveniences to other module directories via relative paths
ISAACLAB_NAV_TASKS_EXT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../"))
"""Path to the extension source directory."""

with open(os.path.join(ISAACLAB_NAV_TASKS_EXT_DIR, "config", "extension.toml"), "rb") as extension_file:
    ISAACLAB_NAV_TASKS_METADATA = tomllib.load(extension_file)
"""Extension metadata dictionary parsed from the extension.toml file."""

# Configure the module-level variables
__version__ = ISAACLAB_NAV_TASKS_METADATA["package"]["version"]

##
# Export terrain types for convenient access.
##

from .terrains import TerrainImporterWithCellMap
from .terrains.terrain_generator_cfg import TERRAIN_GENERATOR_CFG

##
# Register Gym environments.
##

from isaaclab_tasks.utils import import_packages

# The blacklist is used to prevent importing configs from sub-packages
_BLACKLIST_PKGS = ["utils", "terrains"]
# Import all configs in this package
import_packages(__name__, _BLACKLIST_PKGS)
