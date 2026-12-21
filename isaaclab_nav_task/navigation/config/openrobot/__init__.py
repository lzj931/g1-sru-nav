# Copyright (c) 2022-2025, Fan Yang and Per Frivik, ETH Zurich.
# All rights reserved.
#
# SPDX-License-Identifier: MIT

"""Gym registrations for OpenRobot navigation tasks."""

import gymnasium as gym

from . import agents, navigation_env_cfg


gym.register(
    id="Isaac-Nav-PPO-OpenRobot-v0",
    entry_point="isaaclab_nav_task.navigation:NavigationEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": navigation_env_cfg.OpenRobotNavigationEnvCfg,
        "rsl_rl_cfg_entry_point": agents.rsl_rl_cfg.OpenRobotNavPPORunnerCfg,
    },
)

gym.register(
    id="Isaac-Nav-PPO-OpenRobot-Play-v0",
    entry_point="isaaclab_nav_task.navigation:NavigationEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": navigation_env_cfg.OpenRobotNavigationEnvCfg_PLAY,
        "rsl_rl_cfg_entry_point": agents.rsl_rl_cfg.OpenRobotNavPPORunnerCfg,
    },
)

gym.register(
    id="Isaac-Nav-PPO-OpenRobot-Dev-v0",
    entry_point="isaaclab_nav_task.navigation:NavigationEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": navigation_env_cfg.OpenRobotNavigationEnvCfg_DEV,
        "rsl_rl_cfg_entry_point": agents.rsl_rl_cfg.OpenRobotNavPPORunnerDevCfg,
    },
)


__all__ = []
