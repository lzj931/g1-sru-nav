"""Gym registrations for Unitree G1 navigation tasks."""

import gymnasium as gym

from . import agents, navigation_env_cfg


gym.register(
    id="Isaac-Nav-PPO-G1-v0",
    entry_point="isaaclab_nav_task.navigation:NavigationEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": navigation_env_cfg.G1NavigationEnvCfg,
        "rsl_rl_cfg_entry_point": agents.rsl_rl_cfg.G1NavPPORunnerCfg,
    },
)

gym.register(
    id="Isaac-Nav-PPO-G1-Play-v0",
    entry_point="isaaclab_nav_task.navigation:NavigationEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": navigation_env_cfg.G1NavigationEnvCfg_PLAY,
        "rsl_rl_cfg_entry_point": agents.rsl_rl_cfg.G1NavPPORunnerCfg,
    },
)

gym.register(
    id="Isaac-Nav-PPO-G1-Dev-v0",
    entry_point="isaaclab_nav_task.navigation:NavigationEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": navigation_env_cfg.G1NavigationEnvCfg_DEV,
        "rsl_rl_cfg_entry_point": agents.rsl_rl_cfg.G1NavPPORunnerDevCfg,
    },
)

# ---------------------------------------------------------------------------
# Privileged teacher with waypoint path observations and egocentric depth.
# ---------------------------------------------------------------------------
gym.register(
    id="Isaac-Nav-PPO-G1-Teacher-v0",
    entry_point="isaaclab_nav_task.navigation:NavigationEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": navigation_env_cfg.G1NavigationTeacherEnvCfg,
        "rsl_rl_cfg_entry_point": agents.rsl_rl_cfg.G1NavTeacherPPORunnerCfg,
    },
)

gym.register(
    id="Isaac-Nav-PPO-G1-Teacher-Play-v0",
    entry_point="isaaclab_nav_task.navigation:NavigationEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": navigation_env_cfg.G1NavigationTeacherEnvCfg_PLAY,
        "rsl_rl_cfg_entry_point": agents.rsl_rl_cfg.G1NavTeacherPPORunnerCfg,
    },
)

gym.register(
    id="Isaac-Nav-PPO-G1-Teacher-Dev-v0",
    entry_point="isaaclab_nav_task.navigation:NavigationEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": navigation_env_cfg.G1NavigationTeacherEnvCfg_DEV,
        "rsl_rl_cfg_entry_point": agents.rsl_rl_cfg.G1NavTeacherPPORunnerDevCfg,
    },
)

gym.register(
    id="Isaac-Nav-PPO-G1-Teacher-LegacyReset-v0",
    entry_point="isaaclab_nav_task.navigation:NavigationEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": navigation_env_cfg.G1NavigationTeacherEnvCfg,
        "rsl_rl_cfg_entry_point": agents.rsl_rl_cfg.G1NavTeacherLegacyResetPPORunnerCfg,
    },
)

gym.register(
    id="Isaac-Nav-PPO-G1-Teacher-LegacyReset-Dev-v0",
    entry_point="isaaclab_nav_task.navigation:NavigationEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": navigation_env_cfg.G1NavigationTeacherEnvCfg_DEV,
        "rsl_rl_cfg_entry_point": agents.rsl_rl_cfg.G1NavTeacherLegacyResetPPORunnerDevCfg,
    },
)

# ---------------------------------------------------------------------------
# Privileged teacher -> deployable deterministic SRU student distillation.
# ---------------------------------------------------------------------------
gym.register(
    id="Isaac-Nav-Distill-G1-v0",
    entry_point="isaaclab_nav_task.navigation:NavigationEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": navigation_env_cfg.G1NavigationDistillEnvCfg,
        "rsl_rl_cfg_entry_point": agents.rsl_rl_cfg.G1NavDistilledStudentRunnerCfg,
        "teacher_rsl_rl_cfg_entry_point": agents.rsl_rl_cfg.G1NavTeacherPPORunnerCfg,
        "distill_cfg_entry_point": agents.rsl_rl_cfg.G1NavDeterministicDistillationCfg,
    },
)

gym.register(
    id="Isaac-Nav-Distill-G1-Dev-v0",
    entry_point="isaaclab_nav_task.navigation:NavigationEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": navigation_env_cfg.G1NavigationDistillEnvCfg_DEV,
        "rsl_rl_cfg_entry_point": agents.rsl_rl_cfg.G1NavDistilledStudentRunnerCfg,
        "teacher_rsl_rl_cfg_entry_point": agents.rsl_rl_cfg.G1NavTeacherPPORunnerCfg,
        "distill_cfg_entry_point": agents.rsl_rl_cfg.G1NavDeterministicDistillationCfg,
    },
)

gym.register(
    id="Isaac-Nav-Distilled-G1-Play-v0",
    entry_point="isaaclab_nav_task.navigation:NavigationEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": navigation_env_cfg.G1NavigationEnvCfg_PLAY,
        "rsl_rl_cfg_entry_point": agents.rsl_rl_cfg.G1NavDistilledStudentRunnerCfg,
    },
)
