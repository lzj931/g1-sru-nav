# Copyright (c) 2022-2025, Fan Yang and Per Frivik, ETH Zurich.
# All rights reserved.
#
# SPDX-License-Identifier: MIT

"""Navigation SE2 action term for hierarchical control."""
from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers.action_manager import ActionTerm
from isaaclab.utils.assets import check_file_path, read_file

if TYPE_CHECKING:
    from .navigation_se2_actions_cfg import PerceptiveNavigationSE2ActionCfg


class PerceptiveNavigationSE2Action(ActionTerm):
    """Actions to navigate a robot using hierarchical control with a pre-trained locomotion policy."""

    cfg: PerceptiveNavigationSE2ActionCfg
    _env: ManagerBasedRLEnv

    def __init__(self, cfg: PerceptiveNavigationSE2ActionCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        # Check if policy file exists
        if not check_file_path(cfg.low_level_policy_file):
            raise FileNotFoundError(f"Policy file '{cfg.low_level_policy_file}' does not exist.")
        # Load pre-trained locomotion policy
        file_bytes = read_file(self.cfg.low_level_policy_file)
        self.low_level_policy = torch.jit.load(file_bytes, map_location=self.device)
        self.low_level_policy.eval()
        self._low_level_policy_reset = getattr(self.low_level_policy, "reset", None)
        reset_schema = getattr(self._low_level_policy_reset, "schema", None)
        self._low_level_policy_reset_takes_dones = (
            reset_schema is not None and len(reset_schema.arguments) == 2
        )

        # prepare joint position actions
        self.low_level_position_action_term: ActionTerm = self.cfg.low_level_position_action.class_type(cfg.low_level_position_action, env)
        self.low_level_velocity_action_term: ActionTerm = self.cfg.low_level_velocity_action.class_type(cfg.low_level_velocity_action, env)

        # prepare buffers
        self._action_dim = 3  # [vx, vy, omega]

        # set up buffers
        self._init_buffers()

        # Low-pass filter state for velocity commands
        self._prev_filtered_velocity_commands = torch.zeros((self.num_envs, self._action_dim), device=self.device)
        self._low_pass_alpha = self.cfg.low_pass_filter_alpha if hasattr(self.cfg, 'low_pass_filter_alpha') else 0.8
        self._enable_low_pass_filter = self.cfg.enable_low_pass_filter if hasattr(self.cfg, 'enable_low_pass_filter') else True
        # Per-environment per-dimension alpha values (initialized to default, can be randomized per episode)
        # Shape: [num_envs, action_dim] where action_dim = 3 (vx, vy, omega)
        self._per_env_per_dim_low_pass_alpha = torch.full((self.num_envs, self._action_dim), self._low_pass_alpha, device=self.device)


    """
    Properties.
    """

    @property
    def action_dim(self) -> int:
        return self._action_dim

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw_navigation_velocity_actions

    @property
    def processed_actions(self) -> torch.Tensor:
        return self._processed_navigation_velocity_actions

    @property
    def filtered_velocity_commands(self) -> torch.Tensor:
        """Get the current filtered (smoothed) velocity commands."""
        return self._prev_filtered_velocity_commands

    @property
    def low_pass_alpha_values(self) -> torch.Tensor:
        """Get the current per-environment per-dimension low-pass filter alpha values.

        Returns:
            torch.Tensor: Alpha values with shape [num_envs, action_dim] where:
                - action_dim = 3 for [vx, vy, omega]
                - Each environment can have different alpha values for each command dimension
        """
        return self._per_env_per_dim_low_pass_alpha

    @property
    def low_level_actions(self) -> torch.Tensor:
        return torch.cat((self._low_level_position_actions, self._low_level_velocity_actions), dim=1)

    @property
    def low_level_position_actions(self) -> torch.Tensor:
        return self._low_level_position_actions

    @property
    def prev_low_level_position_actions(self) -> torch.Tensor:
        return self._prev_low_level_position_actions

    @property
    def low_level_velocity_actions(self) -> torch.Tensor:
        return self._low_level_velocity_actions

    @property
    def prev_low_level_velocity_actions(self) -> torch.Tensor:
        return self._prev_low_level_velocity_actions

    """
    Operations.
    """

    def apply_low_pass_filter(self, velocity_commands: torch.Tensor) -> torch.Tensor:
        """Apply low-pass filter to velocity commands for smoother locomotion.

        The low-pass filter implements exponential smoothing:
        filtered_cmd(t) = alpha * filtered_cmd(t-1) + (1 - alpha) * new_cmd(t)

        Where alpha is the smoothing factor:
        - alpha = 0.0: No smoothing (pass through)
        - alpha = 1.0: Maximum smoothing (no change)
        - alpha = 0.8: Good balance for locomotion (default)

        This implementation supports per-environment per-dimension alpha values, allowing:
        - Different smoothing for vx, vy, and omega in each environment
        - Independent control over linear and angular velocity response

        Args:
            velocity_commands (torch.Tensor): Raw velocity commands [num_envs, 3] (vx, vy, omega)

        Returns:
            torch.Tensor: Filtered velocity commands with same shape as input
        """
        if not self._enable_low_pass_filter:
            return velocity_commands

        # Use per-environment per-dimension alpha values for filtering
        # Shape: [num_envs, action_dim] - already matches velocity_commands shape
        alpha_values = self._per_env_per_dim_low_pass_alpha

        # Apply exponential smoothing (low-pass filter) with per-environment per-dimension alpha
        filtered_commands = (
            alpha_values * self._prev_filtered_velocity_commands
            + (1.0 - alpha_values) * velocity_commands
        )

        # Update previous filtered commands for next iteration
        self._prev_filtered_velocity_commands.copy_(filtered_commands)

        return filtered_commands

    @staticmethod
    def _project_vx_exclusive(velocity_commands: torch.Tensor) -> torch.Tensor:
        """Project commands onto either ``vx`` mode or the ``vy``/``omega`` mode."""
        abs_commands = velocity_commands.abs()
        vx_mode = (abs_commands[:, 0] >= abs_commands[:, 1]) & (
            abs_commands[:, 0] >= abs_commands[:, 2]
        )

        projected_commands = velocity_commands.clone()
        projected_commands[:, 0] = torch.where(
            vx_mode,
            velocity_commands[:, 0],
            torch.zeros_like(velocity_commands[:, 0]),
        )
        projected_commands[:, 1:] = torch.where(
            vx_mode.unsqueeze(1),
            torch.zeros_like(velocity_commands[:, 1:]),
            velocity_commands[:, 1:],
        )
        return projected_commands

    def process_actions(self, actions):
        """Process low-level navigation actions. This function is called with a frequency of 10Hz.

        Args:
            actions (torch.Tensor): The low-level navigation actions.
        """
        # Store the raw low-level navigation actions
        self._raw_navigation_velocity_actions[:] = actions
        # Apply the affine transformations
        if not self.cfg.use_raw_actions:
            self._processed_navigation_velocity_actions = (
                self._raw_navigation_velocity_actions * self._scale + self._offset
            )
        else:
            self._processed_navigation_velocity_actions[:] = self._raw_navigation_velocity_actions

        if self.cfg.policy_distr_type == "gaussian":
            # scale the actions to the range [-1, 1] for gaussian distribution
            self._processed_navigation_velocity_actions = torch.tanh(self._processed_navigation_velocity_actions)
        elif self.cfg.policy_distr_type == "beta":
            # scale the actions to the range [-1, 1] for beta distribution
            self._processed_navigation_velocity_actions = (self._processed_navigation_velocity_actions - 0.5) * 2.0
        else:
            raise ValueError(f"Unknown policy distribution type: {self.cfg.policy_distr_type}")

        # Read base velocity from the articulation instead of assuming that the first
        # low-level observation term is base linear velocity. Some locomotion policies
        # (including OpenRobot) intentionally omit it from their observation vector.
        base_lin_vel = self._asset.data.root_lin_vel_b
        vel_xyz = base_lin_vel.norm(dim=1, keepdim=True)

        # [vx, vy, omega]
        self._processed_navigation_velocity_actions = (self._processed_navigation_velocity_actions + vel_xyz * self._policy_bias) * self._policy_scaling

        # Keep the command inside the range covered by the locomotion policy's
        # training distribution. Clipping before filtering also keeps the filter
        # state inside that range.
        if self.cfg.low_level_command_clip is not None:
            self._processed_navigation_velocity_actions.clamp_(
                min=-self.cfg.low_level_command_clip,
                max=self.cfg.low_level_command_clip,
            )

        # Apply low-pass filter to smooth velocity commands and add delay effect
        self._processed_navigation_velocity_actions = self.apply_low_pass_filter(self._processed_navigation_velocity_actions)

        # Enforce the constraint after domain randomization and filtering so
        # neither bias nor filter history can reintroduce vx+vy or vx+omega.
        if self.cfg.enforce_vx_exclusive_mode:
            self._processed_navigation_velocity_actions = self._project_vx_exclusive(
                self._processed_navigation_velocity_actions
            )
            # Keep filter memory consistent with the command actually executed.
            self._prev_filtered_velocity_commands.copy_(
                self._processed_navigation_velocity_actions
            )

        # Apply the lateral constraint last so filtering, bias, and action
        # projection cannot reintroduce a non-zero vy command.
        if self.cfg.force_zero_vy:
            self._processed_navigation_velocity_actions[:, 1] = 0.0
            self._prev_filtered_velocity_commands[:, 1] = 0.0

        # Stop the command as soon as the robot enters the goal radius. Clear
        # the filter state too, otherwise its history can produce residual
        # velocity on the following step.
        if self.cfg.stop_at_goal:
            goal_command = self._env.command_manager._terms[self.cfg.goal_command_name]
            goal_xy_error = torch.linalg.vector_norm(
                goal_command._get_unscaled_command()[:, :2], dim=1
            )
            at_goal = goal_xy_error <= self.cfg.goal_distance_threshold
            self._processed_navigation_velocity_actions[at_goal] = 0.0
            self._prev_filtered_velocity_commands[at_goal] = 0.0

    @torch.inference_mode()
    def apply_actions(self):
        """Apply low-level actions for the simulator to the physics engine. This functions is called with the
        simulation frequency of 200Hz. Since low-level locomotion runs at 50Hz, we need to decimate the actions."""

        if self._counter % self.cfg.low_level_decimation == 0:
            self._counter = 0
            self._prev_low_level_position_actions[:] = self._low_level_position_actions.clone()
            self._prev_low_level_velocity_actions[:] = self._low_level_velocity_actions.clone()

            # Get low level actions from low level policy
            actions_phase = self.low_level_policy(
                self._env.observation_manager.compute_group(group_name=self.cfg.observation_group)
            )

            if self.cfg.low_level_action_clip is not None:
                actions_phase = torch.clamp(
                    actions_phase,
                    min=-self.cfg.low_level_action_clip,
                    max=self.cfg.low_level_action_clip,
                )

            expected_action_dim = (
                self.low_level_position_action_term.action_dim + self.low_level_velocity_action_term.action_dim
            )
            if actions_phase.ndim != 2 or actions_phase.shape != (self.num_envs, expected_action_dim):
                raise RuntimeError(
                    "Low-level policy output shape mismatch: "
                    f"expected ({self.num_envs}, {expected_action_dim}), got {tuple(actions_phase.shape)}."
                )

            # Process actions and bring them in the right order
            self._low_level_position_actions[:] = actions_phase[:, :self.low_level_position_action_term.action_dim]
            self._low_level_velocity_actions[:] = actions_phase[:, self.low_level_position_action_term.action_dim:]

            # Process low level actions
            self.low_level_position_action_term.process_actions(self._low_level_position_actions)
            self.low_level_velocity_action_term.process_actions(self._low_level_velocity_actions)

        # Apply low level actions
        self.low_level_position_action_term.apply_actions()
        self.low_level_velocity_action_term.apply_actions()
        self._counter += 1

    def reset(self, env_ids=None):
        """Reset hierarchical action state for the selected environments."""
        if env_ids is None:
            env_ids = slice(None)

        self._raw_navigation_velocity_actions[env_ids] = 0.0
        self._processed_navigation_velocity_actions[env_ids] = 0.0
        self._prev_filtered_velocity_commands[env_ids] = 0.0
        self._low_level_position_actions[env_ids] = 0.0
        self._low_level_velocity_actions[env_ids] = 0.0
        self._prev_low_level_position_actions[env_ids] = 0.0
        self._prev_low_level_velocity_actions[env_ids] = 0.0
        self.low_level_position_action_term.reset(env_ids=env_ids)
        self.low_level_velocity_action_term.reset(env_ids=env_ids)

        # Support both recurrent policies with reset(dones) and stateless
        # policies such as OpenRobot's exported controller with reset().
        if self._low_level_policy_reset is not None:
            if self._low_level_policy_reset_takes_dones:
                dones = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
                dones[env_ids] = True
                self._low_level_policy_reset(dones)
            else:
                self._low_level_policy_reset()

        # Force a fresh low-level policy evaluation before targets are applied again.
        self._counter = 0

    def reset_low_pass_filter(self, env_ids: torch.Tensor):
        """Reset low-pass filter state for specified environments.

        Args:
            env_ids: Environment indices to reset.
        """
        self._prev_filtered_velocity_commands[env_ids] = 0.0

    """
    Helper functions
    """

    def _init_buffers(self):
        # Prepare buffers
        self._raw_navigation_velocity_actions = torch.zeros(self.num_envs, self._action_dim, device=self.device)
        self._processed_navigation_velocity_actions = torch.zeros((self.num_envs, self._action_dim), device=self.device)
        self._low_level_position_actions = torch.zeros(self.num_envs, self.low_level_position_action_term.action_dim, device=self.device)
        self._low_level_velocity_actions = torch.zeros(self.num_envs, self.low_level_velocity_action_term.action_dim, device=self.device)
        self._prev_low_level_position_actions = torch.zeros_like(self._low_level_position_actions)
        self._prev_low_level_velocity_actions = torch.zeros_like(self._low_level_velocity_actions)
        self._low_level_step_dt = self.cfg.low_level_decimation * self._env.physics_dt
        self._counter = 0
        self._scale = torch.tensor(self.cfg.scale, device=self.device)
        self._offset = torch.tensor(self.cfg.offset, device=self.device)
        self._policy_scaling = torch.tensor(self.cfg.policy_scaling, device=self.device).repeat(self.num_envs, 1)
        self._policy_bias = torch.zeros(self.num_envs, self._action_dim, device=self.device)
