"""G1 navigation action term backed by a frozen depth-conditioned locomotion policy."""

from __future__ import annotations

import re
import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

import torch
import torch.nn.functional as F

from .stair_velocity import StairVelocityConfig, StairVelocityGovernor
from ..navigation_contract import NavigationContract, NavigationContractConfig

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers.action_manager import ActionTerm
from isaaclab.utils.assets import check_file_path, read_file

if TYPE_CHECKING:
    from .g1_navigation_se2_actions_cfg import G1NavigationSE2ActionCfg


class G1NavigationSE2Action(ActionTerm):
    """Convert high-level SE(2) velocity actions into 29 G1 joint position targets."""

    cfg: G1NavigationSE2ActionCfg
    _env: ManagerBasedRLEnv

    def __init__(self, cfg: G1NavigationSE2ActionCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        if not check_file_path(cfg.low_level_policy_file):
            raise FileNotFoundError(f"Policy file '{cfg.low_level_policy_file}' does not exist.")
        if cfg.low_level_policy_sha256 is not None:
            if hashlib.sha256(Path(cfg.low_level_policy_file).read_bytes()).hexdigest() != cfg.low_level_policy_sha256:
                raise ValueError("Frozen locomotion model SHA256 mismatch")
        self.low_level_policy = torch.jit.load(read_file(cfg.low_level_policy_file), map_location=self.device)
        self.low_level_policy.eval()
        for parameter in self.low_level_policy.parameters():
            parameter.requires_grad_(False)

        self.low_level_position_action_term: ActionTerm = cfg.low_level_position_action.class_type(
            cfg.low_level_position_action, env
        )
        self._uses_depth = cfg.locomotion_profile != "dd_gait"
        self._depth_camera = env.scene[cfg.depth_sensor_name] if self._uses_depth else None
        self._action_dim = 3
        self._init_buffers()
        self._dd_gait_history = None
        if not self._uses_depth:
            from .dd_gait_observations import DDGaitObservationHistory, DD_GAIT_JOINT_NAMES
            if self._asset.num_joints != 29 or self.low_level_position_action_term.action_dim != 29:
                raise ValueError("dd_gait requires all 29 G1 joints")
            if (tuple(self._asset.joint_names) != DD_GAIT_JOINT_NAMES
                    or self.low_level_position_action_term._joint_names != self._asset.joint_names):
                raise ValueError("G1 observation/action joint order differs from dd_gait training")
            manifest = json.loads(Path(cfg.low_level_manifest_file).read_text())
            expected = torch.tensor(manifest["contract"]["joint_default_positions"], device=self.device)
            if not torch.allclose(self._asset.data.default_joint_pos[0], expected, atol=1e-6, rtol=0):
                raise ValueError("G1 default joint positions differ from dd_gait training")
            if not bool((self._asset.data.default_joint_vel == 0).all()):
                raise ValueError("dd_gait requires zero default joint velocities")
            self._dd_gait_history = DDGaitObservationHistory(
                self.num_envs, self.device, env.physics_dt * cfg.low_level_decimation)
        stair_cfg = StairVelocityConfig(
            enabled=cfg.stair_velocity_enabled,
            target_vx=cfg.stair_velocity_target_vx,
            max_accel_vx=cfg.stair_velocity_max_accel_vx,
            exit_confirm_steps=cfg.stair_velocity_exit_confirm_steps,
            max_abs_vy=cfg.stair_velocity_max_abs_vy,
            max_abs_wz=cfg.stair_velocity_max_abs_wz,
        )
        if stair_cfg.enabled:
            if not callable(cfg.stair_velocity_region_provider):
                raise ValueError("Stair velocity mode requires a current-pose region provider.")
            if not cfg.command_min[0] <= stair_cfg.target_vx <= cfg.command_max[0]:
                raise ValueError("Stair target vx is outside the low-level command limits.")
        self._stair_velocity_governor = StairVelocityGovernor(
            self.num_envs, stair_cfg, backend="torch", device=self.device
        )
        self.simple_navigation_controller = (NavigationContract(
            self.num_envs, NavigationContractConfig(**(cfg.simple_navigation_contract or {})),
            backend="torch", device=self.device) if cfg.simple_navigation_enabled else None)
        self.simple_previous_command = torch.zeros((self.num_envs, 3), device=self.device)
        self._joint_action_clip = None
        if cfg.low_level_action_clip is not None:
            clips = []
            for name in self.low_level_position_action_term._joint_names:
                clips.append(
                    next(
                        (value for pattern, value in cfg.low_level_action_clip.items() if re.fullmatch(pattern, name)),
                        cfg.low_level_action_clip_default,
                    )
                )
            self._joint_action_clip = torch.tensor(clips, device=self.device)

        self._prev_filtered_velocity_commands = torch.zeros((self.num_envs, self._action_dim), device=self.device)
        self._per_env_per_dim_low_pass_alpha = torch.full(
            (self.num_envs, self._action_dim), cfg.low_pass_filter_alpha, device=self.device
        )
        kernel_1d = torch.tensor([0.27406862, 0.45186276, 0.27406862], device=self.device)
        self._depth_blur_kernel = torch.outer(kernel_1d, kernel_1d).view(1, 1, 3, 3)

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
        return self._prev_filtered_velocity_commands

    @property
    def stair_velocity_governor(self):
        """Mode/entry diagnostics, independent of the actor observation."""
        return self._stair_velocity_governor

    @property
    def low_pass_alpha_values(self) -> torch.Tensor:
        return self._per_env_per_dim_low_pass_alpha

    @property
    def low_level_actions(self) -> torch.Tensor:
        return self._low_level_position_actions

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
        return self._low_level_velocity_actions

    @property
    def low_level_depth_latent(self) -> torch.Tensor:
        return self._low_level_depth_latent

    @torch.inference_mode()
    def set_navigation_hold(self, hold: bool, env_ids: Sequence[int] | None = None) -> None:
        """Override NAV with zero physical velocity while locomotion keeps running."""
        if env_ids is None:
            env_ids = slice(None)
        self._navigation_hold[env_ids] = hold
        if hold:
            self._stair_velocity_governor.reset(env_ids)
            if self.simple_navigation_controller is not None:
                self.simple_navigation_controller.reset(env_ids)
            self._raw_navigation_velocity_actions[env_ids] = 0.0
            self._processed_navigation_velocity_actions[env_ids] = 0.0
            self._prev_filtered_velocity_commands[env_ids] = 0.0

    def process_actions(self, actions: torch.Tensor) -> None:
        self.simple_previous_command.copy_(self._processed_navigation_velocity_actions)
        self._raw_navigation_velocity_actions[:] = actions
        if self.cfg.use_raw_actions:
            processed_actions = self._raw_navigation_velocity_actions
        else:
            processed_actions = self._raw_navigation_velocity_actions * self._scale + self._offset

        if self.cfg.policy_distr_type == "gaussian":
            processed_actions = torch.tanh(processed_actions)
        elif self.cfg.policy_distr_type == "beta":
            processed_actions = (processed_actions - 0.5) * 2.0
        else:
            raise ValueError(f"Unknown policy distribution type: {self.cfg.policy_distr_type}")

        speed = self._asset.data.root_lin_vel_b.norm(dim=1, keepdim=True)
        processed_actions = (processed_actions + speed * self._policy_bias) * self._policy_scaling
        processed_actions = processed_actions + self._policy_offset
        if self.simple_navigation_controller is not None:
            from ..simple_navigation_rewards import goal_inputs
            alpha = self._per_env_per_dim_low_pass_alpha
            projector = None
            if getattr(self._env.cfg, 'arm_sweep_enabled', False):
                from ..arm_sweep import project_velocity

                def projector(desired, active):
                    return project_velocity(self._env, desired, self._prev_filtered_velocity_commands,
                                            alpha, self.simple_navigation_controller.config,
                                            self._navigation_hold, terminal=active)

            processed_actions = self.simple_navigation_controller.update(
                processed_actions, self._prev_filtered_velocity_commands, alpha,
                **goal_inputs(self._env), stop=self._navigation_hold, dt=self._env.step_dt, projector=projector)
        else:
            processed_actions = self._apply_low_pass_filter(processed_actions)
        processed_actions = torch.clamp(processed_actions, min=self._command_min, max=self._command_max)
        if self.cfg.stair_velocity_enabled:
            # This pure callback reads current pose/route metadata. Do not call
            # command_manager.compute or reuse its previous-step coarse mask.
            regions = self.cfg.stair_velocity_region_provider(self._env)
            processed_actions = self._stair_velocity_governor.update(
                processed_actions,
                approach=regions["approach"],
                on_stairs=regions["on_stairs"],
                exit_clear=regions["exit_clear"],
                stop=self._navigation_hold,
                dt=self._env.step_dt,
            )
            processed_actions = torch.clamp(processed_actions, min=self._command_min, max=self._command_max)
        # Raw zero still maps to a positive forward command with policy_offset.
        # Hold acts after that mapping and clears the filter's remembered motion.
        processed_actions[self._navigation_hold] = 0.0
        self._raw_navigation_velocity_actions[self._navigation_hold] = 0.0
        self._prev_filtered_velocity_commands.copy_(processed_actions)
        self._processed_navigation_velocity_actions[:] = processed_actions

    @torch.inference_mode()
    def apply_actions(self) -> None:
        if self._counter % self.cfg.low_level_decimation == 0:
            self._counter = 0
            self._prev_low_level_position_actions[:] = self._low_level_position_actions
            proprio = self._compute_proprioception()
            if self._uses_depth:
                depth = self._compute_depth()
                policy_output = self.low_level_policy(proprio, depth)
            else:
                history = self._dd_gait_history.append(proprio, self._processed_navigation_velocity_actions)
                policy_output = self.low_level_policy(history)
            if isinstance(policy_output, tuple):
                low_level_position_actions, depth_latent = policy_output
                if depth_latent.shape != self._low_level_depth_latent.shape:
                    raise ValueError(
                        "Low-level policy returned depth_latent with shape "
                        f"{tuple(depth_latent.shape)}, expected {tuple(self._low_level_depth_latent.shape)}. "
                        "Update G1NavigationSE2ActionCfg.depth_latent_dim if the exported policy changed."
                    )
                self._low_level_depth_latent[:] = depth_latent
            else:
                low_level_position_actions = policy_output
                self._low_level_depth_latent.zero_()

            self._low_level_position_actions[:] = low_level_position_actions
            # WAQ observes the previous raw actor output, but clips before applying
            # joint scale and the default pose. Do not feed clipped targets back.
            joint_actions = self._low_level_position_actions
            if self._joint_action_clip is not None:
                joint_actions = joint_actions.clamp(-self._joint_action_clip, self._joint_action_clip)
            self.low_level_position_action_term.process_actions(joint_actions)

        self.low_level_position_action_term.apply_actions()
        self._counter += 1

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        if env_ids is None:
            env_ids = slice(None)
        self._raw_navigation_velocity_actions[env_ids] = 0.0
        self._processed_navigation_velocity_actions[env_ids] = 0.0
        self._low_level_position_actions[env_ids] = 0.0
        self._prev_low_level_position_actions[env_ids] = 0.0
        self._low_level_depth_latent[env_ids] = 0.0
        self._prev_filtered_velocity_commands[env_ids] = 0.0
        self._stair_velocity_governor.reset(env_ids)
        self.simple_previous_command[env_ids] = 0.0
        if getattr(self._env.cfg, 'arm_sweep_enabled', False):
            from ..arm_sweep import reset_sweep
            reset_sweep(self._env, env_ids)
        if self.simple_navigation_controller is not None:
            self.simple_navigation_controller.reset(env_ids)
        # Keep an explicit interactive hold across an environment reset.
        self.low_level_position_action_term.reset(env_ids)

        if self._dd_gait_history is not None:
            self._dd_gait_history.reset(env_ids)
        else:
            dones = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            dones[env_ids] = True
            self.low_level_policy.reset(dones)
        self._counter = 0

    def reset_low_pass_filter(self, env_ids: torch.Tensor) -> None:
        self._prev_filtered_velocity_commands[env_ids] = 0.0
        self._stair_velocity_governor.reset(env_ids)

    def _apply_low_pass_filter(self, velocity_commands: torch.Tensor) -> torch.Tensor:
        if not self.cfg.enable_low_pass_filter:
            return velocity_commands
        filtered_commands = (
            self._per_env_per_dim_low_pass_alpha * self._prev_filtered_velocity_commands
            + (1.0 - self._per_env_per_dim_low_pass_alpha) * velocity_commands
        )
        self._prev_filtered_velocity_commands.copy_(filtered_commands)
        return filtered_commands

    def _compute_proprioception(self) -> torch.Tensor:
        data = self._asset.data
        proprio = torch.cat(
            (
                data.root_ang_vel_b,
                data.projected_gravity_b,
                self._processed_navigation_velocity_actions,
                data.joint_pos - data.default_joint_pos,
                data.joint_vel - data.default_joint_vel,
                self._low_level_position_actions,
            ),
            dim=-1,
        )
        if self.cfg.proprio_clip is not None:
            proprio = proprio.clamp(-self.cfg.proprio_clip, self.cfg.proprio_clip)
        return proprio

    def _compute_depth(self) -> torch.Tensor:
        camera_output = self._depth_camera.data.output
        if "distance_to_image_plane_noised" in camera_output:
            depth = camera_output["distance_to_image_plane_noised"]
            if depth.ndim == 4:
                depth = depth.squeeze(-1)
            return depth[:, self.cfg.depth_crop_start_row :, :]

        depth = camera_output["distance_to_image_plane"]
        if depth.ndim == 4:
            depth = depth.squeeze(-1)
        depth = torch.nan_to_num(depth, nan=self.cfg.depth_max, posinf=self.cfg.depth_max, neginf=self.cfg.depth_min)
        depth = F.pad(depth.unsqueeze(1), (1, 1, 1, 1), mode="reflect")
        depth = F.conv2d(depth, self._depth_blur_kernel).squeeze(1)
        depth = depth.clamp(self.cfg.depth_min, self.cfg.depth_max)
        depth = (depth - self.cfg.depth_min) / (self.cfg.depth_max - self.cfg.depth_min) - 0.5
        return depth[:, self.cfg.depth_crop_start_row :, :]

    def _init_buffers(self) -> None:
        self._navigation_hold = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._raw_navigation_velocity_actions = torch.zeros((self.num_envs, self._action_dim), device=self.device)
        self._processed_navigation_velocity_actions = torch.zeros_like(self._raw_navigation_velocity_actions)
        self._low_level_position_actions = torch.zeros(
            (self.num_envs, self.low_level_position_action_term.action_dim), device=self.device
        )
        self._prev_low_level_position_actions = torch.zeros_like(self._low_level_position_actions)
        self._low_level_velocity_actions = torch.zeros((self.num_envs, 0), device=self.device)
        self._low_level_depth_latent = torch.zeros((self.num_envs, self.cfg.depth_latent_dim), device=self.device)
        self._counter = 0
        self._scale = torch.tensor(self.cfg.scale, device=self.device)
        self._offset = torch.tensor(self.cfg.offset, device=self.device)
        self._policy_scaling = torch.tensor(self.cfg.policy_scaling, device=self.device).repeat(self.num_envs, 1)
        self._policy_offset = torch.tensor(self.cfg.policy_offset, device=self.device)
        self._command_min = torch.tensor(self.cfg.command_min, device=self.device)
        self._command_max = torch.tensor(self.cfg.command_max, device=self.device)
        self._policy_bias = torch.zeros((self.num_envs, self._action_dim), device=self.device)
