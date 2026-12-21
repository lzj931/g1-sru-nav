#  Copyright 2021 ETH Zurich, NVIDIA CORPORATION
#  Created by Fan Yang, Per Frivik, Robotic Systems Lab, ETH Zurich 2025
#  SPDX-License-Identifier: BSD-3-Clause

"""Actor-Critic module with SRU (Structured Recurrent Unit) memory and attention.

Architecture follows the paper: Self-attention → Cross-attention → SRU → MLP with TC-Dropout.
Attention is applied in batched mode (outside RNN loop) for efficiency.
"""

from __future__ import annotations

import math
import warnings
from typing import Any, List, Optional

import torch
import torch.nn as nn
from tensordict import TensorDict
from torch.distributions import Normal

from rsl_rl.networks import EmpiricalNormalization
from rsl_rl.networks.sru_memory import LSTM_SRU, CrossAttentionFuseModule
from rsl_rl.utils import unpad_trajectories


def _build_bev_cnn(in_channels: int, out_channels: int, num_groups: int = 8) -> nn.Sequential:
    """Trainable CNN encoder for a raw bird's-eye-view (BEV) elevation grid.

    Used by the privileged "teacher" policy: it compresses a raw height map into a
    small spatial feature map (out_channels x h x w) that can be pooled with
    cross-attention. Four stride-2 stages downsample by 16x, so the multi-scale grids
    (~121 and ~126 per axis) both land at ~8x8 -- fine enough to retain near-field
    detail while keeping the attention token count small. Trained end-to-end with RL.

    Uses GroupNorm rather than BatchNorm: during recurrent PPO updates the CNN sees
    zero-padded timesteps (unpadding happens after the RNN), which would pollute
    BatchNorm's running statistics. GroupNorm normalizes per-sample and avoids this.
    """
    hidden_channels = [32, 64, 128]
    layers: list[nn.Module] = []
    prev = in_channels
    for ch in hidden_channels + [out_channels]:
        layers += [
            nn.Conv2d(prev, ch, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(min(num_groups, ch), ch),
            nn.ReLU(inplace=True),
        ]
        prev = ch
    return nn.Sequential(*layers)


class ActorCriticSRU(nn.Module):
    """Actor-Critic network with SRU memory and cross-attention for image processing.

    This module is designed for visual navigation tasks where the actor receives
    image observations and the critic receives both image and height map observations.

    Args:
        num_actor_obs: Total dimension of actor observations.
        num_critic_obs: Total dimension of critic observations.
        num_actions: Number of action dimensions.
        actor_hidden_dims: List of hidden layer dimensions for actor MLP.
        critic_hidden_dims: List of hidden layer dimensions for critic MLP.
        activation: Activation function name.
        init_noise_std: Initial standard deviation for action noise.
        image_input_dims: Tuple of (C, H, W) for image input.
        height_input_dims: Tuple of (C, H, W) for the (pre-encoded) height map input.
            In teacher mode (bev_raw_dims set) this is overridden by the BEV CNN output.
        bev_raw_dims: (C, H, W) tuple -- or a *list* of such tuples for multi-scale /
            "variable resolution" BEV (e.g. [(1, 121, 121), (1, 126, 126)] for a fine
            near-field grid + a coarse far-field grid) -- for the *raw* BEV elevation
            grid(s). When set, the teacher encodes each scale with its own trainable CNN
            and feeds the pooled features to BOTH the actor and the critic (privileged
            teacher). When None (default), the legacy asymmetric-AC behavior is used:
            a pre-encoded height feature map in the critic only.
        bev_feat_channels: Output channel count of the BEV CNN (teacher mode only).
        rnn_type: Type of RNN (currently only 'lstm' supported).
        dropout: Dropout probability.
        rnn_hidden_size: Hidden size of the RNN.
        rnn_num_layers: Number of RNN layers.
        time_embed_dim: Dimension of time embedding for critic.
        num_cameras: Number of cameras (1 or 2).
        random_hidden_state_reset: If true, reproduce the legacy SRU behavior by copying
            recurrent state from randomly selected environments at episode boundaries.
            If false, reset terminated environments to zero using native RSL-RL semantics.
    """

    is_recurrent = True

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        num_actions: int,
        actor_obs_normalization: bool = False,
        critic_obs_normalization: bool = False,
        noise_std_type: str = "log",
        state_dependent_std: bool = False,
        actor_hidden_dims: Optional[list[int]] = None,
        critic_hidden_dims: Optional[list[int]] = None,
        activation: str = "elu",
        init_noise_std: float = 1.0,
        image_input_dims: tuple[int, int, int] = (64, 5, 8),
        height_input_dims: tuple[int, int, int] = (64, 7, 7),
        bev_raw_dims: Optional[tuple] = None,
        bev_feat_channels: int = 64,
        height_in_actor: bool = False,
        rnn_type: str = "lstm_sru",
        dropout: float = 0.2,
        rnn_hidden_dim: int = 256,
        rnn_hidden_size: int | None = None,
        rnn_num_layers: int = 1,
        time_embed_dim: int = 8,
        num_cameras: int = 1,
        random_hidden_state_reset: bool = False,
        arm_state_dim: int = 0,
        arm_embed_dim: int = 64,
        action_noise_min_std: float = 0.05,
        action_noise_max_std: float = 0.8,
        **kwargs: dict[str, Any],
    ):
        if kwargs:
            print(f"[ActorCriticSRU] Warning: got unexpected arguments, which will be ignored: {list(kwargs.keys())}")
        if rnn_type != "lstm_sru":
            print(f"[ActorCriticSRU] Warning: rnn_type='{rnn_type}' is ignored. ActorCriticSRU always uses LSTM_SRU.")
        super().__init__()

        if rnn_hidden_size is not None:
            warnings.warn(
                "'rnn_hidden_size' is deprecated; use 'rnn_hidden_dim' instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            rnn_hidden_dim = rnn_hidden_size

        self.obs_groups = obs_groups
        self.num_actions = num_actions
        self.state_dependent_std = state_dependent_std
        self.noise_std_type = noise_std_type
        self.random_hidden_state_reset = random_hidden_state_reset
        self.action_noise_min_std = float(action_noise_min_std)
        self.action_noise_max_std = float(action_noise_max_std)
        if (not math.isfinite(self.action_noise_min_std)
                or not math.isfinite(self.action_noise_max_std)
                or self.action_noise_min_std <= 0.0
                or self.action_noise_min_std > self.action_noise_max_std):
            raise ValueError(
                "Action-noise bounds require finite 0 < min_std <= max_std; "
                f"got {self.action_noise_min_std=} {self.action_noise_max_std=}"
            )

        num_actor_obs = self._observation_dim(obs, "policy")
        num_critic_obs = self._observation_dim(obs, "critic")

        # Handle mutable default arguments
        if actor_hidden_dims is None:
            actor_hidden_dims = [256, 256, 256]
        if critic_hidden_dims is None:
            critic_hidden_dims = [256, 256, 256]

        self.image_input_dims = image_input_dims
        self.num_cameras = num_cameras

        # Teacher bird's-eye-view: when bev_raw_dims is set, the height/BEV term(s) in the
        # observation are *raw* elevation grids (C, H, W) encoded by trainable CNNs inside
        # the network (end-to-end), instead of the pre-encoded VAE feature map used by the
        # legacy asymmetric-AC setup. Multiple scales are supported (e.g. a fine near-field
        # grid + a coarse far-field grid -- "variable resolution"): pass a list of (C, H, W).
        # Each scale gets its own CNN + cross-attention for BOTH the actor (this makes it a
        # privileged "teacher") and the critic, mirroring the separate actor/critic image
        # encoders. The per-scale attention outputs (each bev_feat_channels wide) are concatenated.
        if bev_raw_dims is not None and isinstance(bev_raw_dims[0], int):
            # A single (C, H, W) tuple -- normalize to a one-element list of scales.
            bev_raw_dims = [tuple(bev_raw_dims)]
        self.use_bev_cnn = bev_raw_dims is not None
        if self.use_bev_cnn:
            self.bev_dims_list = [tuple(d) for d in bev_raw_dims]
            self.num_bev_obs_list = [c * h * w for (c, h, w) in self.bev_dims_list]
            self.num_bev_obs = sum(self.num_bev_obs_list)
            self.bev_cnn_a = nn.ModuleList([_build_bev_cnn(c, bev_feat_channels) for (c, _, _) in self.bev_dims_list])
            self.bev_cnn_c = nn.ModuleList([_build_bev_cnn(c, bev_feat_channels) for (c, _, _) in self.bev_dims_list])
            # Derive each CNN's output spatial size with a dummy forward so the attention
            # positional encodings are sized correctly.
            with torch.no_grad():
                self.bev_out_dims_list = [
                    tuple(cnn(torch.zeros(1, *d)).shape[1:]) for cnn, d in zip(self.bev_cnn_a, self.bev_dims_list)
                ]
            self.bev_feat_total = bev_feat_channels * len(self.bev_dims_list)
        else:
            self.bev_dims_list = []
            self.num_bev_obs = 0
            self.bev_feat_total = 0

        self.height_input_dims = height_input_dims

        # Compute the total number of features from image and height inputs.
        self.num_image_features = image_input_dims[0] * image_input_dims[1] * image_input_dims[2]
        self.num_height_features = height_input_dims[0] * height_input_dims[1] * height_input_dims[2]
        # Size of the height/BEV term(s) as they appear in the observation vector: the raw
        # grid(s) in teacher mode, the pre-encoded feature map in legacy mode.
        self.num_height_obs = self.num_bev_obs if self.use_bev_cnn else self.num_height_features

        # Teacher (simple): feed the *pre-encoded* (frozen-VAE) height feature map to the
        # actor too, with no in-network CNN -- reuses the proven student encoder. Mutually
        # exclusive with the raw-BEV CNN path (bev_raw_dims).
        self.height_in_actor = bool(height_in_actor) and not self.use_bev_cnn
        # Size of the height/BEV block in the *actor* observation vector.
        if self.use_bev_cnn:
            self.num_actor_height_obs = self.num_bev_obs
        elif self.height_in_actor:
            self.num_actor_height_obs = self.num_height_features
        else:
            self.num_actor_height_obs = 0

        self.num_actor_obs = num_actor_obs
        self.num_critic_obs = num_critic_obs

        self.actor_obs_normalization = actor_obs_normalization
        self.critic_obs_normalization = critic_obs_normalization
        self.actor_obs_normalizer = EmpiricalNormalization(num_actor_obs) if actor_obs_normalization else nn.Identity()
        self.critic_obs_normalizer = (
            EmpiricalNormalization(num_critic_obs) if critic_obs_normalization else nn.Identity()
        )

        # For actor: proprioceptive + (raw BEV scales / encoded height in teacher mode) + image
        # For critic: proprioceptive + time + height/BEV + image
        self.actor_proprioceptive_input_dim = (
            num_actor_obs - self.num_image_features * self.num_cameras - self.num_actor_height_obs
        )
        self.critic_proprioceptive_input_dim = (
            num_critic_obs - self.num_height_obs - self.num_image_features * self.num_cameras - 1
        )

        # Optional NAV-only arm block is the last part of raw proprioception.
        # Old configurations create no new modules or state-dict keys.
        self.arm_state_dim = int(arm_state_dim)
        self.arm_embed_dim = int(arm_embed_dim) if self.arm_state_dim else 0
        if (self.arm_state_dim < 0 or (self.arm_state_dim and self.arm_embed_dim <= 0)
                or self.actor_proprioceptive_input_dim <= self.arm_state_dim
                or self.critic_proprioceptive_input_dim <= self.arm_state_dim):
            raise ValueError("Invalid arm observation/embedding dimensions.")
        if self.arm_state_dim:
            def arm_encoder():
                return nn.Sequential(nn.Linear(self.arm_state_dim, self.arm_embed_dim), nn.ELU(),
                                     nn.Linear(self.arm_embed_dim, self.arm_embed_dim), nn.ELU())
            self.arm_encoder_a = arm_encoder()
            self.arm_encoder_c = arm_encoder()
        self.actor_info_dim = self.actor_proprioceptive_input_dim - self.arm_state_dim + self.arm_embed_dim
        self.critic_info_dim = self.critic_proprioceptive_input_dim - self.arm_state_dim + self.arm_embed_dim

        # Actor and critic proprioceptive dims are allowed to differ: this enables
        # asymmetric actor-critic where the critic observes privileged terms (e.g.
        # base_lin_vel) that the actor does not. The attention modules, MLP input
        # dims, and forward-path reshapes below already use the actor/critic dims
        # independently, so no equality constraint is required.

        # MLP input dimensions (after attention: image (+ BEV/height) features + proprioceptive).
        # bev_feat_total is 0 unless use_bev_cnn; the height_in_actor term adds one VAE feature.
        # image_feat is 0 when num_cameras == 0 (e.g. a depth-free privileged teacher).
        image_feat = image_input_dims[0] if self.num_cameras > 0 else 0
        actor_height_feat = self.bev_feat_total + (height_input_dims[0] if self.height_in_actor else 0)
        self.mlp_input_dim_actor = self.actor_info_dim + image_feat + actor_height_feat
        critic_height_feat = self.bev_feat_total if self.use_bev_cnn else height_input_dims[0]
        self.mlp_input_dim_critic = self.critic_info_dim + critic_height_feat + image_feat

        # Attention modules (applied in batch, outside RNN loop)
        # spatial_dims = (D, H, W) where D=num_cameras for image, D=1 for height/BEV
        # The image cross-attention branches only exist when there are cameras. A depth-free
        # privileged teacher (num_cameras == 0) skips them entirely.
        if self.num_cameras > 0:
            self.attn_image_net = CrossAttentionFuseModule(
                image_dim=image_input_dims[0],
                info_dim=self.actor_info_dim,
                num_heads=4,
                spatial_dims=(num_cameras, image_input_dims[1], image_input_dims[2]),
            )
            self.attn_critic_image_net = CrossAttentionFuseModule(
                image_dim=image_input_dims[0],
                info_dim=self.critic_info_dim,
                num_heads=4,
                spatial_dims=(num_cameras, image_input_dims[1], image_input_dims[2]),
            )
        if self.use_bev_cnn:
            # One cross-attention per BEV scale, for the actor and the critic.
            self.attn_bev_actor = nn.ModuleList(
                CrossAttentionFuseModule(
                    image_dim=c, info_dim=self.actor_info_dim, num_heads=4, spatial_dims=(1, h, w)
                )
                for (c, h, w) in self.bev_out_dims_list
            )
            self.attn_bev_critic = nn.ModuleList(
                CrossAttentionFuseModule(
                    image_dim=c, info_dim=self.critic_info_dim, num_heads=4, spatial_dims=(1, h, w)
                )
                for (c, h, w) in self.bev_out_dims_list
            )
        else:
            # Legacy/simple: a single pre-encoded (frozen-VAE) height feature map. The critic
            # always gets it (asymmetric AC); the actor also gets it when height_in_actor,
            # which is what turns the policy into a privileged "teacher".
            self.attn_height_net = CrossAttentionFuseModule(
                image_dim=height_input_dims[0],
                info_dim=self.critic_info_dim,
                num_heads=4,
                spatial_dims=(1, height_input_dims[1], height_input_dims[2]),
            )
            if self.height_in_actor:
                self.attn_height_actor = CrossAttentionFuseModule(
                    image_dim=height_input_dims[0],
                    info_dim=self.actor_info_dim,
                    num_heads=4,
                    spatial_dims=(1, height_input_dims[1], height_input_dims[2]),
                )

        # RNN memory modules (plain LSTM_SRU without attention)
        self.memory_a = MemorySRU(
            input_size=self.mlp_input_dim_actor,
            num_layers=rnn_num_layers,
            hidden_size=rnn_hidden_dim,
        )
        self.memory_c = MemorySRU(
            input_size=self.mlp_input_dim_critic,
            num_layers=rnn_num_layers,
            hidden_size=rnn_hidden_dim,
        )

        # Time embedding layer for critic
        self.time_layer = nn.Linear(1, time_embed_dim)

        # Policy network (Actor)
        self.linear_dropout_actor = LinearConstDropout(
            rnn_hidden_dim, actor_hidden_dims[0], dropout_p=dropout, activation_name=activation
        )
        actor_layers = []
        for layer_index in range(len(actor_hidden_dims)):
            if layer_index == len(actor_hidden_dims) - 1:
                actor_output_dim = 2 * num_actions if state_dependent_std else num_actions
                actor_layers.append(nn.Linear(actor_hidden_dims[layer_index], actor_output_dim))
            else:
                actor_layers.append(nn.Linear(actor_hidden_dims[layer_index], actor_hidden_dims[layer_index + 1]))
                actor_layers.append(get_activation(activation))
        self.actor = nn.Sequential(*actor_layers)

        # Value network (Critic)
        self.linear_dropout_critic = LinearConstDropout(
            rnn_hidden_dim + time_embed_dim, critic_hidden_dims[0], dropout_p=dropout, activation_name=activation
        )
        critic_layers = []
        for layer_index in range(len(critic_hidden_dims)):
            if layer_index == len(critic_hidden_dims) - 1:
                critic_layers.append(nn.Linear(critic_hidden_dims[layer_index], 1))
            else:
                critic_layers.append(nn.Linear(critic_hidden_dims[layer_index], critic_hidden_dims[layer_index + 1]))
                critic_layers.append(get_activation(activation))
        self.critic = nn.Sequential(*critic_layers)

        print(f"[ActorCriticSRU] Actor MLP: {self.actor}")
        print(f"[ActorCriticSRU] Critic MLP: {self.critic}")
        print(f"[ActorCriticSRU] Actor RNN: {self.memory_a}")
        print(f"[ActorCriticSRU] Critic RNN: {self.memory_c}")
        print(f"[ActorCriticSRU] Num cameras: {self.num_cameras}")
        # Action noise. Keep log-std as the default for checkpoint compatibility with the
        # original SRU implementation while supporting the RSL-RL 3.1 scalar mode.
        if state_dependent_std:
            final_actor_layer = next(module for module in reversed(self.actor) if isinstance(module, nn.Linear))
            with torch.no_grad():
                final_actor_layer.weight[num_actions:].zero_()
                if noise_std_type == "scalar":
                    final_actor_layer.bias[num_actions:].fill_(init_noise_std)
                elif noise_std_type == "log":
                    final_actor_layer.bias[num_actions:].fill_(float(torch.log(torch.tensor(init_noise_std + 1e-7))))
                else:
                    raise ValueError("noise_std_type must be either 'scalar' or 'log'.")
        elif noise_std_type == "scalar":
            self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
        elif noise_std_type == "log":
            self.log_std = nn.Parameter(torch.log(init_noise_std * torch.ones(num_actions)))
        else:
            raise ValueError("noise_std_type must be either 'scalar' or 'log'.")
        self.distribution = None
        Normal.set_default_validate_args(False)

    def _observation_dim(self, obs: TensorDict, set_name: str) -> int:
        """Return the flattened dimension of an observation set."""
        dim = 0
        for group_name in self.obs_groups[set_name]:
            group = obs[group_name]
            if len(group.shape) != 2:
                raise ValueError(
                    f"ActorCriticSRU expects concatenated 1-D group '{group_name}', got shape {tuple(group.shape)}."
                )
            dim += group.shape[-1]
        return dim

    def get_actor_obs(self, obs: TensorDict | torch.Tensor) -> torch.Tensor:
        """Concatenate the observation groups used by the actor."""
        if isinstance(obs, torch.Tensor):
            return obs
        return torch.cat([obs[group_name] for group_name in self.obs_groups["policy"]], dim=-1)

    def get_critic_obs(self, obs: TensorDict | torch.Tensor) -> torch.Tensor:
        """Concatenate the observation groups used by the critic."""
        if isinstance(obs, torch.Tensor):
            return obs
        return torch.cat([obs[group_name] for group_name in self.obs_groups["critic"]], dim=-1)

    def get_actor_parameters(self):
        params = (
            list(self.linear_dropout_actor.parameters())
            + list(self.actor.parameters())
            + list(self.memory_a.parameters())
        )
        if hasattr(self, "log_std"):
            params.append(self.log_std)
        if hasattr(self, "std"):
            params.append(self.std)
        if self.num_cameras > 0:
            params += list(self.attn_image_net.parameters())
        if self.use_bev_cnn:
            params += list(self.bev_cnn_a.parameters()) + list(self.attn_bev_actor.parameters())
        elif self.height_in_actor:
            params += list(self.attn_height_actor.parameters())
        if self.arm_state_dim:
            params += list(self.arm_encoder_a.parameters())
        return params

    def get_critic_parameters(self):
        params = (
            list(self.linear_dropout_critic.parameters())
            + list(self.time_layer.parameters())
            + list(self.critic.parameters())
            + list(self.memory_c.parameters())
        )
        if self.num_cameras > 0:
            params += list(self.attn_critic_image_net.parameters())
        if self.use_bev_cnn:
            params += list(self.bev_cnn_c.parameters()) + list(self.attn_bev_critic.parameters())
        else:
            params += list(self.attn_height_net.parameters())
        if self.arm_state_dim:
            params += list(self.arm_encoder_c.parameters())
        return params

    @staticmethod
    def init_weights(sequential, scales):
        """Initialize all Linear layers in a sequential module using orthogonal initialization."""
        linear_modules = [module for module in sequential if isinstance(module, nn.Linear)]
        for idx, module in enumerate(linear_modules):
            torch.nn.init.orthogonal_(module.weight, gain=scales[idx])

    def reset(self, dones=None):
        """Reset all hidden states or only the environments marked done."""
        self.memory_a.reset(dones, use_random_init=self.random_hidden_state_reset)
        self.memory_c.reset(dones, use_random_init=self.random_hidden_state_reset)

    def forward(self):
        raise NotImplementedError("Forward method not implemented.")

    @property
    def action_mean(self):
        return self.distribution.mean

    @property
    def action_std(self):
        return self.distribution.stddev

    @property
    def entropy(self):
        return self.distribution.entropy().sum(dim=-1)

    def _extract_image_observations(self, observations: torch.Tensor) -> list[torch.Tensor]:
        """Extract and reshape image observations based on number of cameras.

        Args:
            observations: Input observations tensor.

        Returns:
            List of reshaped image tensors.
        """
        if self.num_cameras == 0:
            return []
        elif self.num_cameras == 2:
            image_obs_front = observations[..., -self.num_image_features * 2 : -self.num_image_features]
            image_obs_back = observations[..., -self.num_image_features :]
            return [
                image_obs_front.reshape(-1, *self.image_input_dims),
                image_obs_back.reshape(-1, *self.image_input_dims),
            ]
        elif self.num_cameras == 1:
            image_obs_single = observations[..., -self.num_image_features :]
            return [image_obs_single.reshape(-1, *self.image_input_dims)]
        else:
            raise ValueError(f"Unsupported num_cameras: {self.num_cameras}")

    def _encode_bev_scales(self, bev_block, info_obs, cnns, attns) -> torch.Tensor:
        """Encode a concatenated raw multi-scale BEV block.

        Splits ``bev_block`` (shape ``(..., sum(num_bev_obs_list))``, ordered fine->coarse
        to match the observation term order) into its scales, runs each through its CNN,
        pools it with the matching cross-attention queried by ``info_obs`` (the
        proprioceptive features, shape ``(N, proprio)``), and concatenates the per-scale
        features into ``(N, bev_feat_channels * num_scales)``.
        """
        feats = []
        offset = 0
        for dims, n, cnn, attn in zip(self.bev_dims_list, self.num_bev_obs_list, cnns, attns):
            scale = bev_block[..., offset : offset + n]
            offset += n
            feats.append(attn(cnn(scale.reshape(-1, *dims)), info_obs))
        return torch.cat(feats, dim=-1)

    def process_actor_input(self, observations: torch.Tensor, masks, hidden_states) -> torch.Tensor:
        """Process actor observations through attention and RNN.

        Architecture: Self-attention → Cross-attention → SRU → MLP
        Attention is applied in batched mode (all timesteps at once) for efficiency.

        Args:
            observations: Actor observations tensor.
            masks: Mask tensor for batch mode (None for inference).
            hidden_states: Hidden states from previous step.

        Returns:
            Combined features after RNN processing.
        """
        batch_mode = masks is not None

        has_image = self.num_cameras > 0
        img_size = self.num_image_features * self.num_cameras
        has_height = self.num_actor_height_obs > 0

        # Split observations from the tail: [proprioceptive, (height/BEV block), image block].
        # Positive indices keep the empty-image case (img_size == 0, a depth-free teacher)
        # correct -- a[..., -0:] would otherwise select the whole tensor.
        dim = observations.shape[-1]
        tail = img_size + self.num_actor_height_obs
        other_obs = observations[..., : dim - tail]
        if has_height:
            height_block = observations[..., dim - tail : dim - img_size]
        other_obs = other_obs.reshape(-1, self.actor_proprioceptive_input_dim)
        if self.arm_state_dim:
            other_obs = torch.cat((other_obs[..., :-self.arm_state_dim],
                                   self.arm_encoder_a(other_obs[..., -self.arm_state_dim:])), dim=-1)

        # Image cross-attention (skipped for a depth-free privileged teacher, num_cameras == 0)
        if has_image:
            image_list = self._extract_image_observations(observations)
            image_input = image_list if self.num_cameras == 2 else image_list[0]
            image_features = self.attn_image_net(image_input, other_obs)

        # Teacher height/BEV pooled with cross-attention queried by the actor proprio:
        #  - raw multi-scale BEV  -> per-scale CNN then attention (use_bev_cnn)
        #  - pre-encoded VAE BEV  -> attention directly, no CNN (height_in_actor)
        if self.use_bev_cnn:
            height_features = self._encode_bev_scales(height_block, other_obs, self.bev_cnn_a, self.attn_bev_actor)
        elif self.height_in_actor:
            height_features = self.attn_height_actor(height_block.reshape(-1, *self.height_input_dims), other_obs)

        # Reshape for batch mode
        if batch_mode:
            seq_len, batch_size, _ = observations.size()
            other_obs = other_obs.view(seq_len, batch_size, -1)
            if has_image:
                image_features = image_features.view(seq_len, batch_size, -1)
            if has_height:
                height_features = height_features.view(seq_len, batch_size, -1)

        # Concatenate image (+ height/BEV) features with proprioceptive observations
        parts = []
        if has_image:
            parts.append(image_features)
        if has_height:
            parts.append(height_features)
        parts.append(other_obs)
        combined_features = torch.cat(parts, dim=-1)

        # RNN processing
        combined_features = self.memory_a(combined_features, masks, hidden_states)

        return combined_features.squeeze(0)

    def process_critic_input(self, observations: torch.Tensor, masks, hidden_states) -> torch.Tensor:
        """Process critic observations through attention and RNN.

        Architecture: Self-attention → Cross-attention → SRU → MLP
        Attention is applied in batched mode (all timesteps at once) for efficiency.

        Args:
            observations: Critic observations tensor.
            masks: Mask tensor for batch mode (None for inference).
            hidden_states: Hidden states from previous step.

        Returns:
            Combined features after RNN processing with time embedding.
        """
        batch_mode = masks is not None

        has_image = self.num_cameras > 0
        img_size = self.num_image_features * self.num_cameras

        # Split observations from the tail: [proprioceptive, time, height/BEV, image].
        # Positive indices keep the empty-image case (img_size == 0, a depth-free teacher) correct.
        dim = observations.shape[-1]
        time_offset = self.num_height_obs + img_size + 1
        other_obs = observations[..., : dim - time_offset]
        time_obs = observations[..., dim - time_offset].unsqueeze(-1)
        height_obs = observations[..., dim - (img_size + self.num_height_obs) : dim - img_size]

        # Reshape tensors
        other_obs = other_obs.reshape(-1, self.critic_proprioceptive_input_dim)
        if self.arm_state_dim:
            other_obs = torch.cat((other_obs[..., :-self.arm_state_dim],
                                   self.arm_encoder_c(other_obs[..., -self.arm_state_dim:])), dim=-1)

        # Batched attention (process all timesteps at once)
        if self.use_bev_cnn:
            # Teacher: each raw BEV scale -> its CNN -> cross-attention, features concatenated.
            height_features = self._encode_bev_scales(height_obs, other_obs, self.bev_cnn_c, self.attn_bev_critic)
        else:
            height_features = self.attn_height_net(height_obs.reshape(-1, *self.height_input_dims), other_obs)

        # Image cross-attention (skipped for a depth-free privileged teacher, num_cameras == 0)
        if has_image:
            image_list = self._extract_image_observations(observations)
            image_input = image_list if self.num_cameras == 2 else image_list[0]
            image_features = self.attn_critic_image_net(image_input, other_obs)

        # Reshape for batch mode
        if batch_mode:
            seq_len, batch_size, _ = observations.size()
            height_features = height_features.view(seq_len, batch_size, -1)
            other_obs = other_obs.view(seq_len, batch_size, -1)
            if has_image:
                image_features = image_features.view(seq_len, batch_size, -1)

        # Time embedding for the critic
        time_embed = self.time_layer(time_obs)

        # Concatenate height, image, and proprioceptive features
        parts = [height_features]
        if has_image:
            parts.append(image_features)
        parts.append(other_obs)
        combined_features = torch.cat(parts, dim=-1)

        # RNN processing
        combined_features = self.memory_c(combined_features, masks, hidden_states)

        if batch_mode:
            time_embed = unpad_trajectories(time_embed, masks)

        # Concatenate time embedding with combined features
        return torch.cat([combined_features.squeeze(0), time_embed], dim=-1)

    def update_distribution(self, combined_features):
        """Update the action distribution based on actor output."""
        actor_output = self.actor(combined_features)
        if self.state_dependent_std:
            actor_output = actor_output.view(*actor_output.shape[:-1], 2, self.num_actions)
            mean = actor_output[..., 0, :]
            noise = actor_output[..., 1, :]
            std = noise if self.noise_std_type == "scalar" else noise.exp()
        else:
            mean = actor_output
            if self.noise_std_type == "scalar":
                std = self.std.clamp(self.action_noise_min_std, self.action_noise_max_std).expand_as(mean)
            else:
                log_std = self.log_std.clamp(
                    math.log(self.action_noise_min_std),
                    math.log(self.action_noise_max_std),
                )
                std = log_std.exp().expand_as(mean)
        std = std.clamp(self.action_noise_min_std, self.action_noise_max_std)
        self.distribution = Normal(mean, std)

    @torch.no_grad()
    def clamp_action_noise(self) -> None:
        """Keep the trainable exploration scale inside the configured bounds."""
        if self.noise_std_type == "log" and hasattr(self, "log_std"):
            self.log_std.clamp_(
                math.log(self.action_noise_min_std),
                math.log(self.action_noise_max_std),
            )
        elif self.noise_std_type == "scalar" and hasattr(self, "std"):
            self.std.clamp_(self.action_noise_min_std, self.action_noise_max_std)

    @torch.no_grad()
    def reset_action_noise(self, std: float) -> None:
        """Reset exploration scale without changing the actor mean network."""
        std = float(std)
        if not math.isfinite(std) or not self.action_noise_min_std <= std <= self.action_noise_max_std:
            raise ValueError(
                "Reset action-noise std must lie within the configured bounds; "
                f"got {std=} bounds=({self.action_noise_min_std}, {self.action_noise_max_std})"
            )
        if self.noise_std_type == "log" and hasattr(self, "log_std"):
            self.log_std.fill_(math.log(std))
        elif self.noise_std_type == "scalar" and hasattr(self, "std"):
            self.std.fill_(std)
        else:
            raise ValueError("Resetting action noise is unsupported for state-dependent noise.")
        self.clamp_action_noise()

    def act(self, observations, masks=None, hidden_state=None, dropout_masks=None, **kwargs):
        """Sample actions from the policy."""
        if hidden_state is None:
            hidden_state = kwargs.pop("hidden_states", None)
        actor_observations = self.actor_obs_normalizer(self.get_actor_obs(observations))
        combined_features = self.process_actor_input(actor_observations, masks, hidden_state)
        combined_features = self.linear_dropout_actor(combined_features, dropout_masks)
        self.update_distribution(combined_features)
        return self.distribution.sample()

    def get_actions_log_prob(self, actions):
        """Get log probability of actions under current distribution."""
        return self.distribution.log_prob(actions).sum(dim=-1)

    def act_inference(self, observations, masks=None, hidden_state=None, dropout_masks=None, **kwargs):
        """Get deterministic actions for inference."""
        if hidden_state is None:
            hidden_state = kwargs.pop("hidden_states", None)
        actor_observations = self.actor_obs_normalizer(self.get_actor_obs(observations))
        combined_features = self.process_actor_input(actor_observations, masks, hidden_state)
        combined_features = self.linear_dropout_actor(combined_features, dropout_masks)
        actor_output = self.actor(combined_features)
        if self.state_dependent_std:
            actor_output = actor_output.view(*actor_output.shape[:-1], 2, self.num_actions)
            return actor_output[..., 0, :]
        return actor_output

    def evaluate(self, critic_observations, masks=None, hidden_state=None, dropout_masks=None, **kwargs):
        """Evaluate state values."""
        if hidden_state is None:
            hidden_state = kwargs.pop("hidden_states", None)
        critic_tensor = self.critic_obs_normalizer(self.get_critic_obs(critic_observations))
        combined_features = self.process_critic_input(critic_tensor, masks, hidden_state)
        combined_features = self.linear_dropout_critic(combined_features, dropout_masks)
        value = self.critic(combined_features)
        return value

    def update_normalization(self, observations: TensorDict) -> None:
        """Update actor and critic observation statistics once per environment step."""
        if self.actor_obs_normalization:
            self.actor_obs_normalizer.update(self.get_actor_obs(observations))
        if self.critic_obs_normalization:
            self.critic_obs_normalizer.update(self.get_critic_obs(observations))

    def load_state_dict(self, state_dict: dict, strict: bool = True) -> bool:
        """Load new or legacy state dictionaries and report that training can resume."""
        state_dict = dict(state_dict)
        if self.noise_std_type == "log" and "log_std" not in state_dict and "std" in state_dict:
            state_dict["log_std"] = state_dict.pop("std").clamp_min(1e-7).log()
        elif self.noise_std_type == "scalar" and "std" not in state_dict and "log_std" in state_dict:
            state_dict["std"] = state_dict.pop("log_std").exp()
        super().load_state_dict(state_dict, strict=strict)
        self.clamp_action_noise()
        return True

    def get_hidden_states(self):
        """Get current hidden states from actor and critic memories."""
        return self.memory_a.hidden_states, self.memory_c.hidden_states

    def get_dropout_masks(self):
        """Get current dropout masks."""
        return self.linear_dropout_actor.get_dropout_mask(), self.linear_dropout_critic.get_dropout_mask()

    def reset_dropout_masks(self):
        """Reset dropout masks for new episode."""
        self.linear_dropout_actor.reset_dropout_mask()
        self.linear_dropout_critic.reset_dropout_mask()

    def export_jit(self, path: str, filename: str = "policy.pt", normalizer=None):
        """Export policy as a JIT-scripted module for inference.

        The exported module includes the complete actor pipeline:
        CrossAttention → MemorySRU → LinearDropout → Actor MLP

        Uses specialized exporters for single vs dual camera configurations
        to avoid runtime branching and .item() calls for optimal performance.

        Args:
            path: Directory path to save the exported model.
            filename: Name of the exported file. Defaults to "policy.pt".
            normalizer: Optional normalizer module for observations.
        """
        import os

        if self.arm_state_dim:
            raise NotImplementedError("Arm-aware NAV export needs an arm-compatible exporter and deployment FK; use checkpoint play.")

        if self.use_bev_cnn or self.height_in_actor or self.num_cameras == 0 or self.state_dependent_std:
            raise NotImplementedError(
                "JIT export currently supports student SRU policies with one or two cameras, "
                "state-independent standard deviation, and no actor-side height/BEV branch."
            )

        if normalizer is None and self.actor_obs_normalization:
            normalizer = self.actor_obs_normalizer

        # Select optimized exporter based on camera count
        if self.num_cameras == 2:
            exporter = _ActorCriticSRUExporterDualCam(
                attn_image_net=self.attn_image_net,
                memory_a=self.memory_a,
                linear_dropout_actor=self.linear_dropout_actor,
                actor=self.actor,
                image_input_dims=self.image_input_dims,
                num_image_features=self.num_image_features,
                actor_proprioceptive_input_dim=self.actor_proprioceptive_input_dim,
                normalizer=normalizer,
            )
        else:
            exporter = _ActorCriticSRUExporterSingleCam(
                attn_image_net=self.attn_image_net,
                memory_a=self.memory_a,
                linear_dropout_actor=self.linear_dropout_actor,
                actor=self.actor,
                image_input_dims=self.image_input_dims,
                num_image_features=self.num_image_features,
                actor_proprioceptive_input_dim=self.actor_proprioceptive_input_dim,
                normalizer=normalizer,
            )

        exporter.eval()
        exporter.to("cpu")

        os.makedirs(path, exist_ok=True)
        filepath = os.path.join(path, filename)
        scripted = torch.jit.script(exporter)
        scripted.save(filepath)
        print(f"[ActorCriticSRU] Exported JIT policy ({self.num_cameras} camera) to: {filepath}")

    def export_onnx(self, path: str, filename: str = "policy.onnx", normalizer=None):
        """Export policy as an ONNX model for inference.

        The exported module includes the complete actor pipeline:
        CrossAttention → MemorySRU → LinearDropout → Actor MLP

        For recurrent networks, hidden states are exposed as explicit inputs and outputs
        since ONNX doesn't support stateful ops.

        Uses specialized exporters for single vs dual camera configurations.

        The ONNX model has the following interface:
            Inputs:
                - obs: Observation tensor of shape (1, num_actor_obs)
                - h_in: Hidden state tensor of shape (num_layers, 1, hidden_size)
                - c_in: Cell state tensor of shape (num_layers, 1, hidden_size)
            Outputs:
                - actions: Action tensor of shape (1, num_actions)
                - h_out: Updated hidden state
                - c_out: Updated cell state

        Args:
            path: Directory path to save the exported model.
            filename: Name of the exported file. Defaults to "policy.onnx".
            normalizer: Optional normalizer module for observations.
        """
        import os

        if self.arm_state_dim:
            raise NotImplementedError("Arm-aware NAV export needs an arm-compatible exporter and deployment FK; use checkpoint play.")

        if self.use_bev_cnn or self.height_in_actor or self.num_cameras == 0 or self.state_dependent_std:
            raise NotImplementedError(
                "ONNX export currently supports student SRU policies with one or two cameras, "
                "state-independent standard deviation, and no actor-side height/BEV branch."
            )

        if normalizer is None and self.actor_obs_normalization:
            normalizer = self.actor_obs_normalizer

        rnn = self.memory_a.rnn

        # Select optimized exporter based on camera count
        if self.num_cameras == 2:
            exporter = _ActorCriticSRUONNXExporterDualCam(
                attn_image_net=self.attn_image_net,
                memory_a=self.memory_a,
                linear_dropout_actor=self.linear_dropout_actor,
                actor=self.actor,
                image_input_dims=self.image_input_dims,
                num_image_features=self.num_image_features,
                actor_proprioceptive_input_dim=self.actor_proprioceptive_input_dim,
                normalizer=normalizer,
            )
        else:
            exporter = _ActorCriticSRUONNXExporterSingleCam(
                attn_image_net=self.attn_image_net,
                memory_a=self.memory_a,
                linear_dropout_actor=self.linear_dropout_actor,
                actor=self.actor,
                image_input_dims=self.image_input_dims,
                num_image_features=self.num_image_features,
                actor_proprioceptive_input_dim=self.actor_proprioceptive_input_dim,
                normalizer=normalizer,
            )

        exporter.eval()
        exporter.to("cpu")

        os.makedirs(path, exist_ok=True)
        filepath = os.path.join(path, filename)

        # Create dummy inputs
        dummy_obs = torch.zeros(1, self.num_actor_obs)
        dummy_hidden = torch.zeros(rnn.num_layers, 1, rnn.hidden_size)
        dummy_cell = torch.zeros(rnn.num_layers, 1, rnn.hidden_size)
        dummy_inputs = (dummy_obs, dummy_hidden, dummy_cell)

        input_names = ["obs", "h_in", "c_in"]
        output_names = ["actions", "h_out", "c_out"]
        dynamic_axes = {
            "obs": {0: "batch_size"},
            "h_in": {1: "batch_size"},
            "c_in": {1: "batch_size"},
            "actions": {0: "batch_size"},
            "h_out": {1: "batch_size"},
            "c_out": {1: "batch_size"},
        }

        # The CPU fused attention fast path is not supported by the legacy
        # ONNX exporter in Torch 2.7. Restore the caller's setting afterwards.
        previous_fastpath = torch.backends.mha.get_fastpath_enabled()
        torch.backends.mha.set_fastpath_enabled(False)
        try:
            torch.onnx.export(
                exporter,
                dummy_inputs,
                filepath,
                input_names=input_names,
                output_names=output_names,
                dynamic_axes=dynamic_axes,
                opset_version=18,
                do_constant_folding=True,
            )
        finally:
            torch.backends.mha.set_fastpath_enabled(previous_fastpath)
        print(f"[ActorCriticSRU] Exported ONNX policy ({self.num_cameras} camera) to: {filepath}")
        print(f"  - Input 'obs': shape (1, {self.num_actor_obs})")
        print(f"  - Input 'h_in': shape ({rnn.num_layers}, 1, {rnn.hidden_size})")
        print(f"  - Input 'c_in': shape ({rnn.num_layers}, 1, {rnn.hidden_size})")
        print("  - Output 'actions', 'h_out', 'c_out'")
        print("  - Note: Initialize h_in/c_in to zeros at episode start")


class _ActorCriticSRUExporterSingleCam(nn.Module):
    """JIT-exportable wrapper for ActorCriticSRU with single camera (optimized)."""

    __constants__ = ["num_image_features", "actor_proprioceptive_input_dim", "image_c", "image_h", "image_w"]

    def __init__(
        self,
        attn_image_net,
        memory_a,
        linear_dropout_actor,
        actor,
        image_input_dims: tuple,
        num_image_features: int,
        actor_proprioceptive_input_dim: int,
        normalizer=None,
    ):
        super().__init__()
        import copy

        self.attn_image_net = copy.deepcopy(attn_image_net)
        self.rnn = copy.deepcopy(memory_a.rnn)
        self.linear = copy.deepcopy(linear_dropout_actor.linear)
        self.activation = copy.deepcopy(linear_dropout_actor.activation)
        self.actor = copy.deepcopy(actor)
        self.normalizer = copy.deepcopy(normalizer) if normalizer else nn.Identity()

        # Store dimensions as constants (declared in __constants__ for JIT)
        self.num_image_features = num_image_features
        self.actor_proprioceptive_input_dim = actor_proprioceptive_input_dim
        self.image_c = image_input_dims[0]
        self.image_h = image_input_dims[1]
        self.image_w = image_input_dims[2]

        # Register hidden state buffers for LSTM_SRU
        self.register_buffer("hidden_state", torch.zeros(self.rnn.num_layers, 1, self.rnn.hidden_size))
        self.register_buffer("cell_state", torch.zeros(self.rnn.num_layers, 1, self.rnn.hidden_size))

    def forward(self, observations: torch.Tensor, reset: bool = False) -> torch.Tensor:
        # Reset hidden states if requested (new episode)
        if reset:
            self.hidden_state.zero_()
            self.cell_state.zero_()

        observations = self.normalizer(observations)

        # Split observations into proprioceptive and image parts
        other_obs = observations[..., : -self.num_image_features]
        other_obs = other_obs.reshape(-1, self.actor_proprioceptive_input_dim)

        # Extract and reshape single camera image
        image_obs = observations[..., -self.num_image_features :]
        image_obs = image_obs.reshape(-1, self.image_c, self.image_h, self.image_w)

        # Attention processing
        image_features = self.attn_image_net(image_obs, other_obs)

        # Concatenate image features with proprioceptive observations
        combined_features = torch.cat([image_features, other_obs], dim=-1)

        # RNN processing
        combined_features, (h, c) = self.rnn(combined_features.unsqueeze(0), (self.hidden_state, self.cell_state))
        self.hidden_state[:] = h
        self.cell_state[:] = c

        combined_features = combined_features.squeeze(0)

        # Linear + activation (no dropout during inference)
        combined_features = self.activation(self.linear(combined_features))

        # Actor MLP
        return self.actor(combined_features)

    @torch.jit.export
    def reset(self):
        """Reset hidden states for new episode."""
        self.hidden_state.zero_()
        self.cell_state.zero_()


class _ActorCriticSRUExporterDualCam(nn.Module):
    """JIT-exportable wrapper for ActorCriticSRU with dual cameras (optimized)."""

    __constants__ = ["num_image_features", "actor_proprioceptive_input_dim", "image_c", "image_h", "image_w"]

    def __init__(
        self,
        attn_image_net,
        memory_a,
        linear_dropout_actor,
        actor,
        image_input_dims: tuple,
        num_image_features: int,
        actor_proprioceptive_input_dim: int,
        normalizer=None,
    ):
        super().__init__()
        import copy

        self.attn_image_net = copy.deepcopy(attn_image_net)
        self.rnn = copy.deepcopy(memory_a.rnn)
        self.linear = copy.deepcopy(linear_dropout_actor.linear)
        self.activation = copy.deepcopy(linear_dropout_actor.activation)
        self.actor = copy.deepcopy(actor)
        self.normalizer = copy.deepcopy(normalizer) if normalizer else nn.Identity()

        # Store dimensions as constants (declared in __constants__ for JIT)
        self.num_image_features = num_image_features
        self.actor_proprioceptive_input_dim = actor_proprioceptive_input_dim
        self.image_c = image_input_dims[0]
        self.image_h = image_input_dims[1]
        self.image_w = image_input_dims[2]

        # Register hidden state buffers for LSTM_SRU
        self.register_buffer("hidden_state", torch.zeros(self.rnn.num_layers, 1, self.rnn.hidden_size))
        self.register_buffer("cell_state", torch.zeros(self.rnn.num_layers, 1, self.rnn.hidden_size))

    def forward(self, observations: torch.Tensor, reset: bool = False) -> torch.Tensor:
        # Reset hidden states if requested (new episode)
        if reset:
            self.hidden_state.zero_()
            self.cell_state.zero_()

        observations = self.normalizer(observations)

        # Split observations into proprioceptive and image parts (2 cameras)
        other_obs = observations[..., : -self.num_image_features * 2]
        other_obs = other_obs.reshape(-1, self.actor_proprioceptive_input_dim)

        # Extract and reshape dual camera images
        image_obs_front = observations[..., -self.num_image_features * 2 : -self.num_image_features]
        image_obs_back = observations[..., -self.num_image_features :]
        image_list: List[torch.Tensor] = [
            image_obs_front.reshape(-1, self.image_c, self.image_h, self.image_w),
            image_obs_back.reshape(-1, self.image_c, self.image_h, self.image_w),
        ]

        # Attention processing
        image_features = self.attn_image_net(image_list, other_obs)

        # Concatenate image features with proprioceptive observations
        combined_features = torch.cat([image_features, other_obs], dim=-1)

        # RNN processing
        combined_features, (h, c) = self.rnn(combined_features.unsqueeze(0), (self.hidden_state, self.cell_state))
        self.hidden_state[:] = h
        self.cell_state[:] = c

        combined_features = combined_features.squeeze(0)

        # Linear + activation (no dropout during inference)
        combined_features = self.activation(self.linear(combined_features))

        # Actor MLP
        return self.actor(combined_features)

    @torch.jit.export
    def reset(self):
        """Reset hidden states for new episode."""
        self.hidden_state.zero_()
        self.cell_state.zero_()


def get_activation(act_name: str) -> nn.Module:
    """Get activation function by name."""
    if act_name == "elu":
        return nn.ELU(inplace=True)
    elif act_name == "celu":
        return nn.CELU(inplace=True)
    elif act_name == "selu":
        return nn.SELU(inplace=True)
    elif act_name == "relu":
        return nn.ReLU(inplace=True)
    elif act_name == "lrelu":
        return nn.LeakyReLU(inplace=True)
    elif act_name == "tanh":
        return nn.Tanh()
    elif act_name == "sigmoid":
        return nn.Sigmoid()
    else:
        raise ValueError(f"Invalid activation function: {act_name}")


class MemorySRU(torch.nn.Module):
    """Memory module using plain LSTM_SRU (without attention).

    Attention is applied externally in batched mode for efficiency.

    Args:
        input_size: Size of input features (after attention + proprioceptive).
        num_layers: Number of RNN layers.
        hidden_size: Hidden state size.
    """

    def __init__(self, input_size: int, num_layers: int = 1, hidden_size: int = 256):
        super().__init__()
        print(f"[MemorySRU] Init: input_size={input_size}, num_layers={num_layers}, hidden_size={hidden_size}")

        self.rnn = LSTM_SRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
        )
        self.hidden_states = None

    def forward(self, input_features, masks=None, hidden_states=None):
        """Forward pass through the memory module.

        Args:
            input_features: Combined features tensor (after attention).
            masks: Mask tensor for batch mode (None for inference).
            hidden_states: Hidden states from previous step.

        Returns:
            RNN output tensor.
        """
        batch_mode = masks is not None
        if batch_mode:
            # In batch mode, hidden states must be provided.
            if hidden_states is None:
                raise ValueError("Hidden states not passed to memory module during policy update")
            out, _ = self.rnn(input_features, hidden_states)
            out = unpad_trajectories(out, masks)
        else:
            # In inference mode, use (or initialize) the module's hidden state.
            out, self.hidden_states = self.rnn(input_features.unsqueeze(0), self.hidden_states)
        return out

    def reset(self, dones: torch.Tensor | None = None, use_random_init: bool = False):
        """Reset terminated states to zero or reproduce the legacy random-copy behavior."""
        if dones is None:
            self.hidden_states = None
            return
        if self.hidden_states is None:
            return

        done_mask = dones.reshape(-1).to(device=self.hidden_states[0].device, dtype=torch.bool)
        if not done_mask.any():
            return

        done_indices = done_mask.nonzero(as_tuple=True)[0]
        if use_random_init:
            random_indices = torch.randint(
                0,
                done_mask.numel(),
                (done_indices.numel(),),
                device=done_mask.device,
            )
        for hidden_state in self.hidden_states:
            if use_random_init:
                hidden_state[..., done_indices, :] = hidden_state[..., random_indices, :].clone()
            else:
                hidden_state[..., done_mask, :] = 0.0


class SimpleConsistentDropout(nn.Module):
    """Dropout that maintains consistent masks across a trajectory."""

    def __init__(self, p: float):
        super().__init__()
        self.p = p
        self.scale_factor = 1.0 / (1.0 - p)

    def forward(self, x, dropout_masks=None):
        if self.training:
            if dropout_masks is None:
                # Pre-scale the mask to avoid chained multiplications
                dropout_masks = torch.empty_like(x).bernoulli_(1 - self.p).mul_(self.scale_factor)
            out = x * dropout_masks
            return out, dropout_masks
        else:
            return x, None


class LinearConstDropout(nn.Module):
    """Linear layer with activation and consistent dropout.

    Combines a Linear layer, an activation, and consistent dropout that
    maintains the same mask across a trajectory.
    """

    def __init__(self, in_features: int, out_features: int, dropout_p: float, activation_name: str):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.activation = get_activation(activation_name)
        self.dropout = SimpleConsistentDropout(p=dropout_p)
        self.dropout_masks = None

    def forward(self, x, dropout_masks=None):
        x = self.linear(x)
        x = self.activation(x)
        if dropout_masks is None:
            x, self.dropout_masks = self.dropout(x, dropout_masks=self.dropout_masks)
        else:
            x, _ = self.dropout(x, dropout_masks)
        return x

    def get_dropout_mask(self):
        return self.dropout_masks

    def reset_dropout_mask(self):
        self.dropout_masks = None


class _ActorCriticSRUONNXExporterSingleCam(nn.Module):
    """ONNX-exportable wrapper for ActorCriticSRU with single camera.

    Hidden states are explicit inputs/outputs since ONNX doesn't support stateful ops.
    Positional encodings are lazily cached on first forward pass.
    """

    def __init__(
        self,
        attn_image_net,
        memory_a,
        linear_dropout_actor,
        actor,
        image_input_dims: tuple,
        num_image_features: int,
        actor_proprioceptive_input_dim: int,
        normalizer=None,
    ):
        super().__init__()
        import copy

        self.attn_image_net = copy.deepcopy(attn_image_net)
        self.rnn = copy.deepcopy(memory_a.rnn)
        self.linear = copy.deepcopy(linear_dropout_actor.linear)
        self.activation = copy.deepcopy(linear_dropout_actor.activation)
        self.actor = copy.deepcopy(actor)
        self.normalizer = copy.deepcopy(normalizer) if normalizer else nn.Identity()

        # Store dimensions
        self.num_image_features = num_image_features
        self.actor_proprioceptive_input_dim = actor_proprioceptive_input_dim
        self.image_c = image_input_dims[0]
        self.image_h = image_input_dims[1]
        self.image_w = image_input_dims[2]

    def forward(
        self, observations: torch.Tensor, hidden_state: torch.Tensor, cell_state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass with explicit hidden state I/O."""
        observations = self.normalizer(observations)

        # Split observations into proprioceptive and image parts
        other_obs = observations[..., : -self.num_image_features]
        other_obs = other_obs.reshape(-1, self.actor_proprioceptive_input_dim)

        # Extract and reshape single camera image, add depth dimension
        image_obs = observations[..., -self.num_image_features :]
        image_obs = image_obs.reshape(-1, self.image_c, self.image_h, self.image_w)
        image_obs = image_obs.unsqueeze(2)  # (B, C, 1, H, W)

        # Attention processing (positional encoding cached on first call)
        image_features = self.attn_image_net(image_obs, other_obs)

        # Concatenate image features with proprioceptive observations
        combined_features = torch.cat([image_features, other_obs], dim=-1)

        # RNN processing with explicit state I/O
        combined_features, (h_out, c_out) = self.rnn(combined_features.unsqueeze(0), (hidden_state, cell_state))
        combined_features = combined_features.squeeze(0)

        # Linear + activation (no dropout during inference)
        combined_features = self.activation(self.linear(combined_features))

        # Actor MLP
        actions = self.actor(combined_features)
        return actions, h_out, c_out


class _ActorCriticSRUONNXExporterDualCam(nn.Module):
    """ONNX-exportable wrapper for ActorCriticSRU with dual cameras.

    Hidden states are explicit inputs/outputs since ONNX doesn't support stateful ops.
    Positional encodings are lazily cached on first forward pass.
    """

    def __init__(
        self,
        attn_image_net,
        memory_a,
        linear_dropout_actor,
        actor,
        image_input_dims: tuple,
        num_image_features: int,
        actor_proprioceptive_input_dim: int,
        normalizer=None,
    ):
        super().__init__()
        import copy

        self.attn_image_net = copy.deepcopy(attn_image_net)
        self.rnn = copy.deepcopy(memory_a.rnn)
        self.linear = copy.deepcopy(linear_dropout_actor.linear)
        self.activation = copy.deepcopy(linear_dropout_actor.activation)
        self.actor = copy.deepcopy(actor)
        self.normalizer = copy.deepcopy(normalizer) if normalizer else nn.Identity()

        # Store dimensions
        self.num_image_features = num_image_features
        self.actor_proprioceptive_input_dim = actor_proprioceptive_input_dim
        self.image_c = image_input_dims[0]
        self.image_h = image_input_dims[1]
        self.image_w = image_input_dims[2]

    def forward(
        self, observations: torch.Tensor, hidden_state: torch.Tensor, cell_state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass with explicit hidden state I/O."""
        observations = self.normalizer(observations)

        # Split observations into proprioceptive and image parts (2 cameras)
        other_obs = observations[..., : -self.num_image_features * 2]
        other_obs = other_obs.reshape(-1, self.actor_proprioceptive_input_dim)

        # Extract and reshape dual camera images, then stack along depth dimension
        image_obs_front = observations[..., -self.num_image_features * 2 : -self.num_image_features]
        image_obs_back = observations[..., -self.num_image_features :]
        image_front = image_obs_front.reshape(-1, self.image_c, self.image_h, self.image_w)
        image_back = image_obs_back.reshape(-1, self.image_c, self.image_h, self.image_w)
        # Stack along depth dimension: (B, C, 2, H, W)
        image_stacked = torch.stack([image_front, image_back], dim=2)

        # Attention processing (positional encoding cached on first call)
        image_features = self.attn_image_net(image_stacked, other_obs)

        # Concatenate image features with proprioceptive observations
        combined_features = torch.cat([image_features, other_obs], dim=-1)

        # RNN processing with explicit state I/O
        combined_features, (h_out, c_out) = self.rnn(combined_features.unsqueeze(0), (hidden_state, cell_state))
        combined_features = combined_features.squeeze(0)

        # Linear + activation (no dropout during inference)
        combined_features = self.activation(self.linear(combined_features))

        # Actor MLP
        actions = self.actor(combined_features)
        return actions, h_out, c_out
