# Copyright (c) 2022-2025, Fan Yang and Per Frivik, ETH Zurich.
# All rights reserved.
#
# SPDX-License-Identifier: MIT

"""RSL-RL 3.1 configuration extensions for the navigation policies."""

from __future__ import annotations

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import (
    RslRlOnPolicyRunnerCfg as IsaacLabRslRlOnPolicyRunnerCfg,
    RslRlPpoActorCriticCfg as IsaacLabRslRlPpoActorCriticCfg,
    RslRlPpoAlgorithmCfg as IsaacLabRslRlPpoAlgorithmCfg,
)


@configclass
class RslRlPpoActorCriticCfg(IsaacLabRslRlPpoActorCriticCfg):
    """Isaac Lab policy configuration extended with SRU visual-network options."""

    rnn_type: str = "lstm_sru"
    """The recurrent architecture used by the policy."""

    rnn_hidden_dim: int = 256
    """The hidden size of the recurrent layers."""

    rnn_num_layers: int = 1
    """The number of recurrent layers."""

    dropout: float = 0.0
    """The consistent-dropout probability for the actor and critic."""

    num_cameras: int = 1
    """Number of depth cameras encoded into the observation."""

    image_input_dims: tuple[int, int, int] = (64, 5, 8)
    """Encoded depth feature shape as (C, H, W)."""

    height_input_dims: tuple[int, int, int] = (64, 7, 7)
    """Encoded height feature shape as (C, H, W)."""

    bev_raw_dims: tuple[int, int, int] | list[tuple[int, int, int]] | None = None
    """Optional raw bird's-eye-view input dimensions for privileged policies."""

    bev_feat_channels: int = 64
    """Number of output channels used by each raw BEV encoder."""

    height_in_actor: bool = False
    """Whether the actor also receives the encoded height observation."""

    time_embed_dim: int = 8
    """Dimension of the critic time embedding."""

    random_hidden_state_reset: bool = False
    """Copy recurrent state from random environments on reset when reproducing legacy SRU.

    False uses the native RSL-RL behavior and resets terminated environments to zero."""

    action_noise_min_std: float = 0.05
    """Lower bound for the fixed Gaussian exploration standard deviation."""

    action_noise_max_std: float = 0.8
    """Upper bound for the fixed Gaussian exploration standard deviation."""


@configclass
class RslRlPpoAlgorithmCfg(IsaacLabRslRlPpoAlgorithmCfg):
    """Isaac Lab PPO configuration extended for the SRU learning framework."""

    value_clip_param: float | None = None
    """Independent value-function clipping range. None reuses clip_param."""

    max_learning_rate: float = 1.0e-2
    """Upper bound used by PPO's adaptive KL learning-rate schedule."""

    min_learning_rate: float = 1.0e-5
    """Lower bound for PPO's adaptive KL schedule; set explicitly for smaller-LR fine-tuning."""


@configclass
class RslRlMdpoAlgorithmCfg(RslRlPpoAlgorithmCfg):
    """MDPO-specific options kept separate so PPO receives only supported fields."""

    class_name: str = "MDPO"

    distill_coef: float = 0.02
    """Mutual-distillation coefficient used by MDPO."""

    min_learning_rate: float = 1.0e-7
    """Minimum adaptive learning rate used by MDPO."""

    weight_decay: float = 0.0
    """Optimizer weight decay used by MDPO."""

    use_muon: bool = False
    """Whether MDPO should use Muon when the optimizer is available."""


@configclass
class RslRlOnPolicyRunnerCfg(IsaacLabRslRlOnPolicyRunnerCfg):
    """Isaac Lab on-policy runner configuration with SRU reward shifting."""

    reward_shifting_value: float = 0.0
    """Value added to rewards by MDPO before storage."""
